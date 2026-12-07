# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import logging
import os
import os.path as osp
import sys

from mmengine.config import Config, DictAction
from mmengine.model import is_model_wrapper
from mmengine.runner import Runner

from mmagic.utils import print_colored_log


def use_expandable_segments():
    """Let PyTorch's CUDA allocator grow and shrink its memory segments.

    By default the allocator keeps blocks cut from fixed segments, which
    fragments memory when tensor sizes change (validation images of
    different sizes). Expandable segments keep the reserved memory close to
    what is allocated. Values in ``PYTORCH_CUDA_ALLOC_CONF`` or
    ``PYTORCH_ALLOC_CONF`` take precedence. The setting is read when CUDA
    memory is first allocated, so this must run before that. Expandable
    segments are only available on Linux. On WSL2 a job that needs more
    memory than the GPU has then fails with an out-of-memory error instead
    of spilling slowly into system memory;
    ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`` restores the
    default allocator.
    """
    names = ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF',
             'PYTORCH_HIP_ALLOC_CONF')
    if sys.platform.startswith('linux') and not any(n in os.environ
                                                    for n in names):
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def feed_channels_last(runner):
    """Make the data preprocessor of the model return channels-last (NHWC)
    image batches, so that convolutions can use the tensor-core layout."""
    import torch
    model = runner.model.module if is_model_wrapper(
        runner.model) else runner.model

    def to_channels_last(module, args, output):
        inputs = output.get('inputs') if isinstance(output, dict) else None
        if isinstance(inputs, torch.Tensor) and inputs.dim() == 4:
            output['inputs'] = inputs.contiguous(
                memory_format=torch.channels_last)
        return output

    model.data_preprocessor.register_forward_hook(to_channels_last)


def parse_args():
    parser = argparse.ArgumentParser(description='Train a model')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--resume', action='store_true', help='Whether to resume checkpoint.')
    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='enable automatic-mixed-precision training')
    parser.add_argument(
        '--amp-dtype',
        choices=['float16', 'bfloat16'],
        help='data type of the mixed-precision training enabled by --amp '
        '(default: float16). bfloat16 needs an Ampere (RTX 30 series, A100) '
        'or newer GPU.')
    parser.add_argument(
        '--channels-last',
        action='store_true',
        help='feed the model channels-last (NHWC) images, which can make '
        'convolutions faster on tensor cores, especially with --amp')
    parser.add_argument(
        '--auto-scale-lr',
        action='store_true',
        help='enable automatically scaling LR.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    # When using PyTorch version >= 2.0.0, the `torch.distributed.launch`
    # will pass the `--local-rank` parameter to `tools/train.py` instead
    # of `--local_rank`.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def main():
    use_expandable_segments()
    args = parse_args()
    if args.amp_dtype is not None and not args.amp:
        raise ValueError('`--amp-dtype` needs `--amp`.')

    # load config
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir:  # none or empty str
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    # enable automatic-mixed-precision training
    if args.amp is True:
        if ('constructor' not in cfg.optim_wrapper) or \
                cfg.optim_wrapper['constructor'] == 'DefaultOptimWrapperConstructor':  # noqa
            optim_wrapper = cfg.optim_wrapper.type
            if optim_wrapper == 'AmpOptimWrapper':
                print_colored_log(
                    'AMP training is already enabled in your config.',
                    logger='current',
                    level=logging.WARNING)
            else:
                assert optim_wrapper == 'OptimWrapper', (
                    '`--amp` is only supported when the optimizer wrapper '
                    f'`type is OptimWrapper` but got {optim_wrapper}.')
                cfg.optim_wrapper.type = 'AmpOptimWrapper'
                cfg.optim_wrapper.loss_scale = 'dynamic'
            if args.amp_dtype is not None:
                cfg.optim_wrapper.dtype = args.amp_dtype
        else:
            for key, val in cfg.optim_wrapper.items():
                if isinstance(val, dict) and 'type' in val:
                    assert val.type == 'OptimWrapper', (
                        '`--amp` is only supported when the optimizer wrapper '
                        f'`type is OptimWrapper` but got {val.type}.')
                    cfg.optim_wrapper[key].type = 'AmpOptimWrapper'
                    cfg.optim_wrapper[key].loss_scale = 'dynamic'
                    if args.amp_dtype is not None:
                        cfg.optim_wrapper[key].dtype = args.amp_dtype

    if args.resume:
        cfg.resume = True

    # build the runner from config
    runner = Runner.from_cfg(cfg)
    if args.channels_last:
        feed_channels_last(runner)

    print_colored_log(f'Working directory: {cfg.work_dir}')
    print_colored_log(f'Log directory: {runner._log_dir}')

    # start training
    runner.train()

    print_colored_log(f'Log saved under {runner._log_dir}')
    print_colored_log(f'Checkpoint saved under {cfg.work_dir}')


if __name__ == '__main__':
    main()
