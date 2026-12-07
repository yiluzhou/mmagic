# Copyright (c) OpenMMLab. All rights reserved.
"""Convert an MMagic super-resolution model to ONNX Runtime and TensorRT.

    python tools/deployment/convert.py CONFIG CHECKPOINT \
        --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/edsr_x4

For each target, picks MMDeploy's super-resolution deploy config, sets the
range of input sizes, saves it as ``<work-dir>/<target>/deploy_cfg.py`` and
runs MMDeploy's ``tools/deploy.py``, which writes the backend model
(``end2end.onnx`` or ``end2end.engine``) and the files of the MMDeploy SDK
into the same folder. ``tools/deployment/benchmark.py`` then compares the
speed and the outputs of the converted models with the PyTorch model.

MMDeploy supports MMagic's image super-resolution models (single image in,
upscaled image out: EDSR, SRCNN, RDN, ESRGAN, Real-ESRGAN, ...; SwinIR does
not export yet); other MMagic tasks (inpainting, matting, generation, video
super-resolution, diffusion) are not supported by MMDeploy. See
docs/en/user_guides/deploy.md for what was checked.

Targets:

============  ===================================================  ======
Target        Backend model                                        Device
============  ===================================================  ======
ort-fp32      ONNX Runtime, FP32 (runs on the CPU and the CUDA EP)  any
ort-fp16      ONNX Runtime, FP16 weights and compute               any
ort-int8      ONNX Runtime, static INT8 (calibrated)               any
trt-fp32      TensorRT engine, FP32                                 GPU
trt-fp16      TensorRT engine, FP16                                 GPU
trt-int8      TensorRT engine, INT8                                 GPU
============  ===================================================  ======

The models take low-resolution images of any size (dynamic height and
width). TensorRT engines are built for a range of input sizes, by default
32 x 32 to 512 x 512 (MMDeploy's), optimized for 256 x 256
(``--min-size``, ``--opt-size`` and ``--max-size`` change it); the output
is ``scale`` times larger. ``--static H W`` exports for one input size.
INT8 targets calibrate on the first ``--calib-samples`` (32) images of the
model config's validation dataset (``--calib-dataset-cfg`` to use another
one); ONNX Runtime keeps the activations of all of them in memory, so use
small images or crops (whole DIV2K images use tens of GB).
TensorRT engines run only on the GPU model and TensorRT version that built
them.
"""
import argparse
import os
import os.path as osp
import subprocess
import sys
import time

from mmengine.config import Config

# MMDeploy deploy configs for each target: the task config in MMDeploy's
# configs/mmagic/super-resolution and the backend config in
# configs/_base_/backends. MMDeploy has no ONNX Runtime INT8 config for
# super-resolution; the generic backend config works with the task config.
TASK_CFG = 'mmagic/super-resolution/super-resolution_dynamic.py'
DEPLOY_CFGS = {
    'ort-fp32': 'onnxruntime.py',
    'ort-fp16': 'onnxruntime-fp16.py',
    'ort-int8': 'onnxruntime-int8.py',
    'trt-fp32': 'tensorrt.py',
    'trt-fp16': 'tensorrt-fp16.py',
    'trt-int8': 'tensorrt-int8.py',
}
TARGETS = list(DEPLOY_CFGS)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert an MMagic super-resolution model with MMDeploy')
    parser.add_argument('config', help='model config file')
    parser.add_argument('checkpoint', help='checkpoint file or URL')
    parser.add_argument(
        '--targets',
        nargs='+',
        default=['ort-fp32'],
        choices=TARGETS,
        help='backends and precisions to convert to')
    parser.add_argument(
        '--work-dir',
        required=True,
        help='output folder; each target gets a subfolder')
    parser.add_argument(
        '--mmdeploy',
        default=os.environ.get('MMDEPLOY_DIR'),
        help='MMDeploy source folder (with tools/ and configs/). Defaults '
        'to $MMDEPLOY_DIR, or the folder of the installed mmdeploy package')
    parser.add_argument(
        '--img',
        default=osp.join(
            osp.dirname(__file__), '../../tests/data/image/lq/baboon_x4.png'),
        help='low-resolution image for the export and the check of '
        'tools/deploy.py')
    parser.add_argument(
        '--device',
        default='cuda',
        help='device for the conversion (TensorRT needs cuda)')
    parser.add_argument(
        '--calib-dataset-cfg',
        help='config whose val_dataloader gives the INT8 calibration '
        'images (default: the model config\'s)')
    parser.add_argument(
        '--calib-samples',
        type=int,
        default=32,
        help='number of images that INT8 targets calibrate on. ONNX '
        'Runtime keeps the activations of every calibration image in '
        'memory: use small images (crop them in the calibration config\'s '
        'pipeline), whole 2K images take tens of GB')
    parser.add_argument(
        '--deploy-cfg',
        help='use this deploy config instead of picking one (one target)')
    parser.add_argument(
        '--opset',
        type=int,
        default=13,
        help='ONNX opset version (MMDeploy\'s configs use 11; 13 exports '
        'the attention of SwinIR with PyTorch 2.x)')
    parser.add_argument(
        '--static',
        type=int,
        nargs=2,
        metavar=('H', 'W'),
        help='export for one input size H x W')
    parser.add_argument(
        '--min-size',
        type=int,
        nargs=2,
        default=[32, 32],
        metavar=('H', 'W'),
        help='smallest input of TensorRT engines')
    parser.add_argument(
        '--opt-size',
        type=int,
        nargs=2,
        default=[256, 256],
        metavar=('H', 'W'),
        help='input size TensorRT optimizes for')
    parser.add_argument(
        '--max-size',
        type=int,
        nargs=2,
        default=[512, 512],
        metavar=('H', 'W'),
        help='largest input of TensorRT engines')
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='skip targets whose backend model exists already')
    return parser.parse_args()


def find_mmdeploy(path):
    if path is None:
        try:
            import mmdeploy
        except ImportError:
            sys.exit('mmdeploy is not installed; install it (see '
                     'docs/en/user_guides/deploy.md) or pass --mmdeploy')
        path = osp.dirname(osp.dirname(osp.abspath(mmdeploy.__file__)))
    if not osp.isfile(osp.join(path, 'tools', 'deploy.py')):
        sys.exit(f'{path} is not an MMDeploy source folder (no '
                 'tools/deploy.py); pass --mmdeploy /path/to/mmdeploy')
    return osp.abspath(path)


def build_deploy_cfg(mmdeploy_dir, target, args, out_path):
    base = [
        osp.join(mmdeploy_dir, 'configs', TASK_CFG),
        osp.join(mmdeploy_dir, 'configs', '_base_', 'backends',
                 DEPLOY_CFGS[target])
    ]
    deploy_cfg = Config.fromfile(base[0])
    deploy_cfg.merge_from_dict(Config.fromfile(base[1]).to_dict())
    deploy_cfg.onnx_config.opset_version = args.opset
    if deploy_cfg.get('calib_config'):
        deploy_cfg.calib_config.num_samples = args.calib_samples
    if args.static:
        h, w = args.static
        deploy_cfg.onnx_config.input_shape = [w, h]
        deploy_cfg.onnx_config.pop('dynamic_axes', None)
    if target.startswith('trt'):
        if args.static:
            min_hw = opt_hw = max_hw = list(args.static)
        else:
            min_hw, opt_hw, max_hw = (list(args.min_size), list(args.opt_size),
                                      list(args.max_size))
        deploy_cfg.backend_config.common_config = dict(
            deploy_cfg.backend_config.get('common_config', {}),
            max_workspace_size=1 << 32)
        deploy_cfg.backend_config.model_inputs = [
            dict(
                input_shapes=dict(
                    input=dict(
                        min_shape=[1, 3] + min_hw,
                        opt_shape=[1, 3] + opt_hw,
                        max_shape=[1, 3] + max_hw)))
        ]
    deploy_cfg.dump(out_path)
    return ' + '.join(osp.basename(b) for b in base)


def main():
    args = parse_args()
    mmdeploy_dir = find_mmdeploy(args.mmdeploy)
    os.makedirs(args.work_dir, exist_ok=True)
    if args.deploy_cfg and len(args.targets) != 1:
        sys.exit('--deploy-cfg needs exactly one target')
    print(f'MMDeploy: {mmdeploy_dir}')

    failed = []
    for target in args.targets:
        out = osp.abspath(osp.join(args.work_dir, target))
        os.makedirs(out, exist_ok=True)
        deploy_cfg = osp.join(out, 'deploy_cfg.py')
        if args.deploy_cfg:
            Config.fromfile(args.deploy_cfg).dump(deploy_cfg)
            base = args.deploy_cfg
        else:
            base = build_deploy_cfg(mmdeploy_dir, target, args, deploy_cfg)
        model_file = 'end2end.engine' if target.startswith('trt') \
            else 'end2end.onnx'
        if args.skip_existing and osp.exists(osp.join(out, model_file)):
            print(f'[{target}] exists: {out}')
            continue
        device = 'cuda' if target.startswith('trt') else args.device
        cmd = [
            sys.executable,
            osp.join(mmdeploy_dir, 'tools',
                     'deploy.py'), deploy_cfg, args.config, args.checkpoint,
            args.img, '--work-dir', out, '--device', device, '--dump-info'
        ]
        if args.calib_dataset_cfg and target in ('ort-int8', 'trt-int8'):
            cmd += ['--calib-dataset-cfg', args.calib_dataset_cfg]
        print(f'[{target}] {base} -> {out}', flush=True)
        t0 = time.time()
        with open(osp.join(out, 'convert.log'), 'w') as log:
            ret = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        ok = ret.returncode == 0 and osp.exists(osp.join(out, model_file))
        if not ok:
            # a failed FP16/INT8 conversion can leave the FP32 export as
            # end2end.onnx; remove it so that it is not taken for the target
            for f in ('end2end.onnx', 'end2end.engine'):
                if osp.exists(osp.join(out, f)):
                    os.remove(osp.join(out, f))
        print(f'[{target}] {"done" if ok else "FAILED"} in '
              f'{time.time() - t0:.0f} s (log: {out}/convert.log)')
        if not ok:
            failed.append(target)
    if failed:
        sys.exit(f'Failed: {" ".join(failed)}')


if __name__ == '__main__':
    main()
