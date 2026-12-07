# Copyright (c) OpenMMLab. All rights reserved.
"""Compare the speed and outputs of PyTorch and MMDeploy backend models (MMagic
super-resolution).

    python tools/deployment/benchmark.py CONFIG CHECKPOINT \
        --work-dir work_dirs/deploy/edsr_x4 --device cuda

Reads the models that ``tools/deployment/convert.py`` wrote into the
subfolders of ``--work-dir`` and times, on the same images:

- **network**: the network alone, from the preprocessed input tensor on the
  device to the raw outputs (PyTorch ``mode='tensor'``, the backend through
  MMDeploy's wrapper), per batch of ``--batch-size``;
- **end-to-end**: from a decoded low-resolution image (a NumPy array in
  memory) to the upscaled image, through the test pipeline, the data
  preprocessor, the network and the conversion back to pixel values, per
  image;
- **SDK** (``--sdk``): the same with the MMDeploy SDK's Python API
  (``mmdeploy_runtime``), whose pre- and post-processing are written in C++.

It also compares the end-to-end outputs of every backend with those of
PyTorch FP32: the PSNR between the two upscaled images (pixel values 0 to
255), averaged over the images and for the image that agrees least. All
images are cropped to the same size (``--crop``, top-left, 128 x 128 by
default; it must lie within the input range of the TensorRT engines), so
the network and end-to-end times are for one input size. Times are
the lowest median of three rounds of ``--iters / 3`` calls, after
``--warmup`` calls; on the GPU each
call waits for the GPU to finish.
"""
import argparse
import json
import os.path as osp
import platform
import statistics
import sys
import time
from copy import deepcopy

import mmcv
import numpy as np
import torch
from mmengine.config import Config

TARGETS = ('ort-fp32', 'ort-fp16', 'ort-int8', 'trt-fp32', 'trt-fp16',
           'trt-int8')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compare PyTorch and MMDeploy backend models')
    parser.add_argument('config', help='model config file')
    parser.add_argument('checkpoint', help='checkpoint file or URL')
    parser.add_argument(
        '--work-dir',
        required=True,
        help='folder written by tools/deployment/convert.py')
    parser.add_argument(
        '--targets',
        nargs='+',
        choices=TARGETS,
        help='converted models to compare (default: all in --work-dir)')
    parser.add_argument('--device', default='cuda', help='cuda or cpu')
    parser.add_argument(
        '--images',
        default=osp.join(osp.dirname(__file__), '../../tests/data/image/lq'),
        help='image folder, searched recursively (images are used in turn)')
    parser.add_argument(
        '--num-images',
        type=int,
        default=50,
        help='at most this many images, also for the output comparison')
    parser.add_argument(
        '--crop',
        type=int,
        default=128,
        help='crop the low-resolution images to this size (top-left); '
        'images that are smaller are skipped')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--iters', type=int, default=300)
    parser.add_argument(
        '--no-amp',
        action='store_true',
        help='leave out PyTorch with automatic mixed precision (FP16)')
    parser.add_argument(
        '--cuda-graph',
        action='store_true',
        help='also time the GPU backends with CUDA graphs (MMDeploy '
        'optimize-2026 branch)')
    parser.add_argument(
        '--sdk',
        action='store_true',
        help='also time the MMDeploy SDK (needs mmdeploy_runtime)')
    parser.add_argument('--out', help='write the results to this JSON file')
    return parser.parse_args()


# ------------------------------------------------------------------ timing


def median_ms(fn, warmup, iters, sync, rounds=3):
    """The lowest of the medians of ``rounds`` rounds of ``iters // rounds``
    calls, which is less sensitive to other load and clock changes than one
    median."""
    for _ in range(warmup):
        fn()
    if sync:
        torch.cuda.synchronize()
    medians = []
    for _ in range(rounds):
        times = []
        for _ in range(max(1, iters // rounds)):
            t0 = time.perf_counter()
            fn()
            if sync:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        medians.append(statistics.median(times))
    return min(medians)


class Cycle:

    def __init__(self, items):
        self.items, self.i = items, 0

    def __call__(self):
        item = self.items[self.i % len(self.items)]
        self.i += 1
        return item


# ------------------------------------------------- codebase-specific parts


def prepare_model_cfg(cfg):
    """Nothing to change for super-resolution models."""
    return cfg


def summarize(sample):
    """The upscaled image, (C, H, W) float values in [0, 255]."""
    return sample.output.pred_img.float().clamp(0, 255).cpu().numpy()


def summarize_sdk(out):
    """The SDK restorer takes a BGR image (as OpenCV decodes it) and returns an
    (H, W, C) uint8 image in RGB order, like the PyTorch model."""
    return np.asarray(out, dtype=np.float32).transpose(2, 0, 1)


def compare(ref, other):
    if ref.shape != other.shape:
        return dict(psnr=0.0)
    mse = float(((ref.astype(np.float64) - other)**2).mean())
    return dict(psnr=float('inf') if mse == 0 else 10 * np.log10(255**2 / mse))


def merge_comparisons(items):
    if not items:
        return {}
    return dict(
        psnr=round(float(np.mean([c['psnr'] for c in items])), 2),
        worst_image=round(min(c['psnr'] for c in items), 2))


def format_comparison(c):
    if not c:
        return '-'
    return f'{c["psnr"]:.1f} dB / {c["worst_image"]:.1f} dB'


COMPARISON_HEADER = ('PSNR to PyTorch FP32: mean / worst image')


def pytorch_net(model):
    """The network from the input tensor to the upscaled tensor."""
    return lambda x, samples: model(x, mode='tensor')


def sdk_model(work_dir, device, cfg):
    from mmdeploy_runtime import Restorer
    return Restorer(
        model_path=work_dir, device_name=device.split(':')[0], device_id=0)


# ------------------------------------------------------------ main logic


def load_images(path, num, crop):
    exts = ('.jpg', '.jpeg', '.png', '.bmp')
    if osp.isdir(path):
        import os
        files = sorted(
            osp.join(root, f) for root, _, names in os.walk(path)
            for f in names if f.lower().endswith(exts))
    else:
        files = [path]
    imgs = [mmcv.imread(f) for f in files]
    imgs = [img[:crop, :crop] for img in imgs if min(img.shape[:2]) >= crop]
    if not imgs:
        sys.exit(f'No images of at least {crop} x {crop} in {path}')
    return imgs[:num]


def found_targets(work_dir, wanted):
    out = []
    for t in wanted or TARGETS:
        d = osp.join(work_dir, t)
        f = osp.join(
            d, 'end2end.engine' if t.startswith('trt') else 'end2end.onnx')
        if osp.exists(f) and osp.exists(osp.join(d, 'deploy_cfg.py')):
            out.append((t, d, f))
        elif wanted:
            sys.exit(f'{t}: no converted model in {d}')
    return out


def environment(device):
    info = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        cpu=platform.processor() or platform.machine())
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    info['cpu'] = line.split(':', 1)[1].strip()
                    break
    except OSError:
        pass
    if device.startswith('cuda'):
        info['gpu'] = torch.cuda.get_device_name()
    for mod in ('mmdeploy', 'onnxruntime', 'tensorrt'):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    return info


def main():
    args = parse_args()
    from mmdeploy.apis.utils import build_task_processor
    from mmdeploy.utils import get_input_shape

    device = args.device
    on_gpu = device.startswith('cuda')
    if on_gpu:
        torch.backends.cudnn.benchmark = True
    targets = found_targets(args.work_dir, args.targets)
    if not targets:
        sys.exit(f'No converted models in {args.work_dir}; run '
                 'tools/deployment/convert.py first')
    images = load_images(args.images, args.num_images, args.crop)
    model_cfg = prepare_model_cfg(Config.fromfile(args.config))
    rows = []

    def run_rows(name, model, task, input_shape, run_net, sdk=None):

        def make_data(img):
            # MMDeploy's create_input drops the test pipeline's
            # LoadImageFromFile, which converts to RGB, for arrays: give it
            # the RGB image the pipeline would make from the file
            data, _ = task.create_input(img[..., ::-1].copy(), input_shape)
            return data

        # end-to-end outputs on every image, then times
        with torch.no_grad():
            outs = [
                summarize(model.test_step(make_data(img))[0]) for img in images
            ]
            next_img = Cycle(images)
            e2e = median_ms(lambda: model.test_step(make_data(next_img())),
                            args.warmup, args.iters, on_gpu)
            batch = [images[i % len(images)] for i in range(args.batch_size)]
            data, _ = task.create_input([b[..., ::-1].copy() for b in batch],
                                        input_shape)
            prep = model.data_preprocessor(data, False)
            inputs, samples = prep['inputs'], prep['data_samples']
            net = median_ms(lambda: run_net(inputs, samples), args.warmup,
                            args.iters, on_gpu)
        row = dict(
            name=name,
            network_ms=round(net, 3),
            e2e_ms=round(e2e, 3),
            outputs=outs)
        if sdk is not None:
            try:
                # the SDK raises RuntimeError for models it cannot run
                det = sdk_model(sdk, device, model_cfg)
                row['sdk_outputs'] = [
                    summarize_sdk(det(img)) for img in images
                ]
                next_img = Cycle(images)
                row['sdk_ms'] = round(
                    median_ms(lambda: det(next_img()), args.warmup, args.iters,
                              False), 3)
            except Exception as e:  # noqa: BLE001
                row['sdk_error'] = repr(e)[:200]
                print(f'{name}: the MMDeploy SDK cannot run this model '
                      f'({e!r:.200}); SDK skipped')
        rows.append(row)
        print(
            f'{name:28s} network {net:8.3f} ms   end-to-end {e2e:8.3f} ms' +
            (f'   SDK {row["sdk_ms"]:8.3f} ms' if 'sdk_ms' in row else ''),
            flush=True)

    # PyTorch
    first_cfg = Config.fromfile(osp.join(targets[0][1], 'deploy_cfg.py'))
    task = build_task_processor(model_cfg, first_cfg, device)
    input_shape = get_input_shape(first_cfg)
    model = task.build_pytorch_model(args.checkpoint).eval().to(device)
    run_rows('PyTorch FP32', model, task, input_shape, pytorch_net(model))
    if on_gpu and not args.no_amp:

        def amp(fn):

            def wrapped(*a, **k):
                with torch.autocast('cuda', dtype=torch.float16):
                    return fn(*a, **k)

            return wrapped

        class AmpModel:

            def __init__(self, m):
                self.m = m
                self.data_preprocessor = m.data_preprocessor
                self.test_step = amp(m.test_step)

        run_rows('PyTorch AMP (FP16)', AmpModel(model), task, input_shape,
                 amp(pytorch_net(model)))
    model = None
    if on_gpu:
        torch.cuda.empty_cache()

    # backends
    for target, folder, model_file in targets:
        if target.startswith('trt') and not on_gpu:
            continue
        if target == 'ort-int8' and on_gpu:
            print(f'{target}: skipped on the GPU (INT8 ONNX models are for '
                  'the CPU)')
            continue
        deploy_cfg = Config.fromfile(osp.join(folder, 'deploy_cfg.py'))
        variants = [(False, deploy_cfg)]
        if args.cuda_graph and on_gpu:
            cg = deepcopy(deploy_cfg)
            cg.backend_config['cuda_graph'] = True
            variants.append((True, cg))
        for graph, cfg in variants:
            task = build_task_processor(model_cfg, cfg, device)
            backend = task.build_backend_model([model_file])
            # MMDeploy leaves the backend model's data preprocessor on the
            # CPU; the network inputs must be on the backend's device
            backend.data_preprocessor.to(device)
            wrapper, input_name = backend.wrapper, backend.input_name
            name = target + (' + CUDA graph' if graph else '')
            run_rows(
                name,
                backend,
                task,
                get_input_shape(cfg),
                lambda x, _: wrapper({input_name: x}),
                sdk=folder if args.sdk and not graph else None)
            backend = wrapper = None
            if on_gpu:
                torch.cuda.empty_cache()

    # comparisons with PyTorch FP32
    ref = rows[0]['outputs']
    for row in rows:
        row['vs_pytorch'] = merge_comparisons(
            [compare(r, o) for r, o in zip(ref, row.pop('outputs'))])
        if 'sdk_outputs' in row:
            row['sdk_vs_pytorch'] = merge_comparisons(
                [compare(r, o) for r, o in zip(ref, row.pop('sdk_outputs'))])

    env = environment(device)
    print(f'\n{args.config}, device {device}, batch {args.batch_size} for '
          f'the network, {len(images)} images')
    print(', '.join(f'{k} {v}' for k, v in env.items()))
    sdk_col = any('sdk_ms' in r or 'sdk_error' in r for r in rows)
    head = [
        'Model', f'Network ms (batch {args.batch_size})', 'End-to-end ms/img',
        COMPARISON_HEADER
    ]
    if sdk_col:
        head += ['SDK ms/img', 'SDK vs PyTorch FP32']
    print('| ' + ' | '.join(head) + ' |')
    print('|' + '|'.join('---' for _ in head) + '|')
    for r in rows:
        cells = [
            r['name'], f'{r["network_ms"]:.2f}', f'{r["e2e_ms"]:.2f}',
            format_comparison(r['vs_pytorch'])
        ]
        if sdk_col:
            cells += [
                f'{r["sdk_ms"]:.2f}' if 'sdk_ms' in r else
                ('error' if 'sdk_error' in r else '-'),
                format_comparison(r.get('sdk_vs_pytorch'))
            ]
        print('| ' + ' | '.join(cells) + ' |')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(
                dict(
                    config=args.config,
                    device=device,
                    batch_size=args.batch_size,
                    images=len(images),
                    environment=env,
                    rows=rows),
                f,
                indent=1)


if __name__ == '__main__':
    main()
