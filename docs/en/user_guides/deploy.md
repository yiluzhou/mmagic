# Deploy models with MMDeploy (optimize-2026 branch)

This page shows how to convert MMagic super-resolution models to ONNX
Runtime and TensorRT with
[MMDeploy](https://github.com/yiluzhou/mmdeploy/tree/optimize-2026), run
them, and compare their speed and outputs with the PyTorch model. On this
branch use the `optimize-2026` branch of MMDeploy, which runs on the same
stack (Python 3.13+, PyTorch 2.10+, CUDA 13) with ONNX Runtime 1.32 (on the
CPU and with the CUDA execution provider) and TensorRT 11.5, in FP32, FP16
and INT8, and adds opt-in CUDA graphs (see
[CUDA graphs](#cuda-graphs)). The released MMDeploy 1.3.1 does not run on
this stack.

MMagic has two scripts for it in `tools/deployment/`:

- `convert.py` converts a model: it builds MMDeploy's deploy config for the
  backend and precision you choose, sets the range of input sizes, and runs
  MMDeploy's converter.
- `benchmark.py` compares the converted models with the PyTorch model: the
  speed of each, and the PSNR between their outputs and those of PyTorch.

MMDeploy supports MMagic's **image super-resolution** models: one
low-resolution image in, one upscaled image out (MMDeploy's
[list](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/04-supported-codebases/mmagic.md)).
It does not support MMagic's other tasks: inpainting, matting, video
super-resolution and interpolation, image generation (GANs) and diffusion
models. The models checked on this branch are in
[Which models convert](#which-models-convert).

## Install MMDeploy

Install MMDeploy into the environment where MMagic is installed (see
[Installation](../get_started/install.md)), so that it uses your MMagic,
also an editable clone. Building MMDeploy's custom operators needs a C++
compiler, CMake, Ninja, `wget`, `unzip` and `zstd`, and its SDK also the
OpenCV C++ library. On Ubuntu:

```shell
sudo apt install build-essential cmake ninja-build wget unzip zstd libopencv-dev
```

Without root rights, `pip install cmake ninja` and
`conda install -c conda-forge --override-channels zstd` give the tools.
With the environment active:

```shell
# ONNX Runtime and TensorRT for Python, and the FP16/INT8 converters
pip install onnx==1.23.2 onnxruntime-gpu==1.32.0 onnxconverter-common==1.16.0 \
    tensorrt-cu13==11.5.0.63 h5py
# CPU only, instead: pip install onnx==1.23.2 onnxruntime==1.32.0 onnxconverter-common==1.16.0 h5py

git clone -b optimize-2026 --recursive https://github.com/yiluzhou/mmdeploy.git
cd mmdeploy
```

Then build MMDeploy's custom operators and the SDK, and install the Python
package, as described in MMDeploy's
[Build the custom operators and the SDK](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/get_started.md#build-the-custom-operators-and-the-sdk)
(on a CPU-only machine:
[CPU only](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/get_started.md#cpu-only)).
The SDK must be built with MMagic's code base, which the SDK still calls
`mmedit` (or `all`):

```shell
PPLCV_CUDA_ARCHS="86" bash tools/scripts/get_backend_sdks.sh ort-gpu trt cudnn pplcv
# set the variables it prints (ONNXRUNTIME_DIR, TENSORRT_DIR, CUDNN_DIR, PPLCV_DIR
# and LD_LIBRARY_PATH), then build the operators and the SDK
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DMMDEPLOY_TARGET_DEVICES="cpu;cuda" -DMMDEPLOY_TARGET_BACKENDS="ort;trt" \
    -DONNXRUNTIME_DIR=$ONNXRUNTIME_DIR -DTENSORRT_DIR=$TENSORRT_DIR \
    -DCUDNN_DIR=$CUDNN_DIR -Dpplcv_DIR=$PPLCV_DIR/lib/cmake/ppl \
    -DMMDEPLOY_BUILD_SDK=ON -DMMDEPLOY_BUILD_SDK_PYTHON_API=ON \
    -DMMDEPLOY_CODEBASES="mmedit" -DPython_EXECUTABLE=$(which python)
cmake --build build -j 8 && cmake --install build
pip install --no-build-isolation -e .
export PYTHONPATH=$PWD/build/lib:$PYTHONPATH          # the SDK's Python API
export LD_LIBRARY_PATH=$PWD/build/lib:$LD_LIBRARY_PATH
export MMDEPLOY_DIR=$PWD                              # for MMagic's scripts
```

`86` is the compute capability of an RTX 30 series GPU; use your GPU's
(`nvidia-smi --query-gpu=compute_cap --format=csv`). An SDK built without
`mmedit` in `MMDEPLOY_CODEBASES` cannot run MMagic models.

Check it from the MMagic folder:

```shell
python -c "import mmdeploy, mmagic; print(mmdeploy.__file__, mmagic.__file__)"
python -c "from mmdeploy_runtime import Restorer"   # only with the SDK
```

## Convert a model

```shell
python tools/deployment/convert.py configs/edsr/edsr_x4c64b16_1xb16-300k_div2k.py \
    https://download.openmmlab.com/mmediting/restorers/edsr/edsr_x4c64b16_1x16_300k_div2k_20200608-3c2af8a3.pth \
    --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/edsr_x4
```

| Target     | Backend model                                                 | Runs on  |
| ---------- | ------------------------------------------------------------- | -------- |
| `ort-fp32` | ONNX Runtime, FP32                                            | CPU, GPU |
| `ort-fp16` | ONNX Runtime, FP16 weights and compute: half the file size    | CPU, GPU |
| `ort-int8` | ONNX Runtime, static INT8, calibrated on 32 validation images | CPU      |
| `trt-fp32` | TensorRT engine, FP32                                         | GPU      |
| `trt-fp16` | TensorRT engine, FP16                                         | GPU      |
| `trt-int8` | TensorRT engine, INT8, calibrated on 32 validation images     | GPU      |

Each target gets a folder in `--work-dir` with the backend model
(`end2end.onnx` or `end2end.engine`), the deploy config the script used
(`deploy_cfg.py`), the files of the SDK (`deploy.json`, `pipeline.json`,
`detail.json`), the conversion log, and `output_pytorch.jpg` and
`output_<backend>.jpg`, the test image upscaled by both.

- **Input size.** The converted models take low-resolution images of any
  size, like the PyTorch model, and return an image `scale` times larger.
  TensorRT engines are built for a range of input sizes: by default 32 x 32
  to 512 x 512, fastest at 256 x 256 (`--min-size`, `--opt-size`,
  `--max-size`). A x4 model given 512 x 512 returns 2048 x 2048, and
  TensorRT reserves memory for the largest size, so keep `--max-size` to
  the sizes you need. `--static H W` exports for one input size.
- `--mmdeploy` (or the variable `MMDEPLOY_DIR`) is the MMDeploy folder;
  without it the script uses the folder of the installed `mmdeploy`.
- TensorRT engines run only on the GPU model and the TensorRT version that
  built them: convert them on the machine that runs them.
- **INT8 calibration** (`ort-int8`, `trt-int8`) uses the first
  `--calib-samples` (32) images of the model config's validation dataset,
  which must be there; pass `--calib-dataset-cfg calib.py` with a config
  whose `val_dataloader` reads your own images. MMDeploy calibrates with ONNX
  Runtime, which keeps the outputs of every layer for every image in
  memory, and super-resolution networks have large layer outputs: 100 whole
  DIV2K validation images used more than 60 GB of RAM for ESRGAN.
  Calibrate on small crops: add
  `dict(type='Crop', keys=['img'], crop_size=(128, 128), random_crop=False)`
  before `PackInputs` in the calibration config's pipeline. 32 crops of
  128 x 128 need a few GB.
- The script uses ONNX opset 13 (`--opset`).

The script runs MMDeploy's `tools/deploy.py`; the command it ran is at the
top of the conversion log.

### Which models convert

Checked with the released x4 checkpoints: PSNR (RGB, the config's
`crop_border`) on the 100 DIV2K validation images with MMDeploy's
`tools/test.py`, against the PyTorch model:

| Model       | PyTorch FP32 | ort-fp32 | ort-fp16 | ort-int8 (CPU) | trt-fp32 | trt-fp16 | trt-int8 |
| ----------- | ------------ | -------- | -------- | -------------- | -------- | -------- | -------- |
| SRCNN       | 27.7525      | 27.7525  | 27.7525  | 27.0984        | 27.7525  | 27.7504  | fails    |
| EDSR        | 28.9772      | 28.9772  | fails    | 28.6516        | 28.9772  | 28.9767  | 28.6015  |
| RDN         | 29.2037      | 29.2037  | fails    | 28.7821        | 29.2035  | 29.2025  | 28.6946  |
| ESRGAN      | 26.6799      | 26.6802  | fails    | 25.7693        | 26.6801  | 26.6829  | 25.8625  |
| Real-ESRNet | 27.5509      | 27.5510  | fails    | 27.2402        | 27.5510  | 27.5478  | 26.9176  |
| SwinIR      | 30.9435      | fails    | fails    | fails          | fails    | fails    | fails    |

- FP32 and FP16 give the PSNR of the PyTorch model to within 0.004 dB.
- INT8 loses 0.3 to 0.9 dB.
- `ort-fp16` fails for every model but SRCNN: ONNX Runtime stops at the
  last convolution (`Shape mismatch attempting to re-use buffer`). Use
  `trt-fp16` on the GPU.
- `trt-int8` fails for SRCNN: its bicubic upsampling is a TensorRT custom
  operator, unknown to ONNX Runtime, with which MMDeploy calibrates.
- SwinIR does not export: MMDeploy's rewrite of tensor assignment fails on
  the negative slices with which SwinIR builds its attention mask
  (`RuntimeError: Trying to create tensor with negative dimension`).

These are limits of MMDeploy, not of the models.

## Run a converted model

With MMDeploy's Python API, which uses MMagic's pre- and post-processing:

```python
from mmdeploy.apis import inference_model

result = inference_model(
    model_cfg='configs/edsr/edsr_x4c64b16_1xb16-300k_div2k.py',
    deploy_cfg='work_dirs/deploy/edsr_x4/trt-fp16/deploy_cfg.py',
    backend_files=['work_dirs/deploy/edsr_x4/trt-fp16/end2end.engine'],
    img='tests/data/image/lq/baboon_x4.png',
    device='cuda')
print(result[0].output.pred_img.shape)   # (3, 4H, 4W): RGB, values 0 to 255
```

With the SDK, without PyTorch at run time (C, C++, C# and Java have the
same API):

```python
import cv2
from mmdeploy_runtime import Restorer

restorer = Restorer('work_dirs/deploy/edsr_x4/trt-fp16', 'cuda', 0)
img = cv2.imread('tests/data/image/lq/baboon_x4.png')   # BGR, as OpenCV reads it
sr = restorer(img)                                       # (4H, 4W, 3) uint8, RGB
cv2.imwrite('baboon_sr.png', cv2.cvtColor(sr, cv2.COLOR_RGB2BGR))
```

The SDK takes a BGR image and returns an RGB image.

Evaluate a converted model on a dataset with MMDeploy's `tools/test.py`.
MMagic's super-resolution configs test on several datasets with a
`MultiTestLoop`; MMDeploy evaluates one, so make a config with the one you
want, for example Set5:

```python
_base_ = ['configs/edsr/edsr_x4c64b16_1xb16-300k_div2k.py']
test_dataloader = [
    dict(
        num_workers=4,
        persistent_workers=False,
        drop_last=False,
        sampler=dict(type='DefaultSampler', shuffle=False),
        dataset=dict(
            type='BasicImageDataset',
            metainfo=dict(dataset_type='set5', task_name='sisr'),
            data_root='data/Set5',
            data_prefix=dict(img='LRbicx4', gt='GTmod12'),
            pipeline=_base_.test_pipeline))
]
test_evaluator = [
    dict(type='Evaluator', metrics=[
        dict(type='PSNR', crop_border=4, prefix='Set5'),
        dict(type='SSIM', crop_border=4, prefix='Set5'),
    ])
]
test_cfg = dict(type='MultiTestLoop')
```

```shell
python $MMDEPLOY_DIR/tools/test.py work_dirs/deploy/edsr_x4/trt-fp16/deploy_cfg.py \
    edsr_set5.py --model work_dirs/deploy/edsr_x4/trt-fp16/end2end.engine --device cuda
```

Evaluating through the SDK (MMDeploy's `super-resolution_sdk_dynamic.py`
with the folder of the converted model) gives a wrong PSNR on this branch
(about 13.7 dB for EDSR on Set5): MMDeploy passes the RGB images of
MMagic's pipeline to the SDK, which expects BGR. The SDK itself gives the
PyTorch model's output when given BGR images, as in the example above and
in `benchmark.py`.

## Compare speed and outputs with PyTorch

```shell
python tools/deployment/benchmark.py configs/edsr/edsr_x4c64b16_1xb16-300k_div2k.py \
    edsr_x4c64b16_1x16_300k_div2k_20200608-3c2af8a3.pth \
    --work-dir work_dirs/deploy/edsr_x4 --device cuda --sdk \
    --images data/DIV2K/DIV2K_valid_LR_bicubic/X4 --num-images 50
```

runs PyTorch FP32, PyTorch with automatic mixed precision (FP16), and every
model converted into `--work-dir` (ONNX Runtime with the CUDA execution
provider on the GPU) on the same images, cropped to 128 x 128 (`--crop`),
and compares their upscaled images with those of PyTorch FP32: the PSNR,
averaged over the images and for the image that agrees least. `--device cpu`
runs the CPU models (PyTorch and ONNX Runtime). `--out results.json` saves
the table and the environment.

On an RTX 3090 (CUDA 13.4, PyTorch 2.15, ONNX Runtime 1.32, TensorRT 11.5),
EDSR x4, 50 crops of 128 x 128 from the DIV2K validation images (upscaled
to 512 x 512), batch 1:

| Model              | Network ms (batch 1) | End-to-end ms/img | PSNR to PyTorch FP32: mean / worst image | SDK ms/img | SDK vs PyTorch FP32 |
| ------------------ | -------------------- | ----------------- | ---------------------------------------- | ---------- | ------------------- |
| PyTorch FP32       | 5.34                 | 8.20              | inf dB / inf dB                          | -          | -                   |
| PyTorch AMP (FP16) | 7.66                 | 10.30             | 76.9 dB / 68.4 dB                        | -          | -                   |
| ort-fp32           | 5.16                 | 8.95              | 92.8 dB / 82.4 dB                        | 5.60       | 60.1 dB / 58.9 dB   |
| trt-fp32           | 3.29                 | 6.90              | 91.2 dB / 82.5 dB                        | 4.15       | 60.1 dB / 58.9 dB   |
| trt-fp16           | 1.68                 | 5.64              | 70.1 dB / 65.4 dB                        | 2.65       | 59.7 dB / 58.3 dB   |
| trt-int8           | 1.47                 | 5.84              | 42.0 dB / 39.2 dB                        | 2.41       | 41.9 dB / 39.2 dB   |

The SDK returns 8-bit pixels: their rounding alone gives about 59 dB
against PyTorch's floating-point output. Above about 50 dB the two images
cannot be told apart.

Network time in ms of all the models checked, same setting:

| Model       | PyTorch FP32 | PyTorch AMP | ort-fp32 | ort-fp16 | trt-fp32 | trt-fp16 | trt-int8 |
| ----------- | ------------ | ----------- | -------- | -------- | -------- | -------- | -------- |
| SRCNN       | 2.01         | 1.17        | 2.79     | 1.81     | 0.97     | 0.53     | fails    |
| EDSR        | 5.34         | 7.66        | 5.16     | fails    | 3.29     | 1.68     | 1.47     |
| RDN         | 41.17        | 27.00       | 41.10    | fails    | 35.37    | 12.89    | 6.06     |
| ESRGAN      | 47.26        | 69.33       | 40.37    | fails    | 33.49    | 17.33    | 22.91    |
| Real-ESRNet | 48.31        | 69.34       | 40.52    | fails    | 33.92    | 17.72    | 22.31    |

On the CPU (Intel Core i9-10850K, 10 cores; PyTorch and ONNX Runtime with
their default threads), 10 of the same crops, network ms:

| Model       | PyTorch FP32 | ort-fp32 | ort-fp16 | ort-int8 |
| ----------- | ------------ | -------- | -------- | -------- |
| SRCNN       | 79           | 100      | 99       | 153      |
| EDSR        | 159          | 161      | fails    | 96       |
| RDN         | 1776         | 1416     | fails    | 1377     |
| ESRGAN      | 1615         | 1397     | fails    | 1154     |
| Real-ESRNet | 1732         | 1404     | fails    | 1155     |

## CUDA graphs

MMDeploy `optimize-2026` can run ONNX Runtime (CUDA) and TensorRT models
with CUDA graphs, which launch the whole network at once instead of kernel
by kernel. Add `backend_config = dict(cuda_graph=True)` to the deploy
config (in `deploy_cfg.py`, or a config that has it as `_base_`); they
apply to the Python API (`tools/test.py`, `inference_model`), not to the
SDK, and to inputs of one size at a time (a new size records a new graph).
`benchmark.py --cuda-graph` times each GPU model both ways. Network ms per
128 x 128 image at batch 1, same run:

| Model  | TensorRT FP16 | + CUDA graph | TensorRT FP32 | + CUDA graph | ORT CUDA FP32 | + CUDA graph |
| ------ | ------------- | ------------ | ------------- | ------------ | ------------- | ------------ |
| SRCNN  | 0.53          | 0.45         | 0.97          | 0.90         | 2.71          | 2.86         |
| EDSR   | 1.92          | 1.56         | 3.30          | 3.23         | 5.14          | 5.10         |
| RDN    | 13.10         | 12.33        | 35.38         | 34.93        | 41.03         | 41.18        |
| ESRGAN | 23.51 \*      | 15.42        | 33.85         | 32.18        | 40.42         | 40.52        |

\* 17.3 ms in the run of the table above; the GPU clock varied.

The outputs are the same with and without graphs. These networks spend
their time in large convolutions, not in launching kernels, so graphs gain
little: 5 to 20 % for TensorRT FP16, nothing for ONNX Runtime.

## Which backend to use

- **NVIDIA GPU:** `trt-fp16`. It gives the PSNR of the PyTorch model to
  within 0.004 dB and runs 2.7 to 3.8 times faster than PyTorch FP32.
  `trt-int8` is faster still for EDSR and RDN but loses 0.3 to 0.9 dB, and
  is slower than `trt-fp16` for ESRGAN and Real-ESRNet.
- **CPU:** `ort-fp32`, 1.1 to 1.3 times faster than PyTorch for the large
  networks (RDN, ESRGAN, Real-ESRNet), or PyTorch itself for the small ones.
  `ort-int8` is 1.7 times faster for EDSR, but loses 0.3 to 0.9 dB, and is
  slower for SRCNN.
- PyTorch's automatic mixed precision (`--amp` in MMagic's tools) is faster
  than FP32 only for SRCNN and RDN on this GPU.
