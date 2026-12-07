# Python 3.13+ and PyTorch 2.10+ (optimize-2026 branch)

The `optimize-2026` branch trains, validates and tests faster than
`modernize-2026`, with the same results; see
[Training and test speed](#training-and-test-speed). Like `modernize-2026`
it runs on Python 3.13 and 3.14, PyTorch 2.10 to 2.15, CUDA 13, NumPy 2 and
OpenCV 5, with current releases of diffusers (0.43) and transformers (5.x).
The released MMEngine and MMCV packages do not support this stack, and MMCV
publishes no wheels for it, so both are built from their `optimize-2026`
branches, and MMDetection (needed by a few models and the tests) from its
`modernize-2026` branch. The sections further down describe the older
stack and do not apply to this branch.

Tested combinations (Linux, RTX 3090):

| Python | PyTorch | torchvision | CUDA |
| ------ | ------- | ----------- | ---- |
| 3.13   | 2.15.0  | 0.29.2      | 13.4 |
| 3.13   | 2.10.0  | 0.25.0      | CPU  |
| 3.14   | 2.15.0  | 0.29.2      | CPU  |

Checked against MMagic 1.2.0dev0 on Python 3.9 and PyTorch 2.0 (with
diffusers 0.24 and transformers 4.37):

- The unit tests pass (the three ArcFace tests use random weights: the
  released ArcFace weights were hosted on download.openxlab.org.cn, which no
  longer exists).
- All 254 configs load and build their models the same way.
- Nine released super-resolution models (EDSR x2/x3/x4, SRCNN, RDN,
  ESRGAN-PSNR, ESRGAN, SwinIR, RealESRNet) give the same PSNR on Set5,
  Set14 and the DIV2K validation set within 0.0005 dB; DeepFillv2, AOT-GAN
  and StyleGAN2 produce the same images up to GPU rounding (at least 97 % of
  the pixels identical, the others within a few grey levels), and Stable
  Diffusion v1.5 (diffusers 0.43 against 0.24) the same images at 50 to
  56 dB PSNR from the same seeds.
- Short trainings on DIV2K reach the same PSNR within the seed-to-seed
  spread: EDSR x4 from scratch (5,000 iterations, two seeds) 27.82 dB on
  DIV2K val (1.2.0dev0: 27.84), ESRGAN x4 GAN training from the ESRGAN-PSNR
  model (2,000 iterations, four seeds) 26.80 dB (26.82).
- Interrupted training resumes exactly (see
  [Resume training](../user_guides/train_test.md#resume-training)).

There are three ways to set it up; pick one:

- [Conda](#conda): an environment managed by Conda, which can also provide
  the CUDA toolkit.
- [uv](#uv): a virtual environment in the MMagic folder, managed by
  [uv](https://docs.astral.sh/uv/); needs a CUDA toolkit on the system.
- [Docker](#docker): an image with everything built in; only Docker and the
  NVIDIA driver are needed on the host.

### Before you start

- **Operating system:** Linux, or Windows through WSL2. The steps were tested
  on Ubuntu under WSL2.
- **GPU and driver:** an NVIDIA GPU of compute capability 7.5 or newer
  (Turing, RTX 20 series, and later; CUDA 13 no longer supports older GPUs)
  and an NVIDIA driver for CUDA 13 (release 580 or newer). Check with
  `nvidia-smi --query-gpu=name,compute_cap --format=csv`. Under WSL2, install
  the driver on Windows only.
- **Tools (Conda and uv):** `git` and a C++ compiler (`sudo apt install build-essential` on
  Ubuntu), and a CUDA 13 toolkit for compiling MMCV's CUDA operators, which
  takes 10 to 30 minutes.

`TORCH_CUDA_ARCH_LIST` sets the GPU architectures MMCV compiles for. Use your
GPU's compute capability, for example `7.5` (RTX 20 series, T4), `8.0`
(A100), `8.6` (RTX 30 series), `8.9` (RTX 40 series, L4), `9.0` (H100) or
`12.0` (RTX 50 series); several values separated by spaces build for each.

### Conda

```shell
conda create --name mmagic python=3.13 -y
conda activate mmagic

# a CUDA 13 toolkit for compiling MMCV, from Conda or one on the system
conda install -y cuda-toolkit=13.4
export CUDA_HOME=$CONDA_PREFIX

pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"

export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8                    # parallel compile jobs; lower it if memory runs out
pip install -U pip setuptools wheel ninja numpy opencv-python-headless
pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@optimize-2026"
FORCE_CUDA=1 pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@optimize-2026"
pip install --no-build-isolation "mmdet @ git+https://github.com/yiluzhou/mmdetection.git@modernize-2026"

git clone -b optimize-2026 https://github.com/yiluzhou/mmagic.git
cd mmagic
pip install -r requirements/runtime.txt
pip install --no-build-isolation -e .
```

The PyTorch check should print `2.15.0+cu134 13.4 True`. To use a CUDA
toolkit installed on the system instead of Conda's, skip the
`conda install` line and set `CUDA_HOME` to it (for example
`/usr/local/cuda-13.4`) and add `$CUDA_HOME/bin` to `PATH`. The toolkit's
major version must be 13; another minor version also works.

MMDetection is optional: without it MMagic works, except for the few models
that use its components. It is installed from source because `mim install`
does not run on Python 3.12 and newer.

### uv

With a CUDA 13 toolkit installed on the system:

```shell
export CUDA_HOME=/usr/local/cuda-13.4   # or wherever your toolkit is
export PATH=$CUDA_HOME/bin:$PATH

git clone -b optimize-2026 https://github.com/yiluzhou/mmagic.git
cd mmagic
uv venv --python 3.13
source .venv/bin/activate

uv pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8
uv pip install setuptools wheel ninja numpy opencv-python-headless
uv pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@optimize-2026"
FORCE_CUDA=1 uv pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@optimize-2026"
uv pip install --no-build-isolation "mmdet @ git+https://github.com/yiluzhou/mmdetection.git@modernize-2026"
uv pip install -r requirements/runtime.txt
uv pip install --no-build-isolation -e .
```

### Docker

Only Docker and the NVIDIA driver are needed on the host; MMEngine, MMCV,
MMDetection and MMagic are built inside the image. Set up Docker with GPU
access as described in MMSegmentation's
[Docker](https://github.com/yiluzhou/mmsegmentation/blob/modernize-2026/docs/en/get_started.md#docker)
section (Docker Engine and the NVIDIA Container Toolkit, or Docker Desktop
on Windows), then build the image from the
[Dockerfile](https://github.com/yiluzhou/mmagic/blob/optimize-2026/docker/Dockerfile),
which starts from the official PyTorch image (PyTorch 2.15.0, CUDA 13.4,
cuDNN 9, Python 3.12):

```shell
git clone -b optimize-2026 https://github.com/yiluzhou/mmagic.git
cd mmagic
docker build -t mmagic --build-arg TORCH_CUDA_ARCH_LIST=8.6 docker/
docker run --gpus all --shm-size=8g -it \
    -v /path/to/datasets:/mmagic/data \
    -v $PWD/work_dirs:/mmagic/work_dirs \
    -v $HOME/.cache:/root/.cache \
    mmagic
```

| Build argument         | Default                             | Meaning                                                                                            |
| ---------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------- |
| `TORCH_CUDA_ARCH_LIST` | `7.5 8.0 8.6 8.9 9.0 10.0 12.0+PTX` | GPUs to compile MMCV for. One value builds much faster; the default runs on every CUDA 13 GPU.     |
| `PYTORCH`, `CUDA`      | `2.15.0`, `13.4`                    | Base image `pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn9-devel`, for example `2.10.0` and `13.0`. |
| `FORK`                 | `https://github.com/yiluzhou`       | Where the repositories are cloned from.                                                            |
| `MMAGIC_BRANCH`        | `optimize-2026`                     | Branch of MMagic.                                                                                  |
| `BRANCH`               | `optimize-2026`                     | Branch of MMEngine and MMCV.                                                                       |
| `MODERNIZE_BRANCH`     | `modernize-2026`                    | Branch of MMDetection, which has no `optimize-2026` branch.                                        |

The image is built from the branches on GitHub, not from your local files;
rebuild with `--no-cache` to pick up new commits. Your datasets appear under
`data/` in the MMagic folder, where the configs look for them; the
`.cache` mount keeps downloaded checkpoints and Hugging Face models between
containers.

### Optional extras

```shell
pip install -r requirements/optional.txt   # OpenAI CLIP, open_clip, PyQt5 (tools/gui), imageio-ffmpeg
```

Use `uv pip` instead of `pip` in a uv environment. CLIP (for CLIP loss and
Disco Diffusion) is pinned to a newer commit of
[openai/CLIP](https://github.com/openai/CLIP) than MMagic 1.2 used, because
the old one no longer installs with current setuptools; the models are the
same.

Changes you may notice:

- **diffusers and transformers:** the Stable Diffusion family, ControlNet,
  ViCo, FastComposer and AnimateDiff use current diffusers and transformers
  releases; MMagic adapts to the changes of transformers 5 (CLIP text
  encoder layout, tokenizer behaviour).
- **Stable Diffusion weights:** the Hugging Face repositories
  `runwayml/stable-diffusion-v1-5` and `runwayml/stable-diffusion-inpainting`
  no longer exist; the configs use their copies
  `stable-diffusion-v1-5/stable-diffusion-v1-5` and
  `stable-diffusion-v1-5/stable-diffusion-inpainting`.
- **ArcFace:** the face-identity loss (`IDLossModel`, `FaceIdLoss`) downloads
  its weights from download.openxlab.org.cn, which no longer exists; pass
  `ir_se50_weights` with a copy of the IR-SE50 weights to use it.
- **mediapipe** is no longer installed: MMagic does not use it, and
  mediapipe 1.x breaks the import of `controlnet_aux`.
- **face-alignment** 1.4 and newer work (it was pinned to 1.3.4).

### Check the installation

```shell
python demo/mmagic_inference_demo.py --model-name esrgan \
    --img tests/data/image/lq/baboon_x4.png --result-out-dir result.png
```

writes `result.png`, the 125 x 120 test image upscaled four times to
500 x 480 with ESRGAN (the checkpoint is downloaded on first use). Then
train or test a model as described in [Train and test](../user_guides/train_test.md).
To run super-resolution models with ONNX Runtime or TensorRT, see
[Deploy models with MMDeploy](../user_guides/deploy.md).

### Training and test speed

What is faster on the `optimize-2026` branch, by default and with the same
results (200 deterministic training iterations of EDSR and ESRGAN, with a
validation at the end, give bit-identical weights, optimizer state, losses
and validation metrics on both branches; tests give the same metrics):

- **Validation and testing:** PSNR, SSIM and the other per-image metrics
  computed on the CPU run on a background thread while the model processes
  the next images, and SSIM computes the three channels in parallel.
- **Data transfer:** a training batch goes to the GPU in a few copies
  instead of one copy per image (MMEngine `optimize-2026`), which the GPU
  no longer waits for.
- **Memory:** `tools/train.py` and `tools/test.py` enable PyTorch's
  expandable CUDA memory segments, unless `PYTORCH_CUDA_ALLOC_CONF` is set
  (set it to `expandable_segments:False` for the previous behaviour).

On one RTX 3090 with the `tools/train.py` and `tools/test.py` defaults:

| Job                                                                  | `modernize-2026` | `optimize-2026` |
| -------------------------------------------------------------------- | ---------------- | --------------- |
| Test EDSR x4 on Set5, Set14 and DIV2K val (119 images)               | 62 s             | 51 s            |
| Test ESRGAN x4, same images                                          | 99 s             | 62 s            |
| Train ESRGAN x4 (GAN, batch 16, 128 x 128 crops), time per iteration | 0.281 s          | 0.254 s         |
| Train EDSR x4 (batch 16), time per iteration                         | 0.134 s          | 0.134 s         |

The EDSR training above reads whole DIV2K images and decodes two 2K PNG
files per sample, so it waits for data on both branches; MMagic's DIV2K
configs expect the images cut into 480 x 480 sub-images
(`tools/dataset_converters/div2k`), which decode much faster.

Mixed precision is opt-in, because it changes the numerics:

- `--amp` trains with float16 autocast and dynamic loss scaling;
  `--amp-dtype bfloat16` uses bfloat16 instead (Ampere or newer GPUs).
- `--channels-last` makes the data preprocessor return channels-last (NHWC)
  batches.

For these super-resolution networks they save memory but not time on an
RTX 3090: `--amp` halves the peak memory of EDSR (0.85 -> 0.45 GB) and
ESRGAN (4.6 -> 2.7 GB), but ESRGAN trains at 0.30 s per iteration with
float16, 0.29 s with bfloat16 or with `--channels-last`, and 0.28 s with
both, against 0.25 s in full precision. With `--amp` the short trainings above
reach the PSNR of full-precision training on `modernize-2026` (two seeds,
DIV2K val): EDSR 27.82 dB (27.82), ESRGAN 26.83 dB (26.80 over four seeds,
which vary by 0.9 dB).

### Edit MMagic and train from your own folder

The Conda and uv steps install MMagic in editable mode (`-e`): Python loads
MMagic from the cloned folder, so changes to its code (a new data
augmentation, a model, a loss) take effect the next time you start
training, without reinstalling. Only MMagic needs to be installed this way;
MMEngine, MMCV and MMDetection stay as installed above. A typical layout
keeps the clone in your project folder:

```text
my_project/
├── mmagic/            # your clone of MMagic, edited as you like
├── my_config.py       # your configs
└── data/              # your datasets (or a link to them)
```

**1. Install the clone in editable mode.** For a clone in another place
than the steps above, activate the environment and install it from there:

```shell
cd my_project
git clone -b optimize-2026 https://github.com/yiluzhou/mmagic.git
pip install -r mmagic/requirements/runtime.txt
pip install --no-build-isolation -e mmagic
# in a uv environment: uv pip install ... instead of pip install ...
```

This replaces any MMagic installed in the environment before, editable or
not. An environment holds one MMagic: to work on two clones at the same
time, use one environment for each. Check which copy Python loads:

```shell
cd ~   # any folder except my_project, see below
python -c "import mmagic; print(mmagic.__file__)"
# /home/me/my_project/mmagic/mmagic/__init__.py
```

Import MMagic in Python started outside `my_project`, the folder that
directly contains the clone. Started in `my_project` (`python -c ...`, the
interactive prompt, or a script saved in `my_project`), Python takes the
clone's top-level `mmagic` folder for the package: `mmagic.__file__` prints
`None` and MMagic does not work. The tools are not affected:
`python mmagic/tools/train.py` works from `my_project`, because Python looks
for packages in the script's folder, not in the current one. To also run
your own scripts in `my_project`, install the clone with
`pip install --no-build-isolation -e mmagic --config-settings editable_mode=compat`
instead, which puts the clone's folder on Python's path.

**2. Change the code.** Edits to existing files take effect directly. A new
module has to be imported somewhere so that its classes are registered,
usually in the `__init__.py` of its folder. For example, a new transform in
`mmagic/mmagic/datasets/transforms/my_transforms.py`:

```python
from mmcv.transforms import BaseTransform

from mmagic.registry import TRANSFORMS


@TRANSFORMS.register_module()
class MyTransform(BaseTransform):

    def transform(self, results):
        ...
        return results
```

and in `mmagic/mmagic/datasets/transforms/__init__.py`, add
`from .my_transforms import MyTransform` and `'MyTransform'` to `__all__`.
Configs can then use `dict(type='MyTransform')`. Without the import,
training fails with a `KeyError` saying that `MyTransform` is not in the
transform registry.

**3. Train.** Run the clone's tools from your folder:

```shell
cd my_project
python mmagic/tools/train.py my_config.py
```

- `_base_` paths in a config are relative to the config file, so
  `my_project/my_config.py` can start from a config of the clone:
  `_base_ = ['mmagic/configs/edsr/edsr_x4c64b16_1xb16-300k_div2k.py']`.
- Dataset paths such as `data_root='data/DIV2K'`, and the default output
  folder `work_dirs/<config name>`, are relative to the folder you run the
  command in (`my_project` above), not to the clone.
- Running `python /path/to/mmagic/tools/train.py` does not by itself make
  Python use that clone: Python loads the MMagic that is installed in the
  environment. If it was installed without `-e`, your changes are ignored
  until you install the clone as in step 1.

Reinstall (step 1 again) only after moving or renaming the clone's folder
or changing `setup.py` or the `requirements/` files; `git pull` and
switching branches need no reinstall.

**Docker.** The image installs MMagic in editable mode from `/mmagic`.
Mount your clone over it, and the container uses your code:

```shell
docker run --gpus all --shm-size=8g -it \
    -v /path/to/my_project/mmagic:/mmagic \
    -v /path/to/datasets:/mmagic/data \
    -v /path/to/my_project:/project \
    mmagic
# inside the container
python tools/train.py /project/my_config.py --work-dir /project/work_dirs/my_config
```

Training works with that alone. The inferencer's model names (such as
`MMagicInferencer('esrgan')`) also need the links that the install creates
in the clone; run `pip install --no-deps --no-build-isolation -e .` once in
the container to make them. The links then belong to `root` on the host.

# Installation

In this section, you will know about:

- [Installation](#installation)
  - [Installation](#installation-1)
    - [Prerequisites](#prerequisites)
    - [Best practices](#best-practices)
    - [Customize installation](#customize-installation)
      - [CUDA Version](#cuda-version)
      - [Install MMCV without MIM](#install-mmcv-without-mim)
      - [Using MMagic with Docker](#using-mmagic-with-docker)
      - [Trouble shooting](#trouble-shooting)
    - [Developing with multiple MMagic versions](#developing-with-multiple-mmagic-versions)

## Installation

We recommend that users follow our [Best practices](#best-practices) to install MMagic.
However, the whole process is highly customizable. See [Customize installation](#customize-installation) section for more information.

### Prerequisites

In this section, we demonstrate how to prepare an environment with PyTorch.

MMagic works on Linux, Windows, and macOS. It requires:

- Python >= 3.7
- [PyTorch](https://pytorch.org/) >= 1.8
- [MMCV](https://github.com/open-mmlab/mmcv) >= 2.0.0

>

If you are experienced with PyTorch and have already installed it,
just skip this part and jump to the [next section](#best-practices). Otherwise, you can follow these steps for the preparation.

**Step 0.**
Download and install Miniconda from [official website](https://docs.conda.io/en/latest/miniconda.html).

**Step 1.**
Create a [conda environment](https://docs.conda.io/projects/conda/en/latest/user-guide/concepts/environments.html#) and activate it

```shell
conda create --name mmagic python=3.8 -y
conda activate mmagic
```

**Step 2.**
Install PyTorch following [official instructions](https://pytorch.org/get-started/locally/), e.g.

- On GPU platforms:

  ```shell
  conda install pytorch torchvision cudatoolkit=11.3 -c pytorch
  ```

- On CPU platforms:

  ```shell
  conda install pytorch=1.10 torchvision cpuonly -c pytorch
  ```

### Best practices

**Step 0.** Install [MMCV](https://github.com/open-mmlab/mmcv) using [MIM](https://github.com/open-mmlab/mim).

```shell
pip install -U openmim
mim install 'mmcv>=2.0.0'
```

**Step 1.** Install [MMEngine](https://github.com/open-mmlab/mmengine).

```shell
mim install 'mmengine'
```

Or

```shell
pip install mmengine
```

Or

```shell
pip install git+https://github.com/open-mmlab/mmengine.git
```

**Step 2.** Install MMagic.

```shell
mim install 'mmagic'
```

Or

```shell
pip install mmagic
```

Or install [MMagic](https://github.com/open-mmlab/mmagic) from the source code.

```shell
git clone https://github.com/open-mmlab/mmagic.git
cd mmagic
pip3 install -e . -v
```

**Step 5.**
Verify MMagic has been successfully installed.

```shell
cd ~
python -c "import mmagic; print(mmagic.__version__)"
# Example output: 1.0.0
```

The installation is successful if the version number is output correctly.

```{note}
You may be curious about what `-e .` means when supplied with `pip install`.
Here is the description:

- `-e` means [editable mode](https://pip.pypa.io/en/latest/cli/pip_install/#cmdoption-e).
  When `import mmagic`, modules under the cloned directory are imported.
  If `pip install` without `-e`, pip will copy cloned codes to somewhere like `lib/python/site-package`.
  Consequently, modified code under the cloned directory takes no effect unless `pip install` again.
  Thus, `pip install` with `-e` is particularly convenient for developers. If some codes are modified, new codes will be imported next time without reinstallation.
- `.` means code in this directory

You can also use `pip install -e .[all]`, which will install more dependencies, especially for pre-commit hooks and unittests.
```

### Customize installation

#### CUDA Version

When installing PyTorch, you need to specify the version of CUDA. If you are not clear on which to choose, follow our recommendations:

- For Ampere-based NVIDIA GPUs, such as GeForce 30 series and NVIDIA A100, CUDA 11 is a must.
- For older NVIDIA GPUs, CUDA 11 is backward compatible, but CUDA 10.2 offers better compatibility and is more lightweight.

Please make sure the GPU driver satisfies the minimum version requirements.
See [this table](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-major-component-versions__table-cuda-toolkit-driver-versions) for more information.

**note**
Installing CUDA runtime libraries is enough if you follow our best practices,
because no CUDA code will be compiled locally.
However, if you hope to compile MMCV from source or develop other CUDA operators,
you need to install the complete CUDA toolkit from NVIDIA's [website](https://developer.nvidia.com/cuda-downloads),
and its version should match the CUDA version of PyTorch. i.e., the specified version of cudatoolkit in `conda install` command.

#### Install MMCV without MIM

MMCV contains C++ and CUDA extensions, thus depending on PyTorch in a complex way.
MIM solves such dependencies automatically and makes the installation easier. However, it is not a must.

To install MMCV with pip instead of MIM, please follow [MMCV installation guides](https://mmcv.readthedocs.io/en/latest/get_started/installation.html).
This requires manually specifying a find-url based on PyTorch version and its CUDA version.

For example, the following command install mmcv-full built for PyTorch 1.10.x and CUDA 11.3.

```shell
pip install 'mmcv>=2.0.0' -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10/index.html
```

#### Using MMagic with Docker

We provide a [Dockerfile](https://github.com/open-mmlab/mmagic/blob/main/docker/Dockerfile) to build an image.
Ensure that your [docker version](https://docs.docker.com/engine/install/) >=19.03.

```shell
# build an image with PyTorch 1.8, CUDA 11.1
# If you prefer other versions, just modified the Dockerfile
docker build -t mmagic docker/
```

Run it with

```shell
docker run --gpus all --shm-size=8g -it -v {DATA_DIR}:/mmagic/data mmagic
```

#### Trouble shooting

If you have some issues during the installation, please first view the [FAQ](../faq.md) page.
You may [open an issue](https://github.com/open-mmlab/mmagic/issues/new/choose) on GitHub if no solution is found.

### Developing with multiple MMagic versions

The train and test scripts already modify the `PYTHONPATH` to ensure the script uses the `MMagic` in the current directory.

To use the default MMagic installed in the environment rather than that you are working with, you can remove the following line in those scripts

```shell
PYTHONPATH="$(dirname $0)/..":$PYTHONPATH
```
