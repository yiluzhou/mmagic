#!/usr/bin/env bash
# Install MMagic's OpenMMLab dependencies: MMEngine and MMCV from the
# optimize-2026 branches, MMDetection from modernize-2026 (it has no optimize
# branch).
#
# Upstream mmengine, mmcv and mmdetection have no releases for Python 3.13+,
# NumPy 2 and PyTorch 2.10+, so they are built from source. PyTorch and
# torchvision must already be installed. mmcv compiles its CUDA operators
# when CUDA is visible or FORCE_CUDA=1 is set (then CUDA_HOME must point to a
# CUDA toolkit matching PyTorch's CUDA version), and only CPU operators
# otherwise. mmdet is needed by a few models and the tests. Used by CI and
# docker/Dockerfile, and mirrors the commands in docs/en/get_started/install.md.
#
#   FORK=https://github.com/<user> BRANCH=optimize-2026 bash install_deps.sh
set -euxo pipefail
FORK=${FORK:-https://github.com/yiluzhou}
BRANCH=${BRANCH:-optimize-2026}
MODERNIZE_BRANCH=${MODERNIZE_BRANCH:-modernize-2026}

python -m pip install -U pip setuptools wheel ninja numpy \
    opencv-python-headless
python -m pip install "mmengine @ git+${FORK}/mmengine.git@${BRANCH}"
python -m pip install --no-build-isolation -v \
    "mmcv @ git+${FORK}/mmcv.git@${BRANCH}"
python -m pip install --no-build-isolation \
    "mmdet @ git+${FORK}/mmdetection.git@${MODERNIZE_BRANCH}"
