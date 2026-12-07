ARG PYTORCH="2.15.0"
ARG CUDA="13.4"
ARG CUDNN="9"

FROM pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn${CUDNN}-devel

# GitHub account and branches that hold the modernized OpenMMLab repositories:
# MMAGIC_BRANCH for MMagic, BRANCH for MMEngine and MMCV, MODERNIZE_BRANCH
# for MMDetection
ARG FORK="https://github.com/yiluzhou"
ARG BRANCH="optimize-2026"
ARG MODERNIZE_BRANCH="modernize-2026"
ARG MMAGIC_BRANCH="optimize-2026"

# GPUs to compile the mmcv operators for; CUDA 13 supports compute
# capability 7.5 (Turing) and newer. Pass one value, e.g.
# --build-arg TORCH_CUDA_ARCH_LIST=8.6, for a faster build.
ARG TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9 9.0 10.0 12.0+PTX"
ENV TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}"
ENV TORCH_NVCC_FLAGS="-Xfatbin -compress-all"
ENV FORCE_CUDA="1"
ENV MAX_JOBS="8"
# PyTorch 2.12+ images install PyTorch into the system Python 3.12, which is
# marked externally managed; installing next to it is intended in this image
ENV PIP_BREAK_SYSTEM_PACKAGES="1"

# libgl1: opencv-python (a dependency of MMagic) needs it
RUN apt-get update && apt-get install -y --no-install-recommends git libglib2.0-0 libgl1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install MMagic and its OpenMMLab dependencies from source
RUN git clone -b ${MMAGIC_BRANCH} ${FORK}/mmagic.git /mmagic
WORKDIR /mmagic
RUN FORK=${FORK} BRANCH=${BRANCH} MODERNIZE_BRANCH=${MODERNIZE_BRANCH} bash .github/workflows/scripts/install_deps.sh \
    && pip install --no-cache-dir -r requirements/runtime.txt \
    && pip install --no-cache-dir --no-build-isolation -e . \
    && pip cache purge
