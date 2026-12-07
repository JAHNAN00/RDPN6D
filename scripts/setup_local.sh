#!/usr/bin/env bash
# Run from any directory. Set PYTHON to an available Python 3.10 with ensurepip.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
# Reuse an existing data directory/link, or require an explicit server path.
DATASET_ROOT=${DATASET_ROOT:-$(readlink -f datasets 2>/dev/null || true)}
if [[ ! -d "$DATASET_ROOT" ]]; then
    echo "Set DATASET_ROOT to an existing RDPN dataset directory." >&2
    exit 1
fi
DATASET_ROOT=$(readlink -f "$DATASET_ROOT")
if [[ -e datasets || -L datasets ]]; then
    if [[ "$(readlink -f datasets)" != "$DATASET_ROOT" ]]; then
        echo "Existing datasets path differs from DATASET_ROOT: $DATASET_ROOT" >&2
        exit 1
    fi
fi
if [[ -z "${CUDA_HOME:-}" ]]; then
    NVCC=$(command -v nvcc || true)
    if [[ -z "$NVCC" ]]; then
        echo "Set CUDA_HOME to a CUDA Toolkit installation, or add nvcc to PATH." >&2
        exit 1
    fi
    CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$NVCC")")")
fi
export CUDA_HOME
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
    echo "CUDA compiler missing: $CUDA_HOME/bin/nvcc" >&2
    exit 1
fi
export CC=${CC:-gcc}
export CXX=${CXX:-g++}
export MAX_JOBS=${MAX_JOBS:-2}
# Set TORCH_CUDA_ARCH_LIST for cross-compilation; otherwise PyTorch detects GPUs.
command -v "$CC" >/dev/null
command -v "$CXX" >/dev/null
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use Python 3.10 for requirements-local.txt"'
if [[ ! -x .venv/bin/pip ]]; then
    "$PYTHON" -m venv .venv
fi
export PATH="$PWD/.venv/bin:$PATH"
python -c 'import sys; assert sys.version_info[:2] == (3, 10), "Existing .venv must use Python 3.10"'
python -m pip install --upgrade pip==24.0 'setuptools<70' wheel typing_extensions==4.10.0 numpy==1.23.5 pillow==9.5.0
# pip <24.1 accepts the upstream pytorch-lightning 1.6.0 dependency metadata.
python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple
python -m pip install -r requirements-local.txt
if [[ ! -e datasets && ! -L datasets ]]; then
    ln -s "$DATASET_ROOT" datasets
fi
mkdir -p .deps
if [[ ! -d .deps/detectron2/.git ]]; then
    git clone https://github.com/facebookresearch/detectron2.git .deps/detectron2
fi
git -C .deps/detectron2 checkout 70f454304e1a38378200459dd2dbca0f0f4a5ab4
FORCE_CUDA=1 python -m pip install --no-build-isolation ./.deps/detectron2
bash core/csrc/compile.sh
python -m pip check
mkdir -p output/setup
python -m pip freeze > output/setup/requirements-freeze.txt
