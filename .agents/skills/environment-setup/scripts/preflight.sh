#!/usr/bin/env bash
# Read-only prerequisites check. Run from the RDPN6D repository root.
set -euo pipefail
fail() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }
[[ -f scripts/setup_local.sh && -f requirements.txt ]] || fail 'Run from the RDPN6D repository root.'
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Use Linux x86_64 for this tested environment.'
PYTHON=${PYTHON:-python3.10}
for tool in "$PYTHON" git curl make gcc "${CC:-gcc}" "${CXX:-g++}" nvidia-smi; do
    command -v "$tool" >/dev/null || fail "Missing command: $tool"
done
"$PYTHON" - <<'PY'
import ensurepip
from pathlib import Path
import sys
import sysconfig
import venv
assert sys.version_info[:2] == (3, 10), 'Select Python 3.10 with PYTHON.'
header = Path(sysconfig.get_path('include')) / 'Python.h'
assert header.is_file(), f'Install Python development headers: {header}'
print(f'Python: {sys.executable} ({sys.version.split()[0]}); header: {header}')
PY
if [[ -z ${CUDA_HOME:-} ]]; then
    NVCC=$(command -v nvcc) || fail 'Set CUDA_HOME or add nvcc to PATH.'
    CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$NVCC")")")
fi
[[ -x "$CUDA_HOME/bin/nvcc" ]] || fail "Missing CUDA compiler: $CUDA_HOME/bin/nvcc"
printf 'CUDA_HOME=%s CC=%s CXX=%s MAX_JOBS=%s\n' "$CUDA_HOME" "${CC:-gcc}" "${CXX:-g++}" "${MAX_JOBS:-2}"
"$CUDA_HOME/bin/nvcc" --version
"${CC:-gcc}" --version | head -n 1
"${CXX:-g++}" --version | head -n 1
nvidia-smi
DATASET_ROOT=${DATASET_ROOT:-$(readlink -f datasets 2>/dev/null || true)}
[[ -n "$DATASET_ROOT" && -d "$DATASET_ROOT" ]] || fail 'Set DATASET_ROOT to an existing RDPN dataset directory.'
DATASET_ROOT=$(readlink -f "$DATASET_ROOT")
if [[ -e datasets || -L datasets ]]; then
    [[ $(readlink -f datasets) == "$DATASET_ROOT" ]] || fail 'Existing datasets path differs from DATASET_ROOT; preserve it and choose the correct directory.'
fi
for path in BOP_DATASETS/lm/models BOP_DATASETS/lm/image_set BOP_DATASETS/lm/test/xyz_crop \
    BOP_DATASETS/lm/train_pbr BOP_DATASETS/lmo/test lm_imgn/image_set VOCdevkit/VOC2012/JPEGImages; do
    [[ -d "$DATASET_ROOT/$path" ]] || fail "Missing data directory: $DATASET_ROOT/$path (see references/datasets.md)"
done
printf 'PASS: prerequisites and dataset layout. DATASET_ROOT=%s\n' "$DATASET_ROOT"
printf 'Next: bash scripts/setup_local.sh; then bash scripts/check_local.sh\n'
