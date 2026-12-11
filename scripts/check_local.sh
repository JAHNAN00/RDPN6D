#!/usr/bin/env bash
# End-to-end, bounded verification using real LM RGB-D data and official entry points.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
CFG=configs/local/lm_ape_smoke.py
CKPT=pretrained_models/rdpn_lm_ape.pth
mkdir -p output/local_smoke output/setup pretrained_models
if [[ ! -s "$CKPT" ]]; then
    curl -fL --retry 3 \
        'https://huggingface.co/NTU-AI2Lab/RDPN/resolve/68d869c0f3c725a4c5210261418be3f691053dc7/checkpoints/lmso/ape.pth?download=true' \
        -o "$CKPT.part"
    mv "$CKPT.part" "$CKPT"
fi
echo "e3a443bcfba385aa6999d54eca38fd0e03efa7b25356c7237d974a2878acb700  $CKPT" | sha256sum -c -
python -m pip check | tee output/setup/pip-check.log
python tools/check_local_env.py 2>&1 | tee output/setup/environment-check.log
python core/gdrn_modeling/main_gdrn.py --config-file "$CFG" --num-gpus 1 --eval-only \
    --opts MODEL.WEIGHTS="$CKPT" OUTPUT_DIR=output/local_smoke/official_inference \
    2>&1 | tee output/local_smoke/official-inference.log
python core/gdrn_modeling/main_gdrn.py --config-file "$CFG" --num-gpus 1 \
    2>&1 | tee output/local_smoke/training.log
python core/gdrn_modeling/main_gdrn.py --config-file "$CFG" --num-gpus 1 --eval-only \
    --opts MODEL.WEIGHTS=output/local_smoke/train/model_final.pth OUTPUT_DIR=output/local_smoke/reload_inference \
    2>&1 | tee output/local_smoke/reload-inference.log
python tools/summarize_local_smoke.py | tee output/local_smoke/verification.log
