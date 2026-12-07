#!/usr/bin/env bash
# One complete LM13 training epoch, followed by checkpoint inference on the full test split.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
CFG=configs/local/lm13_epoch1.py
OUT=${OUT:-output/local_epoch1/lm13}
mkdir -p "$OUT"
if [[ -f "$OUT/model_final.pth" ]]; then
    echo "A completed training checkpoint exists at $OUT/model_final.pth; choose another OUT." >&2
    exit 1
fi
export OUT
python - <<'PY'
import datetime, json, os
from pathlib import Path
p=Path(os.environ['OUT'])/'run-status.json'
p.write_text(json.dumps({'stage':'training','started_at':datetime.datetime.now().astimezone().isoformat()},indent=2)+'\n')
PY
trap 'code=$?; if [[ -n "${MONITOR:-}" ]]; then kill "$MONITOR" 2>/dev/null || true; fi; if [[ $code -ne 0 ]]; then echo "FAILED exit_code=$code at $(date -Is)" > "$OUT/FAILED"; fi' EXIT
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu --format=csv -l 5 > "$OUT/gpu.csv" &
MONITOR=$!
START=$(date +%s)
set +e
python core/gdrn_modeling/main_gdrn.py --config-file "$CFG" --num-gpus 1 \
    --opts OUTPUT_DIR="$OUT" 'DATASETS.TEST=()' 2>&1 | tee "$OUT/training.log"
CODE=${PIPESTATUS[0]}
set -e
if [[ $CODE -ne 0 ]]; then kill "$MONITOR" 2>/dev/null || true; exit "$CODE"; fi
TRAIN_END=$(date +%s)
python - "$TRAIN_END" "$START" <<'PY'
import datetime, json, os, sys
from pathlib import Path
p=Path(os.environ['OUT'])/'run-status.json'; d=json.loads(p.read_text())
d.update(stage='inference',training_seconds=int(sys.argv[1])-int(sys.argv[2]),training_finished_at=datetime.datetime.now().astimezone().isoformat())
p.write_text(json.dumps(d,indent=2)+'\n')
PY
set +e
python core/gdrn_modeling/main_gdrn.py --config-file "$CFG" --num-gpus 1 --eval-only \
    --opts OUTPUT_DIR="$OUT" MODEL.WEIGHTS="$OUT/model_final.pth" 2>&1 | tee "$OUT/inference.log"
CODE=${PIPESTATUS[0]}
set -e
kill "$MONITOR" 2>/dev/null || true
if [[ $CODE -ne 0 ]]; then exit "$CODE"; fi
END=$(date +%s)
python - "$END" "$TRAIN_END" <<'PY'
import datetime, json, os, sys
from pathlib import Path
p=Path(os.environ['OUT'])/'run-status.json'; d=json.loads(p.read_text())
d.update(stage='complete',inference_seconds=int(sys.argv[1])-int(sys.argv[2]),finished_at=datetime.datetime.now().astimezone().isoformat())
p.write_text(json.dumps(d,indent=2)+'\n')
print(json.dumps(d,indent=2))
PY
python tools/summarize_epoch1.py --output-dir "$OUT" | tee "$OUT/summary.log"
