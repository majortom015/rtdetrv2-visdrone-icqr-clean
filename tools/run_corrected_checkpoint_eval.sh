#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-configs/rtdetrv2/rtdetrv2_r18vd_120e_visdrone10_4090d.yml}
SOURCE_DIR=${2:-output/rtdetrv2_r18vd_120e_visdrone10_4090d}
EVAL_DIR=${3:-output/rtdetrv2_r18vd_120e_visdrone10_corrected_eval}
PACKAGE=${4:-/root/autodl-tmp/rtdetrv2_visdrone10_corrected_eval.tar.gz}

if [[ ! -f "$CONFIG" ]]; then
  echo "Missing config: $CONFIG" >&2
  exit 1
fi

if [[ ! -d "$SOURCE_DIR" ]]; then
  echo "Missing source checkpoint dir: $SOURCE_DIR" >&2
  exit 1
fi

if ! grep -q "remap_category_offset: 1" configs/dataset/visdrone10_detection.yml; then
  echo "configs/dataset/visdrone10_detection.yml must contain remap_category_offset: 1" >&2
  exit 1
fi

if ! grep -q "remap_mscoco_category: False" configs/dataset/visdrone10_detection.yml; then
  echo "configs/dataset/visdrone10_detection.yml must contain remap_mscoco_category: False" >&2
  exit 1
fi

if ! grep -q "remap_category_offset" src/zoo/rtdetr/rtdetr_postprocessor.py; then
  echo "src/zoo/rtdetr/rtdetr_postprocessor.py has not been patched" >&2
  exit 1
fi

rm -rf "$EVAL_DIR"
mkdir -p "$EVAL_DIR/logs" "$EVAL_DIR/provenance"

mapfile -t CHECKPOINTS < <(find "$SOURCE_DIR" -maxdepth 1 -type f -name "checkpoint*.pth" | sort)
if [[ -f "$SOURCE_DIR/last.pth" ]]; then
  CHECKPOINTS+=("$SOURCE_DIR/last.pth")
fi

if [[ ${#CHECKPOINTS[@]} -eq 0 ]]; then
  echo "No checkpoints found in $SOURCE_DIR" >&2
  exit 1
fi

for ckpt in "${CHECKPOINTS[@]}"; do
  name=$(basename "$ckpt" .pth)
  echo "===== Evaluating $name ====="
  python tools/train.py \
    -c "$CONFIG" \
    -d cuda \
    --use-amp \
    --test-only \
    -r "$ckpt" \
    -u output_dir="./$EVAL_DIR/$name" \
    2>&1 | tee "$EVAL_DIR/logs/$name.log"
done

python tools/collect_coco_eval_logs.py \
  --log-dir "$EVAL_DIR/logs" \
  --out-dir "$EVAL_DIR"

python - "$SOURCE_DIR" "$EVAL_DIR" <<'PY'
import csv
import shutil
import sys
from pathlib import Path

source_dir = Path(sys.argv[1])
eval_dir = Path(sys.argv[2])
metrics = eval_dir / "metrics.csv"

with metrics.open("r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise SystemExit("metrics.csv is empty")

best = max(rows, key=lambda row: float(row["AP"]))
best_name = best["checkpoint"]
best_src = source_dir / f"{best_name}.pth"
if not best_src.exists():
    raise SystemExit(f"best checkpoint missing: {best_src}")

shutil.copy2(best_src, eval_dir / "best_corrected.pth")

last_src = source_dir / "last.pth"
if last_src.exists():
    shutil.copy2(last_src, eval_dir / "last_corrected.pth")

(eval_dir / "best_corrected.txt").write_text(
    "\n".join(
        [
            f"best_checkpoint: {best_name}",
            f"best_epoch_index: {best['epoch_index']}",
            f"best_epoch_number: {best['epoch_number']}",
            f"best_AP: {float(best['AP']):.6f}",
            f"best_AP50: {float(best['AP50']):.6f}",
            f"best_AP75: {float(best['AP75']):.6f}",
            f"best_AR_100: {float(best['AR_100']):.6f}",
        ]
    )
    + "\n",
    encoding="utf-8",
)
PY

cp configs/dataset/visdrone10_detection.yml "$EVAL_DIR/provenance/"
cp src/zoo/rtdetr/rtdetr_postprocessor.py "$EVAL_DIR/provenance/"
cp "$CONFIG" "$EVAL_DIR/provenance/"

tar -czf "$PACKAGE" "$EVAL_DIR"

echo "===== Corrected evaluation finished ====="
cat "$EVAL_DIR/summary.md"
echo "Package: $PACKAGE"
