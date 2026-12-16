#!/usr/bin/env bash
set -euo pipefail

# Reproduce Table 9 on the full official D-Rep test set (4,000 image pairs).
# Override paths via environment variables if desired:
#   DREP_TAR=/path/to/test_pairs.tar DREP_LABELS=/path/to/labels.csv bash code/scripts/run_drep.sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CODE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$CODE_ROOT/.." && pwd)"

DREP_TAR="${DREP_TAR:-$REPO_ROOT/data/drep/test_pairs.tar}"
DREP_LABELS="${DREP_LABELS:-$REPO_ROOT/data/drep/labels.csv}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$REPO_ROOT/weights}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/drep_full_test}"
DEVICE="${DEVICE:-auto}"
BATCH_PAIRS="${BATCH_PAIRS:-16}"

export TORCH_HOME="$WEIGHTS_DIR"

python -m unittest discover -s "$CODE_ROOT/tests"

if [ ! -f "$WEIGHTS_DIR/ViT-L-14.pt" ]; then
    python "$SCRIPT_DIR/download_clip.py" "$WEIGHTS_DIR"
fi

if [ ! -f "$DREP_TAR" ] || [ ! -f "$DREP_LABELS" ]; then
    echo "Error: Please download D-Rep test_pairs.tar and labels.csv from:"
    echo "  https://huggingface.co/datasets/WenhaoWang/D-Rep"
    echo "and set DREP_TAR and DREP_LABELS before running this script."
    exit 1
fi

python "$SCRIPT_DIR/evaluate_drep.py" \
    --tar "$DREP_TAR" \
    --labels "$DREP_LABELS" \
    --out "$OUT_DIR" \
    --clip "$WEIGHTS_DIR/ViT-L-14.pt" \
    --torch-home "$WEIGHTS_DIR" \
    --device "$DEVICE" \
    --batch-pairs "$BATCH_PAIRS"

python "$SCRIPT_DIR/report_drep.py" --out "$OUT_DIR"
