# CPDM

![Demo](assets/demo.png)

## Directory Structure

```text
CPDM/
├── README.md
├── requirements.txt
├── assets/
├── cpdm/                         # Core CM metric package
│   ├── __init__.py
│   └── metric.py
├── scripts/                      # Evaluation and utility scripts
│   ├── download_clip.py
│   ├── evaluate_pairs.py
│   ├── evaluate_drep.py
│   ├── report_drep.py
│   └── run_drep.sh
├── generation/                   # Stable Diffusion v2.1 inference utilities
│   ├── sd_inference_v2_1.py
│   └── ldm/
└── tests/                        # Unit tests
    └── test_cpdm.py
```

## Setup

Python 3.12 is recommended.

```bash
python3 -m venv .venv-cm
source .venv-cm/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

Download CLIP ViT-L/14 weights:

```bash
python scripts/download_clip.py weights/
```

## Usage

### Evaluate Custom Image Pairs

Prepare a CSV manifest with columns `name,reference,generated`:

```bash
export TORCH_HOME=$PWD/weights
python scripts/evaluate_pairs.py path/to/manifest.csv \
    --out results/custom_run \
    --clip weights/ViT-L-14.pt \
    --device auto
```

Results are saved to `results/custom_run/pair_scores.csv`.

### Evaluate on D-Rep

```bash
DREP_TAR=/path/to/test_pairs.tar \
DREP_LABELS=/path/to/labels.csv \
OUT_DIR=results/drep_full_test \
WEIGHTS_DIR=weights \
bash scripts/run_drep.sh
```

### Stable Diffusion Inference

See `generation/sd_inference_v2_1.py` and `generation/ldm/`.
