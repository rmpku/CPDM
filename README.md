# CPDM: Copyright Protection from Diffusion Model

Official code repository for **A Dataset and Benchmark for Copyright Infringement Unlearning from Text-to-Image Diffusion Models**.

- 📄 **Paper**: [CPDM_arxiv.pdf](assets/CPDM_arxiv.pdf)
- 🌐 **Project Page**: [https://rmpku.github.io/CPDM-page/](https://rmpku.github.io/CPDM-page/)
- 📚 **Dataset**: [Dropbox](https://www.dropbox.com/scl/fo/rf967in3higx7vurkdy8p/h?dl=0&rlkey=8gu9h5gpq8am45znaixe7odye)
- 📽️ **Demo Video**: [assets/demo_video.mp4](assets/demo_video.mp4)

![Demo](assets/demo.png)

## Directory Structure

```text
CPDM/
├── README.md
├── requirements.txt
├── assets/                       # Paper PDF, figures, and demo media
│   ├── CPDM_arxiv.pdf
│   ├── CPDM-fig.png
│   ├── demo.png
│   ├── fig-5.png
│   └── demo_video.mp4
├── cpdm/                         # Core CPDM Metric (CM) package
│   ├── __init__.py
│   └── metric.py                 # Eqs. (1)-(6): CLIP + InceptionV3 Gram + CM
├── scripts/                      # Evaluation and reproduction scripts
│   ├── download_clip.py          # SHA-256-verified CLIP ViT-L/14 downloader
│   ├── evaluate_pairs.py         # General pairwise CM evaluation CLI
│   ├── evaluate_drep.py          # Streaming extractor for full D-Rep test (4,000 pairs)
│   ├── report_drep.py            # Table 9 metrics and 5-fold cross-validation report
│   └── run_drep.sh               # End-to-end Table 9 reproduction script
├── generation/                   # Stable Diffusion v2.1 inference utilities
│   ├── sd_inference_v2_1.py
│   └── ldm/
└── tests/                        # Unit tests
    └── test_cpdm.py
```

---

## 1. Environment Setup

Python 3.12 is recommended. Install dependencies and run the unit tests:

```bash
python3 -m venv .venv-cm
source .venv-cm/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

Download the official OpenAI CLIP ViT-L/14 visual weights (verified by SHA-256):

```bash
python scripts/download_clip.py weights/
```

The InceptionV3 weights are automatically downloaded by `pytorch-fid` into `$TORCH_HOME` on first run.

---

## 2. Computing CM on Custom Image Pairs

Prepare a CSV manifest with columns `name,reference,generated` (paths relative to the manifest directory; optional `ref_sha256` and `gen_sha256` columns enable integrity checking):

```bash
export TORCH_HOME=$PWD/weights
python scripts/evaluate_pairs.py path/to/manifest.csv \
    --out results/custom_run \
    --clip weights/ViT-L-14.pt \
    --device auto
```

Outputs are written to `results/custom_run/pair_scores.csv` with per-pair `semantic`, `clip_cosine`, `d1`–`d4`, `style`, `inception_cosine`, `product`, `cm`, and `cm_percent`.

### Metric Formulation (Eqs. 2–6)

- **Semantic discrepancy** (`cpdm.semantic_loss`): squared Euclidean distance between L2-normalized OpenAI CLIP ViT-L/14 image embeddings.
- **Style discrepancy** (`cpdm.layer_loss`, `cpdm.style_loss`): squared Frobenius distance between volume-normalized Gram matrices $G^l = F^l (F^l)^\top / (C_l H_l W_l)$ across the four InceptionV3 stages, aggregated with weights `[0.5, 0.1, 60000.0, 40.0]`.
- **CM score** (`cpdm.similarity`):
  $$\mathrm{CM} = 1 - \left(\frac{\mathrm{clip}(M_{\mathrm{sem}} \times M_{\mathrm{style}},\, 1,\, 50) - 1}{49}\right)^2$$

---

## 3. Reproducing Table 9 on the Official D-Rep Test Set (4,000 Pairs)

1. Download `test_pairs.tar` (2.37 GB) and `labels.csv` from the official D-Rep dataset on Hugging Face (`WenhaoWang/D-Rep`).
2. Run the streaming evaluation and Table 9 report generator (no archive extraction required):

```bash
DREP_TAR=/path/to/test_pairs.tar \
DREP_LABELS=/path/to/labels.csv \
OUT_DIR=results/drep_full_test \
WEIGHTS_DIR=weights \
bash scripts/run_drep.sh
```

Expected results on all 4,000 official D-Rep test pairs (1,072 positives, 3,703 unique references):
- **CM (4-layer, Eq. 6)**: AUROC `0.651` (95% CI `0.631–0.670`), optimal-$\gamma$ Acc `55.07%` / F1 `46.85%`, 5-fold cross-validation Acc `55.50%` / Spec `49.42%` / F1 `46.48%` (`99.3%` of products inside `[1, 50]`).
- **CM (deep-style $l=4$ ablation)**: AUROC `0.680` (95% CI `0.661–0.699`), optimal-$\gamma$ Acc `63.73%` / F1 `48.82%`, 5-fold cross-validation Acc `61.35%` / Spec `59.70%` / F1 `47.73%`.

---

## 4. Stable Diffusion Inference

`generation/sd_inference_v2_1.py` and `generation/ldm/` provide the Stable Diffusion v2.1 text-to-image inference utilities used for prompt-conditioned image generation.
