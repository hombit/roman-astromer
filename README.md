# Roman Astromer

Light curve classification for the Roman Space Telescope open-universe simulation using [Astromer](https://github.com/cridonoso/astromer) — a transformer pre-trained on 1.5 M unlabeled MACHO light curves. Each object is observed in four passbands (R, Z, Y, J); Astromer encodes each band independently into a 256-dim embedding, which are concatenated into a 1024-dim feature vector and fed to a downstream classifier.

Baseline result with a Ridge classifier: **88.9 % test accuracy** across 11 transient/variable classes (64 K objects); balanced accuracy 34.9 % reflecting strong class imbalance.

---

## Repository layout

```
run_pipeline.py          # main entry point
data/
  raw/                   # hourglass Parquet files (download below)
  weights/               # pre-trained Astromer weights (download below)
  cache/                 # cached band embeddings (auto-generated)
astromer/                # git submodule — Astromer v2 source & data scripts
```

---

## Setup

```bash
git clone --recurse-submodules https://github.com/hombit/roman-astromer.git
cd roman-astromer
```

Install `uv` first if needed: https://docs.astral.sh/uv/getting-started/installation/

> **Apple Silicon**: `tensorflow-metal` is included automatically via the `pyproject.toml` platform marker.
>
> **Legacy Keras**: the pipeline sets `TF_USE_LEGACY_KERAS=1` internally; no manual action needed.

---

## Data and weights

### Roman open-universe (hourglass) dataset

[Zenodo record 14262943](https://zenodo.org/records/14262943)

```bash
mkdir -p data/raw
wget -O data/raw/hourglass_objects.parquet \
    "https://zenodo.org/records/14262943/files/hourglass_objects.parquet?download=1"
wget -O data/raw/hourglass_photometry.parquet \
    "https://zenodo.org/records/14262943/files/hourglass_photometry.parquet?download=1"
```

### Pre-trained Astromer weights (MACHO v2, 2025)

[Zenodo record 18207945](https://zenodo.org/records/18207945)

```bash
mkdir -p data/weights
wget -O /tmp/pt_macho_v2_2025.zip \
    "https://zenodo.org/records/18207945/files/pt_macho_v2_2025.zip?download=1"
unzip /tmp/pt_macho_v2_2025.zip -d data/weights/
rm /tmp/pt_macho_v2_2025.zip
# result: data/weights/pt_macho_v2_2025/config.toml + weights.*
```

---

## Running the pipeline

```bash
uv run python run_pipeline.py
```

Key options:

| Flag | Default | Description |
|------|---------|-------------|
| `--weights` | `data/weights/pt_macho_v2_2025` | Pre-trained Astromer checkpoint |
| `--objects` | `data/raw/hourglass_objects.parquet` | Object metadata |
| `--photometry` | `data/raw/hourglass_photometry.parquet` | Light curve photometry |
| `--cache` | `data/cache/embeddings_macho_v2.feather` | Embedding cache (reused on re-runs) |
| `--batch-size` | `1024` | Inference batch size |
| `--sample-frac` | `1.0` | Subsample fraction (e.g. `0.05` for a quick test) |
| `--output-cm` | `confusion_matrix.png` | Confusion matrix figure |
| `--output-report` | `results.md` | Markdown results report |

Quick smoke-test on 5 % of the data:

```bash
uv run python run_pipeline.py --sample-frac 0.05 \
    --output-cm confusion_matrix_test.png \
    --output-report results_test.md
```

Embeddings are cached to a `.feather` file after the first run — subsequent runs skip the (slow) encoding step and jump straight to classification.

---

## Proposed experiments

### Classifiers
The current baseline uses a Ridge classifier (closed-form, fast). Drop-in replacements to try:

- **Random Forest / Gradient Boosting** (XGBoost, LightGBM) — handle class imbalance via `class_weight` / `scale_pos_weight`; built-in feature importance is a useful diagnostic.
- **MLP** (2–3 hidden layers, dropout, BatchNorm) — can learn non-linear combinations of the 1024-dim features; add weighted cross-entropy for the rare classes.
- **1-D CNN over stacked passband embeddings** — instead of concatenating the four 256-dim band embeddings into a flat vector, stack them as a `(4, 256)` sequence and apply 1-D convolutions along the band axis; the network can learn cross-band correlations without explicit feature engineering.
- **Logistic Regression / SVM** — stronger linear baselines with proper probability calibration.

### Training strategy
- **Fine-tuning** the encoder end-to-end on the Roman data (low learning rate, e.g. 1e-5) vs. the current frozen-encoder approach.
- **Few-shot / imbalance** — oversample rare classes (KN, TDE, PISN) or use focal loss; evaluate with macro-averaged F1 / balanced accuracy rather than raw accuracy.
- **Multi-window ensembling** — encode multiple non-overlapping 200-observation windows per object and aggregate predictions.
