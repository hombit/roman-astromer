# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Run the full pipeline
uv run python run_pipeline.py

# Quick smoke-test (5 % of data)
uv run python run_pipeline.py --sample-frac 0.05 \
    --output-cm confusion_matrix_test.png \
    --output-report results_test.md
```

There are no tests or linters configured.

## Architecture

`run_pipeline.py` is the single entry point. It does three things in sequence:

1. **Load model** — loads the pre-trained Astromer transformer from `data/weights/pt_macho_v2_2025/` using `astromer/presentation/pipelines/steps/model_design.py:load_pt_model`. The checkpoint directory must contain `config.toml` (model hyperparameters) and `weights.*` (TF SavedModel format).

2. **Generate embeddings** — reads `data/raw/hourglass_objects.parquet` and `data/raw/hourglass_photometry.parquet` via `nested-pandas`, encodes each of the four passbands (R, Z, Y, J) separately through the Astromer encoder, and mean-pools over the time axis to get one 256-dim vector per band per object. The four vectors are concatenated → 1024-dim feature matrix. Embeddings are cached to `data/cache/embeddings_macho_v2.feather` and reloaded on subsequent runs.

3. **Classify** — StandardScaler + RidgeClassifier (sklearn), 60/20/20 stratified split, outputs a confusion matrix PNG and a Markdown report.

### Astromer submodule

`astromer/` is a git submodule pointing to the upstream Astromer v2 repo. It is **not an installable package**; `run_pipeline.py` inserts `astromer/` into `sys.path` at runtime. The only file imported from it is `astromer/presentation/pipelines/steps/model_design.py` (for `load_pt_model`). The encoder is accessed as `model.get_layer('encoder')` after loading.

The relevant model config fields from `config.toml`: `window_size` (200), `pe_dim` (256 = embedding dimension), `arch` ("base" = Astromer v2), `num_layers` (6), `num_heads` (4), `head_dim` (64).

### Data format

`hourglass_objects.parquet` — one row per object, columns include `cid` (join key) and `class` (label).
`hourglass_photometry.parquet` — one row per observation, columns include `cid`, `band`, `mjd`, `sim_mag_obs`, `phot_flag`. Joined via `nested-pandas` on `cid` into a nested `lc` column. Only rows with `phot_flag == 0` are used for encoding.

### Environment notes

- `TF_USE_LEGACY_KERAS=1` is set at the top of `run_pipeline.py` before any TF import — required for Astromer v2 compatibility.
- `tensorflow-metal` is auto-included on Apple Silicon via the `pyproject.toml` platform marker.
