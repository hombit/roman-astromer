"""
Full pipeline: Astromer embeddings → logistic regression on Roman open-universe LCs.
Saves: <cache_file>.npz, confusion_matrix.png, results.md
"""
import os
import sys
import time

os.environ['TF_USE_LEGACY_KERAS'] = '1'

# astromer is a git submodule with no installable package structure
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'astromer'))

import argparse

import matplotlib
import matplotlib.pyplot as plt
import nested_pandas as npd
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

matplotlib.use('Agg')


def load_model(weights_path):
    # Import model_design directly to bypass steps/__init__.py, which
    # auto-imports build_loader and pulls in optional deps not needed for inference.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'model_design',
        os.path.join(os.path.dirname(__file__), 'astromer',
                     'presentation', 'pipelines', 'steps', 'model_design.py'),
    )
    md = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(md)
    return md.load_pt_model(weights_path)


def prepare_batch(lc_list, window_size):
    n_obj = len(lc_list)
    batch_input = np.zeros((n_obj, window_size, 1), dtype=np.float32)
    batch_times = np.zeros((n_obj, window_size, 1), dtype=np.float32)
    batch_mask  = np.ones( (n_obj, window_size, 1), dtype=np.float32)
    for i, lc in enumerate(lc_list):
        if len(lc) == 0:
            continue
        lc    = lc.sort_values('mjd')
        n     = min(len(lc), window_size)
        mags  = lc['sim_mag_obs'].values[:n].astype(np.float32)
        times = lc['mjd'].values[:n].astype(np.float32)
        mags -= mags.mean()
        batch_input[i, :n, 0] = mags
        batch_times[i, :n, 0] = times
        batch_mask [i, :n, 0] = 0.
    return {
        'input':   tf.constant(batch_input),
        'times':   tf.constant(batch_times),
        'mask_in': tf.constant(batch_mask),
    }


def make_encode_fn(encoder):
    @tf.function(input_signature=[{
        'input':   tf.TensorSpec(shape=(None, 200, 1), dtype=tf.float32),
        'times':   tf.TensorSpec(shape=(None, 200, 1), dtype=tf.float32),
        'mask_in': tf.TensorSpec(shape=(None, 200, 1), dtype=tf.float32),
    }])
    def encode_batch(inp):
        z    = encoder(inp, training=False)
        real = 1.0 - inp['mask_in']
        return tf.math.divide_no_nan(
            tf.reduce_sum(z * real, axis=1),
            tf.reduce_sum(real,     axis=1),
        )
    return encode_batch


def get_embeddings(lc_list, encode_fn, window_size, batch_size):
    all_embs = []
    n = len(lc_list)
    for start in range(0, n, batch_size):
        inp = prepare_batch(lc_list[start : start + batch_size], window_size)
        all_embs.append(encode_fn(inp).numpy())
        print(f'  {min(start + batch_size, n)}/{n}', end='\r', flush=True)
    print()
    return np.concatenate(all_embs, axis=0)


def main(args):
    # ── Model ─────────────────────────────────────────────────────────────────
    print('Loading Astromer model...')
    model, config = load_model(args.weights)
    encoder     = model.get_layer('encoder')
    window_size = config['window_size']
    print(f'  window_size={window_size}, emb_dim={config["pe_dim"]}')

    encode_fn = make_encode_fn(encoder)

    # ── Data ──────────────────────────────────────────────────────────────────
    print('Loading data...')
    nf = npd.read_parquet(args.objects).add_nested(
        npd.read_parquet(args.photometry), name='lc', on='cid',
    )
    if args.sample_frac < 1.0:
        nf = nf.sample(frac=args.sample_frac, random_state=42).reset_index(drop=True)
    print(f'  {len(nf)} objects')

    # ── Embeddings (cached) ────────────────────────────────────────────────────
    passbands = ['R', 'Z', 'Y', 'J']

    if os.path.exists(args.cache):
        print(f'Loading cached embeddings from {args.cache}')
        df_cache = pd.read_feather(args.cache)
        band_embeddings = {b: df_cache.loc[:, b].values for b in passbands}
    else:
        band_embeddings = {}
        t0 = time.time()
        for band in passbands:
            print(f'Encoding band {band}...')
            lc_list = [lc.query("band == @band and phot_flag == 0") for lc in nf['lc']]
            band_embeddings[band] = get_embeddings(
                lc_list, encode_fn, window_size, args.batch_size,
            )
            elapsed = time.time() - t0
            print(f'  {band}: {band_embeddings[band].shape}  ({elapsed:.0f}s elapsed)')
        os.makedirs(os.path.dirname(args.cache), exist_ok=True)
        pd.concat(
            {b: pd.DataFrame(band_embeddings[b]) for b in passbands}, axis=1,
        ).to_feather(args.cache)
        print(f'Saved embeddings to {args.cache}')

    # ── Features & labels ─────────────────────────────────────────────────────
    X = np.concatenate([band_embeddings[b] for b in passbands], axis=1)
    print(f'Feature matrix: {X.shape}')

    le = LabelEncoder()
    y  = le.fit_transform(nf['class'].values)
    print('Classes:', le.classes_)

    # ── Drop classes with too few samples for stratified split ────────────────
    min_samples = 5   # need at least 2 in each of train/val/test
    class_counts = np.bincount(y)
    keep_mask = class_counts[y] >= min_samples
    if not keep_mask.all():
        dropped = le.classes_[class_counts < min_samples]
        print(f'Dropping {len(dropped)} rare class(es) with <{min_samples} samples: {dropped}')
        X, y = X[keep_mask], y[keep_mask]
        class_names = le.inverse_transform(y)
        le = LabelEncoder().fit(class_names)
        y  = le.transform(class_names)

    # ── Train / val / test split (60 / 20 / 20) ───────────────────────────────
    X_temp, X_test,  y_temp, y_test  = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp,
    )
    print(f'Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}')

    # ── Logistic regression ────────────────────────────────────────────────────
    print('Fitting ridge classifier...')
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    clf = RidgeClassifier(alpha=1.0)
    clf.fit(X_train, y_train)

    val_acc  = clf.score(X_val,  y_val)
    test_acc = clf.score(X_test, y_test)
    print(f'Val accuracy:  {val_acc:.4f}')
    print(f'Test accuracy: {test_acc:.4f}')

    # ── Classification report ──────────────────────────────────────────────────
    y_pred = clf.predict(X_test)
    report = classification_report(
        y_test, y_pred, target_names=le.classes_, digits=3, zero_division=0,
    )
    print(report)

    # ── Confusion matrix ───────────────────────────────────────────────────────
    # Reorder classes: thermonuclear SNe → core-collapse → exotic → non-SN
    class_order = ['SN_Ia', 'SN_Iax', 'SNIa-91bg',
                   'CCSN', 'SLSN-I', 'PISN', 'ILOT',
                   'KN', 'TDE',
                   'AGN', 'Fixed_mag']
    # Only keep classes present in this run (some may be dropped for small samples)
    class_order = [c for c in class_order if c in le.classes_]
    order_idx = [list(le.classes_).index(c) for c in class_order]

    cm = confusion_matrix(y_test, y_pred)
    cm = cm[np.ix_(order_idx, order_idx)]

    # Normalise row-wise (recall per class) for colour, keep counts as labels
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    labels = np.array([
        [f'{pct:.1f}%\n({n:d})' for pct, n in zip(row_pct, row_n)]
        for row_pct, row_n in zip(cm_pct, cm)
    ])

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Recall (%)')

    n_classes = len(class_order)
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(class_order, rotation=45, ha='right')
    ax.set_yticklabels(class_order)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')

    thresh = 50.0
    for i in range(n_classes):
        for j in range(n_classes):
            color = 'white' if cm_pct[i, j] > thresh else 'black'
            ax.text(j, i, labels[i, j], ha='center', va='center',
                    fontsize=7, color=color)

    ax.set_title('Confusion matrix — test set\n(Astromer MACHO v2, concat 4-band embeddings)')
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.output_cm), exist_ok=True)
    plt.savefig(args.output_cm, dpi=150)
    print(f'Saved {args.output_cm}')

    # ── Markdown report ────────────────────────────────────────────────────────
    bal_acc = balanced_accuracy_score(y_test, y_pred)

    results_md = f"""# Astromer MACHO v2 — Roman Open Universe Classification

## Setup
- **Model**: `{args.weights}` (Astromer v2, pre-trained on MACHO)
- **Features**: one mean-pooled Astromer embedding per passband (R, Z, Y, J), concatenated → {X.shape[1]}-dim vector
- **Classifier**: Ridge classifier (alpha=1, closed-form), StandardScaler
- **Split**: 60 % train / 20 % val / 20 % test (stratified)
- **Dataset**: {len(nf):,} objects, {len(le.classes_)} classes

## Results

| Set | Accuracy |
|-----|----------|
| Validation | {val_acc:.4f} |
| Test | {test_acc:.4f} |
| Test (balanced) | {bal_acc:.4f} |

## Per-class report (test set)

```
{report}```

## Confusion matrix

![Confusion matrix]({args.output_cm})
"""

    with open(args.output_report, 'w') as f:
        f.write(results_md)
    print(f'Saved {args.output_report}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Astromer embeddings → logistic regression on Roman open-universe LCs.',
    )
    parser.add_argument('--weights',       default='data/weights/pt_macho_v2_2025',
                        help='Path to Astromer pre-trained weights directory')
    parser.add_argument('--objects',       default='data/raw/hourglass_objects.parquet')
    parser.add_argument('--photometry',    default='data/raw/hourglass_photometry.parquet')
    parser.add_argument('--cache',         default='data/cache/embeddings_macho_v2.feather',
                        help='Path to load/save band embeddings cache (feather)')
    parser.add_argument('--batch-size',    default=1024, type=int)
    parser.add_argument('--sample-frac',   default=1.0, type=float,
                        help='Fraction of objects to use (e.g. 0.05 for a test run)')
    parser.add_argument('--output-cm',     default='results/confusion_matrix.png')
    parser.add_argument('--output-report', default='results/README.md')
    main(parser.parse_args())
