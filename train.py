"""Train the ANN / 1D-CNN / Bi-LSTM candidates on one identical split.

Usage:  .venv/bin/python -m src.train [--epochs 50] [--batch-size 64] [--patience 5]

Outputs (all under artifacts/):
    models/<candidate>.keras   every candidate (each far below the 50 MB cap)
    best_model.keras           copy of the candidate with the highest VALIDATION AUC
    preprocessor.joblib        fitted tabular preprocessor (needed by the ANN at inference)
    results.json               params, duration, class weights, history, val metrics, best

The test split is never touched here; src/evaluate.py reports test metrics.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from src import data, models

ARTIFACTS = data.ROOT / "artifacts"
MODEL_DIR = ARTIFACTS / "models"
CANDIDATES = ("ann", "cnn", "bilstm")


def prepare_inputs(leakage_cols=data.LEAKAGE_COLS, include_test: bool = False, split_seed: int = data.SEED) -> dict:
    """Load data, split once, and build the inputs every candidate needs.

    ``leakage_cols`` and ``split_seed`` are overridable for ablation / multi-seed runs. Test inputs are only built when
    ``include_test`` is True (src/evaluate.py and src/ablation.py); training never uses them.
    """
    df = data.load_data()
    X_tr, X_va, X_te, y_tr, y_va, y_te = data.split_data(df, seed=split_seed, leakage_cols=leakage_cols)
    pre = data.build_preprocessor(X_tr).fit(X_tr)  # fit on TRAIN only
    extra = {}
    if include_test:
        extra = {"y_test": y_te.to_numpy(), "X_ann_test": pre.transform(X_te),
                 "X_text_test": models.to_text_input(data.serialize_leads(X_te))}
    return {**extra,
        "y_train": y_tr.to_numpy(), "y_val": y_va.to_numpy(),
        "X_ann": (pre.transform(X_tr), pre.transform(X_va)),
        "X_text": (models.to_text_input(data.serialize_leads(X_tr)),
                   models.to_text_input(data.serialize_leads(X_va))),
        "preprocessor": pre,
        "sizes": {"train": len(X_tr), "val": len(X_va), "test": len(X_te)},
        "dropped_features": sorted(set(df.columns) - set(X_tr.columns) - {data.TARGET_COL}),
    }


def build_candidate(name: str, inp: dict):
    """Return (model, (train_x, val_x)) for a candidate name."""
    if name == "ann":
        return models.build_ann_model(inp["X_ann"][0].shape[1]), inp["X_ann"]
    if name == "cnn":
        return models.build_cnn_model(inp["X_text"][0]), inp["X_text"]
    if name == "bilstm":
        return models.build_bilstm_model(inp["X_text"][0]), inp["X_text"]
    raise ValueError(f"unknown candidate {name!r}")


def train_one(name: str, inp: dict, class_weight: dict, epochs: int, batch_size: int, patience: int) -> dict:
    """Train one candidate with EarlyStopping on val AUC; save it; return its log."""
    model, (x_tr, x_va) = build_candidate(name, inp)
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=patience, restore_best_weights=True
    )
    t0 = time.perf_counter()
    hist = model.fit(
        x_tr, inp["y_train"],
        validation_data=(x_va, inp["y_val"]),
        epochs=epochs, batch_size=batch_size,
        class_weight=class_weight, callbacks=[early], verbose=2,
    )
    duration = time.perf_counter() - t0

    # Weights are restored to the best epoch, so this is the best-epoch val score.
    val = model.evaluate(x_va, inp["y_val"], batch_size=256, verbose=0, return_dict=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{name}.keras"
    model.save(path)
    history = {k: [float(v) for v in vs] for k, vs in hist.history.items()}
    return {
        **models.size_report(model),
        "trainable_params": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "train_seconds": round(duration, 2),
        "epochs_run": len(history["loss"]),
        "best_epoch": int(np.argmax(history["val_auc"])) + 1,
        "val_metrics": {k: round(float(v), 4) for k, v in val.items()},
        "model_path": str(path.relative_to(data.ROOT)),
        "model_file_mb": round(models.assert_under_size_limit(path), 3),
        "history": history,
    }


def main(epochs: int = 50, batch_size: int = 64, patience: int = 5, candidates=CANDIDATES) -> dict:
    data.set_seed()
    tf.config.experimental.enable_op_determinism()  # reproducible CPU training
    inp = prepare_inputs()

    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=inp["y_train"])
    class_weight = {0: float(weights[0]), 1: float(weights[1])}
    print(f"split sizes: {inp['sizes']}  class_weight: {class_weight}")

    results = {}
    for name in candidates:
        print(f"\n=== {name} ===")
        results[name] = train_one(name, inp, class_weight, epochs, batch_size, patience)

    best = max(results, key=lambda n: results[n]["val_metrics"]["auc"])  # select on VAL, not test
    ARTIFACTS.mkdir(exist_ok=True)
    shutil.copy(MODEL_DIR / f"{best}.keras", ARTIFACTS / "best_model.keras")
    joblib.dump(inp["preprocessor"], ARTIFACTS / "preprocessor.joblib")
    best_mb = models.assert_under_size_limit(ARTIFACTS / "best_model.keras")

    out = {
        "seed": data.SEED,
        "versions": {"tensorflow": tf.__version__, "keras": tf.keras.__version__, "sklearn": sklearn.__version__},
        "config": {"epochs_max": epochs, "batch_size": batch_size, "early_stopping_patience": patience,
                   "monitor": "val_auc", "class_weight": class_weight, "split": "70/15/15 stratified"},
        "split_sizes": inp["sizes"],
        "dropped_features": inp["dropped_features"],
        "selection_metric": "val_auc",
        "best_model": best,
        "best_model_file_mb": round(best_mb, 3),
        "candidates": results,
    }
    (ARTIFACTS / "results.json").write_text(json.dumps(out, indent=2))
    print(f"\nbest by val AUC: {best}  -> artifacts/best_model.keras ({best_mb:.2f} MB)")
    for n, r in results.items():
        print(f"  {n:7} val_auc={r['val_metrics']['auc']:.4f} params={r['params']:,} "
              f"time={r['train_seconds']}s epochs={r['epochs_run']}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--patience", type=int, default=5)
    a = ap.parse_args()
    main(a.epochs, a.batch_size, a.patience)
