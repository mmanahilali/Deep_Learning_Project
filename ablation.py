"""Leakage ablation: do the sales-assigned columns change the results?

Usage:  .venv/bin/python -m src.ablation [--seeds 42 43 44]

Trains ann / cnn / bilstm (a) WITHOUT the columns in ``data.LEAKAGE_COLS`` (project default) and
(b) WITH them, on the same split, then (c) the ANN with each leakage column added on its own.
Only the training seed varies across repeats (the data split is fixed by ``data.SEED``).
Thresholds are tuned on validation; metrics are reported on the TEST split.
Nothing in artifacts/ other than ablation_leakage.json / .png is touched.

Output: artifacts/ablation_leakage.json, artifacts/ablation_leakage.png
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

from src import data, evaluate, models, train

ARTIFACTS = data.ROOT / "artifacts"
BASE = list(data.LEAKAGE_COLS)


def build(name: str, inp: dict, seed: int):
    if name == "ann":
        return models.build_ann_model(inp["X_ann"][0].shape[1], seed=seed)
    builder = models.build_cnn_model if name == "cnn" else models.build_bilstm_model
    return builder(inp["X_text"][0], seed=seed)


def run_once(name: str, inp: dict, seed: int, epochs: int = 50, batch_size: int = 64, patience: int = 5) -> dict:
    data.set_seed(seed)
    model = build(name, inp, seed)
    x_tr, x_va = inp["X_ann"] if name == "ann" else inp["X_text"]
    x_te = inp["X_ann_test"] if name == "ann" else inp["X_text_test"]
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=inp["y_train"])
    early = tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=patience, restore_best_weights=True)
    t0 = time.perf_counter()
    hist = model.fit(x_tr, inp["y_train"], validation_data=(x_va, inp["y_val"]), epochs=epochs, batch_size=batch_size,
                     class_weight={0: float(w[0]), 1: float(w[1])}, callbacks=[early], verbose=0)
    secs = time.perf_counter() - t0
    p_va = model.predict(x_va, batch_size=256, verbose=0).ravel()
    p_te = model.predict(x_te, batch_size=256, verbose=0).ravel()
    thr = evaluate.best_f1_threshold(inp["y_val"], p_va)
    return {"val_auc": round(float(roc_auc_score(inp["y_val"], p_va)), 4),
            "test_auc": round(float(roc_auc_score(inp["y_test"], p_te)), 4),
            **{k: v for k, v in evaluate.clf_metrics(inp["y_test"], p_te, thr).items() if k != "threshold"},
            "epochs": len(hist.history["loss"]), "seconds": round(secs, 1), "params": int(model.count_params())}


def summarize(runs: list[dict]) -> dict:
    keys = ("val_auc", "test_auc", "precision", "recall", "f1")
    out = {k: {"mean": round(float(np.mean([r[k] for r in runs])), 4),
               "std": round(float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0, 4)} for k in keys}
    out["n_seeds"] = len(runs)
    return out


def main(seeds=(42, 43, 44)) -> dict:
    tf.config.experimental.enable_op_determinism()
    variants = {"without_leakage": BASE, "with_leakage": []}           # leakage_cols argument per variant
    result = {"seeds": list(seeds), "leakage_cols": BASE, "split": "fixed by data.SEED (42); only training seed varies",
              "variants": {}, "ann_single_column": {}}
    for vname, excluded in variants.items():
        inp = train.prepare_inputs(leakage_cols=excluded, include_test=True)
        used = sorted(set(BASE) - set(inp["dropped_features"]))
        print(f"\n##### {vname}: leakage columns actually used as features: {used}", flush=True)
        result["variants"][vname] = {"leakage_cols_in_features": used, "dropped_features": inp["dropped_features"], "models": {}}
        for name in train.CANDIDATES:
            runs = [run_once(name, inp, s) for s in seeds]
            result["variants"][vname]["models"][name] = {"runs": runs, "summary": summarize(runs)}
            s = result["variants"][vname]["models"][name]["summary"]
            print(f"  {name:7} test_auc={s['test_auc']['mean']:.4f}+-{s['test_auc']['std']:.4f} "
                  f"f1={s['f1']['mean']:.4f} P={s['precision']['mean']:.4f} R={s['recall']['mean']:.4f}", flush=True)
    print("\n##### ANN, each leakage column added on its own", flush=True)
    for col in BASE:
        inp = train.prepare_inputs(leakage_cols=[c for c in BASE if c != col], include_test=True)
        if col in inp["dropped_features"]:
            result["ann_single_column"][col] = {"note": "dropped automatically (sparse / near-constant)"}
            print(f"  {col}: not usable (dropped by sparsity rule)")
            continue
        runs = [run_once("ann", inp, s) for s in seeds]
        result["ann_single_column"][col] = {"runs": runs, "summary": summarize(runs)}
        s = result["ann_single_column"][col]["summary"]
        print(f"  +{col:24} test_auc={s['test_auc']['mean']:.4f}+-{s['test_auc']['std']:.4f} f1={s['f1']['mean']:.4f}", flush=True)
    (ARTIFACTS / "ablation_leakage.json").write_text(json.dumps(result, indent=2))
    plot(result, ARTIFACTS / "ablation_leakage.png")
    return result


def plot(result: dict, path) -> None:
    names = list(train.CANDIDATES)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (v, c) in enumerate([("without_leakage", "#06B6D4"), ("with_leakage", "#F43F5E")]):
        m = [result["variants"][v]["models"][n]["summary"]["test_auc"] for n in names]
        ax.bar(np.arange(len(names)) + (i - 0.5) * 0.38, [x["mean"] for x in m], 0.36, yerr=[x["std"] for x in m],
               label=v.replace("_", " "), color=c, capsize=3)
    ax.set_xticks(range(len(names)), [n.upper() for n in names])
    ax.set_ylabel("test ROC-AUC (mean +- std over seeds)")
    ax.set_ylim(0.8, 1.0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Leakage ablation")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    main(tuple(ap.parse_args().seeds))
