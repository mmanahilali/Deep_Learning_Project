"""Multi-seed evaluation: how stable are the model rankings?

Usage:  .venv/bin/python -m src.multiseed [--seeds 42 43 44 45 46]

For every seed s the DATA SPLIT (stratified 70/15/15) and the TRAINING seed both change to s, so the
spread reflects test-set sampling as well as initialisation. Each model is trained with the project
defaults (leakage columns excluded, class weights, EarlyStopping on validation AUC), its decision
threshold is tuned on that seed's validation split, and metrics are measured on that seed's test split.
Models are compared on identical splits, so differences are paired.

Output: artifacts/multiseed.json, artifacts/multiseed.png (artifacts/results.json is NOT modified).
Confidence intervals are t-intervals over seeds; with few seeds they are wide and only indicative.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from scipy import stats

from src import data, train
from src.ablation import run_once

ARTIFACTS = data.ROOT / "artifacts"
METRICS = ("test_auc", "precision", "recall", "f1")


def ci95(x: list[float]) -> list[float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return [float(x.mean())] * 2
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [round(float(x.mean() - half), 4), round(float(x.mean() + half), 4)]


def describe(x: list[float]) -> dict:
    x = np.asarray(x, dtype=float)
    return {"mean": round(float(x.mean()), 4), "std": round(float(x.std(ddof=1)) if len(x) > 1 else 0.0, 4),
            "min": round(float(x.min()), 4), "max": round(float(x.max()), 4), "ci95": ci95(list(x))}


def main(seeds=(42, 43, 44, 45, 46)) -> dict:
    tf.config.experimental.enable_op_determinism()
    per_seed = {n: [] for n in train.CANDIDATES}
    for s in seeds:
        inp = train.prepare_inputs(include_test=True, split_seed=s)
        print(f"\n=== seed {s}: split {inp['sizes']} ===", flush=True)
        for n in train.CANDIDATES:
            r = run_once(n, inp, s)
            per_seed[n].append({"seed": s, **r})
            print(f"  {n:7} test_auc={r['test_auc']:.4f} f1={r['f1']:.4f} P={r['precision']:.4f} R={r['recall']:.4f} "
                  f"epochs={r['epochs']} {r['seconds']}s", flush=True)

    out = {"seeds": list(seeds), "note": "split seed and training seed both = seed; leakage columns excluded",
           "models": {n: {"runs": runs, "summary": {m: describe([r[m] for r in runs]) for m in METRICS + ("seconds",)}}
                      for n, runs in per_seed.items()}, "paired_test_auc_diff": {}}
    for other in ("cnn", "bilstm"):
        d = [a["test_auc"] - b["test_auc"] for a, b in zip(per_seed["ann"], per_seed[other])]
        out["paired_test_auc_diff"][f"ann_minus_{other}"] = {**describe(d), "ann_wins": int(sum(x > 0 for x in d)), "n": len(d)}
    (ARTIFACTS / "multiseed.json").write_text(json.dumps(out, indent=2))
    plot(out, ARTIFACTS / "multiseed.png")

    print("\nSUMMARY (mean +- std over seeds, test split)")
    for n in train.CANDIDATES:
        sm = out["models"][n]["summary"]
        print(f"  {n:7} " + "  ".join(f"{m}={sm[m]['mean']:.4f}+-{sm[m]['std']:.4f}" for m in METRICS))
    for k, v in out["paired_test_auc_diff"].items():
        print(f"  {k}: mean {v['mean']:+.4f}  95% CI {v['ci95']}  ANN better in {v['ann_wins']}/{v['n']} seeds")
    return out


def plot(out: dict, path) -> None:
    names = list(out["models"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, m, title in zip(axes, ("test_auc", "f1"), ("Test ROC-AUC", "Test F1")):
        vals = [[r[m] for r in out["models"][n]["runs"]] for n in names]
        ax.boxplot(vals, tick_labels=[n.upper() for n in names], widths=0.5)
        for i, v in enumerate(vals, 1):
            ax.scatter(np.full(len(v), i), v, color="#06B6D4", zorder=3, s=18)
        ax.set_title(f"{title} across {len(out['seeds'])} seeds")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    main(tuple(ap.parse_args().seeds))
