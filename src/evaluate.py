"""Evaluate all trained candidates on the held-out TEST split.

Usage:  .venv/bin/python -m src.evaluate [--n-failures 10]   (run src.train first)

Produces:
    artifacts/results.json                 gains an "evaluation" block
    artifacts/learning_curves.png          train vs. validation loss / AUC per model
    artifacts/failure_cases.csv            top-confidence FP and FN test rows (best model)

Decision thresholds are chosen on the VALIDATION split (max F1) and then applied
to the test split; metrics at the default 0.5 threshold are reported as well.
ROC-AUC is threshold-free.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score

from src import data, models

ARTIFACTS = data.ROOT / "artifacts"
CANDIDATES = ("ann", "cnn", "bilstm")


def best_f1_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Threshold maximising F1 on the given (validation) data."""
    p, r, t = precision_recall_curve(y_true, prob)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def clf_metrics(y_true: np.ndarray, prob: np.ndarray, thr: float) -> dict:
    pred = (prob >= thr).astype(int)
    return {
        "threshold": round(float(thr), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
    }


def get_inputs(name: str, X, pre):
    """Model input for a candidate: tabular matrix (ann) or serialized text tensor."""
    return pre.transform(X) if name == "ann" else models.to_text_input(data.serialize_leads(X))


def predict_proba(model, x) -> np.ndarray:
    return model.predict(x, batch_size=256, verbose=0).ravel()


def measure_latency(name: str, model, X_test, pre, n_single: int = 200, n_warmup: int = 10) -> dict:
    """ms/sample. 'single' = end-to-end (preprocess/serialize + model) at batch size 1;
    'batch' = model forward pass only, whole test set in one call."""
    rows = [X_test.iloc[[i]] for i in range(min(n_single + n_warmup, len(X_test)))]
    times = []
    for i, row in enumerate(rows):
        t0 = time.perf_counter()
        model(get_inputs(name, row, pre), training=False)
        if i >= n_warmup:
            times.append((time.perf_counter() - t0) * 1000)
    x_all = get_inputs(name, X_test, pre)
    model(x_all[:256], training=False)  # warm-up
    t0 = time.perf_counter()
    model.predict(x_all, batch_size=256, verbose=0)
    batch_ms = (time.perf_counter() - t0) * 1000 / len(X_test)
    return {
        "single_ms_per_sample_mean": round(float(np.mean(times)), 3),
        "single_ms_per_sample_p95": round(float(np.percentile(times, 95)), 3),
        "batch_ms_per_sample": round(batch_ms, 4),
        "n_single_samples": len(times),
    }


def plot_learning_curves(results: dict, path) -> None:
    """Train vs. validation loss (top) and AUC (bottom) for each candidate."""
    fig, axes = plt.subplots(2, len(CANDIDATES), figsize=(4.2 * len(CANDIDATES), 6.5), squeeze=False)
    for j, name in enumerate(CANDIDATES):
        h = results["candidates"][name]["history"]
        best = results["candidates"][name]["best_epoch"]
        for i, (metric, label) in enumerate([("loss", "Loss"), ("auc", "ROC-AUC")]):
            ax = axes[i][j]
            ep = range(1, len(h[metric]) + 1)
            ax.plot(ep, h[metric], label="train")
            ax.plot(ep, h[f"val_{metric}"], label="validation")
            ax.axvline(best, color="gray", ls=":", lw=1, label=f"best epoch ({best})")
            ax.set_title(f"{name.upper()} - {label}")
            ax.set_xlabel("epoch")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.suptitle("Training vs. validation curves")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def export_failures(df, X_test, y_test, probs: dict, best: str, thr: float, n: int, path) -> pd.DataFrame:
    """Top-n most confident false positives and false negatives of the best model.

    Includes ground truth, every model's probability and all model-input feature values.
    """
    p = probs[best]
    pred = (p >= thr).astype(int)
    out = X_test.copy()
    out.insert(0, "Lead Number", df.loc[X_test.index, data.ID_COLS[1]].values)
    out.insert(1, "y_true", y_test.values)
    out.insert(2, "pred_label", pred)
    for k, v in probs.items():
        out.insert(3 + list(probs).index(k), f"prob_{k}", np.round(v, 4))
    fp = out[(pred == 1) & (y_test.values == 0)].sort_values(f"prob_{best}", ascending=False).head(n)
    fn = out[(pred == 0) & (y_test.values == 1)].sort_values(f"prob_{best}", ascending=True).head(n)
    fp.insert(0, "error_type", "FP"), fn.insert(0, "error_type", "FN")
    res = pd.concat([fp, fn])
    res.to_csv(path, index=False)
    return res


# ===========================================================================
# 1. Threshold & capacity / ROI simulator  (pure numpy/pandas, no TensorFlow)
# ===========================================================================
THRESHOLD_GRID = np.round(np.arange(0.05, 0.9501, 0.05), 2)


def threshold_sweep(
    y_true,
    prob,
    thresholds=THRESHOLD_GRID,
    outreach_cost_per_lead: float = 0.0,
    value_per_converted_lead: float = 0.0,
    daily_outreach_cap: int | None = None,
) -> pd.DataFrame:
    """Confusion counts, precision/recall/F1 and expected net value per decision threshold.

    A lead is *contacted* when ``prob >= threshold``. If ``daily_outreach_cap`` is given,
    only the highest-scoring ``cap`` of those leads are contacted (the cap applies to the
    batch passed in, e.g. one day's leads); the rest count as not contacted, so they add
    to FN when they would have converted. Metrics describe the contacted set:

        net_value = TP * value_per_converted_lead - contacted * outreach_cost_per_lead
        roi       = net_value / (contacted * outreach_cost_per_lead)   (NaN if no spend)

    Cost and value are user-supplied assumptions, not dataset facts.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    order = np.argsort(-p, kind="stable")         # best-scored first, so a cap keeps the top leads
    y_sorted, p_sorted = y[order], p[order]
    n_pos = int(y.sum())
    rows = []
    for thr in thresholds:
        k = int((p_sorted >= thr).sum())
        if daily_outreach_cap is not None:
            k = min(k, max(int(daily_outreach_cap), 0))
        tp = int(y_sorted[:k].sum())
        fp, fn = k - tp, n_pos - tp
        tn = len(y) - k - fn
        prec = tp / k if k else 0.0
        rec = tp / n_pos if n_pos else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        spend = k * outreach_cost_per_lead
        revenue = tp * value_per_converted_lead
        rows.append({
            "threshold": float(thr), "contacted": k, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1,
            "expected_revenue": revenue, "outreach_cost": spend, "net_value": revenue - spend,
            "roi": (revenue - spend) / spend if spend > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def best_net_value_threshold(sweep: pd.DataFrame) -> dict:
    """Row of ``sweep`` with the highest net value (first one wins ties)."""
    return sweep.loc[sweep["net_value"].idxmax()].to_dict()


# ===========================================================================
# 2. Calibration & reliability diagnostics
# ===========================================================================
_EPS = 1e-6


def brier_score(y_true, prob) -> float:
    """Mean squared error between predicted probability and the 0/1 outcome (lower is better)."""
    return float(np.mean((np.asarray(prob, float) - np.asarray(y_true, float)) ** 2))


def reliability_bins(y_true, prob, n_bins: int = 10) -> pd.DataFrame:
    """Equal-width reliability table: mean predicted p vs. empirical conversion rate per bin.

    Empty bins are kept with ``count == 0`` and NaN means so the table always has ``n_bins`` rows.
    """
    y, p = np.asarray(y_true, float), np.asarray(prob, float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({
            "bin": f"{b / n_bins:.1f}-{(b + 1) / n_bins:.1f}", "count": int(m.sum()),
            "mean_predicted": float(p[m].mean()) if m.any() else np.nan,
            "empirical_rate": float(y[m].mean()) if m.any() else np.nan,
        })
    return pd.DataFrame(rows)


def expected_calibration_error(y_true, prob, n_bins: int = 10) -> float:
    """Count-weighted mean |predicted - empirical| over reliability bins."""
    t = reliability_bins(y_true, prob, n_bins)
    t = t[t["count"] > 0]
    return float((t["count"] * (t["mean_predicted"] - t["empirical_rate"]).abs()).sum() / t["count"].sum())


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def apply_temperature(prob, temperature: float) -> np.ndarray:
    """sigmoid(logit(p) / T). T > 0; T = 1 is the identity. Model weights are never touched."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    return 1.0 / (1.0 + np.exp(-_logit(prob) / temperature))


def fit_temperature(y_val, p_val, bounds=(0.05, 10.0)) -> float:
    """Fit T > 0 by minimising log loss on VALIDATION probabilities (post-hoc calibration)."""
    from scipy.optimize import minimize_scalar

    y, z = np.asarray(y_val, float), _logit(p_val)

    def nll(t: float) -> float:
        q = np.clip(1.0 / (1.0 + np.exp(-z / t)), _EPS, 1 - _EPS)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

    return float(minimize_scalar(nll, bounds=bounds, method="bounded").x)


def compare_calibration(y_val, p_val, y_test, p_test, n_bins: int = 10) -> dict:
    """Uncalibrated vs. temperature-scaled behaviour on the TEST split (T and thresholds from VAL).

    Temperature scaling is monotonic, so ROC-AUC and ranking are unchanged; what moves is
    the probability scale (Brier / ECE) and where the F1-optimal threshold sits.
    """
    t = fit_temperature(y_val, p_val)
    p_test_t, p_val_t = apply_temperature(p_test, t), apply_temperature(p_val, t)
    thr_raw, thr_cal = best_f1_threshold(np.asarray(y_val), np.asarray(p_val)), best_f1_threshold(np.asarray(y_val), p_val_t)
    return {
        "temperature": round(t, 4),
        "brier_uncalibrated": round(brier_score(y_test, p_test), 4),
        "brier_temperature_scaled": round(brier_score(y_test, p_test_t), 4),
        "ece_uncalibrated": round(expected_calibration_error(y_test, p_test, n_bins), 4),
        "ece_temperature_scaled": round(expected_calibration_error(y_test, p_test_t, n_bins), 4),
        "val_f1_threshold_uncalibrated": round(thr_raw, 4),
        "val_f1_threshold_temperature_scaled": round(thr_cal, 4),
        "test_at_uncalibrated_threshold": clf_metrics(np.asarray(y_test), np.asarray(p_test), thr_raw),
        "test_at_scaled_threshold": clf_metrics(np.asarray(y_test), p_test_t, thr_cal),
        "reliability_uncalibrated": reliability_bins(y_test, p_test, n_bins).replace({np.nan: None}).to_dict("records"),
        "reliability_temperature_scaled": reliability_bins(y_test, p_test_t, n_bins).replace({np.nan: None}).to_dict("records"),
    }


# ===========================================================================
# 3. Drift: missing-rate, categorical and numeric (PSI) shifts vs. a reference split
# ===========================================================================
# Conventional PSI rule-of-thumb bands (industry convention, not tuned on this data).
PSI_STABLE, PSI_MODERATE = 0.10, 0.25
_PSI_EPS = 1e-4


def psi(ref_shares, cur_shares) -> float:
    """Population Stability Index between two share vectors over the same bins (eps-smoothed)."""
    r = np.clip(np.asarray(ref_shares, float), _PSI_EPS, None)
    c = np.clip(np.asarray(cur_shares, float), _PSI_EPS, None)
    r, c = r / r.sum(), c / c.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def js_divergence(p, q) -> float:
    """Jensen-Shannon divergence, base 2 (0 = identical, 1 = disjoint). Symmetric."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    def kl(a, b):  # only over bins where a > 0 (b > 0 there, because m >= a / 2)
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def psi_status(value: float) -> str:
    return "stable" if value < PSI_STABLE else ("moderate shift" if value < PSI_MODERATE else "major shift")


def _numeric_bin_shares(values: pd.Series, edges: list[float]) -> np.ndarray:
    counts = np.bincount(np.digitize(values.dropna().to_numpy(float), edges), minlength=len(edges) + 1)
    return counts / max(counts.sum(), 1)


def build_reference_profile(X_ref: pd.DataFrame, n_bins: int = 10) -> dict:
    """Summarise a reference split (TRAIN) so later batches can be compared without the raw data.

    Per column: missing rate; numeric -> decile edges and bin shares; categorical -> value shares.
    """
    cols = {}
    for c in X_ref.columns:
        s = X_ref[c].replace(data.PLACEHOLDER_VALUES, np.nan)
        entry = {"missing_rate": float(s.isna().mean())}
        if pd.api.types.is_numeric_dtype(s):
            edges = sorted(set(np.round(s.dropna().quantile(np.linspace(0, 1, n_bins + 1)[1:-1]).to_numpy(float), 6).tolist()))
            entry.update(kind="numeric", edges=edges, shares=_numeric_bin_shares(s, edges).tolist())
        else:
            entry.update(kind="categorical", shares=s.dropna().astype(str).value_counts(normalize=True).to_dict())
        cols[c] = entry
    return {"n_rows": int(len(X_ref)), "columns": cols}


def drift_report(profile: dict, X_cur: pd.DataFrame) -> pd.DataFrame:
    """Compare a batch to the reference profile; one row per column, worst PSI first.

    Columns: missing-rate shift; PSI (both kinds); for categoricals also L1, JS divergence and the
    change in the reference's most common category share. Columns absent from the batch are
    reported as fully missing rather than skipped.
    """
    rows = []
    for c, ref in profile["columns"].items():
        s = (X_cur[c] if c in X_cur.columns else pd.Series(np.nan, index=X_cur.index)).replace(data.PLACEHOLDER_VALUES, np.nan)
        row = {"column": c, "kind": ref["kind"], "ref_missing": ref["missing_rate"], "cur_missing": float(s.isna().mean())}
        row["missing_shift"] = row["cur_missing"] - row["ref_missing"]
        row.update(psi=np.nan, l1=np.nan, js=np.nan, top_share_delta=np.nan)
        if s.notna().any():
            if ref["kind"] == "numeric":
                row["psi"] = psi(ref["shares"], _numeric_bin_shares(pd.to_numeric(s, errors="coerce"), ref["edges"]))
            else:
                cur = s.dropna().astype(str).value_counts(normalize=True).to_dict()
                cats = sorted(set(ref["shares"]) | set(cur))
                r, q = np.array([ref["shares"].get(k, 0.0) for k in cats]), np.array([cur.get(k, 0.0) for k in cats])
                top = max(ref["shares"], key=ref["shares"].get)
                row.update(psi=psi(r, q), l1=float(np.abs(r - q).sum()), js=js_divergence(r, q),
                           top_share_delta=cur.get(top, 0.0) - ref["shares"][top])
        row["status"] = psi_status(row["psi"]) if not np.isnan(row["psi"]) else "n/a (all missing)"
        rows.append(row)
    return pd.DataFrame(rows).sort_values("psi", ascending=False, na_position="last").reset_index(drop=True)


# ===========================================================================
# 4. Model footprint & latency summary
# ===========================================================================
def model_footprint(results: dict, artifacts_dir=ARTIFACTS) -> pd.DataFrame:
    """Per-candidate size / params / training time / latency from results.json and the saved files.

    File size is read from disk; anything not available shows as None ("N/A" in the app).
    """
    ev, rows = results.get("evaluation", {}), []
    for n in CANDIDATES:
        cand = results.get("candidates", {}).get(n, {})
        f = Path(artifacts_dir) / "models" / f"{n}.keras"
        mb = round(f.stat().st_size / 1e6, 3) if f.exists() else None
        lat = ev.get(n, {}).get("latency", {})
        rows.append({
            "model": n, "file_mb": mb, "under_limit": (mb <= models.MAX_ARTIFACT_MB) if mb is not None else None,
            "params": cand.get("params"), "train_seconds": cand.get("train_seconds"),
            "single_ms": lat.get("single_ms_per_sample_mean"), "batch_ms": lat.get("batch_ms_per_sample"),
        })
    return pd.DataFrame(rows)


def _jsonable(obj):
    """NaN/inf -> None and numpy scalars -> Python so results.json stays valid JSON."""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def main(n_failures: int = 10, roi: dict | None = None) -> dict:
    data.set_seed()
    results = json.loads((ARTIFACTS / "results.json").read_text())
    df = data.load_data()
    X_tr, X_va, X_te, y_tr, y_va, y_te = data.split_data(df)  # identical to train.py (fixed seed)
    pre = joblib.load(ARTIFACTS / "preprocessor.joblib")
    assert len(X_te) == results["split_sizes"]["test"], "split differs from the one used in training"

    evaluation, probs, val_probs = {}, {}, {}
    for name in CANDIDATES:
        model = tf.keras.models.load_model(ARTIFACTS / "models" / f"{name}.keras")
        p_va = predict_proba(model, get_inputs(name, X_va, pre))
        p_te = predict_proba(model, get_inputs(name, X_te, pre))
        probs[name], val_probs[name] = p_te, p_va
        thr = best_f1_threshold(y_va.values, p_va)
        evaluation[name] = {
            "roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
            "at_val_tuned_threshold": clf_metrics(y_te.values, p_te, thr),
            "at_0.5": clf_metrics(y_te.values, p_te, 0.5),
            "latency": measure_latency(name, model, X_te, pre),
            # T and thresholds are fitted on VALIDATION; scores are reported on TEST.
            "calibration": compare_calibration(y_va.values, p_va, y_te.values, p_te),
        }
        print(name, json.dumps({k: v for k, v in evaluation[name].items() if k != "calibration"}))

    best = results["best_model"]
    thr_best = evaluation[best]["at_val_tuned_threshold"]["threshold"]
    plot_learning_curves(results, ARTIFACTS / "learning_curves.png")
    fails = export_failures(df, X_te, y_te, probs, best, thr_best, n_failures, ARTIFACTS / "failure_cases.csv")
    evaluation["_meta"] = {
        "evaluated_on": "test split", "best_model": best, "n_test": len(X_te),
        "failure_export": {"model": best, "threshold": thr_best,
                           "fp_rows": int((fails.error_type == "FP").sum()),
                           "fn_rows": int((fails.error_type == "FN").sum())},
    }

    # Predictions on disk so the app's ROI / reliability views need no TensorFlow call.
    preds = pd.concat([
        pd.DataFrame({"split": "val", "y_true": y_va.values, **{f"prob_{n}": val_probs[n] for n in CANDIDATES}}),
        pd.DataFrame({"split": "test", "y_true": y_te.values, **{f"prob_{n}": probs[n] for n in CANDIDATES}}),
    ], ignore_index=True)
    preds.to_csv(ARTIFACTS / "eval_predictions.csv", index=False)

    # Drift reference = TRAIN split; the test split is compared against it.
    profile = build_reference_profile(X_tr)
    (ARTIFACTS / "reference_profile.json").write_text(json.dumps(_jsonable(profile), indent=2))
    drift = drift_report(profile, X_te)
    evaluation["_drift_test_vs_train"] = {
        "reference": "train split", "current": "test split",
        "n_major": int((drift["status"] == "major shift").sum()),
        "n_moderate": int((drift["status"] == "moderate shift").sum()),
        "columns": drift.to_dict("records"),
    }
    results["evaluation"] = _jsonable(evaluation)
    results["evaluation"]["_footprint"] = _jsonable(model_footprint(results, ARTIFACTS).to_dict("records"))
    (ARTIFACTS / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote learning_curves.png, failure_cases.csv ({len(fails)} rows), eval_predictions.csv, "
          "reference_profile.json, results.json['evaluation']")
    if roi:
        sweep = threshold_sweep(y_te.values, probs[best], outreach_cost_per_lead=roi["cost"],
                                value_per_converted_lead=roi["value"], daily_outreach_cap=roi.get("cap"))
        print(f"\nROI sweep ({best}, test split; cost/value/cap are YOUR assumptions):\n"
              + sweep.round(3).to_string(index=False))
    return evaluation


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-failures", type=int, default=10, help="FP rows and FN rows to export (>= 8)")
    ap.add_argument("--cost", type=float, help="outreach cost per lead; with --value prints an ROI sweep")
    ap.add_argument("--value", type=float, help="value of one converted lead")
    ap.add_argument("--cap", type=int, help="optional max leads contacted in the batch")
    a = ap.parse_args()
    if (a.cost is None) != (a.value is None):
        ap.error("--cost and --value must be given together")
    main(max(8, a.n_failures), roi={"cost": a.cost, "value": a.value, "cap": a.cap} if a.cost is not None else None)
