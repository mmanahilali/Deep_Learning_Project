"""Pure-numpy tests for the ROI sweep, calibration and drift helpers in src.evaluate (no saved models needed)."""
import numpy as np
import pandas as pd
import pytest

from src import evaluate as ev


# Six leads, sorted so the hand calculation is easy: probabilities 0.9 .. 0.2, labels 1 1 0 1 0 0
Y = np.array([1, 1, 0, 1, 0, 0])
P = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.2])


def test_sweep_hand_computed_net_value():
    row = ev.threshold_sweep(Y, P, [0.5], outreach_cost_per_lead=10, value_per_converted_lead=100).iloc[0]
    # contacted = {0.9, 0.8, 0.7, 0.6} -> TP 3, FP 1, FN 0, TN 2
    assert (row.contacted, row.tp, row.fp, row.fn, row.tn) == (4, 3, 1, 0, 2)
    assert row.precision == pytest.approx(0.75) and row.recall == pytest.approx(1.0)
    assert row.net_value == pytest.approx(3 * 100 - 4 * 10) and row.roi == pytest.approx(260 / 40)


@pytest.mark.parametrize("cap", [None, 1, 2, 10])
def test_sweep_counts_are_consistent(cap):
    s = ev.threshold_sweep(Y, P, ev.THRESHOLD_GRID, 1, 5, cap)
    assert ((s.tp + s.fp + s.fn + s.tn) == len(Y)).all()
    if cap is not None:
        assert (s.contacted <= cap).all()


def test_cap_keeps_top_scored_leads_and_counts_missed_as_fn():
    row = ev.threshold_sweep(Y, P, [0.5], 10, 100, daily_outreach_cap=2).iloc[0]
    assert (row.contacted, row.tp, row.fp, row.fn) == (2, 2, 0, 1)   # the 0.6 converter is cut by the cap


def test_roi_is_nan_without_spend_and_best_threshold_found():
    s = ev.threshold_sweep(Y, P, ev.THRESHOLD_GRID, 0, 100)
    assert s.roi.isna().all()
    assert ev.best_net_value_threshold(s)["net_value"] == s.net_value.max()


def test_brier_and_reliability():
    assert ev.brier_score([1, 0], [1.0, 0.0]) == 0.0
    assert ev.brier_score([1, 0], [0.5, 0.5]) == pytest.approx(0.25)
    rng = np.random.default_rng(0)
    p = rng.random(500)
    t = ev.reliability_bins((rng.random(500) < p).astype(int), p, 10)
    assert len(t) == 10 and t["count"].sum() == 500
    assert ev.reliability_bins([1], [0.99], 10)["count"].sum() == 1        # p close to 1 lands in the last bin


def test_temperature_identity_and_fit():
    rng = np.random.default_rng(1)
    z = rng.normal(size=4000) * 3                                  # over-confident logits
    y = (rng.random(4000) < 1 / (1 + np.exp(-z / 2))).astype(int)  # true T = 2
    p = 1 / (1 + np.exp(-z))
    assert np.allclose(ev.apply_temperature(p, 1.0), p, atol=1e-5)
    t = ev.fit_temperature(y, p)
    assert t > 0 and 1.5 < t < 2.6
    assert ev.brier_score(y, ev.apply_temperature(p, t)) < ev.brier_score(y, p)
    with pytest.raises(ValueError):
        ev.apply_temperature(p, 0)


def test_psi_and_js():
    a = np.array([0.25, 0.25, 0.25, 0.25])
    assert ev.psi(a, a) == pytest.approx(0.0, abs=1e-9)
    assert ev.psi(a, [0.7, 0.1, 0.1, 0.1]) > ev.PSI_MODERATE
    p, q = np.array([0.9, 0.1, 0.0]), np.array([0.1, 0.5, 0.4])
    assert ev.js_divergence(p, q) == pytest.approx(ev.js_divergence(q, p))
    assert ev.js_divergence(p, p) == pytest.approx(0.0, abs=1e-12)
    assert 0 <= ev.js_divergence(p, q) <= 1


def test_drift_report_detects_shift_and_missing():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"num": rng.normal(0, 1, 2000), "cat": rng.choice(["a", "b", "c"], 2000, p=[.6, .3, .1])})
    prof = ev.build_reference_profile(ref)
    same = ev.drift_report(prof, ref.sample(1000, random_state=0)).set_index("column")
    assert (same["status"] == "stable").all()
    cur = pd.DataFrame({"num": rng.normal(2, 1, 1000), "cat": rng.choice(["a", "b", "c"], 1000, p=[.1, .3, .6])})
    cur.loc[:299, "cat"] = np.nan
    d = ev.drift_report(prof, cur).set_index("column")
    assert d.loc["num", "status"] == "major shift" and d.loc["cat", "status"] == "major shift"
    assert d.loc["cat", "missing_shift"] == pytest.approx(0.3, abs=0.01)
    assert ev.drift_report(prof, cur[["num"]]).set_index("column").loc["cat", "cur_missing"] == 1.0   # absent column = all missing


def test_footprint_handles_missing_artifacts(tmp_path):
    f = ev.model_footprint({}, tmp_path)
    assert len(f) == 3 and f["file_mb"].isna().all() and f["params"].isna().all()
