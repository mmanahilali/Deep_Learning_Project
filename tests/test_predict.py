"""Regression tests for LeadScorer. The null / integer-column tests guard two real bugs found during development."""
import json

import numpy as np
import pandas as pd
import pytest

from src import data
from src.predict import LeadScorer


def _records_with_none(df, cols):
    return [{c: (None if pd.isna(v) or v in data.PLACEHOLDER_VALUES else v) for c, v in r.items() if c in cols}
            for r in df.to_dict("records")]


def test_score_output_schema_and_ranges(ann_scorer, sample_df):
    out = ann_scorer.score(sample_df.head(20))
    assert len(out) == 20
    assert out["probability"].between(0, 1).all() and out["score"].between(0, 100).all()
    assert set(out["decision"]) <= {"qualified", "not qualified"}
    assert (out["decision"].eq("qualified") == (out["probability"] >= out["threshold"] - 1e-4)).all()


def test_score_one_returns_dict(ann_scorer):
    r = ann_scorer.score_one({"Lead Origin": "API", "TotalVisits": 3})
    assert {"probability", "score", "decision", "threshold", "model"} <= set(r)


def test_threshold_matches_results_json(ann_scorer):
    res = json.loads((data.ROOT / "artifacts" / "results.json").read_text())
    assert ann_scorer.threshold == res["evaluation"]["ann"]["at_val_tuned_threshold"]["threshold"]


def test_extra_and_missing_columns_are_tolerated(ann_scorer, sample_df):
    full = ann_scorer.predict_proba(sample_df.head(10))                       # raw rows incl. IDs, Tags, target...
    only = ann_scorer.predict_proba(sample_df.head(10)[ann_scorer.feature_cols])
    assert np.allclose(full, only)
    assert ann_scorer.predict_proba({}).shape == (1,)                          # empty lead scores, no crash


def test_select_placeholder_is_missing(ann_scorer):
    a = ann_scorer.predict_proba({"City": "Select", "Lead Origin": "API"})
    b = ann_scorer.predict_proba({"Lead Origin": "API"})
    assert np.allclose(a, b)


def test_none_equals_nan_equals_absent_for_categoricals(ann_scorer):
    """Regression: explicit None/JSON null was encoded as an all-zero unknown category (51.4% -> 91.9%)."""
    base = {"Lead Origin": "API", "Lead Source": "Referral Sites", "TotalVisits": 7.0}
    p_none = ann_scorer.predict_proba({**base, "City": None, "Specialization": None})
    p_nan = ann_scorer.predict_proba({**base, "City": np.nan, "Specialization": np.nan})
    p_absent = ann_scorer.predict_proba(base)
    assert np.allclose(p_none, p_nan) and np.allclose(p_none, p_absent)


@pytest.mark.parametrize("scorer_name", ["ann_scorer", "cnn_scorer"])
def test_dicts_with_nulls_match_dataframe_path(request, scorer_name, sample_df):
    s = request.getfixturevalue(scorer_name)
    df = sample_df.head(60)
    recs = _records_with_none(df, s.feature_cols)
    assert np.allclose(s.predict_proba(df), s.predict_proba(recs), atol=1e-6)


def test_integer_column_serialises_without_decimal(cnn_scorer, sample_df):
    """Regression: 1633.0 vs 1633 changes the token ('16330') the text models see."""
    rows = sample_df.head(30)
    ref = data.serialize_leads(cnn_scorer._prepare(rows)[cnn_scorer.feature_cols].assign(
        **{"Total Time Spent on Website": rows["Total Time Spent on Website"].astype(int).values}))
    as_float = rows[cnn_scorer.feature_cols].copy()
    as_float["Total Time Spent on Website"] = as_float["Total Time Spent on Website"].astype(float)
    assert cnn_scorer.serialize(as_float) == ref
    text = cnn_scorer.serialize({"Total Time Spent on Website": 1633.0})[0]
    assert "Total Time Spent on Website: 1633" in text and "1633.0" not in text


def test_serialize_matches_training_serialisation(cnn_scorer, sample_df):
    """Serving strings must equal the strings produced by the training pipeline for the same rows."""
    rows = sample_df.head(25)
    clean = rows.replace(data.PLACEHOLDER_VALUES, np.nan)[cnn_scorer.feature_cols]
    assert cnn_scorer.serialize(rows) == data.serialize_leads(clean)


def test_numeric_strings_are_coerced(ann_scorer):
    a = ann_scorer.predict_proba({"TotalVisits": "5", "Total Time Spent on Website": "300"})
    b = ann_scorer.predict_proba({"TotalVisits": 5, "Total Time Spent on Website": 300})
    assert np.allclose(a, b)


def test_unknown_model_name_rejected(artifacts_ok):
    if not artifacts_ok:
        pytest.skip("artifacts/ not generated")
    with pytest.raises(ValueError):
        LeadScorer("transformer")


def test_cli_json_and_list(artifacts_ok, capsys):
    if not artifacts_ok:
        pytest.skip("artifacts/ not generated")
    from src.predict import main
    out = main(["--json", '[{"Lead Origin": "API"}, {"Lead Origin": "Lead Add Form"}]'])
    assert len(out) == 2 and {"probability", "decision"} <= set(out.columns)
    assert len(main(["--json", '{"City": null}'])) == 1


def test_what_if_baseline_and_deltas(ann_scorer):
    lead = {"Lead Origin": "API", "Lead Source": "Google", "Last Activity": "Email Opened",
            "TotalVisits": 4, "Total Time Spent on Website": 500, "Page Views Per Visit": 2.0}
    base = ann_scorer.score_one(lead)["probability"]
    wi = ann_scorer.what_if(lead)
    assert not wi.empty
    assert np.allclose(wi["baseline_prob"], ann_scorer.predict_proba(lead)[0])
    assert abs(wi["baseline_prob"].iloc[0] - base) < 1e-3
    assert np.allclose(wi["delta_prob"], wi["perturbed_prob"] - wi["baseline_prob"])
    assert (wi["delta_prob"].abs().diff().dropna() <= 1e-12).all()                     # sorted by |delta|
    cats = ann_scorer.category_options()
    cat_rows = wi[wi["feature"].isin(cats)]
    assert all(v in cats[f] and v != b for f, v, b in zip(cat_rows.feature, cat_rows.new_value, cat_rows.baseline_value))
    # one perturbed row equals scoring that modified lead directly
    r = wi[wi["feature"] == "Last Activity"].iloc[0]
    direct = ann_scorer.predict_proba({**lead, "Last Activity": r["new_value"]})[0]
    assert r["perturbed_prob"] == pytest.approx(direct, abs=1e-6)


def test_what_if_does_not_guess_missing_numeric(ann_scorer):
    wi = ann_scorer.what_if({"Lead Origin": "API"}, features=["TotalVisits", "Lead Origin"])
    assert "TotalVisits" not in set(wi["feature"])


def test_completeness_and_playbook(ann_scorer):
    from src.predict import outreach_playbook, tier_of
    sparse, full = {"Lead Origin": "API"}, {c: (1 if c in ann_scorer.numeric_cols else "x") for c in ann_scorer.feature_cols}
    assert ann_scorer.completeness(sparse).iloc[0] < 50 and ann_scorer.completeness(full).iloc[0] == 100
    pb = outreach_playbook(0.9, tier_of(0.9, 0.5), 20.0, {"Last Activity": "Email Bounced", "Lead Origin": "API"})
    assert {"priority", "contact_angle", "verify_fields", "sparsity_warning"} <= set(pb)
    assert pb["sparsity_warning"] and any("bounced" in v.lower() for v in pb["verify_fields"])
    assert outreach_playbook(0.9, "High Intent", 90.0, {})["sparsity_warning"] is None
    with pytest.raises(ValueError):
        outreach_playbook(0.5, "bogus", 90.0, {})


def test_score_with_context_is_additive(ann_scorer):
    plain, ctx = ann_scorer.score({"Lead Origin": "API"}), ann_scorer.score({"Lead Origin": "API"}, with_context=True)
    assert list(ctx.columns[:len(plain.columns)]) == list(plain.columns) and {"tier", "completeness"} <= set(ctx.columns)
