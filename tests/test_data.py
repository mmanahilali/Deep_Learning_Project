import numpy as np
import pandas as pd
import pytest

from src import data


def test_load_data_converts_placeholders_to_nan(tmp_path):
    csv = tmp_path / "x.csv"
    pd.DataFrame({" City ": ["Select", "Mumbai"], "Converted": [0, 1]}).to_csv(csv, index=False)
    df = data.load_data(csv)
    assert list(df.columns) == ["City", "Converted"]        # header whitespace stripped
    assert df["City"].isna().tolist() == [True, False]


def test_find_raw_csv_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.find_raw_csv(tmp_path)
    (tmp_path / "a.csv").write_text("x\n1\n")
    (tmp_path / "b.csv").write_text("x\n1\n")
    with pytest.raises(RuntimeError):
        data.find_raw_csv(tmp_path)


def test_summarize_counts(toy_df, capsys):
    toy_df = toy_df.replace("Select", np.nan)
    s = data.summarize(toy_df)
    assert s["shape"] == toy_df.shape
    assert sum(s["target_counts"].values()) == len(toy_df)
    assert s["missing"]["City"] == int(toy_df["City"].isna().sum())
    assert s["duplicates"] == 0


def test_split_is_stratified_disjoint_and_complete(toy_df):
    df = toy_df.replace("Select", np.nan)
    Xtr, Xva, Xte, ytr, yva, yte = data.split_data(df)
    assert len(Xtr) + len(Xva) + len(Xte) == len(df)
    idx = [set(x.index) for x in (Xtr, Xva, Xte)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    overall = df["Converted"].mean()
    for y in (ytr, yva, yte):
        assert abs(y.mean() - overall) < 0.03              # stratified
    assert abs(len(Xva) / len(df) - 0.15) < 0.02 and abs(len(Xte) / len(df) - 0.15) < 0.02


def test_split_is_deterministic_for_seed(toy_df):
    df = toy_df.replace("Select", np.nan)
    a = data.split_data(df)[2].index
    b = data.split_data(df)[2].index
    c = data.split_data(df, seed=7)[2].index
    assert a.equals(b) and not a.equals(c)


def test_split_drops_ids_target_leakage_sparse_and_constant(toy_df):
    df = toy_df.replace("Select", np.nan)
    Xtr, Xva, Xte, *_ = data.split_data(df)
    for X in (Xtr, Xva, Xte):
        assert not ({"Prospect ID", "Lead Number", "Converted", "Tags", "Magazine", "Sparse"} & set(X.columns))
        assert list(X.columns) == list(Xtr.columns)        # identical columns in every split
    assert "Tags" in data.split_data(df, leakage_cols=())[0].columns  # ablation switch works


def test_find_uninformative_cols_thresholds():
    df = pd.DataFrame({"const": ["a"] * 100, "sparse": [np.nan] * 80 + ["x"] * 20, "ok": ["a", "b"] * 50})
    found = data.find_uninformative_cols(df)
    assert found["sparse"] == ["sparse"] and found["near_constant"] == ["const"]


def test_preprocessor_no_nan_fixed_width_and_unseen_category(toy_df):
    df = toy_df.replace("Select", np.nan)
    Xtr, Xva, Xte, *_ = data.split_data(df)
    pre = data.build_preprocessor(Xtr).fit(Xtr)
    A, B = pre.transform(Xtr), pre.transform(Xte)
    assert A.shape[1] == B.shape[1] and not np.isnan(A).any() and not np.isnan(B).any()
    odd = Xte.head(1).copy()
    odd["Lead Origin"] = "NEVER SEEN"
    assert pre.transform(odd).shape[1] == A.shape[1]        # handle_unknown="ignore"
    miss = Xte.head(1).copy()
    miss["City"] = np.nan                                   # City has NaNs in train -> a "Missing" category exists
    names = list(pre.get_feature_names_out())
    assert pre.transform(miss)[0, names.index("cat__City_Missing")] == 1.0


def test_lead_to_text_skips_missing_and_formats():
    row = pd.Series({"A": "x", "B": np.nan, "C": None, "D": 3})
    assert data.lead_to_text(row) == "A: x; D: 3"
    assert data.lead_to_text(row, skip=["A"]) == "D: 3"
    assert data.lead_to_text(pd.Series({"A": np.nan})) == ""


def test_serialize_leads_one_string_per_row(toy_df):
    out = data.serialize_leads(toy_df.head(5))
    assert len(out) == 5 and all(isinstance(s, str) for s in out)


def test_make_sample_writes_n_rows(toy_df, tmp_path):
    p = data.make_sample(toy_df, n=20, out_dir=tmp_path)
    assert len(pd.read_csv(p)) == 20


def test_set_seed_reproducible():
    data.set_seed(42)
    a = (np.random.rand(3), __import__("random").random())
    data.set_seed(42)
    b = (np.random.rand(3), __import__("random").random())
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_completeness_score_counts_placeholders_and_absent_columns():
    X = pd.DataFrame({"a": [1, np.nan, 3], "b": ["x", "Select", "Missing"], "c": [np.nan, np.nan, "y"]})
    s = data.completeness_score(X)
    assert s.tolist() == pytest.approx([66.7, 0.0, 66.7], abs=0.1)
    assert data.completeness_score(X, ["a", "zzz"]).tolist() == [50.0, 0.0, 50.0]   # absent column counts as missing
    assert data.flag_sparse(s, 50).tolist() == [False, True, False]
