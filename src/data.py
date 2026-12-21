"""Data loading, inspection, splitting and preprocessing for the Lead Scoring dataset.

Public API
----------
set_seed            -- fix Python / NumPy / TensorFlow seeds (42)
find_raw_csv        -- locate the Kaggle CSV in data/raw/
load_data           -- read CSV, normalise placeholder values to NaN
summarize           -- shape, dtypes, target distribution, missingness
split_data          -- stratified train/val/test split (identical for all models)
build_preprocessor  -- sklearn ColumnTransformer for the tabular (ANN) model
lead_to_text        -- serialise one lead row into a text string
serialize_leads     -- vectorised lead_to_text over a DataFrame
make_sample         -- write a small head() sample CSV for the repo snapshot

Nothing here hard-codes dataset counts; every number is computed from the CSV.
Column-name defaults (TARGET_COL, ID_COLS) are assumptions about the Kaggle
Lead Scoring file -- TODO: confirm against the printed summary.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SAMPLE_DIR = ROOT / "data" / "sample"

# TODO: verify against the actual CSV header.
TARGET_COL = "Converted"
ID_COLS = ["Prospect ID", "Lead Number"]
# Dropdown placeholders that mean "not filled in" rather than a real category.
# TODO: verify these appear in the CSV (e.g. "Select").
PLACEHOLDER_VALUES = ["Select"]

# Post-contact / sales-team-assigned fields. Per the Kaggle data dictionary,
# Tags = "current status of the lead", Lead Quality = employee's judgment,
# Lead Profile = level assigned by the team. They likely encode the outcome, so
# they are dropped by default when scoring NEW leads. Pass leakage_cols=() to
# split_data to run the "with leakage" ablation for the report.
# TODO: confirm with an ablation (with vs. without) before claiming a finding.
LEAKAGE_COLS = ["Tags", "Lead Quality", "Lead Profile", "Last Notable Activity"]
MAX_MISSING_FRAC = 0.70      # drop columns missing more than this in the train split
NEAR_CONSTANT_FRAC = 0.995   # drop columns where one value covers >= this share
MISSING_TOKEN = "Missing"    # NaN becomes its own category (missingness is informative)


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and TensorFlow (if installed) for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:  # data utilities remain usable without TF
        pass


def find_raw_csv(raw_dir: Path = RAW_DIR) -> Path:
    """Return the CSV in ``raw_dir``; raise a helpful error if none/ambiguous."""
    csvs = sorted(Path(raw_dir).glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"No CSV found in {raw_dir}. Download the Kaggle Lead Scoring "
            "dataset and place the .csv file there."
        )
    if len(csvs) > 1:
        raise RuntimeError(f"Multiple CSVs in {raw_dir}: {[c.name for c in csvs]}. Pass path explicitly.")
    return csvs[0]


def read_csv_robust(src) -> pd.DataFrame:
    """read_csv that tolerates non-UTF-8 files (e.g. Excel exports in cp1252/latin-1).

    Accepts a path or a file-like object (rewound between attempts).
    """
    last: Exception | None = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        if hasattr(src, "seek"):
            src.seek(0)
        try:
            return pd.read_csv(src, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last  # unreachable in practice: latin-1 decodes any byte


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the CSV and convert placeholder strings (e.g. 'Select') to NaN."""
    path = Path(path) if path else find_raw_csv()
    df = read_csv_robust(path)
    df.columns = [c.strip() for c in df.columns]
    return df.replace(PLACEHOLDER_VALUES, np.nan)


def summarize(df: pd.DataFrame, target: str = TARGET_COL) -> dict:
    """Print and return shape, dtypes, target distribution and missing counts."""
    missing = df.isna().sum()
    out = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": missing[missing > 0].sort_values(ascending=False).to_dict(),
        "duplicates": int(df.duplicated().sum()),
    }
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumns / dtypes / missing:")
    for c in df.columns:
        print(f"  {c!r:55} {str(df[c].dtype):10} missing={int(df[c].isna().sum())}")
    if target in df.columns:
        dist = df[target].value_counts(dropna=False)
        out["target_counts"] = dist.to_dict()
        out["target_ratio"] = df[target].value_counts(normalize=True, dropna=False).round(4).to_dict()
        print(f"\nTarget '{target}' distribution:\n{dist.to_string()}")
        print(f"Proportions: {out['target_ratio']}")
    else:
        print(f"\nWARNING: target column {target!r} not found. Update TARGET_COL.")
    print(f"\nDuplicate rows: {out['duplicates']}")
    return out


def find_uninformative_cols(
    df: pd.DataFrame,
    max_missing: float = MAX_MISSING_FRAC,
    near_constant: float = NEAR_CONSTANT_FRAC,
) -> dict[str, list[str]]:
    """Columns to drop: too-sparse or (near-)constant. Compute on TRAIN only."""
    sparse = df.columns[df.isna().mean() > max_missing].tolist()
    constant = [
        c for c in df.columns
        if c not in sparse and (df[c].nunique(dropna=False) <= 1
                                or df[c].value_counts(normalize=True, dropna=False).iloc[0] >= near_constant)
    ]
    return {"sparse": sparse, "near_constant": constant}


def split_data(
    df: pd.DataFrame,
    target: str = TARGET_COL,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = SEED,
    leakage_cols: Iterable[str] = LEAKAGE_COLS,
    drop_uninformative: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Stratified train/val/test split. Returns X_train, X_val, X_test, y_train, y_val, y_test.

    Deterministic given ``seed`` so every candidate model sees identical splits.
    ID columns, the target and ``leakage_cols`` are removed from the features. If
    ``drop_uninformative``, sparse / near-constant columns are found on the TRAIN
    split only and removed from all three splits (printed for the report).
    """
    df = df.dropna(subset=[target])
    y = df[target].astype(int)
    drop = [target] + [c for c in list(ID_COLS) + list(leakage_cols) if c in df.columns]
    X = df.drop(columns=drop)
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=rel_val, stratify=y_tmp, random_state=seed
    )
    if drop_uninformative:
        found = find_uninformative_cols(X_train)
        print(f"Dropping sparse cols: {found['sparse']}\nDropping near-constant cols: {found['near_constant']}")
        cols = found["sparse"] + found["near_constant"]
        X_train, X_val, X_test = (x.drop(columns=cols) for x in (X_train, X_val, X_test))
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Median-impute (+ missing flags) and scale numerics; NaN -> "Missing" + one-hot categoricals.

    Column types are inferred from ``X_train``. Fit on the training split ONLY
    (call ``.fit(X_train)``) to avoid leakage.
    """
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_TOKEN)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer([("num", numeric, num_cols), ("cat", categorical, cat_cols)])


def lead_to_text(row: pd.Series, skip: Iterable[str] = ()) -> str:
    """Serialise one lead as 'column: value; column: value; ...' (missing values skipped).

    Feeds the 1D-CNN / Bi-LSTM sequence models via a Keras TextVectorization layer.
    """
    skip = set(skip)
    parts = [f"{k}: {v}" for k, v in row.items() if k not in skip and pd.notna(v)]
    return "; ".join(parts)


def serialize_leads(X: pd.DataFrame) -> list[str]:
    """Apply :func:`lead_to_text` to every row of ``X``."""
    return [lead_to_text(r) for _, r in X.iterrows()]


SPARSE_MIN_COMPLETENESS = 50.0   # stated default cut-off (percent), NOT a validated figure


def completeness_score(X: pd.DataFrame, key_cols: Iterable[str] | None = None) -> pd.Series:
    """Per-lead input completeness: percent of key fields that are known (0-100).

    A field counts as missing if it is NaN/None, a placeholder such as "Select",
    or the ``MISSING_TOKEN`` string. ``key_cols`` defaults to every column of ``X``;
    columns absent from ``X`` count as missing (so a lead that omits a field the
    model expects is correctly penalised).
    """
    cols = list(key_cols) if key_cols is not None else list(X.columns)
    if not cols:
        return pd.Series(100.0, index=X.index)
    known = X.reindex(columns=cols)
    known = known.notna() & ~known.isin(list(PLACEHOLDER_VALUES) + [MISSING_TOKEN])
    return (known.mean(axis=1) * 100).round(1)


def flag_sparse(scores: pd.Series, min_pct: float = SPARSE_MIN_COMPLETENESS) -> pd.Series:
    """True where a lead's completeness is below ``min_pct`` (a sparse lead)."""
    return scores < min_pct


def make_sample(df: pd.DataFrame, n: int = 200, out_dir: Path = SAMPLE_DIR) -> Path:
    """Write the first ``n`` rows to data/sample/lead_scoring_sample.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "lead_scoring_sample.csv"
    df.head(n).to_csv(path, index=False)
    return path


if __name__ == "__main__":
    set_seed()
    data = load_data(sys.argv[1] if len(sys.argv) > 1 else None)
    summarize(data)
