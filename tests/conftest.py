"""Shared fixtures. Data tests use a small synthetic frame; predict tests use the real saved artifacts
and are skipped if artifacts/ has not been generated (run `python -m src.train` first)."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import pytest

from src import data


@pytest.fixture
def toy_df() -> pd.DataFrame:
    """200 synthetic leads mimicking the Kaggle schema (incl. problem columns)."""
    rng = np.random.default_rng(0)
    n = 200
    y = (rng.random(n) < 0.4).astype(int)
    df = pd.DataFrame(
        {
            "Prospect ID": [f"id-{i}" for i in range(n)],
            "Lead Number": np.arange(1000, 1000 + n),
            "Lead Origin": rng.choice(["API", "Landing Page Submission", "Lead Add Form"], n),
            "City": rng.choice(["Mumbai", "Select", "Delhi"], n),
            "Converted": y,
            "TotalVisits": np.where(rng.random(n) < 0.1, np.nan, rng.integers(0, 10, n).astype(float)),
            "Total Time Spent on Website": rng.integers(0, 2000, n),
            "Magazine": "No",                                   # constant -> dropped
            "Sparse": pd.Series(np.where(rng.random(n) < 0.9, None, "x"), dtype=object),  # ~90% missing -> dropped
            "Tags": np.where(y == 1, "Will revert", "Ringing"),    # leakage column -> dropped
        }
    )
    return df


@pytest.fixture(scope="session")
def artifacts_ok() -> bool:
    return all((data.ROOT / "artifacts" / f).exists() for f in ("best_model.keras", "preprocessor.joblib", "results.json"))


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    path = data.SAMPLE_DIR / "lead_scoring_sample.csv"
    if not path.exists():
        pytest.skip("data/sample/lead_scoring_sample.csv missing")
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def ann_scorer(artifacts_ok):
    if not artifacts_ok:
        pytest.skip("artifacts/ not generated")
    from src.predict import LeadScorer
    return LeadScorer("ann")


@pytest.fixture(scope="session")
def cnn_scorer(artifacts_ok):
    if not artifacts_ok:
        pytest.skip("artifacts/ not generated")
    from src.predict import LeadScorer
    return LeadScorer("cnn")
