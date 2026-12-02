"""Shared test fixtures. Puts the repo root on sys.path so tests can import the modules."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "bund_dataset.csv", parse_dates=["date"], index_col="date")
