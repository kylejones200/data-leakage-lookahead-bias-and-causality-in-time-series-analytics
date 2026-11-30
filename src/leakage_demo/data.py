"""FRED monthly series."""

from __future__ import annotations

import hashlib
import urllib.request
import warnings
from pathlib import Path

import pandas as pd

from leakage_demo.config import FRED_SHA256, FRED_URL


def fetch_series_file(series: str, start: str, end: str, cache_dir: Path) -> Path:
    """Return the cached FRED CSV, downloading it when it is not there."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{series}.csv"
    if not path.is_file():
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(FRED_URL.format(series=series, start=start, end=end), partial)
        partial.rename(path)
    expected = FRED_SHA256.get(series)
    if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        warnings.warn(
            f"{series} differs from the version behind output.log; results may differ",
            stacklevel=2,
        )
    return path


def load_series(series: str, start: str, end: str, cache_dir: Path) -> pd.Series:
    """Load one FRED series by month start, without empty observations."""
    raw = pd.read_csv(fetch_series_file(series, start, end, cache_dir))
    index = pd.DatetimeIndex(pd.to_datetime(raw["observation_date"]), name="month")
    values = pd.Series(pd.to_numeric(raw[series], errors="coerce").to_numpy(), index=index)
    return values.loc[start:end].dropna().rename("price")
