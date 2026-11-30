"""Run settings and fixed facts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"
DEFAULT_DATA_DIR = REPO_ROOT / "data"

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}&coed={end}"

# SHA-256 of the files behind output.log (2000-01-01 to 2025-12-31). FRED series are
# revised, so a mismatch is a warning, not an error.
FRED_SHA256 = {
    "PNGASJPUSDM": "b844c2e02f80a693abc72e8217002853b37cf9afa7d1cc4d1962c77b5273508b",
    "PNGASUSUSDM": "c41a8674846af2b65e09a5044cde123a6fc31beceba8a96754a01cac4dbd4324",
    "PNGASEUUSDM": "5b47c9f148e478b7e48919015620ed21bc1cb82be90c4d1ddbdc3eadca7317dd",
    "TERMCBPER24NS": "3e780038b03c7ded4a46aa2921ceaec9c54aeb0bb987138250953a761d237c39",
}


@dataclass(frozen=True)
class DemoConfig:
    """Window, features and split."""

    start: str = "2000-01-01"
    """First month."""
    end: str = "2025-12-31"
    """Last day of the window."""
    japan_series: str = "PNGASJPUSDM"
    """Global price of LNG, Asia (Japan), U.S. dollars per million Btu, monthly."""
    us_series: str = "PNGASUSUSDM"
    """Global price of natural gas, U.S. Henry Hub, dollars per million Btu, monthly."""
    europe_series: str = "PNGASEUUSDM"
    """Global price of natural gas, EU, U.S. dollars per million Btu, monthly."""
    loan_series: str = "TERMCBPER24NS"
    """Finance rate on 24-month personal loans at commercial banks, percent, quarterly."""
    mean_window: int = 7
    """Months in the rolling mean."""
    std_window: int = 10
    """Months in the rolling standard deviation."""
    short_mean_window: int = 5
    """Months in the rolling mean of the lookahead example."""
    train_fraction: float = 0.8
    """Share of months, oldest first, used for training."""
    seed: int = 42
    """Seed of the shuffled split."""
    max_lag: int = 4
    """Largest lag (quarters) the Granger order search may pick."""
    significance: float = 0.05
    """Level for the Holm-adjusted Granger p-values."""
