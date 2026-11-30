"""Correlation, unit-root and Granger tests on quarterly data."""

from __future__ import annotations

import warnings
from itertools import permutations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller


def measure_unit_roots(levels: pd.DataFrame) -> pd.Series:
    """Augmented Dickey-Fuller p-value per column (null: unit root)."""
    return pd.Series({name: adfuller(column)[1] for name, column in levels.items()})


def measure_granger_pairs(table: pd.DataFrame, max_lag: int) -> pd.DataFrame:
    """Test every ordered pair at one lag order chosen by AIC, with Holm adjustment.

    Args:
        table: One column per variable, one row per period.
        max_lag: Largest lag order the AIC search may pick (at least 1 is used).

    Returns:
        One row per pair: cause, effect, lag, p value, Holm-adjusted p value.
    """
    rows = []
    for cause, effect in permutations(table.columns, 2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = VAR(table[[effect, cause]].to_numpy())
            lag = max(1, model.select_order(max_lag).aic)
            result = model.fit(lag).test_causality(0, [1], kind="f")
        rows.append((cause, effect, lag, float(result.pvalue)))
    out = pd.DataFrame(rows, columns=["cause", "effect", "lag", "p"])
    out["p_holm"] = multipletests(out["p"], method="holm")[1]
    return out


def difference_logs(levels: pd.DataFrame, log_columns: list[str]) -> pd.DataFrame:
    """First differences, of logs for the price columns."""
    out = levels.copy()
    out[log_columns] = np.log(out[log_columns])
    return out.diff().dropna()
