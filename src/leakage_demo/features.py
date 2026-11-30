"""Feature sets for predicting the price of month t.

Available features use months up to t-1 only. The other sets each break that rule in
one named way, so the size of each error can be measured.
"""

from __future__ import annotations

import pandas as pd

from leakage_demo.config import DemoConfig

AVAILABLE = ["rolling_mean", "volatility", "price_lag1", "return_lag1"]
CENTRED = ["centred_mean", "centred_std", "price_lag1", "return_lag1"]
SAME_MONTH_RETURN = ["rolling_mean", "volatility", "price_lag1", "same_month_return"]


def build_features(price: pd.Series, config: DemoConfig) -> pd.DataFrame:
    """Build the available features and the leaking ones side by side."""
    before = price.shift(1)
    change = price.pct_change()
    return pd.DataFrame(
        {
            "price": price,
            "price_lag1": before,
            "rolling_mean": before.rolling(config.mean_window).mean(),
            "volatility": before.rolling(config.std_window).std(),
            "return_lag1": change.shift(1),
            # Leaks: the windows contain month t and the months after it.
            "centred_mean": price.rolling(config.mean_window, center=True).mean(),
            "centred_std": price.rolling(config.std_window, center=True).std(),
            # Leak: return of month t is computed from the price of month t.
            "same_month_return": change,
        }
    )


def build_next_month_features(price: pd.Series, config: DemoConfig) -> pd.DataFrame:
    """Build the lookahead example: at the end of month t, predict month t+1."""
    short, long = config.short_mean_window, config.std_window
    return pd.DataFrame(
        {
            "price": price,
            "next_price": price.shift(-1),
            "past_mean": price.rolling(short).mean(),
            "past_std": price.rolling(long).std(),
            # Lookahead: the windows reach into month t+1 and later.
            "centred_mean": price.rolling(short, center=True).mean(),
            "centred_std": price.rolling(long, center=True).std(),
        }
    )
