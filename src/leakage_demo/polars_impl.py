"""The same feature table in DuckDB SQL and Polars.

The window frames state what each feature can see: ``1 PRECEDING`` as the end of the
frame keeps month t and everything after it out.
"""

from __future__ import annotations

import duckdb
import pandas as pd
import polars as pl

from leakage_demo.config import DemoConfig


def build_features(price: pd.Series, config: DemoConfig) -> pl.DataFrame:
    """Build the same columns as :func:`leakage_demo.features.build_features`."""
    prices = pl.DataFrame({"month": price.index.to_numpy(), "price": price.to_numpy()})
    mean_side = config.mean_window // 2
    # pandas centres an even window with one more row before than after.
    std_before = config.std_window // 2
    std_after = config.std_window - std_before - 1
    past_mean = f"{config.mean_window} PRECEDING AND 1 PRECEDING"
    past_std = f"{config.std_window} PRECEDING AND 1 PRECEDING"
    centred_mean = f"{mean_side} PRECEDING AND {mean_side} FOLLOWING"
    centred_std = f"{std_before} PRECEDING AND {std_after} FOLLOWING"
    frames = {
        "rolling_mean": ("AVG(price)", config.mean_window, past_mean),
        "volatility": ("STDDEV_SAMP(price)", config.std_window, past_std),
        "centred_mean": ("AVG(price)", config.mean_window, centred_mean),
        "centred_std": ("STDDEV_SAMP(price)", config.std_window, centred_std),
    }
    columns = []
    for name, (aggregate, rows, frame) in frames.items():
        over = f"OVER (ORDER BY month ROWS BETWEEN {frame})"
        columns.append(
            f"CASE WHEN COUNT(price) {over} = {rows} THEN {aggregate} {over} END AS {name}"
        )
    with duckdb.connect() as connection:
        connection.register("prices", prices.to_arrow())
        return connection.sql(
            f"""
            SELECT
                month,
                price,
                LAG(price, 1) OVER (ORDER BY month) AS price_lag1,
                LAG(price, 1) OVER (ORDER BY month)
                    / LAG(price, 2) OVER (ORDER BY month) - 1 AS return_lag1,
                price / LAG(price, 1) OVER (ORDER BY month) - 1 AS same_month_return,
                {", ".join(columns)}
            FROM prices
            ORDER BY month
            """
        ).pl()
