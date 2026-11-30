"""Linear regression on time-ordered and shuffled splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

PERCENT = 100.0


@dataclass(frozen=True)
class Split:
    """Training and test rows."""

    train: pd.DataFrame
    test: pd.DataFrame


def split_by_time(table: pd.DataFrame, train_fraction: float) -> Split:
    """Train on the oldest rows and test on the rest."""
    cut = int(len(table) * train_fraction)
    return Split(table.iloc[:cut], table.iloc[cut:])


def split_shuffled(table: pd.DataFrame, train_fraction: float, seed: int) -> Split:
    """Split at random, which puts later months in the training rows."""
    order = np.random.default_rng(seed).permutation(len(table))
    cut = int(len(table) * train_fraction)
    return Split(table.iloc[np.sort(order[:cut])], table.iloc[np.sort(order[cut:])])


def score_mape(actual: pd.Series, predicted: np.ndarray | pd.Series) -> float:
    """Mean absolute percentage error, percent."""
    return float(np.mean(np.abs((actual - predicted) / actual)) * PERCENT)


def score_regression(split: Split, features: list[str], target: str) -> float:
    """Fit on the training rows and return the MAPE on the test rows."""
    model = LinearRegression().fit(split.train[features], split.train[target])
    return score_mape(split.test[target], model.predict(split.test[features]))
