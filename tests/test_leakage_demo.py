from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leakage_demo import features, polars_impl
from leakage_demo.causality import difference_logs, measure_granger_pairs
from leakage_demo.cli import main
from leakage_demo.config import DemoConfig
from leakage_demo.data import load_series
from leakage_demo.models import score_mape, split_by_time, split_shuffled

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = DemoConfig()


@pytest.fixture(scope="module")
def price() -> pd.Series:
    return load_series("MHHNGSP", CONFIG.start, CONFIG.end, FIXTURES / "fred")


def test_series_values(price: pd.Series) -> None:
    # First FRED observation of MHHNGSP in the window: 2000-01, 2.42 dollars per million Btu.
    assert price.loc["2000-01-01"] == 2.42


def test_available_features_do_not_see_the_target_month(price: pd.Series) -> None:
    month = pd.Timestamp("2015-06-01")
    changed = price.copy()
    changed.loc[changed.index >= month] = 1e6
    before = features.build_features(price, CONFIG).loc[month, features.AVAILABLE]
    after = features.build_features(changed, CONFIG).loc[month, features.AVAILABLE]
    pd.testing.assert_series_equal(before, after)


@pytest.mark.parametrize("columns", [features.CENTRED, features.SAME_MONTH_RETURN])
def test_leaking_features_do_see_the_target_month(price: pd.Series, columns: list[str]) -> None:
    month = pd.Timestamp("2015-06-01")
    changed = price.copy()
    changed.loc[changed.index >= month] = 1e6
    before = features.build_features(price, CONFIG).loc[month, columns]
    after = features.build_features(changed, CONFIG).loc[month, columns]
    assert not before.equals(after)


def test_past_windows_of_the_next_month_example_stop_at_this_month(price: pd.Series) -> None:
    month = pd.Timestamp("2015-06-01")
    changed = price.copy()
    changed.loc[changed.index > month] = 1e6
    columns = ["price", "past_mean", "past_std"]
    before = features.build_next_month_features(price, CONFIG).loc[month, columns]
    after = features.build_next_month_features(changed, CONFIG).loc[month, columns]
    pd.testing.assert_series_equal(before, after)


def test_rolling_mean_known_value() -> None:
    price = pd.Series(
        np.arange(1.0, 13.0), index=pd.date_range("2020-01-01", periods=12, freq="MS")
    )
    table = features.build_features(price, CONFIG)
    # Month 8 uses months 1 to 7, mean 4; its centred window uses months 5 to 11, mean 8.
    assert table["rolling_mean"].iloc[7] == 4.0
    assert table["centred_mean"].iloc[7] == 8.0


def test_polars_features_match_pandas(price: pd.Series) -> None:
    pandas_table = features.build_features(price, CONFIG)
    polars_table = polars_impl.build_features(price, CONFIG).to_pandas().set_index("month")
    polars_table = polars_table[pandas_table.columns].astype(float)
    pd.testing.assert_frame_equal(
        pandas_table, polars_table, check_names=False, check_freq=False, check_index_type=False
    )


def test_time_split_keeps_test_after_train(price: pd.Series) -> None:
    table = features.build_features(price, CONFIG).dropna()
    split = split_by_time(table, CONFIG.train_fraction)
    assert split.train.index.max() < split.test.index.min()
    mixed = split_shuffled(table, CONFIG.train_fraction, CONFIG.seed)
    assert mixed.train.index.max() > mixed.test.index.min()


def test_mape_known_value() -> None:
    assert score_mape(pd.Series([10.0, 20.0]), np.array([11.0, 18.0])) == pytest.approx(10.0)


def test_granger_finds_a_one_way_link() -> None:
    # Synthetic arrays, only to test the function: y follows last period's x.
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = np.r_[0.0, 0.9 * x[:-1]] + 0.3 * rng.normal(size=400)
    table = measure_granger_pairs(pd.DataFrame({"x": x, "y": y}), 4)
    result = table.set_index(["cause", "effect"])["p_holm"]
    assert result["x", "y"] < 0.001
    assert result["y", "x"] > 0.05


def test_difference_logs_known_value() -> None:
    table = pd.DataFrame({"a": [1.0, np.e], "b": [3.0, 5.0]})
    out = difference_logs(table, ["a"])
    assert out.iloc[0].tolist() == pytest.approx([1.0, 2.0])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_command_runs_offline_and_repeats_exactly(tmp_path, monkeypatch, engine) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("network access in an offline test")

    monkeypatch.setattr("urllib.request.urlretrieve", refuse)
    texts = []
    for name in ("a.log", "b.log"):
        log = tmp_path / name
        arguments = [
            "--leakage-series=MHHNGSP",
            "--lookahead-series=MHHNGSP",
            "--skip-causality",
            f"--engine={engine}",
            f"--data-dir={FIXTURES}",
            f"--output-log={log}",
        ]
        assert main(arguments) == 0
        texts.append(log.read_text(encoding="utf-8"))
    logging.getLogger().handlers.clear()
    assert texts[0] == texts[1]
    assert "Last month's price" in texts[0]
