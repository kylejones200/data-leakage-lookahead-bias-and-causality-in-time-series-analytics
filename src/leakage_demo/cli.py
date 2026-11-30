"""Command line: measure each kind of leak and write output.log."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import pandas as pd

from leakage_demo import features, polars_impl
from leakage_demo.causality import difference_logs, measure_granger_pairs, measure_unit_roots
from leakage_demo.config import DEFAULT_DATA_DIR, OUTPUT_LOG, DemoConfig
from leakage_demo.data import load_series
from leakage_demo.models import score_mape, score_regression, split_by_time, split_shuffled

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Define the command line."""
    defaults = DemoConfig()
    parser = argparse.ArgumentParser(prog="leakage-demo", description=__doc__)
    parser.add_argument("--leakage-series", default=defaults.japan_series)
    parser.add_argument("--lookahead-series", default=defaults.us_series)
    parser.add_argument("--start", default=defaults.start)
    parser.add_argument("--end", default=defaults.end)
    parser.add_argument("--engine", choices=("pandas", "polars"), default="pandas")
    parser.add_argument("--skip-causality", action="store_true")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("MEDIUM_DATA_DIR", DEFAULT_DATA_DIR)),
        help="download cache (or set MEDIUM_DATA_DIR)",
    )
    parser.add_argument("--output-log", type=Path, default=OUTPUT_LOG)
    return parser


def configure_logging(output_log: Path) -> None:
    """Send results to stdout and to a file without timestamps."""
    output_log.parent.mkdir(parents=True, exist_ok=True)
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(output_log, mode="w", encoding="utf-8"),
    ]
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=handlers, force=True)


def build_table(price: pd.Series, config: DemoConfig, engine: str) -> pd.DataFrame:
    """Build the feature table with the chosen implementation, complete rows only."""
    if engine == "polars":
        table = polars_impl.build_features(price, config).to_pandas().set_index("month")
    else:
        table = features.build_features(price, config)
    return table.dropna()


def log_leakage(price: pd.Series, series: str, config: DemoConfig, engine: str) -> dict[str, float]:
    """Score available and leaking feature sets on the same months."""
    table = build_table(price, config, engine)
    by_time = split_by_time(table, config.train_fraction)
    shuffled = split_shuffled(table, config.train_fraction, config.seed)
    test = by_time.test
    scores = {
        "Last month's price": score_mape(test["price"], test["price_lag1"]),
        "Regression, available features": score_regression(by_time, features.AVAILABLE, "price"),
        "Regression, LEAK: same-month return": score_regression(
            by_time, features.SAME_MONTH_RETURN, "price"
        ),
        "Regression, LEAK: centred windows": score_regression(by_time, features.CENTRED, "price"),
    }
    logger.info("")
    logger.info("Leakage: predict %s for month t", series)
    logger.info(
        "%d months used; train to %s (%d), test %s to %s (%d)",
        len(table),
        by_time.train.index[-1].date(),
        len(by_time.train),
        test.index[0].date(),
        test.index[-1].date(),
        len(test),
    )
    for name, value in scores.items():
        logger.info("%-42s MAPE %6.2f%%", name, value)
    available = scores["Regression, available features"]
    baseline = scores["Last month's price"]
    verdict = "beats" if available < baseline else "does not beat"
    logger.info("The regression on available features %s last month's price", verdict)
    logger.info(
        "Shuffled split, available features: MAPE %.2f%%; last month's price on the same "
        "shuffled months: %.2f%%",
        score_regression(shuffled, features.AVAILABLE, "price"),
        score_mape(shuffled.test["price"], shuffled.test["price_lag1"]),
    )
    return scores


def log_lookahead(price: pd.Series, series: str, config: DemoConfig) -> dict[str, float]:
    """Score the next-month example with past and with centred windows."""
    table = features.build_next_month_features(price, config).dropna()
    split = split_by_time(table, config.train_fraction)
    test = split.test
    scores = {
        "This month's price": score_mape(test["next_price"], test["price"]),
        "Regression, past windows": score_regression(
            split, ["past_mean", "past_std"], "next_price"
        ),
        "Regression, past windows and this price": score_regression(
            split, ["price", "past_mean", "past_std"], "next_price"
        ),
        "Regression, LOOKAHEAD: centred windows": score_regression(
            split, ["centred_mean", "centred_std"], "next_price"
        ),
    }
    logger.info("")
    logger.info("Lookahead: at the end of month t, predict %s for month t+1", series)
    logger.info(
        "Train %d months; test %s to %s (%d)",
        len(split.train),
        test.index[0].date(),
        test.index[-1].date(),
        len(test),
    )
    for name, value in scores.items():
        logger.info("%-42s MAPE %6.2f%%", name, value)
    return scores


def log_causality(config: DemoConfig, data_dir: Path) -> pd.DataFrame:
    """Test two gas prices and a U.S. loan rate for correlation and Granger causality."""
    series = {
        "Japan LNG": config.japan_series,
        "EU gas": config.europe_series,
        "US loan rate": config.loan_series,
    }
    columns = {n: load_series(s, config.start, config.end, data_dir) for n, s in series.items()}
    levels = pd.concat(columns, axis=1).dropna()
    changes = difference_logs(levels, ["Japan LNG", "EU gas"])
    logger.info("")
    logger.info(
        "Causality: %d quarterly observations, %s to %s (months when the loan rate is published)",
        len(levels),
        levels.index[0].date(),
        levels.index[-1].date(),
    )
    for a, b in combinations(levels.columns, 2):
        logger.info(
            "Correlation %s / %s: levels %.2f, changes %.2f",
            a,
            b,
            levels[a].corr(levels[b]),
            changes[a].corr(changes[b]),
        )
    for name, p in measure_unit_roots(levels).items():
        logger.info("Unit-root test (ADF) on the level of %s: p = %.3f", name, p)
    granger = measure_granger_pairs(changes, config.max_lag)
    logger.info("Granger tests on changes (log changes for prices), lag by AIC, Holm-adjusted:")
    for row in granger.itertuples():
        mark = "significant" if row.p_holm < config.significance else "not significant"
        logger.info(
            "  %-13s -> %-13s lag %d  p = %.3f  adjusted p = %.3f  %s",
            row.cause,
            row.effect,
            row.lag,
            row.p,
            row.p_holm,
            mark,
        )
    logger.info(
        "A Granger test asks whether past values help predict; it does not establish a cause."
    )
    return granger


def main(argv: list[str] | None = None) -> int:
    """Run the command line."""
    args = build_parser().parse_args(argv)
    configure_logging(args.output_log)
    config = replace(DemoConfig(), start=args.start, end=args.end)
    data_dir = args.data_dir / "fred"
    logger.info("Data: FRED (fredgraph.csv), %s to %s, monthly", config.start, config.end)
    price = load_series(args.leakage_series, config.start, config.end, data_dir)
    log_leakage(price, args.leakage_series, config, args.engine)
    price = load_series(args.lookahead_series, config.start, config.end, data_dir)
    log_lookahead(price, args.lookahead_series, config)
    if not args.skip_causality:
        log_causality(config, data_dir)
    return 0
