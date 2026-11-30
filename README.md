# Data Leakage, Lookahead Bias, and Causality in Time Series Analytics

Companion code for [the post of the same name](https://medium.com/@kyle-t-jones/data-leakage-lookahead-bias-and-causality-in-time-series-analytics-76e271ba2f6b). The post is in [article.md](article.md).

The code measures what each mistake does to the error of a price forecast, on real monthly gas prices, and
tests the gas prices and a U.S. loan rate for Granger predictability.

## Run

```bash
uv sync
uv run leakage-demo                     # downloads four FRED series, writes output.log
uv run leakage-demo --engine polars     # same features with Polars and DuckDB
uv run pytest                           # offline
```

Downloads go to `data/` (git-ignored). Use `--data-dir` or `MEDIUM_DATA_DIR` for another folder. The window is
2000-01 to 2025-12. FRED revises series; a file that differs from the one behind `output.log` gives a warning.

## Data

Monthly and quarterly series from [FRED](https://fred.stlouisfed.org/), no key:

| Series | Content | Source |
|---|---|---|
| `PNGASJPUSDM` | LNG price, Asia (Japan), $/MMBtu | International Monetary Fund |
| `PNGASUSUSDM` | Gas price, U.S. Henry Hub, $/MMBtu | International Monetary Fund |
| `PNGASEUUSDM` | Gas price, EU, $/MMBtu | International Monetary Fund |
| `TERMCBPER24NS` | Finance rate on 24-month personal loans, percent | Board of Governors |

The IMF series are not stored here. The test fixture is `MHHNGSP` (Henry Hub, EIA, public domain).

## Results

Leakage: predict the Japan LNG price of month t. Train on 238 months, test on the last 60 (2020-09 to 2025-08).

| Forecast | MAPE % |
|---|---:|
| Last month's price | 19.54 |
| Regression, available features | 18.44 |
| Regression, leak: return of month t | 11.45 |
| Regression, leak: centred windows | 14.15 |

A shuffled split gives 8.18% with available features and 7.49% for last month's price on the same months. The
shuffled months are easier, and the regression does not beat the last price there.

Lookahead: at the end of month t, predict the Henry Hub price of month t+1 (same 60 months).

| Forecast | MAPE % |
|---|---:|
| This month's price | 12.73 |
| Regression, past windows | 23.90 |
| Regression, past windows and this price | 13.69 |
| Regression, lookahead: centred windows | 10.70 |

No honest regression beats this month's price. Only the one that looks ahead does.

Causality, 104 quarters: changes in Japan LNG and EU gas correlate at 0.81; their changes correlate with changes
in the loan rate at 0.12 and 0.08. After the Holm adjustment for six Granger tests on changes, one is significant
at 5%: loan rate to EU gas (adjusted p = 0.040). Granger tests whether past values help predict. It does not
establish a cause.

## Code

| Topic in the post | Code |
|---|---|
| Right and wrong features | [features.py](src/leakage_demo/features.py), [polars_impl.py](src/leakage_demo/polars_impl.py) |
| Time-ordered and shuffled splits, baselines | [models.py](src/leakage_demo/models.py) |
| Correlation, unit root, Granger | [causality.py](src/leakage_demo/causality.py) |

`41_time_series_windowing_*`, `time_series_windowing*` and `TS split illustration animation*` belong to another post.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT, see [LICENSE](LICENSE).
