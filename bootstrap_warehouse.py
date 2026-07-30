#!/usr/bin/env python3
"""Local demo warehouse when Massive / yfinance are not available."""
from __future__ import annotations

import numpy as np
import pandas as pd

from massive_data_engine import (
    DEFAULT_TICKERS,
    build_close_panel,
    default_window_end,
    default_window_start,
    write_warehouse,
)

RNG = np.random.default_rng(17)


def _synthetic_long(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    dates = pd.bdate_range(start, end)
    n = len(dates)
    k = len(tickers)
    corr = np.full((k, k), 0.45)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)
    shocks = RNG.standard_t(5, size=(n, k)) @ chol.T * 0.018
    starts = [190.0, 420.0, 120.0, 250.0, 480.0][:k]
    rows: list[pd.DataFrame] = []
    for j, t in enumerate(tickers):
        log_p = np.log(starts[j]) + np.cumsum(shocks[:, j])
        close = np.exp(log_p)
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "open": close * 0.998,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "volume": RNG.integers(5_000_000, 80_000_000, n),
                    "ticker": t,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    end = default_window_end()
    start = default_window_start(end)
    tickers = list(DEFAULT_TICKERS)
    long_df = _synthetic_long(tickers, start, end)
    frames = {t: long_df[long_df["ticker"] == t].copy() for t in tickers}
    panel = build_close_panel(frames, tickers)
    meta = write_warehouse(
        long_df,
        panel,
        tickers=tickers,
        start=start,
        end=end,
        source="bootstrap_demo (replace via download_data.py + Massive API)",
    )
    print("Bootstrap warehouse written:")
    for k, v in meta.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
