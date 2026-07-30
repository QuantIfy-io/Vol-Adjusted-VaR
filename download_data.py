#!/usr/bin/env python3
"""Download two years of default tickers → data/*.parquet (Massive, else yfinance)."""
from __future__ import annotations

import os
import sys

import pandas as pd

from massive_data_engine import (
    DEFAULT_TICKERS,
    build_close_panel,
    default_window_end,
    default_window_start,
    download_and_warehouse,
    fetch_yfinance_closes,
    write_warehouse,
)


def _download_yfinance(tickers: list[str], start: str, end: str) -> dict[str, object]:
    panel = fetch_yfinance_closes(tickers, start, end)
    long_rows: list[pd.DataFrame] = []
    for t in tickers:
        s = panel.set_index("date")[t]
        long_rows.append(
            pd.DataFrame(
                {
                    "date": s.index,
                    "open": s.values,
                    "high": s.values,
                    "low": s.values,
                    "close": s.values,
                    "volume": 0,
                    "ticker": t,
                }
            )
        )
    long_df = pd.concat(long_rows, ignore_index=True)
    frames = {t: long_df[long_df["ticker"] == t].copy() for t in tickers}
    panel_built = build_close_panel(frames, tickers)
    return write_warehouse(
        long_df,
        panel_built,
        tickers=tickers,
        start=start,
        end=end,
        source="yfinance (fallback; prefer Massive via MASSIVE_API_KEY)",
    )


def main() -> int:
    end = default_window_end()
    start = default_window_start(end)
    tickers = list(DEFAULT_TICKERS)
    has_key = bool(os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY"))

    try:
        if has_key:
            meta = download_and_warehouse(tickers=tickers, start=start, end=end)
            source_note = "Massive.com"
        else:
            print("No MASSIVE_API_KEY set — falling back to yfinance for default warehouse.")
            meta = _download_yfinance(tickers, start, end)
            source_note = "yfinance"
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        print("Or run: python bootstrap_warehouse.py", file=sys.stderr)
        return 1

    print(f"Downloaded {len(tickers)} tickers via {source_note}: {', '.join(tickers)}")
    print(f"Window: {start} → {end}")
    print("Warehouse updated:")
    for key, val in meta.items():
        print(f"  {key}: {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
