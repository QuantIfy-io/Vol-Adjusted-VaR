"""Massive.com / yfinance daily prices for the vol-adjusted Monte Carlo VaR app."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
MASSIVE_BASE = "https://api.massive.com"

DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "META"]
PRICES_PATH = DATA_DIR / "prices.parquet"
CLOSE_PANEL_PATH = DATA_DIR / "close_panel.parquet"
METADATA_PATH = DATA_DIR / "warehouse_metadata.json"


def default_window_end() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def default_window_start(end: str | None = None) -> str:
    end_dt = datetime.fromisoformat(end or default_window_end()).date()
    return (end_dt - timedelta(days=365 * 2)).isoformat()


def _api_key(explicit: str | None = None) -> str:
    key = (explicit or "").strip() or os.environ.get("MASSIVE_API_KEY") or os.environ.get(
        "POLYGON_API_KEY", ""
    )
    if not key:
        raise ValueError(
            "Provide a Massive.com API key (or set MASSIVE_API_KEY / POLYGON_API_KEY)."
        )
    return key


def fetch_daily_aggs(
    ticker: str,
    start: str,
    end: str,
    *,
    api_key: str | None = None,
) -> pd.DataFrame:
    """Daily OHLCV from Massive v2 aggregates endpoint."""
    import requests

    key = _api_key(api_key)
    url = f"{MASSIVE_BASE}/v2/aggs/ticker/{ticker.upper()}/range/1/day/{start}/{end}"
    params = {"apiKey": key, "adjusted": "true", "sort": "asc", "limit": 50000}
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") not in {"OK", "DELAYED"}:
        raise RuntimeError(f"Massive API error for {ticker}: {payload.get('error', payload)}")
    rows = payload.get("results") or []
    if not rows:
        raise RuntimeError(f"No data returned for {ticker} ({start} → {end}).")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert(None).dt.normalize()
    out = df.rename(
        columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    )[["date", "open", "high", "low", "close", "volume"]]
    out["ticker"] = ticker.upper()
    return out.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def fetch_yfinance_closes(
    tickers: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Adjusted close panel via yfinance (demo / no-API mode)."""
    import yfinance as yf

    tickers = [t.upper() for t in tickers]
    data = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if data.empty:
        raise RuntimeError(f"yfinance returned no data for {', '.join(tickers)}.")
    if isinstance(data.columns, pd.MultiIndex):
        closes = data["Close"].copy()
    else:
        closes = data[["Close"]].rename(columns={"Close": tickers[0]})
    closes = closes.dropna(how="any")
    idx = pd.to_datetime(closes.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(None)
    closes.index = pd.DatetimeIndex(idx).normalize()
    closes = closes.reset_index()
    closes = closes.rename(columns={closes.columns[0]: "date"})
    return closes[["date", *tickers]].sort_values("date").reset_index(drop=True)


def build_close_panel(frames: dict[str, pd.DataFrame], tickers: list[str]) -> pd.DataFrame:
    """Wide close-price panel on common dates."""
    series = [frames[t].set_index("date")["close"].rename(t) for t in tickers]
    panel = pd.concat(series, axis=1).sort_index().dropna(how="any")
    return panel.reset_index()


def write_warehouse(
    long_df: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    tickers: list[str],
    start: str,
    end: str,
    source: str,
) -> dict[str, object]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    long_df.to_parquet(PRICES_PATH, index=False)
    panel.to_parquet(CLOSE_PANEL_PATH, index=False)
    meta = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "window_start": start,
        "window_end": end,
        "tickers": tickers,
        "n_days": int(len(panel)),
        "panel_start": panel["date"].iloc[0].strftime("%Y-%m-%d"),
        "panel_end": panel["date"].iloc[-1].strftime("%Y-%m-%d"),
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def download_and_warehouse(
    *,
    tickers: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    api_key: str | None = None,
) -> dict[str, object]:
    """Pull daily prices from Massive and write parquet warehouse."""
    tickers = [t.upper() for t in (tickers or DEFAULT_TICKERS)]
    end = end or default_window_end()
    start = start or default_window_start(end)
    key = _api_key(api_key)

    long_rows = [fetch_daily_aggs(t, start, end, api_key=key) for t in tickers]
    long_df = pd.concat(long_rows, ignore_index=True)
    frames = {t: long_df[long_df["ticker"] == t].copy() for t in tickers}
    panel = build_close_panel(frames, tickers)
    return write_warehouse(
        long_df, panel, tickers=tickers, start=start, end=end, source="Massive.com"
    )


def fetch_close_panel(
    tickers: list[str],
    start: str,
    end: str,
    *,
    api_key: str,
) -> pd.DataFrame:
    """Live fetch (custom portfolio mode) — does not overwrite default warehouse."""
    tickers = [t.upper() for t in tickers]
    long_rows = [fetch_daily_aggs(t, start, end, api_key=api_key) for t in tickers]
    long_df = pd.concat(long_rows, ignore_index=True)
    frames = {t: long_df[long_df["ticker"] == t].copy() for t in tickers}
    return build_close_panel(frames, tickers)


def load_warehouse_metadata() -> dict[str, object]:
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def load_close_panel() -> pd.DataFrame:
    if not CLOSE_PANEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing warehouse file: {CLOSE_PANEL_PATH}. Run: python download_data.py"
        )
    df = pd.read_parquet(CLOSE_PANEL_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def slice_panel(
    panel: pd.DataFrame,
    tickers: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    missing = [t for t in tickers if t not in panel.columns]
    if missing:
        raise ValueError(f"Tickers not in panel: {', '.join(missing)}")
    mask = (panel["date"] >= start) & (panel["date"] <= end)
    out = panel.loc[mask, ["date", *tickers]].copy()
    if out.empty:
        raise ValueError("No price data in the selected date range.")
    return out.reset_index(drop=True)
