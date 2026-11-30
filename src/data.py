"""Market data loading for the Decision Tree trading model."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf


def fetch_ohlcv(
    ticker: str = "SPY",
    start: str = "2015-01-01",
    end: str | None = None,
    cache_path: Path | None = None,
) -> pd.DataFrame:
    """Download daily OHLCV bars and optionally cache to CSV."""
    if cache_path and cache_path.exists():
        df = pd.read_csv(cache_path, parse_dates=["Date"], index_col="Date")
        return df.sort_index()

    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )[["open", "high", "low", "close", "volume"]].dropna()
    df.index.name = "Date"

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path)

    return df
