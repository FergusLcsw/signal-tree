"""Market data loading via Alpaca Market Data API (same key/secret as paper trading)."""

from __future__ import annotations

import os
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

DEFAULT_DATA_URL = "https://data.alpaca.markets/v2"


def _creds() -> tuple[str, str]:
    key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("ALPACA_API_SECRET") or os.environ.get("APCA_API_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError(
            "Alpaca market data requires ALPACA_API_KEY and ALPACA_API_SECRET "
            "(same key/secret as the paper account)."
        )
    return key, secret


def _data_base() -> str:
    return os.environ.get("ALPACA_DATA_URL", DEFAULT_DATA_URL).rstrip("/")


def _iso_day(value: str | date | datetime | None, *, end_of_day: bool = False) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, date):
        if end_of_day:
            return f"{value.isoformat()}T23:59:59Z"
        return f"{value.isoformat()}T00:00:00Z"
    text = str(value).strip()
    if "T" in text:
        return text
    if end_of_day:
        return f"{text}T23:59:59Z"
    return f"{text}T00:00:00Z"


def _alpaca_get(path: str, params: dict) -> dict:
    key, secret = _creds()
    query = urlencode({k: v for k, v in params.items() if v is not None})
    url = f"{_data_base()}{path}?{query}"
    req = Request(
        url,
        headers={
            "APCA-API-KEY-ID": key,
            "APCA-API-SECRET-KEY": secret,
            "Accept": "application/json",
        },
    )
    try:
        with urlopen(req, timeout=60) as resp:
            import json

            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Alpaca data {path} → {e.code}: {body}") from e
    except URLError as e:
        raise RuntimeError(f"Network error calling Alpaca data API: {e}") from e


def fetch_ohlcv(
    ticker: str = "SPY",
    start: str = "2015-01-01",
    end: str | None = None,
    cache_path: Path | None = None,
    *,
    force_refresh: bool = False,
    timeframe: str = "1Day",
    adjustment: str = "all",
) -> pd.DataFrame:
    """
    Download daily OHLCV bars from Alpaca and optionally cache to CSV.

    Uses the subscribed Market Data API with the same paper key/secret:
      ALPACA_API_KEY / ALPACA_API_SECRET
      optional ALPACA_DATA_URL (default https://data.alpaca.markets/v2)
    """
    if cache_path and cache_path.exists() and not force_refresh:
        df = pd.read_csv(cache_path, parse_dates=["Date"], index_col="Date")
        return df.sort_index()

    start_iso = _iso_day(start)
    end_iso = _iso_day(end or date.today(), end_of_day=True)

    bars: list[dict] = []
    page_token: str | None = None
    symbol = ticker.upper()

    while True:
        payload = _alpaca_get(
            f"/stocks/{symbol}/bars",
            {
                "timeframe": timeframe,
                "start": start_iso,
                "end": end_iso,
                "adjustment": adjustment,
                "limit": 10000,
                "page_token": page_token,
            },
        )
        batch = payload.get("bars") or []
        bars.extend(batch)
        page_token = payload.get("next_page_token")
        if not page_token:
            break

    if not bars:
        raise RuntimeError(f"No Alpaca bars returned for {symbol} ({start_iso} → {end_iso})")

    df = pd.DataFrame(bars)
    df["Date"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(None).dt.normalize()
    df = (
        df.rename(
            columns={
                "o": "open",
                "h": "high",
                "l": "low",
                "c": "close",
                "v": "volume",
            }
        )[["Date", "open", "high", "low", "close", "volume"]]
        .drop_duplicates(subset=["Date"])
        .set_index("Date")
        .sort_index()
        .dropna()
    )
    df.index.name = "Date"

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path)

    return df
