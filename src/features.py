"""Feature engineering and labeling for directional trading signals."""

from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "return_10d",
    "sma_ratio_10",
    "sma_ratio_20",
    "sma_ratio_50",
    "volatility_10",
    "volatility_20",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "volume_zscore_20",
    "high_low_range",
]


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Build technical features from OHLCV bars."""
    close = ohlcv["close"]
    volume = ohlcv["volume"]

    feat = pd.DataFrame(index=ohlcv.index)
    feat["return_1d"] = close.pct_change(1)
    feat["return_5d"] = close.pct_change(5)
    feat["return_10d"] = close.pct_change(10)

    for window in (10, 20, 50):
        sma = close.rolling(window).mean()
        feat[f"sma_ratio_{window}"] = close / sma - 1.0

    feat["volatility_10"] = feat["return_1d"].rolling(10).std()
    feat["volatility_20"] = feat["return_1d"].rolling(20).std()
    feat["rsi_14"] = _rsi(close, 14)

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    signal = macd.ewm(span=9, adjust=False).mean()
    feat["macd"] = macd / close
    feat["macd_signal"] = signal / close
    feat["macd_hist"] = (macd - signal) / close

    vol_mean = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std()
    feat["volume_zscore_20"] = (volume - vol_mean) / vol_std.replace(0, np.nan)
    feat["high_low_range"] = (ohlcv["high"] - ohlcv["low"]) / close

    return feat[FEATURE_COLUMNS]


def make_labels(
    ohlcv: pd.DataFrame,
    horizon: int = 5,
    threshold: float = 0.005,
) -> pd.Series:
    """
    Ternary labels from forward return:
      1  = buy  (forward return > +threshold)
     -1  = sell (forward return < -threshold)
      0  = hold (otherwise)
    """
    forward = ohlcv["close"].pct_change(horizon).shift(-horizon)
    labels = pd.Series(0, index=ohlcv.index, dtype=int)
    labels[forward > threshold] = 1
    labels[forward < -threshold] = -1
    labels.name = "label"
    return labels


def prepare_dataset(
    ohlcv: pd.DataFrame,
    horizon: int = 5,
    threshold: float = 0.005,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return (X, y, aligned OHLCV) with NaNs dropped."""
    X = build_features(ohlcv)
    y = make_labels(ohlcv, horizon=horizon, threshold=threshold)
    data = X.join(y).join(ohlcv[["close", "volume"]]).dropna()
    return data[FEATURE_COLUMNS], data["label"].astype(int), data[["close", "volume"]]
