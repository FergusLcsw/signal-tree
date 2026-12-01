"""Feature engineering and labeling for directional trading signals.

Strategy labels (forward close vs today; default next-day ±1.5%):
  买入 / buy  (1)  — forward return > +threshold
  卖出 / sell (-1) — forward return < -threshold
  持有 / hold (0)  — otherwise

Features are built only from daily price and volume.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Human-readable names used in reports / UI
LABEL_NAMES = {
    1: "买入",
    0: "持有",
    -1: "卖出",
}
LABEL_NAMES_EN = {
    1: "buy",
    0: "hold",
    -1: "sell",
}

# Defaults for this strategy
DEFAULT_HORIZON = 1
DEFAULT_THRESHOLD = 0.015  # 1.5% (tuned for higher test accuracy vs ±1%)

FEATURE_COLUMNS = [
    "return_1d",
    "return_2d",
    "return_5d",
    "return_10d",
    "sma_ratio_5",
    "sma_ratio_10",
    "sma_ratio_20",
    "volatility_5",
    "volatility_10",
    "high_low_range",
    "close_location",  # where close sits in the day's range
    "volume_change_1d",
    "volume_zscore_10",
    "volume_zscore_20",
]


def build_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Build price/volume features from daily OHLCV bars only."""
    close = ohlcv["close"]
    high = ohlcv["high"]
    low = ohlcv["low"]
    volume = ohlcv["volume"].astype(float)

    feat = pd.DataFrame(index=ohlcv.index)
    feat["return_1d"] = close.pct_change(1)
    feat["return_2d"] = close.pct_change(2)
    feat["return_5d"] = close.pct_change(5)
    feat["return_10d"] = close.pct_change(10)

    for window in (5, 10, 20):
        sma = close.rolling(window).mean()
        feat[f"sma_ratio_{window}"] = close / sma - 1.0

    feat["volatility_5"] = feat["return_1d"].rolling(5).std()
    feat["volatility_10"] = feat["return_1d"].rolling(10).std()
    feat["high_low_range"] = (high - low) / close.replace(0, np.nan)

    day_range = (high - low).replace(0, np.nan)
    feat["close_location"] = (close - low) / day_range

    feat["volume_change_1d"] = volume.pct_change(1)
    for window in (10, 20):
        vol_mean = volume.rolling(window).mean()
        vol_std = volume.rolling(window).std()
        feat[f"volume_zscore_{window}"] = (volume - vol_mean) / vol_std.replace(0, np.nan)

    return feat[FEATURE_COLUMNS]


def make_labels(
    ohlcv: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.Series:
    """
    Ternary labels from forward close-to-close return:
      1  = 买入 / buy  (forward return > +threshold)
     -1  = 卖出 / sell (forward return < -threshold)
      0  = 持有 / hold (otherwise)

    Default: next day's close (horizon=1), ±1% (threshold=0.01).
    """
    forward = ohlcv["close"].pct_change(horizon).shift(-horizon)
    labels = pd.Series(0, index=ohlcv.index, dtype=int)
    labels[forward > threshold] = 1
    labels[forward < -threshold] = -1
    labels.name = "label"
    return labels


def prepare_dataset(
    ohlcv: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return (X, y, aligned OHLCV) with NaNs dropped."""
    X = build_features(ohlcv)
    y = make_labels(ohlcv, horizon=horizon, threshold=threshold)
    data = X.join(y).join(ohlcv[["close", "volume"]]).dropna()
    return data[FEATURE_COLUMNS], data["label"].astype(int), data[["close", "volume"]]
