"""Robust-but-simple walk-forward backtest for the Decision Tree idea.

Design goals (kept intentionally small):
  - Expanding train window, predict the next block of days
  - Purge `horizon` bars between train end and test start (label leakage)
  - Optional buy-probability gate (only long when P(buy) is high enough)
  - One-way cost scenarios (0 / 0.5 / 2.0 bp) via run_backtest
  - Always compare to same-window SPY buy & hold
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.backtest import COST_BP_SCENARIOS, run_backtest, run_cost_sweep
from src.features import FEATURE_COLUMNS, prepare_dataset


@dataclass
class WalkForwardResult:
    signals: pd.Series
    proba_buy: pd.Series
    close: pd.Series
    fold_ends: list[str]
    n_folds: int
    metrics_by_cost: dict
    equity_curve: pd.Series
    buy_hold: pd.Series


def _fit_predict_block(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    max_depth: int,
    min_samples_leaf: int,
    min_buy_proba: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    raw = model.predict(X_test).astype(int)
    proba_buy = np.zeros(len(X_test), dtype=float)
    if hasattr(model, "predict_proba") and 1 in list(model.classes_):
        classes = list(model.classes_)
        buy_idx = classes.index(1)
        proba_buy = model.predict_proba(X_test)[:, buy_idx]
        if min_buy_proba > 0:
            # Only keep buy when confidence clears the gate; else flat (0)
            raw = np.where((raw == 1) & (proba_buy >= min_buy_proba), 1, 0)
    else:
        if min_buy_proba > 0:
            raw = np.where(raw == 1, 0, raw)  # cannot gate without proba
    # Trading rule remains long/flat: map sell (-1) → flat (0) for positions
    # but keep -1 in signal series for reporting; backtest already treats only 1 as long.
    return raw, proba_buy


def walk_forward_signals(
    ohlcv: pd.DataFrame,
    horizon: int = 1,
    threshold: float = 0.015,
    max_depth: int = 5,
    min_samples_leaf: int = 40,
    min_buy_proba: float = 0.0,
    train_min_rows: int = 504,
    step_rows: int = 63,
    purge_bars: int | None = None,
    random_state: int = 42,
) -> WalkForwardResult:
    """
    Expanding-window walk-forward.

    Every `step_rows` days: train on all prior eligible rows (after purge),
    predict the next block, append OOS signals.
    """
    X, y, prices = prepare_dataset(ohlcv, horizon=horizon, threshold=threshold)
    close = prices["close"].astype(float)
    purge = horizon if purge_bars is None else int(purge_bars)

    signals = pd.Series(index=X.index, dtype=float)
    proba = pd.Series(index=X.index, dtype=float)
    fold_ends: list[str] = []

    start = train_min_rows
    while start < len(X):
        test_end = min(start + step_rows, len(X))
        train_end = max(0, start - purge)
        if train_end < max(200, min_samples_leaf * 5):
            start = test_end
            continue

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_test = X.iloc[start:test_end]
        if len(X_test) == 0 or len(X_train) < 50:
            break

        raw, p_buy = _fit_predict_block(
            X_train,
            y_train,
            X_test,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_buy_proba=min_buy_proba,
            random_state=random_state,
        )
        signals.iloc[start:test_end] = raw
        proba.iloc[start:test_end] = p_buy
        fold_ends.append(str(X.index[test_end - 1].date()))
        start = test_end

    signals = signals.dropna().astype(int)
    proba = proba.reindex(signals.index).fillna(0.0)
    oos_close = close.reindex(signals.index).dropna()
    signals = signals.reindex(oos_close.index).astype(int)
    proba = proba.reindex(oos_close.index)

    sweep = run_cost_sweep(oos_close, signals.to_numpy(), shares=72)
    zero = sweep["0"]
    equity = zero.pop("_equity_curve")
    buy_hold = zero.pop("_buy_hold")
    zero.pop("_strategy_returns", None)
    metrics_by_cost = {
        k: {kk: vv for kk, vv in v.items() if not str(kk).startswith("_")}
        for k, v in sweep.items()
    }

    return WalkForwardResult(
        signals=signals,
        proba_buy=proba,
        close=oos_close,
        fold_ends=fold_ends,
        n_folds=len(fold_ends),
        metrics_by_cost=metrics_by_cost,
        equity_curve=equity,
        buy_hold=buy_hold,
    )


def simple_config_grid() -> list[dict]:
    """Small, readable grid — not a giant hyperparameter search."""
    return [
        {
            "name": "baseline_1d_1.5pct",
            "horizon": 1,
            "threshold": 0.015,
            "max_depth": 5,
            "min_samples_leaf": 40,
            "min_buy_proba": 0.0,
        },
        {
            "name": "strict_1d_1.5pct_p45",
            "horizon": 1,
            "threshold": 0.015,
            "max_depth": 5,
            "min_samples_leaf": 40,
            "min_buy_proba": 0.45,
        },
        {
            "name": "strict_1d_2pct_p50",
            "horizon": 1,
            "threshold": 0.02,
            "max_depth": 4,
            "min_samples_leaf": 50,
            "min_buy_proba": 0.50,
        },
        {
            "name": "swing_5d_1pct",
            "horizon": 5,
            "threshold": 0.01,
            "max_depth": 4,
            "min_samples_leaf": 40,
            "min_buy_proba": 0.0,
        },
        {
            "name": "swing_5d_1pct_p40",
            "horizon": 5,
            "threshold": 0.01,
            "max_depth": 4,
            "min_samples_leaf": 40,
            "min_buy_proba": 0.40,
        },
        {
            "name": "shallow_1d_1pct",
            "horizon": 1,
            "threshold": 0.01,
            "max_depth": 3,
            "min_samples_leaf": 60,
            "min_buy_proba": 0.0,
        },
    ]


def summarize_vs_spy(metrics_by_cost: dict) -> dict:
    """Pull the MLDT-style headline numbers at 0.5 / 2.0 bp."""
    half = metrics_by_cost["0.5"]
    two = metrics_by_cost["2.0"]
    zero = metrics_by_cost["0"]
    return {
        "sharpe_0": round(zero["sharpe"], 3),
        "sharpe_0_5": round(half["sharpe"], 3),
        "cagr_0_5": round(half["cagr"], 4),
        "max_dd_0_5": round(half["max_drawdown"], 4),
        "hit_0_5": round(half["hit_rate"], 4),
        "sharpe_2": round(two["sharpe"], 3),
        "cagr_2": round(two["cagr"], 4),
        "max_dd_2": round(two["max_drawdown"], 4),
        "hit_2": round(two["hit_rate"], 4),
        "spy_sharpe_0_5": round(half["buy_hold_sharpe"], 3),
        "spy_cagr_0_5": round(half["buy_hold_cagr"], 4),
        "spy_max_dd_0_5": round(half["buy_hold_max_drawdown"], 4),
        "total_return_0_5": round(half["total_return"], 4),
        "spy_total_return_0_5": round(half["buy_hold_return"], 4),
        "time_in_market": round(half["time_in_market"], 4),
        "n_days": int(half["n_days"]),
    }
