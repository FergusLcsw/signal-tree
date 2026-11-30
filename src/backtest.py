"""Simple long/flat backtest driven by Decision Tree signals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    buy_hold: pd.Series
    daily_returns: pd.Series
    strategy_returns: pd.Series
    metrics: dict


def run_backtest(
    close: pd.Series,
    signals: np.ndarray | pd.Series,
    initial_cash: float = 10_000.0,
) -> BacktestResult:
    """
    Position = 1 when signal is buy (1), else 0 (flat).
    Uses next-bar open approximation via close-to-close with lag-1 signal.
    """
    close = close.astype(float)
    sig = pd.Series(signals, index=close.index).astype(float)
    # Act on tomorrow's return with today's signal (no look-ahead)
    position = sig.shift(1).fillna(0.0).clip(lower=0.0)  # long-only: ignore sells as shorts
    # Treat sell (-1) as flat already via clip; optional: short with abs
    # For a clearer demo, map: buy->long, sell/hold->flat
    position = (sig.shift(1) == 1).astype(float).fillna(0.0)

    market_ret = close.pct_change().fillna(0.0)
    strat_ret = position * market_ret

    equity = (1.0 + strat_ret).cumprod() * initial_cash
    buy_hold = (1.0 + market_ret).cumprod() * initial_cash

    metrics = _performance_metrics(strat_ret, market_ret, equity, buy_hold)
    return BacktestResult(
        equity_curve=equity,
        buy_hold=buy_hold,
        daily_returns=market_ret,
        strategy_returns=strat_ret,
        metrics=metrics,
    )


def _performance_metrics(
    strat_ret: pd.Series,
    market_ret: pd.Series,
    equity: pd.Series,
    buy_hold: pd.Series,
) -> dict:
    def _sharpe(r: pd.Series) -> float:
        if r.std() == 0 or np.isnan(r.std()):
            return 0.0
        return float(np.sqrt(252) * r.mean() / r.std())

    def _max_drawdown(curve: pd.Series) -> float:
        peak = curve.cummax()
        dd = curve / peak - 1.0
        return float(dd.min())

    total_strat = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    total_bh = float(buy_hold.iloc[-1] / buy_hold.iloc[0] - 1.0)
    exposure = float((strat_ret != 0).mean())

    return {
        "total_return": total_strat,
        "buy_hold_return": total_bh,
        "sharpe": _sharpe(strat_ret),
        "buy_hold_sharpe": _sharpe(market_ret),
        "max_drawdown": _max_drawdown(equity),
        "buy_hold_max_drawdown": _max_drawdown(buy_hold),
        "time_in_market": exposure,
        "n_days": int(len(equity)),
        "final_equity": float(equity.iloc[-1]),
        "buy_hold_final": float(buy_hold.iloc[-1]),
    }
