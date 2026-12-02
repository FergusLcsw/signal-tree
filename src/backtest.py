"""Long/flat backtest driven by Decision Tree signals (fixed share size)."""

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
    initial_cash: float | None = None,
    shares: int = 72,
) -> BacktestResult:
    """
    Trade a fixed number of shares when the (lagged) signal is buy (1).

    - Today's signal is acted on tomorrow (no look-ahead).
    - buy  → hold `shares` shares
    - sell / hold → flat (0 shares); no shorting
    - Mark-to-market equity = cash + shares * close
    - Buy & hold benchmark also uses the same fixed share count
    """
    close = close.astype(float)
    sig = pd.Series(signals, index=close.index)
    # Act on tomorrow with today's signal
    want_long = (sig.shift(1) == 1).fillna(False)

    if initial_cash is None:
        # Enough cash to buy `shares` on day 0, plus a small buffer
        initial_cash = float(shares * close.iloc[0] * 1.05)

    cash = float(initial_cash)
    position = 0  # shares held
    equity_vals: list[float] = []
    strat_rets: list[float] = []
    prev_equity = cash

    for i, (dt, px) in enumerate(close.items()):
        target = shares if bool(want_long.loc[dt]) else 0
        if target != position:
            # Rebalance at today's close (simple demo fill)
            delta = target - position
            cash -= delta * float(px)
            position = target
        equity = cash + position * float(px)
        ret = 0.0 if prev_equity == 0 else (equity / prev_equity - 1.0)
        equity_vals.append(equity)
        strat_rets.append(ret)
        prev_equity = equity

    equity = pd.Series(equity_vals, index=close.index, name="equity")
    strat_ret = pd.Series(strat_rets, index=close.index, name="strategy_return")
    market_ret = close.pct_change().fillna(0.0)

    # Same-share buy & hold for a fair comparison
    bh_shares = shares
    bh_cash0 = float(initial_cash) - bh_shares * float(close.iloc[0])
    buy_hold = bh_cash0 + bh_shares * close

    metrics = _performance_metrics(strat_ret, market_ret, equity, buy_hold)
    metrics["shares"] = int(shares)
    metrics["initial_cash"] = float(initial_cash)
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
    n_days = int(len(equity))

    def _cagr(total_return: float, days: int) -> float:
        if days <= 0:
            return 0.0
        years = days / 252.0
        if years <= 0:
            return 0.0
        return float((1.0 + total_return) ** (1.0 / years) - 1.0)

    return {
        "total_return": total_strat,
        "buy_hold_return": total_bh,
        "cagr": _cagr(total_strat, n_days),
        "buy_hold_cagr": _cagr(total_bh, n_days),
        "sharpe": _sharpe(strat_ret),
        "buy_hold_sharpe": _sharpe(market_ret),
        "max_drawdown": _max_drawdown(equity),
        "buy_hold_max_drawdown": _max_drawdown(buy_hold),
        "time_in_market": exposure,
        "n_days": n_days,
        "final_equity": float(equity.iloc[-1]),
        "buy_hold_final": float(buy_hold.iloc[-1]),
    }
