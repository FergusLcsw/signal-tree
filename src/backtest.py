"""Long/flat backtest driven by Decision Tree signals (fixed share size)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# One-way cost scenarios matching MLDT-style summaries (bp of traded notional).
COST_BP_SCENARIOS = (0.0, 0.5, 2.0)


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
    cost_bp: float = 0.0,
) -> BacktestResult:
    """
    Trade a fixed number of shares when the (lagged) signal is buy (1).

    - Today's signal is acted on tomorrow (no look-ahead).
    - buy  → hold `shares` shares
    - sell / hold → flat (0 shares); no shorting
    - Mark-to-market equity = cash + shares * close
    - `cost_bp` is a one-way cost in basis points of traded notional on each
      rebalance (enter or exit). A full round-trip therefore pays ~2× cost_bp.
    - Buy & hold benchmark uses the same share count; costs applied once at entry.
    """
    close = close.astype(float)
    sig = pd.Series(signals, index=close.index)
    want_long = (sig.shift(1) == 1).fillna(False)

    if initial_cash is None:
        initial_cash = float(shares * close.iloc[0] * 1.05)

    cost_rate = float(cost_bp) / 10_000.0
    cash = float(initial_cash)
    position = 0
    equity_vals: list[float] = []
    strat_rets: list[float] = []
    trade_notional = 0.0
    n_trades = 0
    prev_equity = cash

    for dt, px in close.items():
        px = float(px)
        target = shares if bool(want_long.loc[dt]) else 0
        if target != position:
            delta = target - position
            traded = abs(delta) * px
            cash -= delta * px
            cash -= traded * cost_rate  # one-way cost
            trade_notional += traded
            n_trades += 1
            position = target
        equity = cash + position * px
        ret = 0.0 if prev_equity == 0 else (equity / prev_equity - 1.0)
        equity_vals.append(equity)
        strat_rets.append(ret)
        prev_equity = equity

    equity = pd.Series(equity_vals, index=close.index, name="equity")
    strat_ret = pd.Series(strat_rets, index=close.index, name="strategy_return")
    market_ret = close.pct_change().fillna(0.0)

    # Buy & hold: pay one-way cost once when establishing the position on day 0
    bh_shares = shares
    entry_px = float(close.iloc[0])
    entry_cost = bh_shares * entry_px * cost_rate
    bh_cash0 = float(initial_cash) - bh_shares * entry_px - entry_cost
    buy_hold = bh_cash0 + bh_shares * close
    # BH daily returns from the equity path so entry costs affect Sharpe / hit rate
    bh_ret = buy_hold.pct_change().fillna(0.0)

    metrics = _performance_metrics(strat_ret, bh_ret, equity, buy_hold)
    # Keep uncosted market Sharpe available for reference charts
    metrics["buy_hold_sharpe_price"] = float(
        0.0
        if market_ret.std() == 0 or np.isnan(market_ret.std())
        else np.sqrt(252) * market_ret.mean() / market_ret.std()
    )
    metrics["shares"] = int(shares)
    metrics["initial_cash"] = float(initial_cash)
    metrics["cost_bp"] = float(cost_bp)
    metrics["n_trades"] = int(n_trades)
    metrics["mean_one_way_turnover"] = (
        float(trade_notional / (float(initial_cash) * max(len(close), 1)))
        if initial_cash
        else 0.0
    )
    return BacktestResult(
        equity_curve=equity,
        buy_hold=buy_hold,
        daily_returns=market_ret,
        strategy_returns=strat_ret,
        metrics=metrics,
    )


def run_cost_sweep(
    close: pd.Series,
    signals: np.ndarray | pd.Series,
    shares: int = 72,
    cost_bps: tuple[float, ...] = COST_BP_SCENARIOS,
) -> dict[str, dict]:
    """Run the same backtest at several one-way cost levels (bp)."""
    out: dict[str, dict] = {}
    for bp in cost_bps:
        key = _bp_key(bp)
        bt = run_backtest(close, signals, shares=shares, cost_bp=bp)
        out[key] = {
            k: (round(v, 6) if isinstance(v, float) else v) for k, v in bt.metrics.items()
        }
        # Keep the 0 bp curves for charting from the caller if needed
        if bp == 0.0:
            out[key]["_equity_curve"] = bt.equity_curve
            out[key]["_buy_hold"] = bt.buy_hold
            out[key]["_strategy_returns"] = bt.strategy_returns
    return out


def cost_sweep_summary_rows(sweep: dict[str, dict]) -> list[dict]:
    """Flatten a cost sweep into MLDT-style metric rows (idea vs SPY BH)."""
    z = sweep[_bp_key(0.0)]
    half = sweep[_bp_key(0.5)]
    two = sweep[_bp_key(2.0)]

    def _pct(x: float) -> float:
        return float(x)

    rows = [
        {
            "metric": "Sample (holdout days)",
            "idea": z["n_days"],
            "spy": z["n_days"],
        },
        {
            "metric": "Mean gross return",
            "idea": f'{z["mean_return_bp"]:.2f} bp',
            "spy": f'{z["buy_hold_mean_return_bp"]:.2f} bp',
        },
        {
            "metric": "Mean one-way turnover",
            "idea": f'{z["mean_one_way_turnover"]:.3f}',
            "spy": "≈0 (one entry)",
        },
        {
            "metric": "Sharpe, 0 bp",
            "idea": round(z["sharpe"], 3),
            "spy": round(z["buy_hold_sharpe"], 3),
        },
        {
            "metric": "Sharpe, 0.5 bp",
            "idea": round(half["sharpe"], 3),
            "spy": round(half["buy_hold_sharpe"], 3),
            "highlight": True,
        },
        {
            "metric": "CAGR, 0.5 bp",
            "idea": _pct(half["cagr"]),
            "spy": _pct(half["buy_hold_cagr"]),
            "fmt": "pct",
        },
        {
            "metric": "Max drawdown, 0.5 bp",
            "idea": _pct(half["max_drawdown"]),
            "spy": _pct(half["buy_hold_max_drawdown"]),
            "fmt": "pct",
        },
        {
            "metric": "Hit rate, 0.5 bp",
            "idea": _pct(half["hit_rate"]),
            "spy": _pct(half["buy_hold_hit_rate"]),
            "fmt": "pct",
        },
        {
            "metric": "Sharpe, 2.0 bp",
            "idea": round(two["sharpe"], 3),
            "spy": round(two["buy_hold_sharpe"], 3),
        },
        {
            "metric": "CAGR, 2.0 bp",
            "idea": _pct(two["cagr"]),
            "spy": _pct(two["buy_hold_cagr"]),
            "fmt": "pct",
        },
        {
            "metric": "Max drawdown, 2.0 bp",
            "idea": _pct(two["max_drawdown"]),
            "spy": _pct(two["buy_hold_max_drawdown"]),
            "fmt": "pct",
        },
        {
            "metric": "Hit rate, 2.0 bp",
            "idea": _pct(two["hit_rate"]),
            "spy": _pct(two["buy_hold_hit_rate"]),
            "fmt": "pct",
        },
        {
            "metric": "Total return, 0.5 / 2.0 bp",
            "idea": f'{half["total_return"]*100:.2f}% / {two["total_return"]*100:.2f}%',
            "spy": f'{half["buy_hold_return"]*100:.2f}% / {two["buy_hold_return"]*100:.2f}%',
        },
        {
            "metric": "n_trades (0 bp path)",
            "idea": z["n_trades"],
            "spy": 1,
        },
    ]
    return rows


def _bp_key(bp: float) -> str:
    if float(bp) == 0.0:
        return "0"
    if float(bp) == 0.5:
        return "0.5"
    if float(bp) == 2.0:
        return "2.0"
    return str(bp)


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

    def _hit_rate(r: pd.Series) -> float:
        active = r[r.abs() > 1e-12]
        if len(active) == 0:
            return 0.0
        return float((active > 0).mean())

    def _cagr(total_return: float, days: int) -> float:
        if days <= 0:
            return 0.0
        years = days / 252.0
        if years <= 0:
            return 0.0
        # Guard negative total ruin for CAGR
        if total_return <= -1.0:
            return -1.0
        return float((1.0 + total_return) ** (1.0 / years) - 1.0)

    total_strat = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    total_bh = float(buy_hold.iloc[-1] / buy_hold.iloc[0] - 1.0)
    exposure = float((strat_ret.abs() > 1e-12).mean())
    n_days = int(len(equity))

    return {
        "total_return": total_strat,
        "buy_hold_return": total_bh,
        "cagr": _cagr(total_strat, n_days),
        "buy_hold_cagr": _cagr(total_bh, n_days),
        "sharpe": _sharpe(strat_ret),
        "buy_hold_sharpe": _sharpe(market_ret),
        "max_drawdown": _max_drawdown(equity),
        "buy_hold_max_drawdown": _max_drawdown(buy_hold),
        "hit_rate": _hit_rate(strat_ret),
        "buy_hold_hit_rate": _hit_rate(market_ret),
        "mean_return_bp": float(strat_ret.mean() * 10_000),
        "buy_hold_mean_return_bp": float(market_ret.mean() * 10_000),
        "time_in_market": exposure,
        "n_days": n_days,
        "final_equity": float(equity.iloc[-1]),
        "buy_hold_final": float(buy_hold.iloc[-1]),
    }
