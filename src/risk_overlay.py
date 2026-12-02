"""Risk overlays on top of a long/flat signal.

Keeps the Decision Tree idea, but sizes / gates exposure with:
  - optional SMA trend gate (only risk-on if price > SMA)
  - volatility targeting (scale position toward a target annualized vol)
  - crash cooldown (flatten after a large down day)
  - hard vol gate (flatten when realized vol is too high)
  - price drawdown cooldown (flatten after a peak-to-trough shock)

All decisions at close t earn the return from t → t+1 (no look-ahead).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def apply_signal_filters(
    close: pd.Series,
    signal: pd.Series,
    *,
    crash_shock: float | None = None,
    crash_cool_days: int = 0,
    vol_cap: float | None = None,
    vol_window: int = 20,
    price_dd_limit: float | None = None,
    price_dd_cool_days: int = 0,
) -> pd.Series:
    """Asymmetric risk filters on the raw {0,1} signal (still pre-shift)."""
    close = close.astype(float)
    out = signal.reindex(close.index).fillna(0).astype(float).copy()
    ret = close.pct_change().fillna(0.0)

    if crash_shock is not None and crash_cool_days > 0:
        left = 0
        for i in range(len(close)):
            if i > 0 and float(ret.iloc[i]) <= float(crash_shock):
                left = int(crash_cool_days)
            if left > 0:
                out.iloc[i] = 0.0
                left -= 1

    if vol_cap is not None:
        vol = ret.rolling(int(vol_window)).std() * np.sqrt(252)
        gate = (vol <= float(vol_cap)).astype(float)
        out = out * gate.fillna(0.0)

    if price_dd_limit is not None and price_dd_cool_days > 0:
        peak = float(close.iloc[0]) if len(close) else 0.0
        left = 0
        filtered = out.copy()
        for i in range(len(close)):
            px = float(close.iloc[i])
            peak = max(peak, px)
            if px / peak - 1.0 <= -abs(float(price_dd_limit)):
                left = int(price_dd_cool_days)
                peak = px  # reset so the breaker can re-arm later
            if left > 0:
                filtered.iloc[i] = 0.0
                left -= 1
        out = filtered

    return out


def apply_risk_overlay(
    close: pd.Series,
    signal: pd.Series,
    *,
    sma_window: int | None = 200,
    target_vol: float | None = 0.08,
    vol_window: int = 20,
    max_leverage: float = 2.0,
    cost_bp: float = 0.5,
    crash_shock: float | None = None,
    crash_cool_days: int = 0,
    vol_cap: float | None = None,
    price_dd_limit: float | None = None,
    price_dd_cool_days: int = 0,
) -> dict:
    """
    Parameters
    ----------
    signal : series of {1=want long, 0/-1=flat} indexed like close
    sma_window : if set, require close > SMA to allow risk-on
    target_vol : if set, scale exposure to this annualized vol (else 1.0 when on)
    crash_shock / crash_cool_days : flatten for N days after a daily return ≤ shock
    vol_cap : flatten when realized vol exceeds this annualized level
    price_dd_limit / price_dd_cool_days : flatten after a peak-to-trough move
    cost_bp : one-way bp of traded exposure change
    """
    close = close.astype(float)
    ret = close.pct_change()

    filtered = apply_signal_filters(
        close,
        signal,
        crash_shock=crash_shock,
        crash_cool_days=crash_cool_days,
        vol_cap=vol_cap,
        vol_window=vol_window,
        price_dd_limit=price_dd_limit,
        price_dd_cool_days=price_dd_cool_days,
    )
    want = (filtered > 0).astype(float)

    if sma_window:
        sma = close.rolling(int(sma_window)).mean()
        want = want * (close > sma).astype(float)

    if target_vol is None:
        scale = pd.Series(1.0, index=close.index)
    else:
        vol = ret.rolling(int(vol_window)).std() * np.sqrt(252)
        scale = (float(target_vol) / vol.replace(0, np.nan)).clip(0, float(max_leverage))
        scale = scale.fillna(0.0)

    raw_exposure = want * scale
    # Decide at close t, earn next day's return
    live = raw_exposure.shift(1).fillna(0.0)
    traded = live.diff().abs().fillna(live.abs())
    cost_rate = float(cost_bp) / 10_000.0
    fee_drag = traded * cost_rate
    port_ret = live * ret.fillna(0.0) - fee_drag

    equity = (1.0 + port_ret).cumprod()
    # Synthetic buy & hold equity for the same window (one entry cost)
    bh_ret = ret.fillna(0.0).copy()
    if len(bh_ret):
        # charge one-way entry cost on first day
        bh_ret.iloc[0] = bh_ret.iloc[0] - cost_rate
    buy_hold = (1.0 + bh_ret).cumprod()

    metrics = _metrics_from_returns(port_ret, bh_ret)
    # Turnover / fee diagnostics (exposure units; 1.0 ≈ full notional turn)
    metrics["mean_one_way_turnover"] = float(traded.mean()) if len(traded) else 0.0
    metrics["total_fee_drag_bp"] = float(fee_drag.sum() * 10_000.0) if len(fee_drag) else 0.0
    metrics["cost_bp_one_way"] = float(cost_bp)
    metrics["cost_bp_round_trip_implied"] = float(cost_bp) * 2.0
    return {
        "port_ret": port_ret,
        "equity": equity,
        "buy_hold": buy_hold,
        "exposure": live,
        "traded": traded,
        "fee_drag": fee_drag,
        "metrics": metrics,
    }


def _metrics_from_returns(port_ret: pd.Series, bh_ret: pd.Series) -> dict:
    def _pack(r: pd.Series) -> dict:
        r = r.dropna()
        if len(r) < 2 or float(r.std()) == 0.0:
            return {
                "n_days": int(len(r)),
                "total_return": 0.0,
                "cagr": 0.0,
                "sharpe": 0.0,
                "max_drawdown": 0.0,
                "hit_rate": 0.0,
                "mean_return_bp": 0.0,
                "time_in_market": 0.0,
            }
        eq = (1.0 + r).cumprod()
        total = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
        years = len(r) / 252.0
        cagr = float((1.0 + total) ** (1.0 / years) - 1.0) if years > 0 and total > -1 else -1.0
        sharpe = float(np.sqrt(252) * r.mean() / r.std())
        dd = float((eq / eq.cummax() - 1.0).min())
        active = r[r.abs() > 1e-12]
        hit = float((active > 0).mean()) if len(active) else 0.0
        return {
            "n_days": int(len(r)),
            "total_return": total,
            "cagr": cagr,
            "sharpe": sharpe,
            "max_drawdown": dd,
            "hit_rate": hit,
            "mean_return_bp": float(r.mean() * 10_000),
            "time_in_market": float((r.abs() > 1e-12).mean()),
        }

    idea = _pack(port_ret)
    spy = _pack(bh_ret)
    cagr = idea["cagr"]
    dd_abs = abs(idea["max_drawdown"])
    ratio = float(dd_abs / cagr) if cagr > 1e-6 else float("inf")
    return {
        **{k: idea[k] for k in idea},
        "buy_hold_total_return": spy["total_return"],
        "buy_hold_cagr": spy["cagr"],
        "buy_hold_sharpe": spy["sharpe"],
        "buy_hold_max_drawdown": spy["max_drawdown"],
        "buy_hold_hit_rate": spy["hit_rate"],
        "buy_hold_mean_return_bp": spy["mean_return_bp"],
        "dd_cagr_ratio": ratio,
        "beats_sharpe_target_1_5": idea["sharpe"] >= 1.5,
        # Mentor bar: |MaxDD| / CAGR <= 0.2 is "good enough"
        "beats_ratio_target": ratio <= 0.2,
    }


def cost_table_from_overlay_metrics(metrics_by_cost: dict) -> list[dict]:
    """MLDT-style rows for overlay metrics at 0 / 0.5 / 2.0 bp."""
    z = metrics_by_cost["0"]
    half = metrics_by_cost["0.5"]
    two = metrics_by_cost["2.0"]

    def pct(x: float) -> float:
        return float(x)

    turn = half.get("mean_one_way_turnover")
    fee_drag = half.get("total_fee_drag_bp")
    return [
        {"metric": "Sample (days)", "idea": z["n_days"], "spy": z["n_days"]},
        {
            "metric": "Mean one-way turnover",
            "idea": round(float(turn), 3) if turn is not None else "—",
            "spy": "1 entry",
        },
        {
            "metric": "Fee drag @0.5 bp (sum)",
            "idea": f"{float(fee_drag):.1f} bp" if fee_drag is not None else "—",
            "spy": "entry only",
        },
        {
            "metric": "Mean net return (after fees)",
            "idea": f'{half["mean_return_bp"]:.2f} bp',
            "spy": f'{half["buy_hold_mean_return_bp"]:.2f} bp',
            "highlight": True,
        },
        {
            "metric": "Mean gross return (0 bp)",
            "idea": f'{z["mean_return_bp"]:.2f} bp',
            "spy": f'{z["buy_hold_mean_return_bp"]:.2f} bp',
        },
        {"metric": "Sharpe, 0 bp", "idea": round(z["sharpe"], 3), "spy": round(z["buy_hold_sharpe"], 3)},
        {
            "metric": "Sharpe, 0.5 bp",
            "idea": round(half["sharpe"], 3),
            "spy": round(half["buy_hold_sharpe"], 3),
            "highlight": True,
        },
        {
            "metric": "Total return, 0.5 bp",
            "idea": pct(half["total_return"]),
            "spy": pct(half["buy_hold_total_return"]),
            "fmt": "pct",
            "highlight": True,
        },
        {
            "metric": "CAGR, 0.5 bp",
            "idea": pct(half["cagr"]),
            "spy": pct(half["buy_hold_cagr"]),
            "fmt": "pct",
        },
        {
            "metric": "Max drawdown, 0.5 bp",
            "idea": pct(half["max_drawdown"]),
            "spy": pct(half["buy_hold_max_drawdown"]),
            "fmt": "pct",
        },
        {
            "metric": "|MaxDD|/CAGR, 0.5 bp",
            "idea": round(half["dd_cagr_ratio"], 3),
            "spy": round(
                abs(half["buy_hold_max_drawdown"]) / half["buy_hold_cagr"]
                if half["buy_hold_cagr"] > 1e-6
                else float("inf"),
                3,
            ),
            "highlight": True,
        },
        {
            "metric": "Hit rate, 0.5 bp",
            "idea": pct(half["hit_rate"]),
            "spy": pct(half["buy_hold_hit_rate"]),
            "fmt": "pct",
        },
        {"metric": "Sharpe, 2.0 bp", "idea": round(two["sharpe"], 3), "spy": round(two["buy_hold_sharpe"], 3)},
        {
            "metric": "Total return, 2.0 bp",
            "idea": pct(two["total_return"]),
            "spy": pct(two["buy_hold_total_return"]),
            "fmt": "pct",
        },
        {
            "metric": "CAGR, 2.0 bp",
            "idea": pct(two["cagr"]),
            "spy": pct(two["buy_hold_cagr"]),
            "fmt": "pct",
        },
        {
            "metric": "Max drawdown, 2.0 bp",
            "idea": pct(two["max_drawdown"]),
            "spy": pct(two["buy_hold_max_drawdown"]),
            "fmt": "pct",
        },
        {
            "metric": "|MaxDD|/CAGR, 2.0 bp",
            "idea": round(two["dd_cagr_ratio"], 3),
            "spy": round(
                abs(two["buy_hold_max_drawdown"]) / two["buy_hold_cagr"]
                if two["buy_hold_cagr"] > 1e-6
                else float("inf"),
                3,
            ),
        },
        {
            "metric": "Targets @0.5bp (Sharpe≥1.5, |DD|/CAGR≤0.2)",
            "idea": f'{half["beats_sharpe_target_1_5"]} / {half["beats_ratio_target"]}',
            "spy": (
                f'{half["buy_hold_sharpe"] >= 1.5} / '
                f'{abs(half["buy_hold_max_drawdown"]) / half["buy_hold_cagr"] <= 0.2 if half["buy_hold_cagr"] > 1e-6 else False}'
            ),
        },
    ]
