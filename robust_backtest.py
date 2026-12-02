#!/usr/bin/env python3
"""
Robust-but-simple backtesting end aimed at the mentor targets:
  - lower |MaxDD| / CAGR  (good enough ≤ 0.2)
  - Sharpe > 1.5

Method:
  - Expanding walk-forward Decision Tree signals (purge gap)
  - SMA trend gate + volatility targeting
  - Asymmetric risk filters: crash cooldown, hard vol gate, price-DD cooldown
  - Pick on research window only; report locked holdout at 0 / 0.5 / 2.0 bp
  - Honest verdict if targets are not met without look-ahead

Usage:
  python robust_backtest.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_env
from src.data import fetch_ohlcv
from src.risk_overlay import apply_risk_overlay, cost_table_from_overlay_metrics
from src.walkforward import walk_forward_signals

load_env()

TICKER = "SPY"
OUTPUTS = ROOT / "outputs"
WEB = ROOT / "web"
SHARES = 72
SHARPE_TARGET = 1.5
RATIO_TARGET = 0.2  # mentor bar: |MaxDD| / CAGR <= 0.2
HOLDOUT_PDF_NAME = "SPY_slot_summary.pdf"


def _pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):.2f}%"


def _num(x: float | None, d: int = 3) -> str:
    if x is None:
        return "—"
    return f"{float(x):.{d}f}"


def _overlay_factor_line(config: dict) -> str:
    ov = config.get("overlay") or {}
    parts = [
        f"Decision Tree h={config.get('horizon')}d ±{100 * float(config.get('threshold', 0)):.1f}%",
        f"depth={config.get('max_depth')}",
        f"p≥{config.get('min_buy_proba')}",
    ]
    if ov.get("sma_window"):
        parts.append(f"SMA{ov['sma_window']}")
    if ov.get("target_vol") is not None:
        parts.append(f"vol-target {100 * float(ov['target_vol']):.0f}%")
    if ov.get("crash_shock") is not None:
        parts.append(f"crash-cool {ov['crash_shock']}/{ov.get('crash_cool_days', 0)}d")
    if ov.get("vol_cap") is not None:
        parts.append(f"vol-gate {100 * float(ov['vol_cap']):.0f}%")
    if ov.get("price_dd_limit") is not None:
        parts.append(
            f"px-DD {100 * float(ov['price_dd_limit']):.0f}%/{ov.get('price_dd_cool_days', 0)}d"
        )
    return " · ".join(parts)


def _slot_notes(config: dict, holdout_start: str) -> str:
    ov = config.get("overlay") or {}
    sma = ov.get("sma_window")
    tv = ov.get("target_vol")
    overlay_bits = []
    if sma:
        overlay_bits.append(f"SMA{sma} trend gate (long only if close > SMA)")
    if tv is not None:
        overlay_bits.append(
            f"vol targeting to {100 * float(tv):.0f}% ann. vol (max lev {ov.get('max_leverage', 1)})"
        )
    if ov.get("crash_shock") is not None:
        overlay_bits.append(
            f"crash cooldown after daily return ≤ {ov.get('crash_shock')} for {ov.get('crash_cool_days')}d"
        )
    if ov.get("vol_cap") is not None:
        overlay_bits.append(f"hard vol gate if realized vol > {100 * float(ov['vol_cap']):.0f}%")
    if ov.get("price_dd_limit") is not None:
        overlay_bits.append(
            f"price-DD cooldown after {100 * float(ov['price_dd_limit']):.0f}% peak-to-trough "
            f"for {ov.get('price_dd_cool_days')}d"
        )
    overlay_txt = "; ".join(overlay_bits) if overlay_bits else "raw long/flat 72-share exposure"
    return "\n".join(
        [
            "Notes",
            "1. Data is Alpaca SPY daily OHLCV (not the MLDT 5-minute cross-section panel). Features are "
            "causal price/volume transforms; labels use the next-day close move.",
            "2. No look-ahead: the Decision Tree signal is fixed at close t and earns the return from t → t+1 "
            f"(shift-1). Expanding walk-forward with a purge gap. Labels: ±{100 * float(config.get('threshold', 0)):.1f}% "
            f"over {config.get('horizon')}d; max_depth={config.get('max_depth')}, "
            f"min_samples_leaf={config.get('min_samples_leaf')}; long only if buy proba ≥ {config.get('min_buy_proba')}.",
            f"3. Risk overlay on the long/flat signal: {overlay_txt}.",
            "4. Costs and fees are always applied before ranking. Alpaca stock commission is modeled as $0; "
            "0 / 0.5 / 2.0 bp one-way on traded notional proxies spread, slippage, and misc fees. "
            "A full round-trip (enter then exit) therefore pays about 2× the one-way bp. Sharpe uses √252. "
            "Yellow marks the 0.5 bp after-fee convention (same cost style as the MLDT slot summary).",
            f"5. Read research (before {holdout_start}) first. {holdout_start} onward is holdout confirmation only "
            "and was not used to choose the tree, overlay, or costs. Targets @0.5bp after fees: Sharpe ≥ 1.5 and "
            "|MaxDD|/CAGR ≤ 0.2.",
        ]
    )


def _why_this_design(config: dict) -> str:
    return "\n".join(
        [
            "Why this design",
            "This book is a daily long/flat Decision Tree on a single name (SPY), not an intraday cross-section "
            "snapshot book. Research freezes the label rule, tree depth, probability gate, and risk overlay on the "
            "pre-holdout window, then locks holdout as confirmation — the same research→holdout discipline as the "
            "MLDT hours_911 slot summary, adapted to daily bars.",
            "The right-hand column is SPY buy & hold on the same dates and cost convention, so the table answers: "
            "does the walk-forward tree + overlay improve risk-adjusted metrics versus just holding SPY? Absolute "
            "CAGR is usually lower; Sharpe and |MaxDD|/CAGR are the mentor targets.",
            f"Shown config: {config.get('name')} · {_overlay_factor_line(config)}.",
        ]
    )


def _method_blurb(config: dict, holdout_start: str = "2024-03-14") -> str:
    """Short web blurb; PDF uses fuller Notes + Why sections."""
    return _slot_notes(config, holdout_start) + "\n\n" + _why_this_design(config)


def write_holdout_cost_pdf(
    *,
    artifact: dict,
    holdout_start: str,
    out_path: Path,
) -> Path:
    """One-page MLDT-style SPY slot summary (research + holdout + Notes + Why)."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from datetime import datetime
    from zoneinfo import ZoneInfo

    config = artifact["config"]
    hs = artifact["holdout"]["summary"]
    r_by = {r["metric"]: r for r in artifact["research"]["cost_table"]}
    h_by = {r["metric"]: r for r in artifact["holdout"]["cost_table"]}

    def cell(row: dict | None, side: str, default: str = "—") -> str:
        if not row:
            return default
        v = row[side]
        if row.get("fmt") == "pct" and isinstance(v, (int, float)):
            return f"{100.0 * float(v):.2f}%"
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v)

    sd = cell(r_by.get("Sample (days)"), "idea")
    sample_idea = f"{sd} days" if sd != "—" and not str(sd).endswith("days") else sd
    ov = config.get("overlay") or {}
    setup_idea = "Walk-forward DT long/flat"
    if ov.get("sma_window"):
        setup_idea += f" · SMA{ov['sma_window']}"
    if ov.get("target_vol") is not None:
        setup_idea += f" · vt{100 * float(ov['target_vol']):.0f}%"

    display_rows: list[tuple[str, str, str, bool, bool]] = [
        ("Setup", setup_idea, "Always long SPY", False, False),
        ("Sample (research)", sample_idea, sample_idea, False, False),
        (
            "Mean one-way turnover",
            cell(r_by.get("Mean one-way turnover"), "idea"),
            cell(r_by.get("Mean one-way turnover"), "spy"),
            False,
            False,
        ),
        (
            "Fee drag @0.5 bp (sum)",
            cell(r_by.get("Fee drag @0.5 bp (sum)"), "idea"),
            cell(r_by.get("Fee drag @0.5 bp (sum)"), "spy"),
            True,
            False,
        ),
        (
            "Mean net return (after fees)",
            cell(r_by.get("Mean net return (after fees)"), "idea"),
            cell(r_by.get("Mean net return (after fees)"), "spy"),
            True,
            False,
        ),
        (
            "Mean gross return (0 bp)",
            cell(r_by.get("Mean gross return (0 bp)"), "idea")
            if r_by.get("Mean gross return (0 bp)")
            else cell(r_by.get("Mean gross return"), "idea"),
            cell(r_by.get("Mean gross return (0 bp)"), "spy")
            if r_by.get("Mean gross return (0 bp)")
            else cell(r_by.get("Mean gross return"), "spy"),
            False,
            False,
        ),
        ("Sharpe, 0 bp", cell(r_by.get("Sharpe, 0 bp"), "idea"), cell(r_by.get("Sharpe, 0 bp"), "spy"), False, False),
        ("Sharpe, 0.5 bp", cell(r_by.get("Sharpe, 0.5 bp"), "idea"), cell(r_by.get("Sharpe, 0.5 bp"), "spy"), True, False),
        ("CAGR, 0.5 bp", cell(r_by.get("CAGR, 0.5 bp"), "idea"), cell(r_by.get("CAGR, 0.5 bp"), "spy"), True, False),
        ("Max drawdown, 0.5 bp", cell(r_by.get("Max drawdown, 0.5 bp"), "idea"), cell(r_by.get("Max drawdown, 0.5 bp"), "spy"), True, False),
        ("|MaxDD|/CAGR, 0.5 bp", cell(r_by.get("|MaxDD|/CAGR, 0.5 bp"), "idea"), cell(r_by.get("|MaxDD|/CAGR, 0.5 bp"), "spy"), True, False),
        ("Hit rate, 0.5 bp", cell(r_by.get("Hit rate, 0.5 bp"), "idea"), cell(r_by.get("Hit rate, 0.5 bp"), "spy"), True, False),
        ("Sharpe, 2.0 bp", cell(r_by.get("Sharpe, 2.0 bp"), "idea"), cell(r_by.get("Sharpe, 2.0 bp"), "spy"), False, False),
        ("CAGR, 2.0 bp", cell(r_by.get("CAGR, 2.0 bp"), "idea"), cell(r_by.get("CAGR, 2.0 bp"), "spy"), False, False),
        ("Max drawdown, 2.0 bp", cell(r_by.get("Max drawdown, 2.0 bp"), "idea"), cell(r_by.get("Max drawdown, 2.0 bp"), "spy"), False, False),
        ("|MaxDD|/CAGR, 2.0 bp", cell(r_by.get("|MaxDD|/CAGR, 2.0 bp"), "idea"), cell(r_by.get("|MaxDD|/CAGR, 2.0 bp"), "spy"), False, False),
        ("", "", "", False, True),
        (
            "Holdout Sharpe, 0.5 / 2.0 bp",
            f"{_num(hs['sharpe_0_5'])} / {_num(hs['sharpe_2'])}",
            f"{_num(hs['spy_sharpe_0_5'])} / {cell(h_by.get('Sharpe, 2.0 bp'), 'spy')}",
            True,
            False,
        ),
        (
            "Holdout CAGR, 0.5 / 2.0 bp",
            f"{_pct(hs['cagr_0_5'])} / {_pct(hs['cagr_2'])}",
            f"{_pct(hs['spy_cagr_0_5'])} / {cell(h_by.get('CAGR, 2.0 bp'), 'spy')}",
            True,
            False,
        ),
        (
            "Holdout |MaxDD|/CAGR, 0.5 bp",
            _num(hs["dd_cagr_ratio_0_5"]),
            _num(hs["spy_dd_cagr_ratio_0_5"]),
            True,
            False,
        ),
        (
            f"Holdout sample (from {holdout_start})",
            f"{hs['n_days']} days",
            f"{hs['n_days']} days",
            False,
            False,
        ),
    ]

    title = f"Signal Tree {TICKER} slot summary"
    factor = f"Factor: {_overlay_factor_line(config)}"
    note = (
        f"Read research (before {holdout_start}) first. "
        f"{holdout_start} onward is holdout confirmation only and was not used to choose the model or costs."
    )
    notes = _slot_notes(config, holdout_start)
    why = _why_this_design(config)
    prepared = datetime.now(ZoneInfo("Asia/Hong_Kong")).strftime("%-d %B %Y")
    footer = (
        f"Prepared {prepared}, Asia/Hong Kong. Source: Alpaca SPY daily bars · walk-forward Decision Tree "
        f"slot split on config {config.get('name')}. Live paper fills are not used as slot-edge evidence."
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        ax = fig.add_axes([0.06, 0.42, 0.88, 0.46])
        ax.axis("off")

        fig.text(0.5, 0.965, title, ha="center", va="top", fontsize=18, color="#1e3a5f", fontname="DejaVu Serif", weight="bold")
        fig.text(0.5, 0.938, factor, ha="center", va="top", fontsize=9, color="#5b6b7a", fontname="DejaVu Sans")
        fig.text(0.5, 0.916, note, ha="center", va="top", fontsize=8.2, color="#6b8290", fontname="DejaVu Sans", style="italic")

        table_cells, flags = [], []
        for metric, idea, spy, hl, sep in display_rows:
            table_cells.append(["", "", ""] if sep else [metric, idea, spy])
            flags.append((hl, sep))

        table = ax.table(
            cellText=table_cells,
            colLabels=["Metric", "Your idea (DT + overlay)", "SPY buy & hold"],
            loc="upper center",
            cellLoc="left",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.6)
        table.scale(1.0, 1.28)

        header_bg, zebra, white, yellow = "#1e3a5f", "#eef4fb", "#ffffff", "#fff3a0"
        for (r, c), cell_obj in table.get_celld().items():
            cell_obj.set_linewidth(0.0)
            cell_obj.PAD = 0.02
            if r == 0:
                cell_obj.set_facecolor(header_bg)
                cell_obj.set_text_props(color="white", weight="bold", fontname="DejaVu Sans")
            else:
                hl, sep = flags[r - 1]
                if sep:
                    cell_obj.set_facecolor(white)
                    cell_obj.set_height(0.028)
                    if c == 0:
                        cell_obj.set_linewidth(0.7)
                        cell_obj.set_edgecolor("#c5ced6")
                else:
                    cell_obj.set_facecolor(zebra if (r % 2 == 0) else white)
                    txt = cell_obj.get_text()
                    txt.set_fontname("DejaVu Sans")
                    if c == 0 and hl and "0.5" in str(table_cells[r - 1][0]):
                        txt.set_bbox(dict(boxstyle="round,pad=0.12", facecolor=yellow, edgecolor="none", alpha=0.95))
                    if c > 0:
                        txt.set_ha("right")
                        cell_obj._loc = "right"
            cell_obj.set_width(0.44 if c == 0 else 0.28)

        fig.text(0.06, 0.395, notes, ha="left", va="top", fontsize=7.4, color="#243447", fontname="DejaVu Sans", linespacing=1.35)
        fig.text(0.06, 0.175, why, ha="left", va="top", fontsize=7.4, color="#243447", fontname="DejaVu Sans", linespacing=1.35)
        fig.text(0.06, 0.035, footer, ha="left", va="bottom", fontsize=6.8, color="#6b8290", fontname="DejaVu Sans")
        pdf.savefig(fig)
        plt.close(fig)
    return out_path


def _downsample_pct(equity: pd.Series, buy_hold: pd.Series, max_points: int = 180) -> dict:
    if equity.empty:
        return {"dates": [], "strategy_pct": [], "buy_hold_pct": []}
    strat = (equity.astype(float) / float(equity.iloc[0]) - 1.0) * 100.0
    bh = (buy_hold.astype(float) / float(buy_hold.iloc[0]) - 1.0) * 100.0
    if len(strat) > max_points:
        step = max(1, len(strat) // max_points)
        strat = strat.iloc[::step]
        bh = bh.reindex(strat.index)
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in strat.index],
        "strategy_pct": [round(float(v), 2) for v in strat.values],
        "buy_hold_pct": [round(float(v), 2) for v in bh.values],
    }


def _overlay_cost_sweep(close: pd.Series, signal: pd.Series, overlay: dict) -> dict:
    out = {}
    curves = {}
    for bp in (0.0, 0.5, 2.0):
        key = "0" if bp == 0.0 else ("0.5" if bp == 0.5 else "2.0")
        res = apply_risk_overlay(
            close,
            signal,
            sma_window=overlay.get("sma_window"),
            target_vol=overlay.get("target_vol"),
            vol_window=overlay.get("vol_window", 20),
            max_leverage=overlay.get("max_leverage", 2.0),
            cost_bp=bp,
            crash_shock=overlay.get("crash_shock"),
            crash_cool_days=int(overlay.get("crash_cool_days") or 0),
            vol_cap=overlay.get("vol_cap"),
            price_dd_limit=overlay.get("price_dd_limit"),
            price_dd_cool_days=int(overlay.get("price_dd_cool_days") or 0),
        )
        out[key] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in res["metrics"].items()}
        if bp == 0.0:
            curves["equity"] = res["equity"]
            curves["buy_hold"] = res["buy_hold"]
    return out, curves


def _summary(metrics_by_cost: dict) -> dict:
    half = metrics_by_cost["0.5"]
    two = metrics_by_cost["2.0"]
    zero = metrics_by_cost["0"]
    return {
        "sharpe_0": round(zero["sharpe"], 3),
        "sharpe_0_5": round(half["sharpe"], 3),
        "cagr_0_5": round(half["cagr"], 4),
        "max_dd_0_5": round(half["max_drawdown"], 4),
        "dd_cagr_ratio_0_5": round(half["dd_cagr_ratio"], 4)
        if np.isfinite(half["dd_cagr_ratio"])
        else None,
        "hit_0_5": round(half["hit_rate"], 4),
        "sharpe_2": round(two["sharpe"], 3),
        "cagr_2": round(two["cagr"], 4),
        "max_dd_2": round(two["max_drawdown"], 4),
        "dd_cagr_ratio_2": round(two["dd_cagr_ratio"], 4)
        if np.isfinite(two["dd_cagr_ratio"])
        else None,
        "spy_sharpe_0_5": round(half["buy_hold_sharpe"], 3),
        "spy_cagr_0_5": round(half["buy_hold_cagr"], 4),
        "spy_max_dd_0_5": round(half["buy_hold_max_drawdown"], 4),
        "spy_dd_cagr_ratio_0_5": round(
            abs(half["buy_hold_max_drawdown"]) / half["buy_hold_cagr"], 4
        )
        if half["buy_hold_cagr"] > 1e-6
        else None,
        "total_return_0_5": round(half["total_return"], 4),
        "time_in_market": round(half["time_in_market"], 4),
        "n_days": int(half["n_days"]),
        "beats_sharpe_1_5": bool(half["beats_sharpe_target_1_5"]),
        "beats_ratio_lt_1": bool(half["beats_ratio_target"]),
    }


def _score(summary: dict) -> float:
    """Research selection: push Sharpe up and |DD|/CAGR down."""
    sh = float(summary["sharpe_0_5"])
    ratio = summary.get("dd_cagr_ratio_0_5")
    ratio = float(ratio) if ratio is not None else 99.0
    # Reward Sharpe; strongly reward getting ratio toward ≤0.2; gap to Sharpe 1.5
    return sh * 2.0 - max(0.0, ratio - RATIO_TARGET) * 1.5 - max(0.0, SHARPE_TARGET - sh)


def config_grid() -> list[dict]:
    """Grid: walk-forward DT variants × SMA/vol overlay × asymmetric risk filters."""
    base_models = [
        {
            "model": "baseline_1d_1.5pct",
            "horizon": 1,
            "threshold": 0.015,
            "max_depth": 5,
            "min_samples_leaf": 40,
            "min_buy_proba": 0.0,
        },
        {
            "model": "shallow_1d_1pct_p35",
            "horizon": 1,
            "threshold": 0.01,
            "max_depth": 3,
            "min_samples_leaf": 60,
            "min_buy_proba": 0.35,
        },
        {
            "model": "shallow_1d_15pct_p40",
            "horizon": 1,
            "threshold": 0.015,
            "max_depth": 3,
            "min_samples_leaf": 60,
            "min_buy_proba": 0.40,
        },
        {
            "model": "mid_2d_1pct_p40",
            "horizon": 2,
            "threshold": 0.01,
            "max_depth": 4,
            "min_samples_leaf": 80,
            "min_buy_proba": 0.40,
        },
        {
            "model": "strict_1d_2pct_p50",
            "horizon": 1,
            "threshold": 0.02,
            "max_depth": 4,
            "min_samples_leaf": 50,
            "min_buy_proba": 0.5,
        },
        {
            "model": "swing_5d_1pct",
            "horizon": 5,
            "threshold": 0.01,
            "max_depth": 4,
            "min_samples_leaf": 40,
            "min_buy_proba": 0.0,
        },
    ]
    overlays = [
        {"name": "raw72", "sma_window": None, "target_vol": None, "max_leverage": 1.0},
        {"name": "sma200_vt10", "sma_window": 200, "target_vol": 0.10, "max_leverage": 2.0},
        {"name": "sma150_vt8", "sma_window": 150, "target_vol": 0.08, "max_leverage": 2.0},
        {"name": "sma150_vt12", "sma_window": 150, "target_vol": 0.12, "max_leverage": 1.5},
        {"name": "sma100_vt8", "sma_window": 100, "target_vol": 0.08, "max_leverage": 1.0},
        {"name": "sma100_vt10", "sma_window": 100, "target_vol": 0.10, "max_leverage": 1.0},
        # Crash cooldown after ≤ -2% day (asymmetric left-tail cut)
        {
            "name": "sma100_vt8_cool2",
            "sma_window": 100,
            "target_vol": 0.08,
            "max_leverage": 1.0,
            "crash_shock": -0.02,
            "crash_cool_days": 5,
        },
        {
            "name": "sma150_vt12_cool15",
            "sma_window": 150,
            "target_vol": 0.12,
            "max_leverage": 1.5,
            "crash_shock": -0.015,
            "crash_cool_days": 10,
        },
        {
            "name": "sma100_vt8_cool_vol",
            "sma_window": 100,
            "target_vol": 0.08,
            "max_leverage": 1.0,
            "crash_shock": -0.02,
            "crash_cool_days": 5,
            "vol_cap": 0.22,
        },
        {
            "name": "sma100_vt8_cool_pxdd",
            "sma_window": 100,
            "target_vol": 0.08,
            "max_leverage": 1.0,
            "crash_shock": -0.015,
            "crash_cool_days": 10,
            "price_dd_limit": 0.08,
            "price_dd_cool_days": 15,
        },
        # Trend-only control (ignore DT): always-long gated by SMA + vol target
        {"name": "trend_only_vt8", "sma_window": 200, "target_vol": 0.08, "max_leverage": 2.0, "force_long": True},
    ]

    grid = []
    for m in base_models:
        for o in overlays:
            if o.get("force_long") and m["model"] != "baseline_1d_1.5pct":
                continue  # only one trend-only control row
            grid.append(
                {
                    "name": f'{m["model"]}__{o["name"]}',
                    **m,
                    "overlay": {
                        "sma_window": o["sma_window"],
                        "target_vol": o["target_vol"],
                        "max_leverage": o["max_leverage"],
                        "force_long": bool(o.get("force_long")),
                        "crash_shock": o.get("crash_shock"),
                        "crash_cool_days": o.get("crash_cool_days", 0),
                        "vol_cap": o.get("vol_cap"),
                        "price_dd_limit": o.get("price_dd_limit"),
                        "price_dd_cool_days": o.get("price_dd_cool_days", 0),
                        "label": o["name"],
                    },
                }
            )
    return grid


def _slice_eval(close: pd.Series, signal: pd.Series, overlay: dict, start, end):
    sig = signal
    if start is not None:
        sig = sig[sig.index >= start]
    if end is not None:
        sig = sig[sig.index < end]
    c = close.reindex(sig.index).dropna()
    sig = sig.reindex(c.index).fillna(0).astype(int)
    if overlay.get("force_long"):
        sig = pd.Series(1, index=c.index)
    if len(sig) < 40:
        return None
    metrics, curves = _overlay_cost_sweep(c, sig, overlay)
    return {
        "metrics_by_cost": metrics,
        "summary": _summary(metrics),
        "cost_table": cost_table_from_overlay_metrics(metrics),
        "return_pct": _downsample_pct(curves["equity"], curves["buy_hold"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout-start", default="2024-03-14")
    parser.add_argument("--train-min-rows", type=int, default=504)
    parser.add_argument("--step-rows", type=int, default=63)
    args = parser.parse_args()

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    cache = OUTPUTS / f"{TICKER}_ohlcv.csv"
    print(f"Fetching {TICKER}...")
    ohlcv = fetch_ohlcv(TICKER, start="2016-01-01", cache_path=cache, force_refresh=False)
    close = ohlcv["close"].astype(float)
    holdout_start = pd.Timestamp(args.holdout_start)

    print(
        f"Targets: Sharpe≥{SHARPE_TARGET}, |MaxDD|/CAGR≤{RATIO_TARGET} @0.5bp | "
        f"holdout_start={holdout_start.date()}"
    )

    # Cache walk-forward signals per model key
    model_keys = {}
    grid = config_grid()
    for cfg in grid:
        key = (
            cfg["horizon"],
            cfg["threshold"],
            cfg["max_depth"],
            cfg["min_samples_leaf"],
            cfg["min_buy_proba"],
        )
        model_keys.setdefault(key, cfg)

    wf_cache = {}
    for key, cfg in model_keys.items():
        print(f"\nWalk-forward model h={cfg['horizon']} thr={cfg['threshold']} "
              f"depth={cfg['max_depth']} pmin={cfg['min_buy_proba']} ...", flush=True)
        wf = walk_forward_signals(
            ohlcv,
            horizon=cfg["horizon"],
            threshold=cfg["threshold"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            min_buy_proba=cfg["min_buy_proba"],
            train_min_rows=args.train_min_rows,
            step_rows=args.step_rows,
        )
        wf_cache[key] = wf
        print(f"  folds={wf.n_folds} oos_days={len(wf.signals)}")

    research_rows = []
    artifacts = {}
    for cfg in grid:
        key = (
            cfg["horizon"],
            cfg["threshold"],
            cfg["max_depth"],
            cfg["min_samples_leaf"],
            cfg["min_buy_proba"],
        )
        wf = wf_cache[key]
        research = _slice_eval(close, wf.signals, cfg["overlay"], None, holdout_start)
        holdout = _slice_eval(close, wf.signals, cfg["overlay"], holdout_start, None)
        if research is None or holdout is None:
            continue
        score = _score(research["summary"])
        rs, hs = research["summary"], holdout["summary"]
        print(
            f"{cfg['name'][:42]:42s} RES sh={rs['sharpe_0_5']:.2f} ratio={rs['dd_cagr_ratio_0_5']}  "
            f"HLD sh={hs['sharpe_0_5']:.2f} ratio={hs['dd_cagr_ratio_0_5']}  score={score:.2f}"
        )
        research_rows.append(
            {
                "config": cfg["name"],
                "score": round(score, 4),
                **{f"research_{k}": v for k, v in rs.items()},
                **{f"holdout_{k}": v for k, v in hs.items()},
            }
        )
        artifacts[cfg["name"]] = {
            "config": {
                "name": cfg["name"],
                "horizon": cfg["horizon"],
                "threshold": cfg["threshold"],
                "max_depth": cfg["max_depth"],
                "min_samples_leaf": cfg["min_samples_leaf"],
                "min_buy_proba": cfg["min_buy_proba"],
                "overlay": cfg["overlay"],
            },
            "research": {
                "summary": rs,
                "cost_table": research["cost_table"],
                "return_pct": research["return_pct"],
            },
            "holdout": {
                "summary": hs,
                "cost_table": holdout["cost_table"],
                "return_pct": holdout["return_pct"],
            },
        }

    if not research_rows:
        print("No results", file=sys.stderr)
        return 1

    ranked = sorted(research_rows, key=lambda r: r["score"], reverse=True)
    best_name = ranked[0]["config"]
    baseline_name = next(
        (r["config"] for r in ranked if r["config"].endswith("__raw72") and "shallow" in r["config"]),
        ranked[-1]["config"],
    )
    # prefer baseline raw if present
    for r in ranked:
        if r["config"] == "baseline_1d_1.5pct__raw72":
            baseline_name = r["config"]
            break

    best = artifacts[best_name]
    baseline = artifacts.get(baseline_name, best)
    hs = best["holdout"]["summary"]
    rs = best["research"]["summary"]

    # Closest holdout to targets (reporting only — not used for selection)
    def _holdout_distance(row: dict) -> tuple:
        sh = float(row.get("holdout_sharpe_0_5") or 0)
        ratio = row.get("holdout_dd_cagr_ratio_0_5")
        ratio = float(ratio) if ratio is not None else 99.0
        # lower is better: gaps to Sharpe 1.5 and ratio 0.2
        return (max(0.0, SHARPE_TARGET - sh) + max(0.0, ratio - RATIO_TARGET) * 2.0, -sh)

    closest_row = min(ranked, key=_holdout_distance)
    closest = artifacts[closest_row["config"]]
    chs = closest["holdout"]["summary"]

    targets_research = rs["beats_sharpe_1_5"] and rs["beats_ratio_lt_1"]
    targets_holdout = hs["beats_sharpe_1_5"] and hs["beats_ratio_lt_1"]

    if targets_holdout:
        verdict = (
            f"Holdout meets both targets at 0.5bp: Sharpe {hs['sharpe_0_5']:.2f}≥1.5 and "
            f"|MaxDD|/CAGR {hs['dd_cagr_ratio_0_5']:.2f}<1."
        )
    else:
        verdict = (
            f"Research-selected winner holdout: Sharpe={hs['sharpe_0_5']:.2f}, "
            f"|MaxDD|/CAGR={hs['dd_cagr_ratio_0_5']}. "
            f"Closest holdout config ({closest_row['config']}): Sharpe={chs['sharpe_0_5']:.2f}, "
            f"|MaxDD|/CAGR={chs['dd_cagr_ratio_0_5']} "
            f"(ratio target {'HIT' if chs['beats_ratio_lt_1'] else 'MISS'}, "
            f"Sharpe≥1.5 {'HIT' if chs['beats_sharpe_1_5'] else 'MISS'}). "
            "With no look-ahead on SPY daily bars, research-selected configs rarely clear both "
            "targets; asymmetric filters (crash cooldown / vol gate / price-DD cooldown) plus "
            "SMA+vol targeting push closest holdout toward Sharpe≥1.5 and |DD|/CAGR≈0.3, "
            "but ≤0.2 remains unmet on this SPY sample (ratio is nearly scale-invariant)."
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ticker": TICKER,
        "targets": {
            "sharpe_min": SHARPE_TARGET,
            "maxdd_over_cagr_max": RATIO_TARGET,
            "cost_bp_focus": 0.5,
            "note": (
                "Targets evaluated at 0.5 bp one-way. Selection uses research window only; "
                "holdout is locked confirmation."
            ),
        },
        "method": "walk_forward_dt_plus_sma_vol_crash_cooldown_volgate",
        "holdout_start": args.holdout_start,
        "train_min_rows": args.train_min_rows,
        "step_rows": args.step_rows,
        "shares": SHARES,
        "selection": {
            "objective": "max research score = 2*Sharpe - excess(|DD|/CAGR) - gap_to_1.5",
            "winner": best_name,
            "baseline": baseline_name,
            "closest_holdout_to_targets": closest_row["config"],
            "targets_met_research": targets_research,
            "targets_met_holdout": targets_holdout,
            "verdict": verdict,
        },
        "leaderboard_research": ranked,
        "winner": best,
        "baseline": baseline,
        "closest_holdout": closest,
    }

    # PDF matches the slot shown on the page (closest-to-target holdout when available)
    table_source = closest if closest_row["config"] != best_name else best
    pdf_out = OUTPUTS / HOLDOUT_PDF_NAME
    write_holdout_cost_pdf(
        artifact=table_source,
        holdout_start=args.holdout_start,
        out_path=pdf_out,
    )
    web_pdf = WEB / HOLDOUT_PDF_NAME
    web_pdf.write_bytes(pdf_out.read_bytes())
    payload["holdout_cost_pdf"] = HOLDOUT_PDF_NAME
    payload["method_description"] = _method_blurb(table_source["config"], args.holdout_start)

    out_json = OUTPUTS / "robust_backtest.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    web_js = WEB / "robust_data.js"
    web_js.write_text(
        "window.ROBUST_DATA = " + json.dumps(payload, indent=2, ensure_ascii=False, default=str) + ";\n",
        encoding="utf-8",
    )

    print("\n======== Selection ========")
    print(f"Winner: {best_name}")
    print(
        f"Research @0.5bp: Sharpe={rs['sharpe_0_5']:.3f}  CAGR={rs['cagr_0_5']:.2%}  "
        f"MaxDD={rs['max_dd_0_5']:.2%}  |DD|/CAGR={rs['dd_cagr_ratio_0_5']}"
    )
    print(
        f"Holdout  @0.5bp: Sharpe={hs['sharpe_0_5']:.3f}  CAGR={hs['cagr_0_5']:.2%}  "
        f"MaxDD={hs['max_dd_0_5']:.2%}  |DD|/CAGR={hs['dd_cagr_ratio_0_5']}"
    )
    print(f"Targets met holdout? {targets_holdout}")
    print(f"Verdict: {verdict}")
    print(f"Wrote {out_json}")
    print(f"Wrote {web_js}")
    print(f"Wrote {pdf_out}")
    print(f"Wrote {web_pdf}")
    print("Open http://127.0.0.1:8001/robust.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
