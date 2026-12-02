#!/usr/bin/env python3
"""
Robust-but-simple backtesting end for the Decision Tree idea.

What makes it more robust than the single train/test chart:
  1) Expanding walk-forward (retrain every ~63 trading days)
  2) Purge gap = label horizon (no label leakage into the next fold)
  3) Small config grid + pick on a research window only
  4) Locked holdout report at 0 / 0.5 / 2.0 bp vs SPY buy & hold
  5) Optional buy-probability gate (trade less, hopefully cleaner)

Honest goal: either find a modestly better simple variant, or confirm the
edge is weak after costs — both are useful outcomes.

Usage:
  python robust_backtest.py
  python robust_backtest.py --holdout-start 2024-03-14 --shares 72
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

from src.backtest import cost_sweep_summary_rows, run_cost_sweep
from src.config import load_env
from src.data import fetch_ohlcv
from src.walkforward import (
    simple_config_grid,
    summarize_vs_spy,
    walk_forward_signals,
)

load_env()

TICKER = "SPY"
OUTPUTS = ROOT / "outputs"
SHARES = 72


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


def _slice_result(wf, start: pd.Timestamp | None, end: pd.Timestamp | None):
    sig = wf.signals
    if start is not None:
        sig = sig[sig.index >= start]
    if end is not None:
        sig = sig[sig.index < end]
    close = wf.close.reindex(sig.index).dropna()
    sig = sig.reindex(close.index).astype(int)
    if len(sig) < 30:
        return None
    sweep = run_cost_sweep(close, sig.to_numpy(), shares=SHARES)
    metrics = {
        k: {kk: vv for kk, vv in v.items() if not str(kk).startswith("_")}
        for k, v in sweep.items()
    }
    zero = sweep["0"]
    return {
        "signals": sig,
        "close": close,
        "metrics_by_cost": metrics,
        "summary": summarize_vs_spy(metrics),
        "cost_table": cost_sweep_summary_rows(metrics),
        "equity_curve": zero["_equity_curve"],
        "buy_hold": zero["_buy_hold"],
        "return_pct": _downsample_pct(zero["_equity_curve"], zero["_buy_hold"]),
    }


def _score(summary: dict) -> float:
    """Research-window selection score: Sharpe@0.5bp, soft-penalize deep DD."""
    sharpe = float(summary["sharpe_0_5"])
    dd = float(summary["max_dd_0_5"])  # negative
    # Prefer higher Sharpe; mild penalty if DD worse than -25%
    penalty = 0.0 if dd > -0.25 else abs(dd + 0.25)
    return sharpe - 0.5 * penalty


def main() -> int:
    parser = argparse.ArgumentParser(description="Walk-forward robust backtest for SPY Decision Tree")
    parser.add_argument("--holdout-start", default="2024-03-14")
    parser.add_argument("--train-min-rows", type=int, default=504)
    parser.add_argument("--step-rows", type=int, default=63)
    parser.add_argument("--shares", type=int, default=72)
    args = parser.parse_args()
    global SHARES
    SHARES = args.shares

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    cache = OUTPUTS / f"{TICKER}_ohlcv.csv"
    print(f"Fetching {TICKER} from Alpaca...")
    ohlcv = fetch_ohlcv(TICKER, start="2016-01-01", cache_path=cache, force_refresh=False)
    holdout_start = pd.Timestamp(args.holdout_start)

    print(
        f"Bars={len(ohlcv)}  {ohlcv.index.min().date()} → {ohlcv.index.max().date()}  "
        f"holdout_start={holdout_start.date()}  step={args.step_rows}d"
    )

    grid = simple_config_grid()
    research_rows = []
    holdout_rows = []
    artifacts = {}

    for cfg in grid:
        print(f"\n=== Config {cfg['name']} ===", flush=True)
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
        print(f"  walk-forward folds={wf.n_folds}  oos_days={len(wf.signals)}")

        research = _slice_result(wf, None, holdout_start)
        holdout = _slice_result(wf, holdout_start, None)
        if research is None or holdout is None:
            print("  SKIP: not enough OOS days in research or holdout")
            continue

        rsum = research["summary"]
        hsum = holdout["summary"]
        score = _score(rsum)
        print(
            f"  research @0.5bp  sharpe={rsum['sharpe_0_5']:.3f}  "
            f"cagr={rsum['cagr_0_5']:.2%}  dd={rsum['max_dd_0_5']:.2%}  "
            f"vs SPY sharpe={rsum['spy_sharpe_0_5']:.3f}"
        )
        print(
            f"  holdout  @0.5bp  sharpe={hsum['sharpe_0_5']:.3f}  "
            f"cagr={hsum['cagr_0_5']:.2%}  dd={hsum['max_dd_0_5']:.2%}  "
            f"vs SPY sharpe={hsum['spy_sharpe_0_5']:.3f}  score={score:.3f}"
        )

        row_r = {"config": cfg["name"], **cfg, **{f"research_{k}": v for k, v in rsum.items()}, "score": round(score, 4)}
        row_h = {"config": cfg["name"], **cfg, **{f"holdout_{k}": v for k, v in hsum.items()}}
        research_rows.append(row_r)
        holdout_rows.append(row_h)
        artifacts[cfg["name"]] = {
            "config": cfg,
            "n_folds": wf.n_folds,
            "research": {
                "summary": rsum,
                "cost_table": research["cost_table"],
                "return_pct": research["return_pct"],
            },
            "holdout": {
                "summary": hsum,
                "cost_table": holdout["cost_table"],
                "return_pct": holdout["return_pct"],
            },
        }

    if not research_rows:
        print("No configs produced results.", file=sys.stderr)
        return 1

    # Pick on research window only (locked holdout is for reporting)
    ranked = sorted(research_rows, key=lambda r: r["score"], reverse=True)
    best_name = ranked[0]["config"]
    baseline_name = "baseline_1d_1.5pct"
    best = artifacts[best_name]
    baseline = artifacts.get(baseline_name, best)

    beat_spy_research = best["research"]["summary"]["sharpe_0_5"] > best["research"]["summary"]["spy_sharpe_0_5"]
    beat_spy_holdout = best["holdout"]["summary"]["sharpe_0_5"] > best["holdout"]["summary"]["spy_sharpe_0_5"]

    verdict = (
        "Selected config beats SPY Sharpe@0.5bp on holdout — still verify live risk."
        if beat_spy_holdout
        else (
            "Research looked better, but holdout still lags SPY after costs — "
            "treat as no deployable edge yet."
            if beat_spy_research
            else "Walk-forward + costs still do not beat SPY buy & hold. "
            "The idea is robustly weak on this sample, not just unlucky on one split."
        )
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ticker": TICKER,
        "method": "expanding_walk_forward",
        "holdout_start": args.holdout_start,
        "train_min_rows": args.train_min_rows,
        "step_rows": args.step_rows,
        "shares": SHARES,
        "cost_model": {
            "unit": "one_way_bp_of_traded_notional",
            "scenarios_bp": [0.0, 0.5, 2.0],
            "note": "Round-trip ≈ 2× one-way bp. Selection uses research Sharpe@0.5bp only.",
        },
        "selection": {
            "objective": "max research Sharpe@0.5bp with mild DD penalty",
            "winner": best_name,
            "baseline": baseline_name,
            "beat_spy_sharpe_research": beat_spy_research,
            "beat_spy_sharpe_holdout": beat_spy_holdout,
            "verdict": verdict,
        },
        "leaderboard_research": ranked,
        "holdout_by_config": holdout_rows,
        "winner": best,
        "baseline": baseline,
    }

    out_json = OUTPUTS / "robust_backtest.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    web_js = ROOT / "web" / "robust_data.js"
    web_js.write_text(
        "window.ROBUST_DATA = " + json.dumps(payload, indent=2, ensure_ascii=False, default=str) + ";\n",
        encoding="utf-8",
    )

    print("\n======== Selection ========")
    print(f"Winner (research): {best_name}")
    print(f"Baseline:          {baseline_name}")
    hs = best["holdout"]["summary"]
    print(
        f"Winner holdout @0.5bp: sharpe={hs['sharpe_0_5']:.3f}  "
        f"cagr={hs['cagr_0_5']:.2%}  dd={hs['max_dd_0_5']:.2%}  |  "
        f"SPY sharpe={hs['spy_sharpe_0_5']:.3f} cagr={hs['spy_cagr_0_5']:.2%}"
    )
    print(f"Verdict: {verdict}")
    print(f"Wrote {out_json}")
    print(f"Wrote {web_js}")
    print("Open: cd web && python -m http.server 8001  →  http://127.0.0.1:8001/robust.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
