#!/usr/bin/env python3
"""Train a Decision Tree on next-day 买入/卖出/持有 labels and backtest 72 shares."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.backtest import cost_sweep_summary_rows, run_backtest, run_cost_sweep
from src.config import load_env
from src.data import fetch_ohlcv
from src.features import (
    DEFAULT_HORIZON,
    DEFAULT_THRESHOLD,
    FEATURE_COLUMNS,
    LABEL_NAMES,
    LABEL_NAMES_EN,
    prepare_dataset,
)
from src.model import save_model, train_decision_tree

load_env()

TICKER = "SPY"
SHARES = 72                        # fixed size for backtest fills
MAX_DEPTH = 5
MIN_SAMPLES_LEAF = 40
OUTPUTS = ROOT / "outputs"


def _downsample_series(series: pd.Series, max_points: int = 180) -> list[dict]:
    if len(series) <= max_points:
        idx = series.index
        values = series
    else:
        step = max(1, len(series) // max_points)
        values = series.iloc[::step]
        idx = values.index
    return [
        {"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
        for d, v in zip(idx, values.values)
    ]


def _to_return_pct(series: pd.Series) -> pd.Series:
    """Convert a level series to cumulative return in percent (0 at start)."""
    s = series.astype(float)
    return (s / float(s.iloc[0]) - 1.0) * 100.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SPY decision-tree strategy")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="Forward days for label")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Abs return threshold for 买入/卖出 (e.g. 0.015 = ±1.5%)",
    )
    parser.add_argument("--shares", type=int, default=SHARES)
    parser.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    parser.add_argument("--min-samples-leaf", type=int, default=MIN_SAMPLES_LEAF)
    args = parser.parse_args()

    horizon = args.horizon
    threshold = args.threshold
    shares = args.shares

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    cache = OUTPUTS / f"{TICKER}_ohlcv.csv"

    print(f"Fetching {TICKER} daily bars from Alpaca Market Data...")
    ohlcv = fetch_ohlcv(TICKER, start="2015-01-01", cache_path=cache, force_refresh=True)
    print(f"  bars: {len(ohlcv)}  range: {ohlcv.index.min().date()} → {ohlcv.index.max().date()}")

    print(
        f"Labels: {horizon}-day forward close ±{threshold:.1%} → "
        f"{LABEL_NAMES[1]}/buy, {LABEL_NAMES[-1]}/sell, {LABEL_NAMES[0]}/hold"
    )
    X, y, prices = prepare_dataset(ohlcv, horizon=horizon, threshold=threshold)
    print(f"Dataset: {len(X)} rows, {X.shape[1]} price/volume features")
    print("Label distribution:")
    counts = y.value_counts().sort_index()
    for k, v in counts.items():
        print(f"  {int(k):2d}  {LABEL_NAMES.get(int(k), '?')} / {LABEL_NAMES_EN.get(int(k), '?')}: {v}")

    result = train_decision_tree(
        X,
        y,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
    )
    print("\n=== Train metrics ===")
    print(f"accuracy={result.train_metrics['accuracy']:.3f}  macro_f1={result.train_metrics['macro_f1']:.3f}")
    print("\n=== Test metrics ===")
    print(f"accuracy={result.test_metrics['accuracy']:.3f}  macro_f1={result.test_metrics['macro_f1']:.3f}")
    print(f"CV macro-F1 (train window): {[round(s, 3) for s in result.cv_scores]}")
    print("\nClassification report (test):")
    print(result.test_metrics["report"])

    test_close = prices.loc[result.test_index, "close"]
    bt = run_backtest(test_close, result.y_pred, shares=shares, cost_bp=0.0)
    sweep_raw = run_cost_sweep(test_close, result.y_pred, shares=shares)
    # Drop internal series before JSON
    cost_sweep = {
        k: {kk: vv for kk, vv in v.items() if not str(kk).startswith("_")}
        for k, v in sweep_raw.items()
    }
    cost_table = cost_sweep_summary_rows(cost_sweep)
    print(f"\n=== Backtest (test window, {shares} shares, long/flat, 0 bp) ===")
    for k, v in bt.metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
    print("\n=== Cost sweep (one-way bp) ===")
    for row in cost_table:
        print(f"  {row['metric']}: idea={row['idea']}  spy={row['spy']}")

    save_model(result, OUTPUTS / "decision_tree_model.joblib")

    imp = pd.Series(result.feature_importances).sort_values(ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    imp.plot(kind="barh", ax=axes[0], color="#0f766e")
    axes[0].set_title("Feature importance (Gini)")
    axes[0].set_xlabel("Importance")

    strat_pct = _to_return_pct(bt.equity_curve)
    bh_pct = _to_return_pct(bt.buy_hold)
    axes[1].plot(strat_pct.index, strat_pct.values, label="Decision Tree", color="#0f766e")
    axes[1].plot(bh_pct.index, bh_pct.values, label=f"Buy & Hold ({shares} sh)", color="#94a3b8", linestyle="--")
    axes[1].axhline(0.0, color="#94a3b8", linewidth=0.8, alpha=0.6)
    axes[1].set_title(f"{TICKER} return % — {horizon}d ±{threshold:.1%}, {shares} shares")
    axes[1].set_ylabel("Cumulative return (%)")
    axes[1].legend()
    fig.tight_layout()
    report_png = OUTPUTS / "training_report.png"
    fig.savefig(report_png, dpi=140)
    plt.close(fig)
    # Keep the static web UI image in sync
    web_report = ROOT / "web" / "training_report.png"
    web_report.write_bytes(report_png.read_bytes())

    label_counts = {
        LABEL_NAMES_EN.get(int(k), str(k)): int(v) for k, v in y.value_counts().items()
    }
    label_counts_zh = {
        LABEL_NAMES.get(int(k), str(k)): int(v) for k, v in y.value_counts().items()
    }
    sorted_imp = sorted(result.feature_importances.items(), key=lambda x: -x[1])
    cm_labels = sorted(y.unique().tolist())

    summary = {
        "ticker": TICKER,
        "strategy": {
            "description": (
                "Decision tree classifies forward close move using daily price & volume only. "
                f"{horizon}-day close up >{threshold:.1%} → 买入/buy; down >{threshold:.1%} → 卖出/sell; else 持有/hold. "
                f"Backtest trades a fixed {shares} shares when signal is buy (else flat)."
            ),
            "horizon_days": horizon,
            "threshold": threshold,
            "shares": shares,
            "labels": {
                "buy": "买入",
                "hold": "持有",
                "sell": "卖出",
            },
            "feature_source": "daily price and volume only",
        },
        "horizon_days": horizon,
        "threshold": threshold,
        "shares": shares,
        "max_depth": args.max_depth,
        "min_samples_leaf": args.min_samples_leaf,
        "n_rows": int(len(X)),
        "date_start": str(X.index.min().date()),
        "date_end": str(X.index.max().date()),
        "test_start": str(result.test_index.min().date()),
        "test_end": str(result.test_index.max().date()),
        "features": FEATURE_COLUMNS,
        "label_counts": label_counts,
        "label_counts_zh": label_counts_zh,
        "train": {
            "accuracy": round(result.train_metrics["accuracy"], 4),
            "macro_f1": round(result.train_metrics["macro_f1"], 4),
            "n_samples": result.train_metrics["n_samples"],
        },
        "test": {
            "accuracy": round(result.test_metrics["accuracy"], 4),
            "macro_f1": round(result.test_metrics["macro_f1"], 4),
            "n_samples": result.test_metrics["n_samples"],
        },
        "cv_macro_f1": [round(s, 4) for s in result.cv_scores],
        "cv_macro_f1_mean": round(float(np.mean(result.cv_scores)), 4),
        "feature_importances": [
            {"feature": name, "importance": round(score, 4)} for name, score in sorted_imp
        ],
        "confusion_matrix": {
            "labels": [LABEL_NAMES_EN.get(int(l), str(l)) for l in cm_labels],
            "labels_zh": [LABEL_NAMES.get(int(l), str(l)) for l in cm_labels],
            "matrix": result.confusion,
        },
        "backtest": {
            k: (round(v, 4) if isinstance(v, float) else v) for k, v in bt.metrics.items()
        },
        "cost_model": {
            "unit": "one_way_bp_of_traded_notional",
            "note": (
                "bp figures are one-way costs on traded notional at each rebalance. "
                "A full enter+exit round-trip therefore pays about 2× the stated bp. "
                "SPY buy & hold pays the one-way cost once at entry."
            ),
            "scenarios_bp": [0.0, 0.5, 2.0],
        },
        "cost_sweep": cost_sweep,
        "cost_table": cost_table,
        "equity_curve": _downsample_series(bt.equity_curve),
        "buy_hold_curve": _downsample_series(bt.buy_hold),
        "return_pct_curve": _downsample_series(strat_pct),
        "buy_hold_return_pct_curve": _downsample_series(bh_pct),
        "tree_rules_preview": "\n".join(result.tree_rules.splitlines()[:40]),
        "ml_takeaways": [
            f"Labels use a {horizon}-day forward close: >+{threshold:.1%} 买入, <-{threshold:.1%} 卖出, else 持有.",
            "Features come only from daily price and volume (returns, SMA ratios, volatility, volume z-scores).",
            "The tree is readable in tree_rules.txt — each split is a threshold a person can follow.",
            f"Backtest buys a fixed {shares} shares on buy signals and stays flat on sell/hold (no short).",
            "Cost table reports Sharpe / CAGR / Max DD / Hit rate at 0, 0.5, and 2.0 bp one-way (MLDT-style).",
            "Chronological train/test + TimeSeriesSplit avoids leaking future bars into training.",
        ],
    }

    summary_path = OUTPUTS / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (OUTPUTS / "tree_rules.txt").write_text(result.tree_rules)

    # Keep the static web UI in sync with the latest summary
    web_data = ROOT / "web" / "data.js"
    web_data.write_text(
        "window.MODEL_DATA = "
        + json.dumps(summary, indent=2, ensure_ascii=False)
        + ";\n"
    )

    print(f"\nWrote {summary_path}")
    print(f"Wrote {OUTPUTS / 'training_report.png'}")
    print(f"Wrote {OUTPUTS / 'decision_tree_model.joblib'}")
    print(f"Wrote {web_data}")
    print("Done.")


if __name__ == "__main__":
    main()
