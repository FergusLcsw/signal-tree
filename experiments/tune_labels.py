#!/usr/bin/env python3
"""Try alternate label horizons/thresholds; compare test accuracy and 72-share backtest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest import run_backtest
from src.config import load_env
from src.data import fetch_ohlcv
from src.features import LABEL_NAMES, LABEL_NAMES_EN, prepare_dataset
from src.model import train_decision_tree

load_env()

TICKER = "SPY"
SHARES = 72
OUTPUTS = ROOT / "outputs"
RESULTS = OUTPUTS / "label_tuning_results.json"

# (horizon_days, threshold)
CANDIDATES = [
    (1, 0.010),  # current baseline
    (1, 0.015),
    (1, 0.020),
    (3, 0.010),
    (3, 0.015),
    (5, 0.010),
    (5, 0.015),
    (5, 0.005),
]


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    cache = OUTPUTS / f"{TICKER}_ohlcv.csv"
    print("Fetching Alpaca bars...")
    ohlcv = fetch_ohlcv(TICKER, start="2015-01-01", cache_path=cache, force_refresh=False)
    print(f"  bars={len(ohlcv)}  {ohlcv.index.min().date()} → {ohlcv.index.max().date()}")

    rows = []
    for horizon, threshold in CANDIDATES:
        X, y, prices = prepare_dataset(ohlcv, horizon=horizon, threshold=threshold)
        result = train_decision_tree(X, y, max_depth=5, min_samples_leaf=40)
        bt = run_backtest(prices.loc[result.test_index, "close"], result.y_pred, shares=SHARES)
        label_counts = {
            LABEL_NAMES_EN.get(int(k), str(k)): int(v) for k, v in y.value_counts().items()
        }
        row = {
            "horizon_days": horizon,
            "threshold": threshold,
            "threshold_pct": round(threshold * 100, 2),
            "n_rows": int(len(X)),
            "label_counts": label_counts,
            "train_accuracy": round(result.train_metrics["accuracy"], 4),
            "train_macro_f1": round(result.train_metrics["macro_f1"], 4),
            "test_accuracy": round(result.test_metrics["accuracy"], 4),
            "test_macro_f1": round(result.test_metrics["macro_f1"], 4),
            "cv_macro_f1_mean": round(float(np.mean(result.cv_scores)), 4),
            "backtest_total_return": round(bt.metrics["total_return"], 4),
            "buy_hold_return": round(bt.metrics["buy_hold_return"], 4),
            "backtest_sharpe": round(bt.metrics["sharpe"], 4),
            "backtest_max_drawdown": round(bt.metrics["max_drawdown"], 4),
            "time_in_market": round(bt.metrics["time_in_market"], 4),
        }
        rows.append(row)
        print(
            f"h={horizon}d thr=±{threshold:.1%}  "
            f"test_acc={row['test_accuracy']:.3f}  f1={row['test_macro_f1']:.3f}  "
            f"ret={row['backtest_total_return']:.3f}  dd={row['backtest_max_drawdown']:.3f}  "
            f"labels={label_counts}"
        )

    # Rank by test accuracy, then macro-F1, then sharpe
    ranked = sorted(
        rows,
        key=lambda r: (r["test_accuracy"], r["test_macro_f1"], r["backtest_sharpe"]),
        reverse=True,
    )
    best = ranked[0]
    payload = {
        "ticker": TICKER,
        "shares": SHARES,
        "candidates": rows,
        "best_by_test_accuracy": best,
        "note": (
            "Higher test accuracy does not always mean better trading results; "
            "compare return, Sharpe, and drawdown too."
        ),
    }
    RESULTS.write_text(json.dumps(payload, indent=2))
    print("\nBest by test accuracy:")
    print(
        f"  horizon={best['horizon_days']}d  threshold=±{best['threshold']:.1%}  "
        f"test_acc={best['test_accuracy']:.3f}  f1={best['test_macro_f1']:.3f}  "
        f"ret={best['backtest_total_return']:.3f}"
    )
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
