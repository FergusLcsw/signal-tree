#!/usr/bin/env python3
"""Train a Decision Tree trading model on SPY and export artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.backtest import run_backtest
from src.data import fetch_ohlcv
from src.features import FEATURE_COLUMNS, prepare_dataset
from src.model import save_model, train_decision_tree

TICKER = "SPY"
HORIZON = 5
THRESHOLD = 0.005
MAX_DEPTH = 5
MIN_SAMPLES_LEAF = 40
OUTPUTS = ROOT / "outputs"


def _downsample_series(series: pd.Series, max_points: int = 180) -> list[dict]:
    if len(series) <= max_points:
        idx = series.index
    else:
        step = max(1, len(series) // max_points)
        series = series.iloc[::step]
        idx = series.index
    return [
        {"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
        for d, v in zip(idx, series.values)
    ]


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    cache = OUTPUTS / f"{TICKER}_ohlcv.csv"

    print(f"Fetching {TICKER} daily bars...")
    ohlcv = fetch_ohlcv(TICKER, start="2015-01-01", cache_path=cache)
    print(f"  bars: {len(ohlcv)}  range: {ohlcv.index.min().date()} → {ohlcv.index.max().date()}")

    X, y, prices = prepare_dataset(ohlcv, horizon=HORIZON, threshold=THRESHOLD)
    print(f"Dataset: {len(X)} rows, {X.shape[1]} features")
    print("Label distribution:")
    print(y.value_counts().sort_index().to_string())

    result = train_decision_tree(
        X,
        y,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
    )
    print("\n=== Train metrics ===")
    print(f"accuracy={result.train_metrics['accuracy']:.3f}  macro_f1={result.train_metrics['macro_f1']:.3f}")
    print("\n=== Test metrics ===")
    print(f"accuracy={result.test_metrics['accuracy']:.3f}  macro_f1={result.test_metrics['macro_f1']:.3f}")
    print(f"CV macro-F1 (train window): {[round(s, 3) for s in result.cv_scores]}")
    print("\nClassification report (test):")
    print(result.test_metrics["report"])

    # Backtest on the held-out test window only
    test_close = prices.loc[result.test_index, "close"]
    bt = run_backtest(test_close, result.y_pred)
    print("\n=== Backtest (test window, long/flat) ===")
    for k, v in bt.metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    save_model(result, OUTPUTS / "decision_tree_model.joblib")

    # Feature importance plot
    imp = pd.Series(result.feature_importances).sort_values(ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    imp.plot(kind="barh", ax=axes[0], color="#2a6f97")
    axes[0].set_title("Feature importance (Gini)")
    axes[0].set_xlabel("Importance")

    axes[1].plot(bt.equity_curve.index, bt.equity_curve.values, label="Decision Tree", color="#2a6f97")
    axes[1].plot(bt.buy_hold.index, bt.buy_hold.values, label="Buy & Hold", color="#adb5bd", linestyle="--")
    axes[1].set_title(f"{TICKER} equity curve (test window)")
    axes[1].set_ylabel("Equity ($)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUTS / "training_report.png", dpi=140)
    plt.close(fig)

    # Persist machine-readable summary for dashboards / canvas
    label_map = {-1: "sell", 0: "hold", 1: "buy"}
    label_counts = {label_map.get(int(k), str(k)): int(v) for k, v in y.value_counts().items()}
    sorted_imp = sorted(result.feature_importances.items(), key=lambda x: -x[1])

    cm_labels = sorted(y.unique().tolist())
    summary = {
        "ticker": TICKER,
        "horizon_days": HORIZON,
        "threshold": THRESHOLD,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "n_rows": int(len(X)),
        "date_start": str(X.index.min().date()),
        "date_end": str(X.index.max().date()),
        "test_start": str(result.test_index.min().date()),
        "test_end": str(result.test_index.max().date()),
        "features": FEATURE_COLUMNS,
        "label_counts": label_counts,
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
            "labels": [label_map.get(int(l), str(l)) for l in cm_labels],
            "matrix": result.confusion,
        },
        "backtest": {
            k: (round(v, 4) if isinstance(v, float) else v) for k, v in bt.metrics.items()
        },
        "equity_curve": _downsample_series(bt.equity_curve),
        "buy_hold_curve": _downsample_series(bt.buy_hold),
        "tree_rules_preview": "\n".join(result.tree_rules.splitlines()[:40]),
        "ml_takeaways": [
            "A Decision Tree recursively splits features (RSI, SMA ratios, volatility…) to separate buy/sell/hold.",
            "We use a chronological split and TimeSeriesSplit so future bars never leak into training.",
            "class_weight='balanced' counters the dominance of hold / mild-move days.",
            "max_depth and min_samples_leaf are the main regularizers against overfitting noisy markets.",
            "Directional accuracy alone is weak edge; the long/flat backtest shows whether signals are usable.",
        ],
    }

    summary_path = OUTPUTS / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    (OUTPUTS / "tree_rules.txt").write_text(result.tree_rules)

    print(f"\nWrote {summary_path}")
    print(f"Wrote {OUTPUTS / 'training_report.png'}")
    print(f"Wrote {OUTPUTS / 'decision_tree_model.joblib'}")
    print("Done.")


if __name__ == "__main__":
    main()
