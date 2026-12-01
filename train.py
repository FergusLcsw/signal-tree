#!/usr/bin/env python3
"""Train a Decision Tree on next-day ±1% 买入/卖出/持有 labels and backtest 72 shares."""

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
HORIZON = DEFAULT_HORIZON          # next day's close
THRESHOLD = DEFAULT_THRESHOLD      # ±1%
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


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    cache = OUTPUTS / f"{TICKER}_ohlcv.csv"
    # Refresh bars so training uses current data
    if cache.exists():
        cache.unlink()

    print(f"Fetching {TICKER} daily bars from Alpaca Market Data...")
    ohlcv = fetch_ohlcv(TICKER, start="2015-01-01", cache_path=cache, force_refresh=True)
    print(f"  bars: {len(ohlcv)}  range: {ohlcv.index.min().date()} → {ohlcv.index.max().date()}")

    print(
        f"Labels: next-day close ±{THRESHOLD:.0%} → "
        f"{LABEL_NAMES[1]}/buy, {LABEL_NAMES[-1]}/sell, {LABEL_NAMES[0]}/hold"
    )
    X, y, prices = prepare_dataset(ohlcv, horizon=HORIZON, threshold=THRESHOLD)
    print(f"Dataset: {len(X)} rows, {X.shape[1]} price/volume features")
    print("Label distribution:")
    counts = y.value_counts().sort_index()
    for k, v in counts.items():
        print(f"  {int(k):2d}  {LABEL_NAMES.get(int(k), '?')} / {LABEL_NAMES_EN.get(int(k), '?')}: {v}")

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

    test_close = prices.loc[result.test_index, "close"]
    bt = run_backtest(test_close, result.y_pred, shares=SHARES)
    print(f"\n=== Backtest (test window, {SHARES} shares, long/flat) ===")
    for k, v in bt.metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    save_model(result, OUTPUTS / "decision_tree_model.joblib")

    imp = pd.Series(result.feature_importances).sort_values(ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    imp.plot(kind="barh", ax=axes[0], color="#0f766e")
    axes[0].set_title("Feature importance (Gini)")
    axes[0].set_xlabel("Importance")

    axes[1].plot(bt.equity_curve.index, bt.equity_curve.values, label="Decision Tree", color="#0f766e")
    axes[1].plot(bt.buy_hold.index, bt.buy_hold.values, label=f"Buy & Hold ({SHARES} sh)", color="#94a3b8", linestyle="--")
    axes[1].set_title(f"{TICKER} equity — next-day ±1%, {SHARES} shares")
    axes[1].set_ylabel("Equity ($)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUTS / "training_report.png", dpi=140)
    plt.close(fig)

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
                "Decision tree classifies next-day move using daily price & volume only. "
                f"Next close up >{THRESHOLD:.0%} → 买入/buy; down >{THRESHOLD:.0%} → 卖出/sell; else 持有/hold. "
                f"Backtest trades a fixed {SHARES} shares when signal is buy (else flat)."
            ),
            "horizon_days": HORIZON,
            "threshold": THRESHOLD,
            "shares": SHARES,
            "labels": {
                "buy": "买入",
                "hold": "持有",
                "sell": "卖出",
            },
            "feature_source": "daily price and volume only",
        },
        "horizon_days": HORIZON,
        "threshold": THRESHOLD,
        "shares": SHARES,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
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
        "equity_curve": _downsample_series(bt.equity_curve),
        "buy_hold_curve": _downsample_series(bt.buy_hold),
        "tree_rules_preview": "\n".join(result.tree_rules.splitlines()[:40]),
        "ml_takeaways": [
            "Labels use the next day's close: >+1% 买入, <-1% 卖出, else 持有.",
            "Features come only from daily price and volume (returns, SMA ratios, volatility, volume z-scores).",
            "The tree is readable in tree_rules.txt — each split is a threshold a person can follow.",
            "Backtest buys a fixed 72 shares on buy signals and stays flat on sell/hold (no short).",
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
