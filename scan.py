#!/usr/bin/env python3
"""
Multi-stock scanner using Alpaca Market Data + per-ticker Decision Trees.

For each symbol in universe.txt:
  1) download daily bars from Alpaca
  2) train a tree on that symbol's own history (same 买入/持有/卖出 rule)
  3) predict the latest bar → buy / hold / sell

Usage:
  python scan.py
  python scan.py --universe universe.txt --shares 72
  python scan.py --buys-only
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_env
from src.data import fetch_ohlcv
from src.features import (
    DEFAULT_HORIZON,
    DEFAULT_THRESHOLD,
    FEATURE_COLUMNS,
    LABEL_NAMES,
    LABEL_NAMES_EN,
    build_features,
    prepare_dataset,
)

load_env()

OUTPUTS = ROOT / "outputs"
CACHE_DIR = OUTPUTS / "scanner_cache"
MODELS_DIR = OUTPUTS / "scanner_models"


def load_universe(path: Path) -> list[str]:
    tickers: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tickers.append(line.upper())
    # preserve order, drop dupes
    seen: set[str] = set()
    out: list[str] = []
    for t in tickers:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def fit_symbol_model(
    ticker: str,
    horizon: int,
    threshold: float,
    max_depth: int,
    min_samples_leaf: int,
) -> dict:
    cache = CACHE_DIR / f"{ticker}_ohlcv.csv"
    ohlcv = fetch_ohlcv(ticker, start="2016-01-01", cache_path=cache, force_refresh=True)
    X, y, prices = prepare_dataset(ohlcv, horizon=horizon, threshold=threshold)
    if len(X) < max(200, min_samples_leaf * 5):
        raise RuntimeError(f"{ticker}: not enough rows after feature/label drop ({len(X)})")

    # Fit on all available history for scanning (latest signal); keep a simple holdout metric
    split = int(len(X) * 0.75)
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X.iloc[:split], y.iloc[:split])
    test_acc = float((model.predict(X.iloc[split:]) == y.iloc[split:]).mean()) if split < len(X) else None

    # Refit on full sample for the live scan decision
    live = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=42,
    )
    live.fit(X, y)

    feats = build_features(ohlcv).dropna()
    row = feats.iloc[-1]
    x_live = row[FEATURE_COLUMNS].to_frame().T
    pred = int(live.predict(x_live)[0])
    proba = None
    if hasattr(live, "predict_proba"):
        classes = list(live.classes_)
        p = live.predict_proba(x_live)[0]
        proba = {
            LABEL_NAMES_EN.get(int(c), str(c)): round(float(v), 4) for c, v in zip(classes, p)
        }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": live, "feature_names": FEATURE_COLUMNS, "ticker": ticker}, MODELS_DIR / f"{ticker}.joblib")

    return {
        "ticker": ticker,
        "as_of": str(feats.index[-1].date()),
        "close": float(ohlcv.loc[feats.index[-1], "close"]),
        "signal": pred,
        "signal_label": LABEL_NAMES_EN.get(pred, str(pred)),
        "signal_label_zh": LABEL_NAMES.get(pred, str(pred)),
        "target_position": "long" if pred == 1 else "flat",
        "probabilities": proba,
        "n_bars": int(len(ohlcv)),
        "n_train_rows": int(len(X)),
        "holdout_accuracy": None if test_acc is None else round(test_acc, 4),
        "features": {k: round(float(row[k]), 6) for k in FEATURE_COLUMNS},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Alpaca multi-stock decision-tree scanner")
    parser.add_argument("--universe", type=Path, default=ROOT / "universe.txt")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--min-samples-leaf", type=int, default=40)
    parser.add_argument("--shares", type=int, default=72, help="Suggested size when signal is buy")
    parser.add_argument("--buys-only", action="store_true", help="Print/save only 买入 rows")
    parser.add_argument("--limit", type=int, default=0, help="Scan only first N tickers (0=all)")
    args = parser.parse_args()

    if not args.universe.exists():
        print(f"Universe file not found: {args.universe}", file=sys.stderr)
        return 2

    tickers = load_universe(args.universe)
    if args.limit and args.limit > 0:
        tickers = tickers[: args.limit]

    print(
        f"Scanning {len(tickers)} symbols on Alpaca | "
        f"horizon={args.horizon}d threshold=±{args.threshold:.1%} shares={args.shares}"
    )

    results: list[dict] = []
    errors: list[dict] = []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    for i, ticker in enumerate(tickers, 1):
        print(f"[{i}/{len(tickers)}] {ticker} ...", flush=True)
        try:
            row = fit_symbol_model(
                ticker,
                horizon=args.horizon,
                threshold=args.threshold,
                max_depth=args.max_depth,
                min_samples_leaf=args.min_samples_leaf,
            )
            row["suggested_shares"] = args.shares if row["signal"] == 1 else 0
            row["suggested_notional"] = (
                round(args.shares * row["close"], 2) if row["signal"] == 1 else 0.0
            )
            results.append(row)
            print(
                f"    {row['signal_label_zh']}/{row['signal_label']}  "
                f"close={row['close']:.2f}  holdout_acc={row['holdout_accuracy']}"
            )
        except Exception as e:  # noqa: BLE001 — continue scanning other names
            errors.append({"ticker": ticker, "error": str(e)})
            print(f"    ERROR: {e}")

    # Sort: buys first, then by buy probability if present
    def sort_key(r: dict):
        buy_p = 0.0
        if r.get("probabilities") and "buy" in r["probabilities"]:
            buy_p = float(r["probabilities"]["buy"])
        return (0 if r["signal"] == 1 else 1 if r["signal"] == 0 else 2, -buy_p)

    results_sorted = sorted(results, key=sort_key)
    visible = [r for r in results_sorted if (not args.buys_only) or r["signal"] == 1]

    payload = {
        "scanned_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "alpaca_market_data",
        "horizon_days": args.horizon,
        "threshold": args.threshold,
        "shares": args.shares,
        "universe_file": str(args.universe),
        "n_requested": len(tickers),
        "n_ok": len(results),
        "n_errors": len(errors),
        "counts": {
            "buy": sum(1 for r in results if r["signal"] == 1),
            "hold": sum(1 for r in results if r["signal"] == 0),
            "sell": sum(1 for r in results if r["signal"] == -1),
        },
        "results": visible,
        "errors": errors,
        "note": (
            "Each ticker gets its own Decision Tree trained on that ticker's Alpaca history. "
            "买入 → suggested long shares; 持有/卖出 → flat (no short)."
        ),
    }

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUTS / "scan_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    web_js = ROOT / "web" / "scan_data.js"
    web_js.write_text(
        "window.SCAN_DATA = " + json.dumps(payload, indent=2, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )

    print("\n=== Scan summary ===")
    print(f"买入/buy: {payload['counts']['buy']}  持有/hold: {payload['counts']['hold']}  卖出/sell: {payload['counts']['sell']}")
    print(f"Wrote {out_json}")
    print(f"Wrote {web_js}")
    print("Open web/scan.html via:  cd web && python -m http.server 8001")
    return 0 if not errors else 0  # still success if some tickers failed


if __name__ == "__main__":
    raise SystemExit(main())
