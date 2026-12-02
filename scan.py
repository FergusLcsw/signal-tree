#!/usr/bin/env python3
"""
Multi-stock scanner using Alpaca Market Data + per-ticker Decision Trees.

For each symbol in universe.txt:
  1) download daily bars from Alpaca
  2) train a tree on that symbol's own history (same 买入/持有/卖出 rule)
  3) predict the latest bar → buy / hold / sell
  4) backtest 72-share long/flat on the holdout window (for equity comparison)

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

from src.backtest import run_backtest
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
    seen: set[str] = set()
    out: list[str] = []
    for t in tickers:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _downsample_equity(equity: pd.Series, buy_hold: pd.Series, max_points: int = 90) -> dict:
    """Cumulative return curves in percent (0% at start) for cross-ticker comparison."""
    if equity.empty:
        return {"dates": [], "strategy_pct": [], "buy_hold_pct": []}
    strat = equity.astype(float)
    bh = buy_hold.astype(float)
    strat_pct = (strat / float(strat.iloc[0]) - 1.0) * 100.0
    bh_pct = (bh / float(bh.iloc[0]) - 1.0) * 100.0
    if len(strat_pct) > max_points:
        step = max(1, len(strat_pct) // max_points)
        strat_pct = strat_pct.iloc[::step]
        bh_pct = bh_pct.reindex(strat_pct.index)
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in strat_pct.index],
        "strategy_pct": [round(float(v), 2) for v in strat_pct.values],
        "buy_hold_pct": [round(float(v), 2) for v in bh_pct.values],
    }


def fit_symbol_model(
    ticker: str,
    horizon: int,
    threshold: float,
    max_depth: int,
    min_samples_leaf: int,
    shares: int,
) -> dict:
    cache = CACHE_DIR / f"{ticker}_ohlcv.csv"
    ohlcv = fetch_ohlcv(ticker, start="2016-01-01", cache_path=cache, force_refresh=True)
    X, y, prices = prepare_dataset(ohlcv, horizon=horizon, threshold=threshold)
    if len(X) < max(200, min_samples_leaf * 5):
        raise RuntimeError(f"{ticker}: not enough rows after feature/label drop ({len(X)})")

    split = int(len(X) * 0.75)
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X.iloc[:split], y.iloc[:split])
    y_hat = model.predict(X.iloc[split:])
    test_acc = float((y_hat == y.iloc[split:]).mean()) if split < len(X) else None

    # Holdout backtest (same window as accuracy) for equity comparison charts
    test_close = prices.loc[X.iloc[split:].index, "close"]
    bt = run_backtest(test_close, y_hat, shares=shares)
    equity_cmp = _downsample_equity(bt.equity_curve, bt.buy_hold)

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
    joblib.dump(
        {"model": live, "feature_names": FEATURE_COLUMNS, "ticker": ticker},
        MODELS_DIR / f"{ticker}.joblib",
    )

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
        "backtest": {
            "total_return": round(bt.metrics["total_return"], 4),
            "buy_hold_return": round(bt.metrics["buy_hold_return"], 4),
            "cagr": round(bt.metrics["cagr"], 4),
            "buy_hold_cagr": round(bt.metrics["buy_hold_cagr"], 4),
            "sharpe": round(bt.metrics["sharpe"], 4),
            "buy_hold_sharpe": round(bt.metrics["buy_hold_sharpe"], 4),
            "max_drawdown": round(bt.metrics["max_drawdown"], 4),
            "buy_hold_max_drawdown": round(bt.metrics["buy_hold_max_drawdown"], 4),
            "final_equity": round(bt.metrics["final_equity"], 2),
            "buy_hold_final": round(bt.metrics["buy_hold_final"], 2),
            "n_days": int(bt.metrics["n_days"]),
            "test_start": str(test_close.index.min().date()),
            "test_end": str(test_close.index.max().date()),
        },
        "equity_compare": equity_cmp,
        "features": {k: round(float(row[k]), 6) for k in FEATURE_COLUMNS},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Alpaca multi-stock decision-tree scanner")
    parser.add_argument("--universe", type=Path, default=ROOT / "universe.txt")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--min-samples-leaf", type=int, default=40)
    parser.add_argument("--shares", type=int, default=72, help="Share size for buy + equity backtest")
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
                shares=args.shares,
            )
            row["suggested_shares"] = args.shares if row["signal"] == 1 else 0
            row["suggested_notional"] = (
                round(args.shares * row["close"], 2) if row["signal"] == 1 else 0.0
            )
            results.append(row)
            bt = row["backtest"]
            print(
                f"    {row['signal_label_zh']}/{row['signal_label']}  "
                f"close={row['close']:.2f}  "
                f"holdout_acc={row['holdout_accuracy']}  "
                f"strat_ret={bt['total_return']:.3f}  bh_ret={bt['buy_hold_return']:.3f}"
            )
        except Exception as e:  # noqa: BLE001
            errors.append({"ticker": ticker, "error": str(e)})
            print(f"    ERROR: {e}")

    def sort_key(r: dict):
        buy_p = 0.0
        if r.get("probabilities") and "buy" in r["probabilities"]:
            buy_p = float(r["probabilities"]["buy"])
        return (0 if r["signal"] == 1 else 1 if r["signal"] == 0 else 2, -buy_p)

    results_sorted = sorted(results, key=sort_key)
    visible = [r for r in results_sorted if (not args.buys_only) or r["signal"] == 1]

    spy_row = next((r for r in results if r["ticker"] == "SPY"), None)
    spy_benchmark = None
    if spy_row is not None:
        sbt = spy_row["backtest"]
        # SPY buy & hold is the market reference for every idea
        spy_benchmark = {
            "ticker": "SPY",
            "total_return": sbt["buy_hold_return"],
            "cagr": sbt["buy_hold_cagr"],
            "sharpe": sbt["buy_hold_sharpe"],
            "max_drawdown": sbt["buy_hold_max_drawdown"],
            "test_start": sbt["test_start"],
            "test_end": sbt["test_end"],
            "n_days": sbt["n_days"],
        }
        for r in visible:
            bt = r["backtest"]
            r["vs_spy"] = {
                "cagr_diff": round(bt["cagr"] - spy_benchmark["cagr"], 4),
                "max_drawdown_diff": round(bt["max_drawdown"] - spy_benchmark["max_drawdown"], 4),
                "sharpe_diff": round(bt["sharpe"] - spy_benchmark["sharpe"], 4),
                "total_return_diff": round(bt["total_return"] - spy_benchmark["total_return"], 4),
            }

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
        "spy_benchmark": spy_benchmark,
        "results": visible,
        "errors": errors,
        "note": (
            "Each ticker gets its own Decision Tree on Alpaca history. "
            "Charts show cumulative return in percent. "
            "Metrics compare each idea vs SPY buy & hold (CAGR, Max DD, Sharpe). "
            "买入 → long shares; 持有/卖出 → flat."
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
    print(
        f"买入/buy: {payload['counts']['buy']}  "
        f"持有/hold: {payload['counts']['hold']}  "
        f"卖出/sell: {payload['counts']['sell']}"
    )
    print(f"Wrote {out_json}")
    print(f"Wrote {web_js}")
    print("Open: cd web && python -m http.server 8001  →  http://127.0.0.1:8001/scan.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
