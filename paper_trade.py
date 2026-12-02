#!/usr/bin/env python3
"""
Verify the Decision Tree SPY strategy on Alpaca paper trading.

Strategy (matches backtest):
  - signal == buy (1)  → long SPY
  - signal == hold/sell → flat

Credentials (never commit these):
  export ALPACA_API_KEY='...'
  export ALPACA_API_SECRET='...'
  export ALPACA_BASE_URL='https://paper-api.alpaca.markets/v2'

Usage:
  python paper_trade.py --dry-run
  python paper_trade.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import requests

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import alpaca_trade_base, load_env
from src.data import fetch_ohlcv
from src.features import build_features

load_env()

LABEL_MAP = {-1: "sell", 0: "hold", 1: "buy"}
LABEL_MAP_ZH = {-1: "卖出", 0: "持有", 1: "买入"}
DEFAULT_SHARES = 72


class AlpacaClient:
    def __init__(self, key: str, secret: str, base_url: str | None = None):
        self.base_url = (base_url or alpaca_trade_base()).rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(
            {
                "APCA-API-KEY-ID": key,
                "APCA-API-SECRET-KEY": secret,
                "Content-Type": "application/json",
            }
        )

    def _req(self, method: str, path: str, **kwargs):
        url = f"{self.base_url}{path}"
        r = self.session.request(method, url, timeout=30, **kwargs)
        if r.status_code >= 400:
            raise RuntimeError(f"Alpaca {method} {path} → {r.status_code}: {r.text}")
        if r.status_code == 204 or not r.content:
            return None
        return r.json()

    def account(self):
        return self._req("GET", "/account")

    def clock(self):
        return self._req("GET", "/clock")

    def get_position(self, symbol: str):
        r = self.session.get(f"{self.base_url}/positions/{symbol}", timeout=30)
        if r.status_code == 404:
            return None
        if r.status_code >= 400:
            raise RuntimeError(f"positions/{symbol} → {r.status_code}: {r.text}")
        return r.json()

    def list_positions(self):
        return self._req("GET", "/positions") or []

    def list_orders(self, status: str = "open", limit: int = 20):
        return self._req("GET", "/orders", params={"status": status, "limit": limit}) or []

    def cancel_all_orders(self):
        return self._req("DELETE", "/orders")

    def submit_order(self, **body):
        return self._req("POST", "/orders", json=body)

    def close_position(self, symbol: str):
        r = self.session.delete(f"{self.base_url}/positions/{symbol}", timeout=30)
        if r.status_code == 404:
            return None
        if r.status_code >= 400:
            raise RuntimeError(f"close {symbol} → {r.status_code}: {r.text}")
        return r.json() if r.content else None


def load_model(path: Path):
    payload = joblib.load(path)
    return payload["model"], payload["feature_names"]


def latest_signal(ticker: str, model, feature_names: list[str], cache: Path) -> dict:
    # Refresh bars from Alpaca Market Data (ignore stale cache)
    ohlcv = fetch_ohlcv(
        ticker, start="2015-01-01", cache_path=cache, force_refresh=True
    )
    feats = build_features(ohlcv).dropna()
    if feats.empty:
        raise RuntimeError("No feature rows available")

    row = feats.iloc[-1]
    X = row[feature_names].to_frame().T
    pred = int(model.predict(X)[0])
    proba = None
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        p = model.predict_proba(X)[0]
        proba = {LABEL_MAP.get(int(c), str(c)): round(float(v), 4) for c, v in zip(classes, p)}

    return {
        "ticker": ticker,
        "as_of": str(feats.index[-1].date()),
        "close": float(ohlcv.loc[feats.index[-1], "close"]),
        "signal": pred,
        "signal_label": LABEL_MAP.get(pred, str(pred)),
        "signal_label_zh": LABEL_MAP_ZH.get(pred, str(pred)),
        "target_position": "long" if pred == 1 else "flat",
        "probabilities": proba,
        "features": {k: round(float(row[k]), 6) for k in feature_names},
        "n_bars": int(len(ohlcv)),
        "bar_end": str(ohlcv.index.max().date()),
    }


def target_qty(account: dict, price: float, notional_frac: float = 0.25) -> int:
    """Allocate a fraction of equity to SPY; whole shares."""
    equity = float(account.get("equity") or account.get("cash") or 0)
    budget = max(0.0, equity * notional_frac)
    if price <= 0:
        return 0
    return int(budget // price)


def _order_body(symbol: str, qty: int, side: str, market_open: bool) -> dict:
    """Market day order when open; market-on-open when the session is closed."""
    return {
        "symbol": symbol,
        "qty": str(qty),
        "side": side,
        "type": "market",
        "time_in_force": "day" if market_open else "opg",
    }


def sync_position(
    client: AlpacaClient,
    symbol: str,
    want_long: bool,
    qty: int,
    dry_run: bool,
    market_open: bool,
) -> dict:
    pos = client.get_position(symbol)
    current_qty = int(float(pos["qty"])) if pos else 0
    actions = []
    order = None

    if want_long and qty <= 0:
        return {
            "action": "skip",
            "reason": "computed qty is 0",
            "current_qty": current_qty,
            "target_qty": qty,
        }

    if want_long:
        if current_qty == qty and current_qty > 0:
            return {
                "action": "hold",
                "reason": "already at target long size",
                "current_qty": current_qty,
                "target_qty": qty,
            }
        if current_qty < 0:
            actions.append("cover_short")
            if not dry_run:
                if market_open:
                    client.close_position(symbol)
                else:
                    client.submit_order(**_order_body(symbol, abs(current_qty), "buy", market_open))
            current_qty = 0
        delta = qty - current_qty
        if delta > 0:
            actions.append(f"buy_{delta}")
            body = _order_body(symbol, delta, "buy", market_open)
            order = {"dry_run": True, **body} if dry_run else client.submit_order(**body)
        elif delta < 0:
            actions.append(f"sell_{-delta}")
            body = _order_body(symbol, -delta, "sell", market_open)
            order = {"dry_run": True, **body} if dry_run else client.submit_order(**body)
        return {
            "action": "+".join(actions) or "noop",
            "current_qty": current_qty,
            "target_qty": qty,
            "order": order,
        }

    if current_qty == 0:
        return {
            "action": "flat",
            "reason": "already flat",
            "current_qty": 0,
            "target_qty": 0,
        }
    actions.append(f"close_{current_qty}")
    body = _order_body(
        symbol, abs(current_qty), "sell" if current_qty > 0 else "buy", market_open
    )
    if dry_run:
        order = {"dry_run": True, **body}
    elif market_open:
        order = client.close_position(symbol)
    else:
        order = client.submit_order(**body)
    return {
        "action": "+".join(actions),
        "current_qty": current_qty,
        "target_qty": 0,
        "order": order,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Paper-trade the SPY decision tree")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument(
        "--shares",
        type=int,
        default=DEFAULT_SHARES,
        help="Fixed share size when signal is buy (default 72)",
    )
    parser.add_argument(
        "--notional-frac",
        type=float,
        default=None,
        help="If set, size by equity fraction instead of --shares",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Model path (default: scanner model for ticker, else SPY decision_tree_model.joblib)",
    )
    args = parser.parse_args()

    if args.model is None:
        scanner_model = ROOT / "outputs" / "scanner_models" / f"{args.ticker.upper()}.joblib"
        spy_model = ROOT / "outputs" / "decision_tree_model.joblib"
        args.model = scanner_model if scanner_model.exists() else spy_model

    from src.config import require_alpaca_creds

    try:
        key, secret = require_alpaca_creds()
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 2
    base = alpaca_trade_base()
    if not args.model.exists():
        print(f"Model not found: {args.model}", file=sys.stderr)
        return 2

    client = AlpacaClient(key, secret, base)
    account = client.account()
    clock = client.clock()
    model, feature_names = load_model(args.model)

    signal_info = latest_signal(
        args.ticker,
        model,
        feature_names,
        cache=ROOT / "outputs" / f"{args.ticker}_ohlcv.csv",
    )

    if args.notional_frac is not None:
        qty = target_qty(account, signal_info["close"], args.notional_frac)
    else:
        qty = int(args.shares)
    want_long = signal_info["target_position"] == "long"

    cancelled = []
    open_orders = client.list_orders(status="open")
    if open_orders and not args.dry_run:
        client.cancel_all_orders()
        cancelled = [o.get("id") for o in open_orders]

    market_open = bool(clock.get("is_open"))
    trade = sync_position(
        client,
        args.ticker,
        want_long,
        qty,
        dry_run=args.dry_run,
        market_open=market_open,
    )

    positions = client.list_positions() if not args.dry_run else []
    account_after = client.account() if not args.dry_run else account

    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "paper": True,
        "dry_run": args.dry_run,
        "account": {
            "account_number": account.get("account_number"),
            "status": account.get("status"),
            "equity_before": float(account.get("equity", 0)),
            "cash_before": float(account.get("cash", 0)),
            "equity_after": float(account_after.get("equity", 0)),
            "cash_after": float(account_after.get("cash", 0)),
            "buying_power": float(account_after.get("buying_power", 0)),
        },
        "clock": clock,
        "signal": signal_info,
        "sizing": {
            "shares": qty if args.notional_frac is None else None,
            "notional_frac": args.notional_frac,
            "target_qty": qty,
            "approx_notional": round(qty * signal_info["close"], 2),
        },
        "cancelled_open_orders": cancelled,
        "trade": trade,
        "positions_after": positions,
        "strategy_note": (
            "Next-day ±1% tree: 买入/buy→long fixed shares, 卖出/sell or 持有/hold→flat. "
            "Default size is 72 shares. If market closed, uses market-on-open (opg)."
        ),
    }

    out = ROOT / "outputs" / "paper_verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    print(f"\nWrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
