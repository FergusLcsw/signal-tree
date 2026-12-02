#!/usr/bin/env python3
"""
Paper-trading daemon: periodically refresh the Decision Tree signal and
sync the Alpaca PAPER account (buy → long fixed shares; hold/sell → flat).

Credentials come from local `.env` (gitignored) — never put secrets on argv
or in committed files.

Usage (from project root, not web/):
  python paper_daemon.py --dry-run          # signal + planned orders only
  python paper_daemon.py                   # live paper orders
  python paper_daemon.py --interval 300    # every 5 minutes
  python paper_daemon.py --once            # single pass then exit

Stop with Ctrl+C.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_env, require_alpaca_creds

load_env()


def run_pass(ticker: str, shares: int, dry_run: bool) -> int:
    cmd = [
        sys.executable,
        str(ROOT / "paper_trade.py"),
        "--ticker",
        ticker,
        "--shares",
        str(shares),
    ]
    if dry_run:
        cmd.append("--dry-run")
    print(
        f"\n[{datetime.now(timezone.utc).isoformat()}] "
        f"daemon pass: {' '.join(cmd)}",
        flush=True,
    )
    proc = subprocess.run(cmd, cwd=str(ROOT))
    return int(proc.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Alpaca paper trading daemon")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--shares", type=int, default=72)
    parser.add_argument(
        "--interval",
        type=int,
        default=300,
        help="Seconds between passes (default 300 = 5 min)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--once", action="store_true", help="Run one pass and exit")
    args = parser.parse_args()

    try:
        require_alpaca_creds()
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 2

    mode = "DRY-RUN" if args.dry_run else "PAPER LIVE"
    print(
        f"Paper daemon starting [{mode}] ticker={args.ticker} "
        f"shares={args.shares} interval={args.interval}s",
        flush=True,
    )
    print("Monitor account with: python paper_dashboard.py → http://127.0.0.1:8765/", flush=True)

    while True:
        code = run_pass(args.ticker, args.shares, args.dry_run)
        report = ROOT / "outputs" / "paper_verification.json"
        if report.exists():
            try:
                data = json.loads(report.read_text(encoding="utf-8"))
                sig = data.get("signal", {})
                trade = data.get("trade", {})
                print(
                    f"  signal={sig.get('signal_label_zh')}/{sig.get('signal_label')} "
                    f"as_of={sig.get('as_of')} close={sig.get('close')} "
                    f"action={trade.get('action')} target_qty={trade.get('target_qty')}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                print(f"  (could not summarize report: {e})", flush=True)
        if args.once:
            return code
        if code != 0:
            print(f"  pass exited {code}; will retry after interval", flush=True)
        time.sleep(max(30, int(args.interval)))


if __name__ == "__main__":
    raise SystemExit(main())
