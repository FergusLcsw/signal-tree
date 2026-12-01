#!/usr/bin/env python3
"""
Local web dashboard for an Alpaca PAPER account.

Uses key/secret from environment only (never put them in the browser):

  set ALPACA_API_KEY=...
  set ALPACA_API_SECRET=...
  set ALPACA_BASE_URL=https://paper-api.alpaca.markets/v2

  python paper_dashboard.py

Then open http://127.0.0.1:8765/
"""

from __future__ import annotations

import json
import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DEFAULT_BASE = "https://paper-api.alpaca.markets/v2"
HOST = "127.0.0.1"
PORT = 8765


def _creds() -> tuple[str, str, str]:
    key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("ALPACA_API_SECRET") or os.environ.get("APCA_API_SECRET_KEY")
    base = os.environ.get("ALPACA_BASE_URL", DEFAULT_BASE).rstrip("/")
    if not key or not secret:
        raise RuntimeError("Set ALPACA_API_KEY and ALPACA_API_SECRET first")
    return key, secret, base


def alpaca_get(path: str):
    key, secret, base = _creds()
    req = Request(
        f"{base}{path}",
        headers={
            "APCA-API-KEY-ID": key,
            "APCA-API-SECRET-KEY": secret,
            "Accept": "application/json",
        },
    )
    try:
        with urlopen(req, timeout=30) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8") or "null")
    except HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Alpaca {path} → {e.code}: {body}") from e
    except URLError as e:
        raise RuntimeError(f"Network error calling Alpaca: {e}") from e


def snapshot() -> dict:
    account = alpaca_get("/account")
    clock = alpaca_get("/clock")
    positions = alpaca_get("/positions") or []
    open_orders = alpaca_get("/orders?status=open&limit=50") or []
    closed_orders = alpaca_get("/orders?status=closed&limit=20&direction=desc") or []
    return {
        "ok": True,
        "account": account,
        "clock": clock,
        "positions": positions,
        "open_orders": open_orders,
        "closed_orders": closed_orders,
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory: str | None = None, **kwargs):
        super().__init__(*args, directory=directory, **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            return self._send_file(WEB / "paper.html", "text/html; charset=utf-8")
        if self.path == "/api/account":
            return self._send_api()
        if self.path.startswith("/api/"):
            return self._json(404, {"ok": False, "error": "not found"})
        # static assets from web/
        return super().do_GET()

    def _send_api(self) -> None:
        try:
            data = snapshot()
            self._json(200, data)
        except Exception as e:  # noqa: BLE001 — surface to UI
            self._json(500, {"ok": False, "error": str(e)})

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self.send_error(404, f"Missing {path.name}")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> int:
    try:
        _creds()
    except RuntimeError as e:
        print(e, file=sys.stderr)
        print(
            "Example (Windows CMD):\n"
            "  set ALPACA_API_KEY=...\n"
            "  set ALPACA_API_SECRET=...\n"
            "  set ALPACA_BASE_URL=https://paper-api.alpaca.markets/v2\n"
            "  python paper_dashboard.py",
            file=sys.stderr,
        )
        return 2

    handler = partial(Handler, directory=str(WEB))
    server = ThreadingHTTPServer((HOST, PORT), handler)
    print(f"Paper account dashboard: http://{HOST}:{PORT}/")
    print("Stop with Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
