"""Load local Alpaca credentials from a gitignored .env file."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"

_LOADED = False


def load_env(dotenv_path: Path | None = None) -> Path | None:
    """
    Read KEY=VALUE lines from `.env` into os.environ (does not override
    variables already set in the shell).

    Create `.env` once next to train.py (see `.env.example`). `.env` is
    gitignored so secrets are not pushed to GitHub.
    """
    global _LOADED
    path = dotenv_path or ENV_PATH
    if _LOADED and dotenv_path is None:
        return path if path.exists() else None
    _LOADED = True
    if not path.exists():
        return None

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value
    return path


def require_alpaca_creds() -> tuple[str, str]:
    load_env()
    key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("ALPACA_API_SECRET") or os.environ.get("APCA_API_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError(
            "Missing Alpaca credentials. Create a local .env file (gitignored):\n"
            f"  {ENV_PATH}\n"
            "with:\n"
            "  ALPACA_API_KEY=...\n"
            "  ALPACA_API_SECRET=...\n"
            "  ALPACA_BASE_URL=https://paper-api.alpaca.markets/v2\n"
            "  ALPACA_DATA_URL=https://data.alpaca.markets/v2\n"
            "See .env.example. Do not commit real keys to GitHub."
        )
    return key, secret
