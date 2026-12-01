"""Load local Alpaca credentials from a gitignored .env file."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"

_LOADED = False

# Straight + common curly quotes from Notepad / Word copy-paste
_QUOTE_CHARS = "\"'" + "“”‘’"


def _clean_value(value: str) -> str:
    """Strip whitespace and wrapping quotes so URLs stay valid (https://...)."""
    text = value.strip().lstrip("\ufeff")  # BOM
    # Peel matching / leftover quotes repeatedly
    while len(text) >= 2 and text[0] in _QUOTE_CHARS and text[-1] in _QUOTE_CHARS:
        text = text[1:-1].strip()
    while text and text[0] in _QUOTE_CHARS:
        text = text[1:].strip()
    while text and text[-1] in _QUOTE_CHARS:
        text = text[:-1].strip()
    return text


def load_env(dotenv_path: Path | None = None, *, override: bool = False) -> Path | None:
    """
    Read KEY=VALUE lines from `.env` into os.environ.

    By default does not override variables already set in the shell.
    Create `.env` once next to train.py (see `.env.example`). `.env` is
    gitignored so secrets are not pushed to GitHub.

    Tip (Windows): do NOT wrap values in quotes:
      ALPACA_DATA_URL=https://data.alpaca.markets/v2
    """
    global _LOADED
    path = dotenv_path or ENV_PATH
    if _LOADED and dotenv_path is None and not override:
        return path if path.exists() else None
    _LOADED = True
    if not path.exists():
        return None

    # utf-8-sig handles Notepad BOM
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = _clean_value(value)
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
    return path


def require_alpaca_creds() -> tuple[str, str]:
    load_env()
    key = _clean_value(
        os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID") or ""
    )
    secret = _clean_value(
        os.environ.get("ALPACA_API_SECRET") or os.environ.get("APCA_API_SECRET_KEY") or ""
    )
    if not key or not secret:
        raise RuntimeError(
            "Missing Alpaca credentials. Create a local .env file (gitignored):\n"
            f"  {ENV_PATH}\n"
            "with (no quotes around values):\n"
            "  ALPACA_API_KEY=PK...\n"
            "  ALPACA_API_SECRET=...\n"
            "  ALPACA_BASE_URL=https://paper-api.alpaca.markets/v2\n"
            "  ALPACA_DATA_URL=https://data.alpaca.markets/v2\n"
            "See .env.example. Do not commit real keys to GitHub."
        )
    return key, secret


def alpaca_data_base() -> str:
    load_env()
    raw = os.environ.get("ALPACA_DATA_URL", "https://data.alpaca.markets/v2")
    return _clean_value(raw).rstrip("/")


def alpaca_trade_base() -> str:
    load_env()
    raw = os.environ.get("ALPACA_BASE_URL", "https://paper-api.alpaca.markets/v2")
    return _clean_value(raw).rstrip("/")
