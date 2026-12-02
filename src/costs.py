"""Transaction cost / fee conventions for Signal Tree backtests.

Aligned with the MLDT slot-summary style: report results at 0 / 0.5 / 2.0 bp
and treat the quoted number as a **one-way** cost on traded notional.

Fee stack (what the bp proxy is meant to cover)
-----------------------------------------------
- Alpaca US equity **commission**: $0 on standard paper/live stock routing
  (no per-share ticket in this model).
- **Spread + slippage + market-impact proxy**: the bp charge on each
  exposure change (enter, exit, or resize).
- **Regulatory / misc** (SEC/TAF-scale): tiny vs SPY; folded into the same
  bp proxy rather than modeled separately.

So:
  one-way cost_bp = 0.5  →  charge 0.5 bp of |Δexposure| × price each rebalance
  full round-trip (flat→long→flat) ≈ 2 × cost_bp of the traded notional

All Sharpe / CAGR / MaxDD figures in the slot summary are **after** these costs
unless the row explicitly says \"0 bp\".
"""

from __future__ import annotations

# MLDT-style one-way scenarios (bp of traded notional).
COST_BP_SCENARIOS = (0.0, 0.5, 2.0)
FOCUS_COST_BP = 0.5

# Human-readable fee note for PDF / web.
FEE_STACK_NOTE = (
    "Costs and fees: Alpaca stock commission modeled as $0; "
    "0 / 0.5 / 2.0 bp one-way on traded notional proxy spread, slippage, and misc. "
    "A full round-trip (enter then exit) therefore pays about 2× the one-way bp. "
    "Reported Sharpe/CAGR/MaxDD at 0.5 bp and 2.0 bp are after these charges."
)


def one_way_rate(cost_bp: float) -> float:
    """Convert basis points to a decimal rate."""
    return float(cost_bp) / 10_000.0


def round_trip_bp(one_way_bp: float) -> float:
    """Implied round-trip bp for a flat→long→flat cycle."""
    return 2.0 * float(one_way_bp)


def cost_drag(exposure: "pd.Series", ret: "pd.Series", cost_bp: float) -> "pd.Series":
    """Daily portfolio returns after one-way costs on exposure changes."""
    import pandas as pd

    live = exposure.astype(float)
    traded = live.diff().abs().fillna(live.abs())
    gross = live * ret.fillna(0.0)
    return gross - traded * one_way_rate(cost_bp)
