"""Write the synthetic daily returns of the EVT risk example (design note 16.1).

Usage, from the repository root: ``uv run python scripts/make_example_daily_returns.py``

Every number is made up: seeded draws, no real data. The returns have the two features extreme
value theory is for: fat tails (Student-t innovations with 4 degrees of freedom) and volatility
that clusters (a GARCH(1,1) variance shared by the three assets). A test checks that the
committed file equals this script's output.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["OUTPUT", "daily_returns", "main"]

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "examples" / "data" / "daily_returns.csv"
SEED = 20261118
DAYS = 3000
DEGREES = 4  # Student-t innovations: a tail shape of 1/4
OMEGA, ALPHA, BETA = 2e-6, 0.08, 0.90  # long-run variance 1e-4: 1 % a day


def _unit_t(rng: np.random.Generator, size: int) -> np.ndarray:
    """Return Student-t draws scaled to unit variance."""
    scale = float(np.sqrt((DEGREES - 2) / DEGREES))
    draws: np.ndarray = rng.standard_t(DEGREES, size) * scale
    return draws


def daily_returns() -> pd.DataFrame:
    """Return the example's daily simple returns, one column per asset."""
    rng = np.random.default_rng(SEED)
    z = _unit_t(rng, DAYS)
    em_own = _unit_t(rng, DAYS)
    bond_own = rng.standard_normal(DAYS)
    shock = np.empty(DAYS)
    variance = OMEGA / (1.0 - ALPHA - BETA)
    for t in range(DAYS):
        shock[t] = np.sqrt(variance) * z[t]
        variance = OMEGA + ALPHA * shock[t] ** 2 + BETA * variance
    frame = pd.DataFrame(
        {
            "equity_world": 0.0003 + shock,
            "equity_em": 0.0003 + 1.1 * shock + 0.008 * em_own,
            "bonds": 0.0001 - 0.15 * shock + 0.003 * bond_own,
        },
        index=pd.bdate_range("2014-01-01", periods=DAYS, name="date"),
    )
    return frame.round(6)


def main() -> int:
    """Write the file and say where."""
    daily_returns().to_csv(OUTPUT, date_format="%Y-%m-%d", lineterminator="\n")
    sys.stdout.write(f"wrote {OUTPUT.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
