r"""A plain fixed-for-floating interest-rate swap on one zero curve (design note 22.8).

The swap starts on the curve's date; its fixed leg pays :math:`K / m` on the notional :math:`m`
times a year to the maturity :math:`T`. With one curve for discounting and for the floating
rate, the floating leg is worth :math:`N\,(1 - P(T))` at a reset date, whatever its frequency:

- **annuity** :math:`A = \sum_{i=1}^{mT} P(i/m) / m`;
- **payer** (pays fixed, receives floating) :math:`V = N\,[(1 - P(T)) - K\,A]`, the receiver
  :math:`-V`;
- **par rate** :math:`K^* = (1 - P(T)) / A`, the fixed rate at which :math:`V = 0`;
- **DV01** the change in :math:`V` when every zero rate rises by 0.01 %, by full revaluation.

Payment times are exact fractions of a year: no day count, calendar or business-day rule. No
collateral, credit or funding adjustment, and no basis between the discounting and the floating
rate: on a government curve the swap spread is missing, and the caller says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from qrlab.core.errors import ValidationError
from qrlab.derivatives.market import ZeroCurve, finite

__all__ = [
    "PAYMENTS_PER_YEAR",
    "Swap",
    "SwapSide",
    "annuity",
    "dv01",
    "par_rate",
    "swap_value",
]

SwapSide = Literal["payer", "receiver"]
PAYMENTS_PER_YEAR = (1, 2, 4, 12)
"""The fixed leg's payments a year that a swap may have."""
_BUMP = 1e-4  # one basis point


def _payments(maturity: float, payments_per_year: int) -> int:
    """Return the fixed leg's number of payments, refusing a maturity off its grid."""
    if type(payments_per_year) is not int or payments_per_year not in PAYMENTS_PER_YEAR:
        raise ValidationError(
            f"payments a year must be one of {PAYMENTS_PER_YEAR}, got {payments_per_year!r}"
        )
    maturity = finite(maturity, "a maturity")
    count = maturity * payments_per_year
    if maturity <= 0 or abs(count - round(count)) > 1e-9:
        raise ValidationError(
            f"a maturity of {maturity:g} years is not a whole number of payments at "
            f"{payments_per_year} a year"
        )
    return round(count)


@dataclass(frozen=True)
class Swap:
    """A swap: its maturity in years, fixed rate, fixed payments a year, side and notional."""

    maturity: float
    fixed_rate: float
    payments_per_year: int
    side: SwapSide
    notional: float = 1.0

    def __post_init__(self) -> None:
        """Check the maturity's grid, the rate, the side and the notional."""
        _payments(self.maturity, self.payments_per_year)
        finite(self.fixed_rate, "a fixed rate")
        if self.side not in ("payer", "receiver"):
            raise ValidationError(f'side must be "payer" or "receiver", got {self.side!r}')
        if finite(self.notional, "a notional") <= 0:
            raise ValidationError("a swap's notional must be above zero")


def annuity(curve: ZeroCurve, maturity: float, payments_per_year: int) -> float:
    r"""Return :math:`\sum_{i=1}^{mT} P(i/m) / m`, the value of 1 a year paid on the fixed leg."""
    count = _payments(maturity, payments_per_year)
    times = np.arange(1, count + 1, dtype=np.float64) / payments_per_year
    return float(sum(curve.discount(float(t)) for t in times)) / payments_per_year


def par_rate(curve: ZeroCurve, maturity: float, payments_per_year: int) -> float:
    r"""Return :math:`(1 - P(T)) / A`, the fixed rate of a swap worth zero on the curve."""
    return (1.0 - curve.discount(float(maturity))) / annuity(curve, maturity, payments_per_year)


def swap_value(swap: Swap, curve: ZeroCurve) -> float:
    r"""Return the swap's value on the curve: :math:`\pm N\,[(1 - P(T)) - K A]`."""
    floating = 1.0 - curve.discount(float(swap.maturity))
    fixed = swap.fixed_rate * annuity(curve, swap.maturity, swap.payments_per_year)
    sign = 1.0 if swap.side == "payer" else -1.0
    value = sign * swap.notional * (floating - fixed)
    if not math.isfinite(value):
        raise ValidationError("the swap's value is not finite on this curve")
    return value


def dv01(swap: Swap, curve: ZeroCurve) -> float:
    """Return the change in the swap's value when every zero rate rises by 0.01 %."""
    return swap_value(swap, curve.shifted(_BUMP)) - swap_value(swap, curve)
