"""Option contracts as data, and day counts (design note 17.1).

A contract says what is owned: a call or a put, its exercise style, strike, expiry date, and
the underlying's name and currency. The market it is valued in is
:class:`qrlab.derivatives.Market`. Time between two dates is a year fraction under a stated
:class:`DayCount`, never a silent default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from enum import Enum

from qrlab.core.errors import CurrencyError, ValidationError
from qrlab.core.money import Currency

__all__ = [
    "Barrier",
    "BarrierKind",
    "DayCount",
    "ExerciseStyle",
    "OptionContract",
    "OptionType",
    "year_fraction",
]


class OptionType(Enum):
    """A call (the right to buy) or a put (the right to sell)."""

    CALL = "call"
    PUT = "put"


class ExerciseStyle(Enum):
    """European exercise (at expiry only) or American (at any time up to expiry)."""

    EUROPEAN = "european"
    AMERICAN = "american"


class BarrierKind(Enum):
    """Where a barrier is and what touching it does: knock the option out, or in."""

    DOWN_AND_OUT = "down_and_out"
    UP_AND_OUT = "up_and_out"
    DOWN_AND_IN = "down_and_in"
    UP_AND_IN = "up_and_in"

    @property
    def down(self) -> bool:
        """Return whether the barrier is below the spot."""
        return self in (BarrierKind.DOWN_AND_OUT, BarrierKind.DOWN_AND_IN)

    @property
    def knock_out(self) -> bool:
        """Return whether touching the barrier ends the option."""
        return self in (BarrierKind.DOWN_AND_OUT, BarrierKind.UP_AND_OUT)


@dataclass(frozen=True)
class Barrier:
    """A barrier monitored continuously, with no rebate (design note 17.2)."""

    kind: BarrierKind
    level: float

    def __post_init__(self) -> None:
        """Check the level."""
        if not (math.isfinite(self.level) and self.level > 0):
            raise ValidationError(f"the barrier level must be above zero, got {self.level}")


class DayCount(Enum):
    """How the days between two dates become a fraction of a year."""

    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"

    @property
    def days_per_year(self) -> int:
        """Return the denominator: 365 or 360."""
        return 365 if self is DayCount.ACT_365F else 360

    @property
    def day(self) -> float:
        """Return one calendar day as a year fraction."""
        return 1.0 / self.days_per_year


def year_fraction(start: date, end: date, day_count: DayCount) -> float:
    """Return the actual days from ``start`` to ``end`` over the convention's year.

    Negative when ``end`` is before ``start``.
    """
    return (end - start).days / day_count.days_per_year


@dataclass(frozen=True)
class OptionContract:
    """One option on one underlying.

    Parameters
    ----------
    option_type
        Call or put.
    style
        European or American exercise.
    strike
        The strike, above zero, in the underlying's currency.
    expiry
        The last exercise date.
    underlying
        The underlying's name, for the outputs.
    currency
        The ISO 4217 code of the strike and the premium.
    barrier
        Optional (17.2): a barrier, valued by Crank-Nicolson.
    """

    option_type: OptionType
    style: ExerciseStyle
    strike: float
    expiry: date
    underlying: str
    currency: str
    barrier: Barrier | None = None

    def __post_init__(self) -> None:
        """Check the strike, the names and the currency."""
        if not (math.isfinite(self.strike) and self.strike > 0):
            raise ValidationError(f"strike must be above zero, got {self.strike}")
        if not self.underlying.strip():
            raise ValidationError("give the underlying a name")
        try:
            Currency(self.currency)
        except CurrencyError:
            raise ValidationError(
                f"currency must be an ISO 4217 code like EUR, got {self.currency!r}"
            ) from None
