"""Option contracts as data, and day counts (design note 17.1).

A contract says what is owned: a call or a put, its exercise style, strike, expiry date, and
the underlying's name and currency. The market it is valued in is
:class:`qrlab.derivatives.Market`. Time between two dates is a year fraction under a stated
:class:`DayCount`, never a silent default.

Exotic payoffs (design note 17.4) are data too: a :class:`Barrier` with its rebate and
monitoring, and a contract's optional ``payoff``, one of :class:`Digital`, :class:`Asian`,
:class:`Lookback` and :class:`Compound`. Without a payoff the contract is the vanilla option.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Literal

from qrlab.core.errors import CurrencyError, ValidationError
from qrlab.core.money import Currency

__all__ = [
    "Asian",
    "Average",
    "Barrier",
    "BarrierKind",
    "Compound",
    "DayCount",
    "Digital",
    "DigitalKind",
    "ExerciseStyle",
    "Lookback",
    "LookbackStrike",
    "Monitoring",
    "OptionContract",
    "OptionType",
    "Payoff",
    "require_vanilla",
    "year_fraction",
]

Monitoring = int | Literal["continuous"]
"""How a path is watched: continuously, or on this many equally spaced dates up to expiry."""


def _monitoring(value: object) -> None:
    if value == "continuous":
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValidationError(
            f'monitoring must be "continuous" or a number of dates (1 or more), got {value!r}'
        )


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
    """A barrier (design notes 17.2 and 17.4).

    ``rebate`` is paid at the hit for a knock-out, at expiry for a knock-in that is never hit.
    ``monitoring`` is ``"continuous"`` or the number of equally spaced dates up to expiry.
    """

    kind: BarrierKind
    level: float
    rebate: float = 0.0
    monitoring: Monitoring = "continuous"

    def __post_init__(self) -> None:
        """Check the level, the rebate and the monitoring."""
        if not (math.isfinite(self.level) and self.level > 0):
            raise ValidationError(f"the barrier level must be above zero, got {self.level}")
        if not (math.isfinite(self.rebate) and self.rebate >= 0):
            raise ValidationError(f"the rebate must be zero or more, got {self.rebate}")
        _monitoring(self.monitoring)


class DigitalKind(Enum):
    """What a digital option pays when it ends in the money."""

    CASH = "cash"
    ASSET = "asset"


@dataclass(frozen=True)
class Digital:
    """A digital payoff: a fixed ``amount`` (cash-or-nothing), or the asset (asset-or-nothing)."""

    kind: DigitalKind
    amount: float | None = None

    def __post_init__(self) -> None:
        """Check the amount: required and above zero for cash, absent for the asset."""
        if self.kind is DigitalKind.ASSET:
            if self.amount is not None:
                raise ValidationError("an asset-or-nothing option pays the asset: no amount")
            return
        if self.amount is None or not (math.isfinite(self.amount) and self.amount > 0):
            raise ValidationError(
                f"a cash-or-nothing option needs an amount above zero, got {self.amount}"
            )


class Average(Enum):
    """The average an Asian option pays on."""

    GEOMETRIC = "geometric"
    ARITHMETIC = "arithmetic"


@dataclass(frozen=True)
class Asian:
    """An average-price payoff on ``fixings`` equally spaced dates, the last at expiry."""

    average: Average
    fixings: int

    def __post_init__(self) -> None:
        """Check that there is at least one fixing."""
        count: object = self.fixings
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValidationError(f"an Asian option needs one fixing or more, got {self.fixings!r}")


class LookbackStrike(Enum):
    """A fixed strike (paid on the extreme) or a floating one (the extreme is the strike)."""

    FIXED = "fixed"
    FLOATING = "floating"


@dataclass(frozen=True)
class Lookback:
    """A lookback payoff on the path's maximum (a fixed call, a floating put) or minimum.

    A fixed strike needs ``extreme``, the running maximum (call) or minimum (put) observed so
    far. A floating strike's running extreme is the contract's own strike, so it has none here.
    """

    strike: LookbackStrike
    extreme: float | None = None
    monitoring: Monitoring = "continuous"

    def __post_init__(self) -> None:
        """Check the running extreme and the monitoring."""
        if self.strike is LookbackStrike.FLOATING:
            if self.extreme is not None:
                raise ValidationError(
                    "a floating-strike lookback's running extreme is its strike: give no extreme"
                )
        elif self.extreme is None or not (math.isfinite(self.extreme) and self.extreme > 0):
            raise ValidationError(
                f"a fixed-strike lookback needs its running extreme above zero, got {self.extreme}"
            )
        _monitoring(self.monitoring)


@dataclass(frozen=True)
class Compound:
    """An option on a vanilla option, which expires after the compound option.

    The underlying is ``underlying_type`` struck at ``underlying_strike``, expiring at
    ``underlying_expiry``.
    """

    underlying_type: OptionType
    underlying_strike: float
    underlying_expiry: date

    def __post_init__(self) -> None:
        """Check the underlying's strike."""
        if not (math.isfinite(self.underlying_strike) and self.underlying_strike > 0):
            raise ValidationError(
                f"the underlying's strike must be above zero, got {self.underlying_strike}"
            )


Payoff = Digital | Asian | Lookback | Compound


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
        Optional (17.2): a barrier, with its rebate and monitoring (17.4).
    payoff
        Optional (17.4): an exotic payoff; none is the vanilla option. A floating-strike
        lookback's strike is its running extreme.
    """

    option_type: OptionType
    style: ExerciseStyle
    strike: float
    expiry: date
    underlying: str
    currency: str
    barrier: Barrier | None = None
    payoff: Payoff | None = None

    def __post_init__(self) -> None:
        """Check the strike, the names, the currency and the payoff."""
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
        if self.payoff is None:
            return
        if self.style is ExerciseStyle.AMERICAN:
            raise ValidationError("an exotic payoff is European here: American exotics are out")
        if self.barrier is not None:
            raise ValidationError("a barrier on an exotic payoff is out of scope (17.4)")
        if isinstance(self.payoff, Compound) and self.payoff.underlying_expiry <= self.expiry:
            raise ValidationError(
                f"a compound option's underlying must expire after it ({self.expiry}), got "
                f"{self.payoff.underlying_expiry}"
            )


def require_vanilla(contract: OptionContract, method: str) -> None:
    """Refuse an exotic payoff in a method that values vanilla payoffs only (17.4)."""
    if contract.payoff is not None:
        name = type(contract.payoff).__name__.lower()
        raise ValidationError(
            f"a {name} payoff is valued by exotic_value or exotic_monte_carlo_value, not by "
            f"{method}"
        )
