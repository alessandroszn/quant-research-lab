r"""The market an option is valued in: rates, dividends and the rest (design note 17.1).

Conventions:

- **rates** are continuously compounded zero rates, so a payment at :math:`t` years is worth
  :math:`e^{-z(t)\,t}` today. A :class:`FlatRate` is one rate for every maturity; a
  :class:`ZeroCurve` is interpolated linearly in the rate between its maturities (the ECB's
  AAA spot curve is continuously compounded, :mod:`qrlab.data.ecb`). Beyond the last maturity
  a curve refuses; below the first it refuses or holds the first rate flat, as stated;
- **dividends** are a continuous yield (Merton) or cash amounts on dates, which the escrowed
  model subtracts from the spot at their present value (an approximation, as Hull says);
- **time** is a year fraction under the market's stated :class:`DayCount`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import BarrierWindow, DayCount, Watched, year_fraction

__all__ = [
    "CashDividends",
    "DividendYield",
    "FlatRate",
    "Market",
    "ZeroCurve",
]

BelowFirst = Literal["refuse", "flat"]


def finite(value: float, name: str) -> float:
    """Return ``value`` as a float, refusing NaN and infinities."""
    number = float(value)
    if not math.isfinite(number):
        raise ValidationError(f"{name} must be a finite number, got {value}")
    return number


@dataclass(frozen=True)
class FlatRate:
    """One continuously compounded rate for every maturity (negative allowed)."""

    rate: float

    def __post_init__(self) -> None:
        """Check that the rate is finite."""
        finite(self.rate, "rate")

    def zero_rate(self, time: float) -> float:
        """Return the rate, whatever the maturity."""
        return self.rate

    def discount(self, time: float) -> float:
        """Return :math:`e^{-rt}`."""
        return math.exp(-self.rate * time)

    def shifted(self, shift: float) -> FlatRate:
        """Return the rate moved by ``shift``."""
        return FlatRate(self.rate + shift)


@dataclass(frozen=True)
class ZeroCurve:
    """Zero rates at increasing maturities, linear in the rate between them.

    Parameters
    ----------
    maturities
        Years, above zero and strictly increasing.
    rates
        Continuously compounded zero rates, one per maturity.
    below_first
        ``"refuse"`` a maturity below the first, or hold the first rate ``"flat"`` there. The
        ECB's curve starts at one year, while most options expire sooner: the choice is the
        caller's, and it is stated.
    """

    maturities: tuple[float, ...]
    rates: tuple[float, ...]
    below_first: BelowFirst
    _grid: np.ndarray = field(init=False, repr=False, compare=False)
    _values: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Check the maturities, the rates and the choice below the first maturity."""
        if not self.maturities:
            raise ValidationError("a zero curve needs at least one maturity")
        if len(self.rates) != len(self.maturities):
            raise ValidationError("a zero curve needs as many rates as maturities")
        grid = np.array([finite(m, "a maturity") for m in self.maturities], dtype=np.float64)
        values = np.array([finite(r, "a zero rate") for r in self.rates], dtype=np.float64)
        if grid[0] <= 0:
            raise ValidationError("a curve's maturities must be above zero")
        if np.any(np.diff(grid) <= 0):
            raise ValidationError("a curve's maturities must be strictly increasing")
        if self.below_first not in ("refuse", "flat"):
            raise ValidationError(
                f'below_first must be "refuse" or "flat", got {self.below_first!r}'
            )
        object.__setattr__(self, "_grid", grid)
        object.__setattr__(self, "_values", values)

    def zero_rate(self, time: float) -> float:
        """Return the zero rate for ``time`` years (see ``below_first``)."""
        first, last = float(self._grid[0]), float(self._grid[-1])
        if time > last:
            raise ValidationError(
                f"{time:.6g} years is beyond the curve's last maturity {last:g}: it is not "
                "extrapolated"
            )
        if time < first and self.below_first == "refuse":
            raise ValidationError(f"{time:.6g} years is below the curve's first maturity {first:g}")
        return float(np.interp(time, self._grid, self._values))

    def discount(self, time: float) -> float:
        r"""Return :math:`e^{-z(t)\,t}`."""
        return math.exp(-self.zero_rate(time) * time)

    def shifted(self, shift: float) -> ZeroCurve:
        """Return the curve with every rate moved by ``shift`` (a parallel shift)."""
        return ZeroCurve(
            self.maturities, tuple(r + shift for r in self.rates), below_first=self.below_first
        )


@dataclass(frozen=True)
class DividendYield:
    """A continuous dividend yield ``rate`` a year (Merton's model)."""

    rate: float

    def __post_init__(self) -> None:
        """Check that the yield is finite."""
        finite(self.rate, "the dividend yield")


@dataclass(frozen=True)
class CashDividends:
    """Cash dividends, one amount per date, for the escrowed model.

    ``payments`` are kept sorted by date; a date given twice, a negative or non-finite amount
    and an empty list are refused.
    """

    payments: tuple[tuple[date, float], ...]

    def __post_init__(self) -> None:
        """Check and sort the payments."""
        if not self.payments:
            raise ValidationError("cash dividends need at least one payment")
        days = [day for day, _ in self.payments]
        if len(set(days)) != len(days):
            raise ValidationError("a dividend date is given twice")
        for day, amount in self.payments:
            if finite(amount, f"the dividend of {day}") < 0:
                raise ValidationError(f"the dividend of {day} is negative: {amount}")
        ordered = tuple(sorted(((d, float(a)) for d, a in self.payments), key=lambda p: p[0]))
        object.__setattr__(self, "payments", ordered)


Dividends = DividendYield | CashDividends | None


@dataclass(frozen=True)
class Market:
    """What an option is valued with, on one date.

    Parameters
    ----------
    valuation_date
        The date of the value.
    spot
        The underlying's price, above zero, in the contract's currency.
    volatility
        The Black-Scholes volatility a year, above zero.
    rates
        The discount curve (:class:`FlatRate` or :class:`ZeroCurve`).
    dividends
        A :class:`DividendYield`, :class:`CashDividends` or ``None`` for none.
    day_count
        How dates become year fractions.
    """

    valuation_date: date
    spot: float
    volatility: float
    rates: FlatRate | ZeroCurve
    dividends: Dividends
    day_count: DayCount

    def __post_init__(self) -> None:
        """Check the spot and the volatility."""
        if not (math.isfinite(self.spot) and self.spot > 0):
            raise ValidationError(f"spot must be above zero, got {self.spot}")
        if not (math.isfinite(self.volatility) and self.volatility > 0):
            raise ValidationError(f"volatility must be above zero, got {self.volatility}")

    def time_to(self, day: date) -> float:
        """Return the year fraction from the valuation date to ``day``."""
        return year_fraction(self.valuation_date, day, self.day_count)

    def time_to_window(self, window: BarrierWindow) -> float:
        """Return the years to a barrier window's date, which must be still to come (21.4)."""
        years = self.time_to(window.date)
        if years > 0:
            return years
        if window.watched is Watched.UNTIL:
            raise ValidationError(
                f"the barrier was watched until {window.date}, not after the valuation date "
                f"{self.valuation_date}: if it was not touched the option is a vanilla one now"
            )
        raise ValidationError(
            f"the barrier is watched from {window.date}, not after the valuation date "
            f"{self.valuation_date}: it is an ordinary barrier now, without a window"
        )

    def cash_flows(self, expiry: date) -> Sequence[tuple[float, float]]:
        """Return the cash dividends as ``(time, amount)`` pairs, checked against the dates."""
        if not isinstance(self.dividends, CashDividends):
            return ()
        out = []
        for day, amount in self.dividends.payments:
            if day <= self.valuation_date:
                raise ValidationError(
                    f"the dividend of {day} must be after the valuation date {self.valuation_date}"
                )
            if day > expiry:
                raise ValidationError(
                    f"the dividend of {day} is after the expiry {expiry}: leave it out"
                )
            out.append((self.time_to(day), amount))
        return out
