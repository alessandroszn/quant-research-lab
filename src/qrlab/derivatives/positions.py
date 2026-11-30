"""Option positions at expiry: the payoff, its bounds and its break-evens (design note 17.7c).

A position is European calls and puts with one expiry (its *legs*, each with a quantity, bought
when positive and sold when negative) plus a quantity of the underlying. At expiry its payoff
is piecewise linear in the underlying's price S_T, with kinks at the strikes, so its largest
gain and loss and its break-evens are found exactly, not read off a grid:

- the profit is the payoff less the position's **cost today, at face value** (the cost is not
  carried at the rate and the underlying's dividends are not counted, as textbook diagrams
  draw it);
- between two kinks, and from 0 to the first, the profit is linear, so its extremes are among
  its values at 0 and at the strikes;
- beyond the last strike its slope is the underlying's quantity plus the calls' quantities: a
  positive slope makes the gain unbounded, a negative one the loss;
- each linear piece has at most one root, unless the profit is zero all along it; such a
  piece is kept whole, and its two ends count as break-evens.

Values today and Greeks are the pricing modules' job; this module only reads the payoff.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import OptionType

__all__ = ["ExpiryProfile", "Leg", "expiry_profile", "payoff_at_expiry"]


@dataclass(frozen=True)
class Leg:
    """One option of a position: its type, strike and quantity (above 0 bought, below sold)."""

    option_type: OptionType
    strike: float
    quantity: float

    def __post_init__(self) -> None:
        """Refuse a strike that is not above 0 and finite, and a quantity that is zero."""
        if not (math.isfinite(self.strike) and self.strike > 0.0):
            raise ValidationError(f"a leg's strike must be above 0 and finite, got {self.strike}")
        if not math.isfinite(self.quantity) or self.quantity == 0.0:
            raise ValidationError(
                f"a leg's quantity must be a non-zero number, got {self.quantity}"
            )


@dataclass(frozen=True)
class ExpiryProfile:
    """A position's profit at expiry, at face value.

    ``max_gain`` and ``max_loss`` are the highest and the lowest profit over S_T ≥ 0 (``None``
    when unbounded; the lowest may be above 0, for a position that cannot lose). The
    break-evens are sorted; ``zero_pieces`` are the stretches where the profit is zero
    throughout, whose ends are among the break-evens (an end may be infinite).
    """

    max_gain: float | None
    max_loss: float | None
    break_evens: tuple[float, ...]
    zero_pieces: tuple[tuple[float, float], ...]


def payoff_at_expiry(
    legs: Sequence[Leg], underlying: float, spots: np.ndarray | Sequence[float]
) -> np.ndarray:
    """Return the position's payoff at each price of the underlying at expiry."""
    s = np.asarray(spots, dtype=np.float64)
    total = underlying * s
    for leg in legs:
        if leg.option_type is OptionType.CALL:
            total = total + leg.quantity * np.maximum(s - leg.strike, 0.0)
        else:
            total = total + leg.quantity * np.maximum(leg.strike - s, 0.0)
    return np.asarray(total, dtype=np.float64)


def expiry_profile(legs: Sequence[Leg], underlying: float, cost: float) -> ExpiryProfile:
    """Return the largest gain and loss and the break-evens of a position at expiry.

    Parameters
    ----------
    legs
        The options, at least one.
    underlying
        The quantity of the underlying held (0 for none).
    cost
        The position's value today: what it costs, or (negative) what it pays.

    Returns
    -------
    ExpiryProfile
        Exact, from the payoff's linear pieces.
    """
    if not legs:
        raise ValidationError("a position needs at least one leg")
    if not math.isfinite(underlying):
        raise ValidationError(f"the underlying's quantity must be finite, got {underlying}")
    if not math.isfinite(cost):
        raise ValidationError(f"the cost must be finite, got {cost}")
    points = np.array([0.0, *sorted({leg.strike for leg in legs})])
    profit = payoff_at_expiry(legs, underlying, points) - cost
    slope = underlying + sum(leg.quantity for leg in legs if leg.option_type is OptionType.CALL)
    roots: set[float] = set()
    pieces: list[tuple[float, float]] = []
    for a, b, fa, fb in zip(points[:-1], points[1:], profit[:-1], profit[1:], strict=True):
        if fa == 0.0 and fb == 0.0:
            pieces.append((float(a), float(b)))
            roots.update((float(a), float(b)))
        elif fa == 0.0:
            roots.add(float(a))
        elif fb == 0.0:
            roots.add(float(b))
        elif (fa < 0.0) != (fb < 0.0):
            roots.add(float(a + (0.0 - fa) * (b - a) / (fb - fa)))
    last, f_last = float(points[-1]), float(profit[-1])
    if f_last == 0.0:
        roots.add(last)
        if slope == 0.0:
            pieces.append((last, math.inf))
    elif slope != 0.0 and (f_last < 0.0) != (slope < 0.0):
        roots.add(last - f_last / slope)
    values = [float(v) for v in profit]
    gain = None if slope > 0.0 else max(values)
    loss = None if slope < 0.0 else min(values)
    return ExpiryProfile(gain, loss, tuple(sorted(roots)), _merged(pieces))


def _merged(pieces: list[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """Join zero pieces that touch (0 to 95 and 95 to 105 are one piece, 0 to 105)."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(pieces):
        if out and out[-1][1] == a:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return tuple(out)
