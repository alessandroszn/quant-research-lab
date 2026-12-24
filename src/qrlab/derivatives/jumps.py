r"""Merton's log-normal jumps in the price, to add to Heston: the model of Bates (note 21.3).

Jumps arrive as a Poisson process of intensity :math:`\lambda` a year, independent of the
diffusion. Each multiplies the price by :math:`Y`, :math:`\ln Y \sim N(m, \delta^2)`, so the
average jump is

.. math::

    k = E[Y] - 1 = e^{m + \delta^2/2} - 1,

and the price's drift is lowered by :math:`\lambda k`, which keeps the discounted price a
martingale (Merton 1976; Bates 1996). A jump is stated by its **average** :math:`k`, as a
fraction of the price (-0.12 is a fall of 12 % on average), not by :math:`m`: papers use both,
and one read as the other moves the price.

The characteristic function of :math:`\ln(F_T/F_0)` gains the factor

.. math::

    \exp\big(\lambda T\,[e^{ium - u^2\delta^2/2} - 1 - iuk]\big),

and the cumulants of the jumps' part, less the drift, add to the diffusion's:
:math:`c_1 = \lambda T(m - k)`, :math:`c_2 = \lambda T(m^2 + \delta^2)` and
:math:`c_4 = \lambda T(m^4 + 6m^2\delta^2 + 3\delta^4)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qrlab.core.errors import ValidationError

__all__ = ["JUMP_TAIL", "PriceJumps"]

JUMP_TAIL = 6.0
r"""How many :math:`\delta` of a jump's logarithm COS's range is widened by (see ``margin``)."""


@dataclass(frozen=True)
class PriceJumps:
    r"""Merton's jumps: how many a year, how large on average and how scattered.

    ``intensity`` is :math:`\lambda`, the average number of jumps a year (at least zero);
    ``average`` is :math:`k`, the average jump as a fraction of the price (above -1); and
    ``volatility`` is :math:`\delta`, the standard deviation of the jump's logarithm (at least
    zero).
    """

    intensity: float
    average: float
    volatility: float

    def __post_init__(self) -> None:
        """Check each parameter against the model."""
        for name in ("intensity", "average", "volatility"):
            if not math.isfinite(getattr(self, name)):
                raise ValidationError(f"the jumps' {name} must be a finite number, got "
                                      f"{getattr(self, name)}")  # fmt: skip
        for name in ("intensity", "volatility"):
            if getattr(self, name) < 0:
                raise ValidationError(f"the jumps' {name} must be at least zero, got "
                                      f"{getattr(self, name)}")  # fmt: skip
        if self.average <= -1:
            raise ValidationError(
                f"the jumps' average must be above -1 (a fall of 100 %), got {self.average}"
            )

    @property
    def log_mean(self) -> float:
        r"""Return :math:`m = \ln(1 + k) - \delta^2/2`, the mean of a jump's logarithm."""
        return math.log1p(self.average) - 0.5 * self.volatility**2

    @property
    def yearly_variance(self) -> float:
        r"""Return :math:`\lambda(m^2 + \delta^2)`, the variance the jumps add in a year."""
        return self.intensity * (self.log_mean**2 + self.volatility**2)

    @property
    def moves(self) -> bool:
        """Return whether the jumps can move the price at all."""
        return self.intensity > 0 and (self.average != 0 or self.volatility > 0)

    @property
    def margin(self) -> float:
        r"""Return how much wider COS's half-range must be: :math:`|m| + 6\delta`.

        A rare, wide jump hardly moves the cumulants that set the range, but its tail is still
        there. Zero when the jumps move nothing.
        """
        return abs(self.log_mean) + JUMP_TAIL * self.volatility if self.moves else 0.0

    def no_jump(self, time: float) -> float:
        r"""Return the chance of no jump at all in ``time`` years, :math:`e^{-\lambda T}`."""
        return math.exp(-self.intensity * _time(time))

    def factor(self, u: ArrayLike, time: float) -> NDArray[np.complex128]:
        """Return the jumps' factor of the characteristic function at each ``u``, real or not."""
        t = _time(time)
        w = np.asarray(u, dtype=np.complex128)
        jump = np.exp(1j * w * self.log_mean - 0.5 * self.volatility**2 * w * w)
        return np.asarray(np.exp(self.intensity * t * (jump - 1.0 - 1j * w * self.average)),
                          dtype=np.complex128)  # fmt: skip

    def cumulants(self, time: float) -> tuple[float, float, float]:
        """Return what the jumps and their drift add to the first, second and fourth cumulant."""
        n = self.intensity * _time(time)
        m, v = self.log_mean, self.volatility**2
        return (n * (m - self.average), n * (m * m + v), n * (m**4 + 6.0 * m * m * v + 3.0 * v * v))


def _time(value: float) -> float:
    if not (math.isfinite(value) and value > 0):
        raise ValidationError(f"time must be above zero, got {value}")
    return float(value)
