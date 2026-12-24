r"""Heston's stochastic volatility, priced by its characteristic function (note 17.6, 17.6a).

**The model**, under the pricing measure:

.. math::

    \frac{dS}{S} = (r - q)\,dt + \sqrt v\,dW_1, \qquad
    dv = \kappa(\theta - v)\,dt + \sigma\sqrt v\,dW_2, \qquad dW_1\,dW_2 = \rho\,dt,

with :math:`v_0` today's variance, :math:`\theta` the long-run variance, :math:`\kappa` the
speed of mean reversion, :math:`\sigma` the volatility of variance and :math:`\rho` the
correlation. The Feller condition :math:`2\kappa\theta \ge \sigma^2` is reported
(:attr:`HestonParameters.feller_gap`), never required.

**The characteristic function** of :math:`x = \ln(F_T/F_0)` under the :math:`T`-forward
measure depends on the parameters and :math:`T` only; rates and dividends enter through the
forward :math:`F(T)` and the discount factor :math:`D(T)`. Its form is the "little Heston
trap" (Albrecher, Mayer, Schoutens and Tistaert 2007; Fang and Oosterlee 2008, §3.3). With
:math:`b = \kappa - \rho\sigma iu`, :math:`s = iu + u^2` and :math:`d = \sqrt{b^2 + \sigma^2 s}`
(the principal root),

.. math::

    \phi(u) = \exp(C + D v_0), \quad
    D = \frac{b - d}{\sigma^2}\,\frac{1 - e^{-dT}}{1 - g e^{-dT}}, \quad
    C = \frac{\kappa\theta}{\sigma^2}\Big[(b - d)T
        - 2\ln\frac{1 - g e^{-dT}}{1 - g}\Big], \quad g = \frac{b - d}{b + d}.

It is computed without cancellation: :math:`(b - d)/\sigma^2 = -s/(b + d)` exactly, and the
logarithm is :math:`\ln(1 + z)` with :math:`z = g(1 - e^{-dT})/(1 - g)`, which is of order
:math:`\sigma^2`, taken by its series when small. So the function is continuous down to
:math:`\sigma = 0`, where it is the Gaussian of the average variance :math:`\bar v`,
:math:`\exp(-\tfrac12\bar vT(iu + u^2))`.

**COS** (Fang and Oosterlee 2008) values a put on :math:`y = \ln(F_T/K)` by a cosine series
on :math:`[a, b]`, :math:`a = \ln(F/K) + c_1 - H`, :math:`b = \ln(F/K) + c_1 + H`, with
:math:`H = L\sqrt{c_2 + \sqrt{c_4}}`, :math:`L` = :data:`COS_WIDTH`, from the cumulants of
:math:`x` (:func:`heston_cumulants`). Calls follow by put-call parity: the put's payoff is
bounded by :math:`K`, so the mass outside the range costs at most :math:`K` times that mass.
Two numerical errors are reported with every value, never assumed away:

- **the series**: :math:`N` starts at :data:`COS_TERMS` and doubles until two values differ
  by less than ``tolerance`` times the forward, the last change being ``series_error``.
  Beyond :data:`MAX_COS_TERMS` the value is refused;
- **the range**: the value again on a range :data:`COS_RANGE_CHECK` times wider, the change
  being ``range_error``. A range too narrow leaves an error that more terms never remove,
  which is what this catches.

Delta and gamma are the series differentiated term by term in :math:`\ln F` at a fixed range
(Fang and Oosterlee 2008, Remark 3.2).

**Lewis's integral** (Lewis 2001) is the second route, one strike at a time:

.. math::

    C = D\Big(F - \frac{\sqrt{FK}}{\pi}\int_0^\infty
        \frac{\mathrm{Re}[e^{iuk}\phi(u - i/2)]}{u^2 + 1/4}\,du\Big), \qquad k = \ln(F/K).

Its contour needs only :math:`E[(F_T/F)^{1/2}] \le 1`, finite for every Heston parameter, so
there is no damping exponent to choose, unlike Carr and Madan's.

At :math:`\sigma = 0` the variance is deterministic, and :func:`heston_cos` returns Black-76
at :math:`\bar v` in closed form.

**Jumps in the price** (note 21.3): every function here but the calibration's takes optional
:class:`~qrlab.derivatives.jumps.PriceJumps`, which makes the model Bates's. They multiply the
characteristic function by one factor, and widen COS's range by their own margin, since a rare,
wide jump hardly moves the cumulants. With jumps, :math:`\sigma = 0` takes the series too.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, optimize

from qrlab.core.errors import ValidationError
from qrlab.derivatives.black_scholes import black76_implied_volatility, black76_value
from qrlab.derivatives.contracts import (
    ExerciseStyle,
    OptionContract,
    OptionType,
    require_vanilla,
)
from qrlab.derivatives.jumps import PriceJumps
from qrlab.derivatives.market import CashDividends, DividendYield, Market

__all__ = [
    "CALIBRATION_LOWER",
    "CALIBRATION_UPPER",
    "COS_RANGE_CHECK",
    "COS_TERMS",
    "COS_TOLERANCE",
    "COS_WIDTH",
    "MAX_COS_TERMS",
    "MIN_CALIBRATION_QUOTES",
    "SENSITIVITY_STEP",
    "CosValues",
    "HestonCalibration",
    "HestonCumulants",
    "HestonFit",
    "HestonParameters",
    "HestonQuotes",
    "HestonValue",
    "LewisValue",
    "calibrate_heston",
    "heston",
    "heston_characteristic_function",
    "heston_cos",
    "heston_cumulants",
    "heston_exponents",
    "heston_lewis",
    "heston_model_volatility",
    "heston_sensitivities",
    "heston_smile",
    "heston_starts",
]

Array = NDArray[np.float64]
Complex = NDArray[np.complex128]

COS_TERMS = 256
"""The first number of terms of the COS series."""
MAX_COS_TERMS = 2**16
"""The most terms the COS series may take before the value is refused."""
COS_TOLERANCE = 1e-10
"""Two values of the series must differ by less than this, times the forward."""
COS_WIDTH = 12.0
r"""L, the range's half-width in units of :math:`\sqrt{c_2 + \sqrt{c_4}}`."""
COS_RANGE_CHECK = 1.5
"""How much wider the range is when the range's error is measured."""
SENSITIVITY_STEP = 1e-5
"""The step of the central differences of :func:`heston_sensitivities`."""
_LOG1P_SERIES = 1e-3  # below this |z|, ln(1 + z) by its series
_LEWIS_TOLERANCE = 1e-13


def _finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValidationError(f"{name} must be a finite number, got {value}")
    return number


def _positive(value: float, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValidationError(f"{name} must be above zero, got {value}")
    return number


@dataclass(frozen=True)
class HestonParameters:
    """Heston's five parameters, a year.

    ``v0`` today's variance (at least zero), ``kappa`` the speed of mean reversion (above
    zero), ``theta`` the long-run variance (above zero), ``sigma`` the volatility of variance
    (at least zero) and ``rho`` the correlation of the spot and the variance (strictly
    between -1 and 1).
    """

    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float

    def __post_init__(self) -> None:
        """Check each parameter against the model."""
        for name in ("v0", "kappa", "theta", "sigma", "rho"):
            _finite(getattr(self, name), name)
        if self.v0 < 0:
            raise ValidationError(f"v0 must be at least zero, got {self.v0}")
        if self.sigma < 0:
            raise ValidationError(f"sigma must be at least zero, got {self.sigma}")
        _positive(self.kappa, "kappa")
        _positive(self.theta, "theta")
        if not -1.0 < self.rho < 1.0:
            raise ValidationError(f"rho must be strictly between -1 and 1, got {self.rho}")

    @property
    def feller_gap(self) -> float:
        r"""Return :math:`2\kappa\theta - \sigma^2`; below zero, the variance can reach 0."""
        return 2.0 * self.kappa * self.theta - self.sigma**2

    def average_variance(self, time: float) -> float:
        r"""Return :math:`\bar v = \theta + (v_0 - \theta)(1 - e^{-\kappa T})/(\kappa T)`.

        The expected average variance to ``time``: :math:`E\int_0^T v\,dt = \bar vT`.
        """
        t = _positive(time, "time")
        k = self.kappa * t
        return self.theta + (self.v0 - self.theta) * -math.expm1(-k) / k


def _log1p(z: Complex) -> Complex:
    """Return ln(1 + z) on the principal branch, with its digits when z is small."""
    small = np.abs(z) < _LOG1P_SERIES
    series = z * (1 - z * (1 / 2 - z * (1 / 3 - z * (1 / 4 - z * (1 / 5 - z / 6)))))
    return np.where(small, series, np.log(1 + np.where(small, 0, z)))


def heston_exponents(
    u: ArrayLike, time: float, parameters: HestonParameters
) -> tuple[Complex, Complex]:
    r"""Return :math:`C(u)` and :math:`D(u)`, the characteristic function being :math:`e^{C+Dv_0}`.

    Neither depends on ``parameters.v0``: one pair serves every variance at once (21.5).
    """
    t = _positive(time, "time")
    p = parameters
    w = np.asarray(u, dtype=np.complex128)
    s2 = p.sigma * p.sigma
    b = p.kappa - p.rho * p.sigma * 1j * w
    s = 1j * w + w * w
    d = np.sqrt(b * b + s2 * s)
    bd = b + d
    e = np.exp(-d * t)
    q = -s / bd  # (b - d) / sigma^2
    g = s2 * q / bd  # (b - d) / (b + d)
    y = q * -np.expm1(-d * t) / (bd * (1 - g))  # [(1 - g e)/(1 - g) - 1] / sigma^2
    logarithm = _log1p(s2 * y) / s2 if s2 > 0 else y
    c = p.kappa * p.theta * (q * t - 2.0 * logarithm)
    big_d = q * -np.expm1(-d * t) / (1 - g * e)
    return np.asarray(c, dtype=np.complex128), np.asarray(big_d, dtype=np.complex128)


def heston_characteristic_function(
    u: ArrayLike, time: float, parameters: HestonParameters, jumps: PriceJumps | None = None
) -> Complex:
    r"""Return :math:`E[e^{iu\ln(F_T/F_0)}]` under the forward measure, at each ``u``.

    ``u`` may be complex; the little-trap form of the module note, continuous on the
    principal branch, and exact down to :math:`\sigma = 0`. ``jumps`` multiply it by their factor.
    """
    c, big_d = heston_exponents(u, time, parameters)
    phi = np.exp(c + big_d * parameters.v0)
    if jumps is not None:
        phi = phi * jumps.factor(np.asarray(u, dtype=np.complex128), float(time))
    return np.asarray(phi, dtype=np.complex128)


@dataclass(frozen=True)
class HestonCumulants:
    r"""The first, second and fourth cumulants of :math:`\ln(F_T/F_0)`."""

    c1: float
    c2: float
    c4: float


def heston_cumulants(
    time: float, parameters: HestonParameters, jumps: PriceJumps | None = None
) -> HestonCumulants:
    r"""Return the cumulants that set COS's range.

    :math:`c_1 = -\tfrac12\bar vT` exactly; :math:`c_2` and :math:`c_4` by five-point
    differences of :math:`\ln\phi` at zero, with a step of :math:`0.01/\sqrt{\bar vT}`.
    They only set a range, whose error is measured. :math:`c_4` is floored at zero, which
    only narrows the range; at :math:`\sigma = 0` they are :math:`\bar vT` and 0 exactly.
    ``jumps`` add their own, exactly.
    """
    if jumps is not None:
        diffusion, extra = heston_cumulants(time, parameters), jumps.cumulants(time)
        return HestonCumulants(diffusion.c1 + extra[0], diffusion.c2 + extra[1],
                               diffusion.c4 + extra[2])  # fmt: skip
    total = parameters.average_variance(time) * time
    c1 = -0.5 * total
    if parameters.sigma == 0:
        return HestonCumulants(c1, total, 0.0)
    h = 0.01 / math.sqrt(total)
    f = np.log(heston_characteristic_function(h * np.arange(-2.0, 3.0), time, parameters))
    second = (-f[4] + 16 * f[3] - 30 * f[2] + 16 * f[1] - f[0]) / (12 * h * h)
    fourth = (f[0] - 4 * f[1] + 6 * f[2] - 4 * f[3] + f[4]) / h**4
    return HestonCumulants(c1, float(-second.real), max(float(fourth.real), 0.0))


@dataclass(frozen=True)
class CosValues:
    r"""COS values at each strike, their Greeks in the forward, and their numerical errors.

    ``delta`` and ``gamma`` are with respect to the forward. ``terms`` is the number of terms
    used (0 at :math:`\sigma = 0`, in closed form), ``series_error`` the change on the last
    doubling, ``range_error`` the change on a wider range, and ``half_width`` the range's
    :math:`H`.
    """

    price: Array
    delta: Array
    gamma: Array
    terms: int
    series_error: Array
    range_error: Array
    half_width: float


@dataclass(frozen=True)
class _Series:
    price: Array
    delta: Array
    gamma: Array


def _strikes(values: ArrayLike) -> Array:
    strikes = np.atleast_1d(np.asarray(values, dtype=float))
    if strikes.ndim != 1 or strikes.size == 0:
        raise ValidationError("give at least one strike, in a flat list")
    if not (np.all(np.isfinite(strikes)) and np.all(strikes > 0)):
        raise ValidationError(f"strikes must be above zero, got {strikes.tolist()}")
    return strikes


def _series(
    option_type: OptionType,
    *,
    forward: float,
    strikes: Array,
    time: float,
    discount: float,
    parameters: HestonParameters,
    lower: Array,
    length: float,
    terms: int,
    jumps: PriceJumps | None = None,
) -> _Series:
    """Return the COS values with ``terms`` terms on ``[lower, lower + length]`` per strike."""
    x = np.log(forward / strikes)
    k = np.arange(terms)
    u = k * math.pi / length
    phi = heston_characteristic_function(u, time, parameters, jumps)
    shift = np.exp(1j * np.outer(x - lower, u))  # e^{iu(x - a)}, strikes by terms
    a = lower[:, None]
    end = np.minimum(0.0, lower + length)[:, None]  # the put pays on y < 0
    span = end - a
    cos_d, sin_d = np.cos(u * span), np.sin(u * span)
    chi = (cos_d * np.exp(end) - np.exp(a) + u * sin_d * np.exp(end)) / (1.0 + u * u)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(k == 0, span, sin_d / np.where(k == 0, 1.0, u))
    coefficients = 2.0 / length * strikes[:, None] * (psi - chi)
    coefficients = np.where(span > 0, coefficients, 0.0)
    coefficients[:, 0] *= 0.5  # the series' first term is halved
    terms_at = phi * shift * coefficients
    put = discount * np.real(terms_at).sum(axis=1)
    dx = discount * np.real(terms_at * (1j * u)).sum(axis=1)
    dxx = discount * np.real(terms_at * (1j * u) ** 2).sum(axis=1)
    delta = dx / forward
    gamma = (dxx - dx) / forward**2
    if option_type is OptionType.CALL:
        return _Series(put + discount * (forward - strikes), delta + discount, gamma)
    return _Series(put, delta, gamma)


def _adaptive(
    option_type: OptionType,
    *,
    forward: float,
    strikes: Array,
    time: float,
    discount: float,
    parameters: HestonParameters,
    half_width: float,
    tolerance: float,
    jumps: PriceJumps | None = None,
) -> tuple[_Series, int, Array]:
    """Return the series doubled until it settles, its terms, and the last change."""
    c1 = heston_cumulants(time, parameters, jumps).c1
    lower = np.log(forward / strikes) + c1 - half_width

    def series(terms: int) -> _Series:
        return _series(option_type, forward=forward, strikes=strikes, time=time,
                       discount=discount, parameters=parameters, lower=lower,
                       length=2.0 * half_width, terms=terms, jumps=jumps)  # fmt: skip

    terms, last = COS_TERMS, series(COS_TERMS)
    while True:
        terms *= 2
        current = series(terms)
        change = np.abs(current.price - last.price)
        if float(np.max(change)) <= tolerance * forward:
            return current, terms, change
        if terms >= MAX_COS_TERMS:
            worst = float(strikes[int(np.argmax(change))])
            raise ValidationError(
                f"the COS series has not converged by {MAX_COS_TERMS} terms: at the strike "
                f"{worst:g} two values still differ by {float(np.max(change)):.3g}"
            )
        last = current


def _half_width(
    time: float, parameters: HestonParameters, width: float, jumps: PriceJumps | None = None
) -> float:
    c = heston_cumulants(time, parameters, jumps)
    half = width * math.sqrt(c.c2 + math.sqrt(c.c4))
    return half if jumps is None else half + jumps.margin


def heston_cos(
    option_type: OptionType,
    *,
    forward: float,
    strikes: ArrayLike,
    time: float,
    discount: float,
    parameters: HestonParameters,
    tolerance: float = COS_TOLERANCE,
    width: float = COS_WIDTH,
    jumps: PriceJumps | None = None,
) -> CosValues:
    r"""Return Heston's values of European options at each strike, by the COS method.

    ``forward`` and ``discount`` are :math:`F(T)` and :math:`D(T)`, so any rates and
    dividend yield are allowed; see the module note for the range, the series and their
    errors. At :math:`\sigma = 0` and without ``jumps`` the values are Black-76's at
    :math:`\bar v`, exactly.
    """
    f = _positive(forward, "forward")
    k = _strikes(strikes)
    t = _positive(time, "time")
    d = _positive(discount, "discount")
    tol = _positive(tolerance, "tolerance")
    span = _positive(width, "width")
    if parameters.sigma == 0 and jumps is None:
        volatility = math.sqrt(parameters.average_variance(t))
        black = [black76_value(option_type, forward=f, strike=float(strike), time=t,
                               rate=-math.log(d) / t, volatility=volatility)
                 for strike in k]  # fmt: skip
        zero = np.zeros(k.size)
        return CosValues(price=np.array([b.price for b in black]),
                         delta=np.array([b.delta for b in black]),
                         gamma=np.array([b.gamma for b in black]), terms=0,
                         series_error=zero, range_error=zero, half_width=0.0)  # fmt: skip
    inputs = {"forward": f, "strikes": k, "time": t, "discount": d, "parameters": parameters,
              "tolerance": tol, "jumps": jumps}  # fmt: skip
    half = _half_width(t, parameters, span, jumps)
    value, terms, change = _adaptive(option_type, half_width=half, **inputs)  # type: ignore[arg-type]
    wide, _, _ = _adaptive(option_type, half_width=COS_RANGE_CHECK * half, **inputs)  # type: ignore[arg-type]
    return CosValues(price=value.price, delta=value.delta, gamma=value.gamma, terms=terms,
                     series_error=change, range_error=np.abs(wide.price - value.price),
                     half_width=half)  # fmt: skip


@dataclass(frozen=True)
class LewisValue:
    """A value by Lewis's integral and quadrature's own estimate of its error."""

    price: float
    error: float


def heston_lewis(
    option_type: OptionType,
    *,
    forward: float,
    strike: float,
    time: float,
    discount: float,
    parameters: HestonParameters,
    jumps: PriceJumps | None = None,
) -> LewisValue:
    r"""Return Heston's value of a European option by Lewis's integral (the module note).

    The integral is :func:`scipy.integrate.quad`'s on :math:`[0, \infty)`; a put follows by
    put-call parity. A quadrature that reports trouble is refused with its message.
    """
    f = _positive(forward, "forward")
    k = _positive(strike, "strike")
    t = _positive(time, "time")
    d = _positive(discount, "discount")
    log_moneyness = math.log(f / k)

    def integrand(u: float) -> float:
        value = heston_characteristic_function(np.array([u - 0.5j]), t, parameters, jumps)[0]
        return float((np.exp(1j * u * log_moneyness) * value).real / (u * u + 0.25))

    result = integrate.quad(integrand, 0.0, math.inf, limit=2000, epsabs=_LEWIS_TOLERANCE,
                            epsrel=_LEWIS_TOLERANCE, full_output=1)  # fmt: skip
    if len(result) > 3:
        raise ValidationError(f"Lewis's integral did not settle: {result[3]}")
    scale = math.sqrt(f * k) / math.pi
    call = d * (f - scale * float(result[0]))
    price = call if option_type is OptionType.CALL else call - d * (f - k)
    return LewisValue(price=price, error=d * scale * float(result[1]))


@dataclass(frozen=True)
class HestonValue:
    """A contract's Heston value by COS, its Greeks in the spot, and Lewis's check.

    ``delta`` and ``gamma`` are per unit of the spot; ``forward``, ``discount`` and ``time``
    are those of the expiry; ``terms``, ``series_error`` and ``range_error`` are COS's (see
    :class:`CosValues`); ``lewis`` and ``lewis_error`` the second route's value and its
    quadrature error.
    """

    price: float
    delta: float
    gamma: float
    forward: float
    discount: float
    time: float
    terms: int
    series_error: float
    range_error: float
    lewis: float
    lewis_error: float

    @property
    def difference(self) -> float:
        """Return COS's value minus Lewis's."""
        return self.price - self.lewis


@dataclass(frozen=True)
class _Carry:
    time: float
    forward: float
    discount: float


def _carry(contract: OptionContract, market: Market) -> _Carry:
    require_vanilla(contract, "heston")
    if contract.barrier is not None:
        raise ValidationError(
            "a barrier under Heston is valued on paths (note 17.6, step 17.6b), not by the "
            "characteristic function"
        )
    if contract.style is ExerciseStyle.AMERICAN:
        raise ValidationError(
            "the characteristic function values European options: American exercise under Heston "
            "is valued on a grid (heston_pde_value) or on paths (heston_least_squares)"
        )
    if isinstance(market.dividends, CashDividends):
        raise ValidationError(
            "cash dividends are refused under Heston: give a dividend yield, so that the "
            "forward is S e^(-qT) / D(T)"
        )
    t = market.time_to(contract.expiry)
    if t <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {market.valuation_date}"
        )
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
    discount = market.rates.discount(t)
    return _Carry(t, market.spot * math.exp(-q * t) / discount, discount)


def heston(
    contract: OptionContract,
    market: Market,
    parameters: HestonParameters,
    jumps: PriceJumps | None = None,
) -> HestonValue:
    """Return Heston's value of a European ``contract`` by COS, checked by Lewis's integral.

    The market's rates and dividend yield give the forward and the discount factor at
    expiry; its Black-Scholes volatility is not used. With ``jumps`` the model is Bates's.
    Barriers, American exercise, exotic payoffs and cash dividends are refused.
    """
    c = _carry(contract, market)
    cos = heston_cos(contract.option_type, forward=c.forward, strikes=[contract.strike],
                     time=c.time, discount=c.discount, parameters=parameters,
                     jumps=jumps)  # fmt: skip
    check = heston_lewis(contract.option_type, forward=c.forward, strike=contract.strike,
                         time=c.time, discount=c.discount, parameters=parameters,
                         jumps=jumps)  # fmt: skip
    ratio = c.forward / market.spot  # dF/dS
    return HestonValue(
        price=float(cos.price[0]), delta=float(cos.delta[0]) * ratio,
        gamma=float(cos.gamma[0]) * ratio**2, forward=c.forward, discount=c.discount,
        time=c.time, terms=cos.terms, series_error=float(cos.series_error[0]),
        range_error=float(cos.range_error[0]), lewis=check.price, lewis_error=check.error,
    )  # fmt: skip


def _allowed(x: float, low: float, inclusive: bool, high: float) -> bool:
    return (x >= low if inclusive else x > low) and x < high


def _difference(value: Callable[[float], float], at: float, low: float, inclusive: bool,
                high: float = math.inf) -> float:  # fmt: skip
    """Return a derivative by central differences, or one-sided ones of second order.

    A step that would leave the model (below ``low``, or at ``high``) is not taken: the
    difference is then one-sided, forward or backward, still of second order.
    """
    h = SENSITIVITY_STEP
    if _allowed(at - h, low, inclusive, high) and _allowed(at + h, low, inclusive, high):
        return (value(at + h) - value(at - h)) / (2 * h)
    if _allowed(at + 2 * h, low, inclusive, high):
        return (-3.0 * value(at) + 4.0 * value(at + h) - value(at + 2 * h)) / (2 * h)
    return (3.0 * value(at) - 4.0 * value(at - h) + value(at - 2 * h)) / (2 * h)


_BOUNDS = {  # the lowest value each parameter may take, whether it may take it, and the highest
    "v0": (0.0, True, math.inf),
    "kappa": (0.0, False, math.inf),
    "theta": (0.0, False, math.inf),
    "sigma": (0.0, True, math.inf),
    "rho": (-1.0, False, 1.0),
}
_JUMP_BOUNDS = {
    "intensity": (0.0, True, math.inf),
    "average": (-1.0, False, math.inf),
    "volatility": (0.0, True, math.inf),
}


def heston_sensitivities(
    contract: OptionContract,
    market: Market,
    parameters: HestonParameters,
    jumps: PriceJumps | None = None,
) -> dict[str, float]:
    r"""Return the value's derivatives in each parameter and in the rates, by differences.

    Labelled as finite differences: steps of :data:`SENSITIVITY_STEP`, central, or one-sided
    of second order where a step would leave the model (:math:`v_0` or :math:`\sigma` at
    zero, :math:`\rho` near :math:`\pm 1`). ``rate`` is a parallel shift of the zero rates.
    Every value uses the base's COS terms and range, so the differences see a smooth
    function, not the series' own steps. With ``jumps``, their three parameters follow, as
    ``jump_intensity``, ``jump_average`` and ``jump_volatility``.
    """
    c = _carry(contract, market)
    strikes = np.array([contract.strike])
    half = _half_width(c.time, parameters, COS_WIDTH, jumps)
    _, terms, _ = _adaptive(contract.option_type, forward=c.forward, strikes=strikes,
                            time=c.time, discount=c.discount, parameters=parameters,
                            half_width=half, tolerance=COS_TOLERANCE, jumps=jumps)  # fmt: skip
    lower = np.log(c.forward / strikes) + heston_cumulants(c.time, parameters, jumps).c1 - half

    def price(p: HestonParameters, forward: float, discount: float,
              j: PriceJumps | None = jumps) -> float:  # fmt: skip
        series = _series(contract.option_type, forward=forward, strikes=strikes, time=c.time,
                         discount=discount, parameters=p, lower=lower, length=2.0 * half,
                         terms=terms, jumps=j)  # fmt: skip
        return float(series.price[0])

    out: dict[str, float] = {}
    for name, (low, inclusive, high) in _BOUNDS.items():

        def moved(x: float, name: str = name) -> float:
            return price(replace(parameters, **{name: x}), c.forward, c.discount)

        out[name] = _difference(moved, getattr(parameters, name), low, inclusive, high)

    def shifted(shift: float) -> float:
        discount = market.rates.shifted(shift).discount(c.time)
        return price(parameters, c.forward * c.discount / discount, discount)

    out["rate"] = _difference(shifted, 0.0, -math.inf, True)
    if jumps is None:
        return out
    for name, (low, inclusive, high) in _JUMP_BOUNDS.items():

        def jumped(x: float, name: str = name, base: PriceJumps = jumps) -> float:
            return price(parameters, c.forward, c.discount, replace(base, **{name: x}))

        out[f"jump_{name}"] = _difference(jumped, getattr(jumps, name), low, inclusive, high)
    return out


_SMALLEST_READ = 1e-10
"""The least undiscounted value, as a share of the forward, whose volatility is read: COS's
rounding reaches 1e-13, and below this it would show in the volatility (21.3)."""


def heston_smile(
    *,
    forward: float,
    strikes: ArrayLike,
    time: float,
    discount: float,
    parameters: HestonParameters,
    jumps: PriceJumps | None = None,
) -> Array:
    """Return the Black-76 implied volatility of Heston's value at each strike.

    Each strike is valued out of the money (a put below the forward, a call at or above),
    where the value carries the most digits. NaN where no volatility gives the value: a
    value at or beyond Black's bounds, to rounding, far from the money. NaN also where the
    undiscounted value is below 1e-10 of the forward: its volatility would be rounding.
    """
    f = _positive(forward, "forward")
    k = _strikes(strikes)
    out = np.full(k.size, np.nan)
    for option_type, chosen in ((OptionType.PUT, k < f), (OptionType.CALL, k >= f)):
        if not np.any(chosen):
            continue
        values = heston_cos(option_type, forward=f, strikes=k[chosen], time=time,
                            discount=discount, parameters=parameters,
                            jumps=jumps).price  # fmt: skip
        for index, strike, value in zip(np.flatnonzero(chosen), k[chosen], values, strict=True):
            if value < _SMALLEST_READ * f * discount:
                continue
            try:
                out[index] = black76_implied_volatility(float(value), option_type, forward=f,
                                                        strike=float(strike), time=time,
                                                        discount=discount)  # fmt: skip
            except ValidationError:
                out[index] = math.nan
    return out


# Calibration (17.6c) ---------------------------------------------------------------------------

CALIBRATION_LOWER = HestonParameters(v0=1e-4, kappa=0.01, theta=1e-4, sigma=0.01, rho=-0.999)
"""The lowest value calibration lets each parameter take."""
CALIBRATION_UPPER = HestonParameters(v0=1.0, kappa=20.0, theta=1.0, sigma=5.0, rho=0.999)
"""The highest value calibration lets each parameter take."""
MIN_CALIBRATION_QUOTES = 5
"""The fewest quotes calibration accepts: Heston has five parameters."""
_NAMES = ("v0", "kappa", "theta", "sigma", "rho")
_START_GRID = (  # kappa, sigma, rho, v0 and theta as multiples of the quotes' mean variance
    (1.0, 0.5, -0.5, 1.0, 1.0),
    (4.0, 1.0, -0.8, 1.0, 1.0),
    (0.5, 0.3, -0.2, 0.5, 2.0),
    (2.0, 0.8, -0.3, 2.0, 0.5),
    (8.0, 1.5, -0.9, 1.0, 1.0),
    (1.5, 0.2, 0.0, 1.0, 1.0),
    (3.0, 2.0, -0.6, 0.5, 1.5),
    (0.2, 0.6, -0.7, 1.5, 1.0),
)
_LEAST_SQUARES_TOLERANCE = 1e-12


def _vector(parameters: HestonParameters) -> Array:
    return np.array([getattr(parameters, name) for name in _NAMES])


def _parameters(x: Array) -> HestonParameters:
    return HestonParameters(**{name: float(value) for name, value in zip(_NAMES, x, strict=True)})


@dataclass(frozen=True)
class HestonQuotes:
    """Quotes to calibrate Heston to: one implied volatility per strike and expiry.

    Each quote has its ``time`` to expiry in years, its expiry's ``forward`` and ``discount``
    factor, its ``strike`` and its Black-76 implied ``volatility``. They are checked when
    built: at least :data:`MIN_CALIBRATION_QUOTES` quotes over at least two expiries, since
    with one expiry the speed of mean reversion and the long-run variance trade off almost
    exactly.
    """

    time: Array
    forward: Array
    discount: Array
    strike: Array
    volatility: Array

    def __post_init__(self) -> None:
        """Check the quotes and store them as arrays."""
        columns = {}
        for name in ("time", "forward", "discount", "strike", "volatility"):
            column = np.atleast_1d(np.asarray(getattr(self, name), dtype=float))
            if column.ndim != 1:
                raise ValidationError(f"quotes: {name} must be a flat list")
            if not (np.all(np.isfinite(column)) and np.all(column > 0)):
                raise ValidationError(f"quotes: every {name} must be above zero")
            columns[name] = column
            object.__setattr__(self, name, column)
        if len({c.size for c in columns.values()}) != 1:
            raise ValidationError("quotes: give one time, forward, discount, strike and volatility "
                                  "per quote")  # fmt: skip
        if columns["time"].size < MIN_CALIBRATION_QUOTES:
            raise ValidationError(
                f"calibration needs at least {MIN_CALIBRATION_QUOTES} quotes (Heston has five "
                f"parameters), got {columns['time'].size}"
            )
        if np.unique(columns["time"]).size < 2:
            raise ValidationError(
                "calibration needs quotes at two expiries at least: with one, the speed of mean "
                "reversion and the long-run variance trade off almost exactly"
            )

    def __len__(self) -> int:
        """Return the number of quotes."""
        return int(self.time.size)


def heston_starts(count: int, variance: float) -> tuple[HestonParameters, ...]:
    """Return the first ``count`` starts of calibration's fixed grid.

    The grid fixes the speed of mean reversion, the volatility of variance and the
    correlation; today's and the long-run variance are multiples of ``variance``, the quotes'
    mean implied variance, held within :data:`CALIBRATION_LOWER` and
    :data:`CALIBRATION_UPPER`. So the starts, and the calibration, are deterministic.
    """
    if type(count) is not int or not 1 <= count <= len(_START_GRID):
        raise ValidationError(f"starts must be a whole number from 1 to {len(_START_GRID)}, got "
                              f"{count}")  # fmt: skip
    level = _positive(variance, "variance")
    low, high = CALIBRATION_LOWER, CALIBRATION_UPPER
    return tuple(
        HestonParameters(v0=min(max(a * level, low.v0), high.v0), kappa=kappa,
                         theta=min(max(b * level, low.theta), high.theta), sigma=sigma, rho=rho)
        for kappa, sigma, rho, a, b in _START_GRID[:count]
    )  # fmt: skip


def heston_model_volatility(quotes: HestonQuotes, parameters: HestonParameters) -> Array:
    """Return Heston's Black-76 implied volatility at each quote.

    Each quote is valued out of the money by COS's series, converged as :func:`heston_cos`'s
    is (the range's own error is not measured here). A value at or below Black's lower bound,
    to rounding, has the volatility 0, its limit.
    """
    out = np.zeros(len(quotes))
    keys = np.stack([quotes.time, quotes.forward, quotes.discount], axis=1)
    for key in np.unique(keys, axis=0):
        t, f, d = (float(x) for x in key)
        at = np.flatnonzero(np.all(keys == key, axis=1))
        strikes = quotes.strike[at]
        half = _half_width(t, parameters, COS_WIDTH)
        for option_type, chosen in ((OptionType.PUT, strikes < f), (OptionType.CALL, strikes >= f)):
            if not np.any(chosen):
                continue
            series, _, _ = _adaptive(option_type, forward=f, strikes=strikes[chosen], time=t,
                                     discount=d, parameters=parameters, half_width=half,
                                     tolerance=COS_TOLERANCE)  # fmt: skip
            for index, strike, value in zip(at[chosen], strikes[chosen], series.price,
                                            strict=True):  # fmt: skip
                try:
                    out[index] = black76_implied_volatility(float(value), option_type, forward=f,
                                                            strike=float(strike), time=t,
                                                            discount=d)  # fmt: skip
                except ValidationError:
                    out[index] = 0.0
    return out


@dataclass(frozen=True)
class HestonFit:
    """One start's calibration: where it began, where it ended and how well it fits.

    ``errors`` are the model's implied volatilities less the quotes', in volatility (0.01 is
    one point), ``rmse`` their root mean square, ``evaluations`` the model's evaluations and
    ``message`` the optimiser's own account of why it stopped.
    """

    start: HestonParameters
    parameters: HestonParameters
    errors: Array
    rmse: float
    evaluations: int
    message: str


@dataclass(frozen=True)
class HestonCalibration:
    r"""Heston calibrated to quotes from several starts, and how firmly the quotes fix it.

    ``parameters`` are the best fit's, the lowest root mean square error over ``fits`` (the
    first start's on a tie); ``model_volatility`` and ``errors`` are its implied volatilities
    and their differences from the quotes. ``condition_number`` is that of
    :math:`J^\top J` at the best fit, :math:`J` the Jacobian of the errors in the parameters
    as given: a large number means some combination of parameters barely moves the fit.
    """

    parameters: HestonParameters
    model_volatility: Array
    errors: Array
    rmse: float
    largest_error: float
    condition_number: float
    fits: tuple[HestonFit, ...]


def _within(start: HestonParameters) -> None:
    for name in _NAMES:
        value = getattr(start, name)
        low, high = getattr(CALIBRATION_LOWER, name), getattr(CALIBRATION_UPPER, name)
        if not low <= value <= high:
            raise ValidationError(f"a start's {name} of {value:g} is outside calibration's bounds, "
                                  f"[{low:g}, {high:g}]")  # fmt: skip


def calibrate_heston(
    quotes: HestonQuotes, starts: tuple[HestonParameters, ...]
) -> HestonCalibration:
    """Return Heston calibrated to ``quotes``' implied volatilities, from each start.

    The loss is the sum of squared differences of the model's implied volatility
    (:func:`heston_model_volatility`) from each quote's, with equal weights, minimised by
    :func:`scipy.optimize.least_squares` (trust-region reflective) within
    :data:`CALIBRATION_LOWER` and :data:`CALIBRATION_UPPER`. The Feller condition is not
    imposed. Every start's end is returned, so that starts reaching the same loss at
    different parameters show what the quotes do not pin down. A start outside the bounds is
    refused.
    """
    if not starts:
        raise ValidationError("give at least one start")
    for start in starts:
        _within(start)
    lower, upper = _vector(CALIBRATION_LOWER), _vector(CALIBRATION_UPPER)

    def errors(x: Array) -> Array:
        return heston_model_volatility(quotes, _parameters(x)) - quotes.volatility

    fits, jacobians = [], []
    for start in starts:
        result = optimize.least_squares(errors, _vector(start), bounds=(lower, upper),
                                        method="trf", x_scale="jac",
                                        xtol=_LEAST_SQUARES_TOLERANCE,
                                        ftol=_LEAST_SQUARES_TOLERANCE,
                                        gtol=_LEAST_SQUARES_TOLERANCE)  # fmt: skip
        found = np.asarray(result.fun, dtype=float)
        fits.append(HestonFit(start=start, parameters=_parameters(result.x), errors=found,
                              rmse=float(np.sqrt(np.mean(found**2))), evaluations=int(result.nfev),
                              message=str(result.message)))  # fmt: skip
        jacobians.append(np.asarray(result.jac, dtype=float))
    best = int(np.argmin([fit.rmse for fit in fits]))
    fit, jacobian = fits[best], jacobians[best]
    return HestonCalibration(
        parameters=fit.parameters, model_volatility=quotes.volatility + fit.errors,
        errors=fit.errors, rmse=fit.rmse, largest_error=float(np.max(np.abs(fit.errors))),
        condition_number=float(np.linalg.cond(jacobian.T @ jacobian)), fits=tuple(fits),
    )  # fmt: skip
