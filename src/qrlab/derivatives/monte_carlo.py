r"""Monte Carlo done properly (design note 17.3, step 17.3a).

A Monte Carlo value is an estimate, so every number here comes with its standard error:

- **numbers** are kept apart from paths. Pseudo-random normals come from a seeded
  :class:`numpy.random.Generator`; Sobol points are scrambled (SciPy's linear matrix
  scrambling with a digital shift), centred in their dyadic cell (so none is 0 or 1) and
  mapped to normals by the inverse normal CDF. A Sobol run is **randomised QMC**: R
  independent scramblings, whose spread gives the standard error (Student-t, R - 1 degrees
  of freedom). One scrambling alone has no error estimate;
- **paths** of geometric Brownian motion follow the exact scheme on any time grid,

  .. math::

      S(t_{i+1}) = S(t_i)\exp\big(\ln\tfrac{D(t_i)}{D(t_{i+1})} - q\Delta t_i
      - \tfrac12\sigma^2\Delta t_i + \sigma\,\Delta W_i\big),

  with the curve's own forward over each step, cash dividends by the escrowed model of 17.1,
  and the Brownian motion built in time order or by the **Brownian bridge** (the path's end
  first, then midpoints), which puts most of the variance on Sobol's first coordinates;
- **estimators**: the plain mean; **antithetic** pairs (Z, -Z), whose standard error is taken
  on the pair averages, since the two halves of a pair are not independent; a **control
  variate** with a known mean, its coefficient estimated on the same paths (a bias of order
  1/n, as Glasserman 2004, section 4.1, says); and both together;
- **Greeks on the same paths** (Broadie and Glasserman 1996): pathwise delta, vega, theta
  and rho, gamma by the mixed estimator (the likelihood ratio applied to the pathwise delta),
  and the likelihood-ratio delta, gamma and vega beside them.

Each estimate's ``variance_ratio`` is the plain estimator's variance at the same number of
paths over its own: how many times fewer paths it needs, measured on the run. A pair counts as
two paths; R scramblings of n points as R n.

The rate of a European option is the curve's zero rate at expiry, exactly the curve's drift
over one step; theta holds the zero rates fixed and rho is a parallel shift of the curve, as
:func:`qrlab.derivatives.black_scholes` does, escrowed dividends included.
"""

from __future__ import annotations

import math
import zlib
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Literal

import numpy as np
from scipy.special import ndtri
from scipy.stats import norm, qmc
from scipy.stats import t as student_t

from qrlab.core.errors import QrlabError, ValidationError
from qrlab.derivatives.contracts import (
    ExerciseStyle,
    OptionContract,
    OptionType,
    require_vanilla,
)
from qrlab.derivatives.market import DividendYield, Market

__all__ = [
    "MAX_CELLS",
    "MIN_PATHS",
    "MIN_REPLICATIONS",
    "Estimate",
    "Generator",
    "MonteCarloValue",
    "brownian_paths",
    "check_settings",
    "contract_seed",
    "control_variate",
    "european_estimators",
    "gbm_paths",
    "monte_carlo_value",
    "pseudo_normals",
    "sample_estimate",
    "sobol_normals",
]

Generator = Literal["pseudo", "sobol"]
MIN_PATHS = 1_024
"""Fewer paths are refused: the convergence table starts here (17.3b)."""
MIN_REPLICATIONS = 8
"""Sobol needs at least this many scramblings for its standard error."""
MAX_CELLS = 2**23
"""At most this many normals in one value (paths x steps x replications), refused before any
is drawn."""
_SOBOL_BITS = 30  # SciPy's default resolution: points are k / 2**30
_SOBOL_START = (
    (0.0, 0.5, 0.75, 0.25, 0.375, 0.875, 0.625, 0.125),
    (0.0, 0.5, 0.25, 0.75, 0.375, 0.875, 0.125, 0.625),
    (0.0, 0.5, 0.25, 0.75, 0.625, 0.125, 0.875, 0.375),
)
"""The first eight unscrambled Sobol points on three axes (Joe and Kuo's numbers, by hand)."""
Cash = Sequence[tuple[float, float]]


@dataclass(frozen=True)
class Estimate:
    """A Monte Carlo estimate and its standard error.

    ``estimator`` is ``mean`` (a price), ``pathwise``, ``mixed``, ``likelihood_ratio`` or
    ``bump`` (central differences on common random numbers, 17.4b).
    ``degrees_of_freedom`` is ``None`` for a normal interval (pseudo-random numbers) and
    R - 1 for R scramblings of Sobol points. ``variance_ratio`` is the plain estimator's
    variance at the same paths over this one's (NaN when there is no variance at all).
    """

    value: float
    standard_error: float
    estimator: str
    degrees_of_freedom: int | None
    variance_ratio: float

    def quantile(self, level: float) -> float:
        """Return the two-sided ``level`` interval's half-width in standard errors."""
        if not 0 < level < 1:
            raise ValidationError(f"the interval's level must be between 0 and 1, got {level}")
        tail = 0.5 + level / 2
        if self.degrees_of_freedom is None:
            return float(norm.ppf(tail))
        return float(student_t.ppf(tail, self.degrees_of_freedom))

    def interval(self, level: float) -> tuple[float, float]:
        """Return the two-sided ``level`` interval around the estimate."""
        half = self.quantile(level) * self.standard_error
        return self.value - half, self.value + half

    def covers(self, value: float, level: float) -> bool:
        """Return whether ``value`` lies in the estimate's ``level`` interval."""
        low, high = self.interval(level)
        return low <= value <= high


@dataclass(frozen=True)
class MonteCarloValue:
    """A dated European contract's Monte Carlo value and Greeks, each with its error.

    The Greeks are the pathwise estimators (gamma the mixed one), per year and per 1.00 of
    volatility and rate as in :class:`qrlab.derivatives.OptionValue`; ``likelihood_ratio``
    holds the likelihood-ratio delta, gamma and vega on the same paths.
    ``control_correlation`` is the price's correlation with its control (the mean over
    scramblings), ``None`` without a control.
    """

    price: Estimate
    delta: Estimate
    gamma: Estimate
    vega: Estimate
    theta: Estimate
    rho: Estimate
    likelihood_ratio: Mapping[str, Estimate]
    time: float
    paths: int
    generator: Generator
    antithetic: bool
    control_variate: bool
    replications: int | None
    days_per_year: int
    control_correlation: float | None = field(default=None)


# Numbers ------------------------------------------------------------------------------------


def _cells(paths: int, dimensions: int, replications: int = 1) -> None:
    cells = paths * dimensions * replications
    if cells > MAX_CELLS:
        raise ValidationError(
            f"{paths} paths x {dimensions} steps x {replications} replications is {cells} "
            f"numbers, above the limit of {MAX_CELLS}"
        )


def contract_seed(seed: int, name: str) -> np.random.SeedSequence:
    """Return a contract's stream: the run's ``seed`` and the CRC-32 of the contract's name.

    A contract's numbers then depend on its name, not its position: adding or reordering
    contracts changes no other contract's value.
    """
    return np.random.SeedSequence([_seed(seed), zlib.crc32(name.encode("utf-8"))])


def _seed(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValidationError(f"a seed must be a non-negative integer, got {seed!r}")
    return seed


def pseudo_normals(rng: np.random.Generator, paths: int, dimensions: int) -> np.ndarray:
    """Return ``paths`` x ``dimensions`` standard normals from ``rng``."""
    _cells(paths, dimensions)
    return np.asarray(rng.standard_normal((paths, dimensions)), dtype=float)


@cache
def _check_sobol_table() -> None:
    """Refuse to go on when SciPy cannot read its table of Sobol direction numbers.

    SciPy then prints a warning and returns points that are all zero: wrong prices with no
    error. It happened in a packaged program that lacked the file. Checked once per process.
    """
    start = qmc.Sobol(d=len(_SOBOL_START), scramble=False).random_base2(3)
    if not np.array_equal(start, np.transpose(_SOBOL_START)):
        raise QrlabError("SciPy's table of Sobol points is missing or damaged: reinstall")


def sobol_normals(rng: np.random.Generator, points: int, dimensions: int) -> np.ndarray:
    """Return one scrambling of ``points`` Sobol points as standard normals.

    ``points`` must be a power of two, the size at which Sobol's points are balanced. Each
    point is moved to the centre of its cell of width 2**-30, so none is 0 or 1.
    """
    if points < 1 or points & (points - 1):
        raise ValidationError(f"Sobol points must be a power of two, got {points}")
    _cells(points, dimensions)
    _check_sobol_table()
    engine = qmc.Sobol(d=dimensions, scramble=True, bits=_SOBOL_BITS, rng=rng)
    uniform = engine.random_base2(int(math.log2(points))) + 2.0 ** -(_SOBOL_BITS + 1)
    return np.asarray(ndtri(uniform), dtype=float)


# Paths --------------------------------------------------------------------------------------


def _times(times: np.ndarray) -> np.ndarray:
    grid = np.asarray(times, dtype=float)
    if grid.ndim != 1 or grid.size == 0:
        raise ValidationError("a time grid needs at least one time")
    if grid[0] <= 0:
        raise ValidationError("a path's times must be after the valuation (above zero)")
    if np.any(np.diff(grid) <= 0):
        raise ValidationError("a path's times must be strictly increasing")
    return grid


def brownian_paths(times: np.ndarray, normals: np.ndarray, *, bridge: bool) -> np.ndarray:
    """Return a Brownian motion at ``times``, one row per row of ``normals``.

    With ``bridge``, the first normal builds the last time, the next ones the midpoints of
    the intervals left, coarsest first (the Brownian bridge); otherwise the increments are in
    time order. Both give the covariance min(s, t).
    """
    grid = _times(times)
    z = np.asarray(normals, dtype=float)
    if z.ndim != 2 or z.shape[1] != grid.size:
        raise ValidationError(
            f"a path needs one normal per time: {grid.size} times, normals of shape {z.shape}"
        )
    if not bridge:
        steps = np.sqrt(np.diff(grid, prepend=0.0))
        return np.asarray(np.cumsum(z * steps, axis=1), dtype=float)
    last = grid.size - 1
    w = np.empty_like(z)
    w[:, last] = math.sqrt(grid[last]) * z[:, 0]
    column = 1
    pending: deque[tuple[int, int]] = deque([(-1, last)])  # (known left, known right); -1: 0
    while pending:
        left, right = pending.popleft()
        if right - left < 2:
            continue
        mid = left + (right - left) // 2
        t_left = 0.0 if left < 0 else float(grid[left])
        w_left = 0.0 if left < 0 else w[:, left]
        t_mid, t_right = float(grid[mid]), float(grid[right])
        span = t_right - t_left
        mean = ((t_right - t_mid) * w_left + (t_mid - t_left) * w[:, right]) / span
        w[:, mid] = mean + math.sqrt((t_mid - t_left) * (t_right - t_mid) / span) * z[:, column]
        column += 1
        pending.extend(((left, mid), (mid, right)))
    return w


def gbm_paths(
    *,
    spot: float,
    times: np.ndarray,
    discount: Callable[[float], float],
    dividend_yield: float,
    volatility: float,
    normals: np.ndarray,
    bridge: bool,
    cash: Cash = (),
) -> np.ndarray:
    """Return geometric Brownian motion paths at ``times`` by the exact scheme.

    Parameters
    ----------
    spot
        The price today, dividends included.
    times
        Years after the valuation, strictly increasing.
    discount
        The discount factor for a time in years; its forwards are the drift.
    dividend_yield, volatility
        A year, continuously compounded.
    normals
        One row per path, one column per time (see :func:`brownian_paths`).
    bridge
        Build the Brownian motion by the bridge rather than in time order.
    cash
        ``(time, amount)`` dividends, escrowed: the path is the price less the present value
        of those still to come, which is added back at each time. A dividend paid at a time
        has gone ex there.
    """
    grid = _times(times)
    for time, _ in cash:
        if time > grid[-1]:
            raise ValidationError(
                f"a dividend at {time:g} years is after the last time {grid[-1]:g}: leave it out"
            )
    present = sum(amount * discount(time) for time, amount in cash)
    escrowed = spot - present
    if escrowed <= 0:
        raise ValidationError(
            f"the spot {spot} minus the dividends' present value {present:.4f} must be above zero"
        )
    factors = np.array([discount(float(t)) for t in grid])
    w = brownian_paths(grid, normals, bridge=bridge)
    drift = -np.log(factors) - (dividend_yield + 0.5 * volatility**2) * grid
    paths = escrowed * np.exp(drift + volatility * w)
    to_come = np.array([
        sum(a * discount(tj) for tj, a in cash if tj > ti) / factor
        for ti, factor in zip(grid, factors, strict=True)
    ])  # fmt: skip
    return np.asarray(paths + to_come, dtype=float)


# Estimators ---------------------------------------------------------------------------------


def _paired(values: np.ndarray) -> np.ndarray:
    if values.size % 2:
        raise ValidationError("antithetic pairs need an even number of values")
    half = values.size // 2
    return np.asarray((values[:half] + values[half:]) / 2, dtype=float)


def control_variate(
    values: np.ndarray, control: np.ndarray, control_mean: float
) -> tuple[np.ndarray, float, float]:
    """Return ``values - b (control - control_mean)``, the coefficient b and the correlation.

    b is the sample covariance over the control's sample variance, estimated on the same
    values (a bias of order 1/n). A control with no variance is not used (b = 0).
    """
    x = np.asarray(control, dtype=float)
    y = np.asarray(values, dtype=float)
    var_x = float(np.var(x, ddof=1))
    if var_x == 0:
        return y.copy(), 0.0, 0.0
    cov = float(np.cov(x, y, ddof=1)[0, 1])
    var_y = float(np.var(y, ddof=1))
    b = cov / var_x
    correlation = 0.0 if var_y == 0 else cov / math.sqrt(var_x * var_y)
    return np.asarray(y - b * (x - control_mean), dtype=float), b, correlation


def sample_estimate(
    values: np.ndarray,
    *,
    antithetic: bool,
    control: np.ndarray | None = None,
    control_mean: float | None = None,
) -> tuple[float, float, float | None]:
    """Return the mean of ``values``, its standard error and the control's correlation.

    With ``antithetic``, the first half of the values is paired with the second (Z with -Z)
    and the error is taken on the pair averages. With a ``control``, its known
    ``control_mean`` is required, and the control is applied to the pairs if any.
    """
    y = np.asarray(values, dtype=float)
    x = None if control is None else np.asarray(control, dtype=float)
    if antithetic:
        y = _paired(y)
        x = None if x is None else _paired(x)
    correlation = None
    if x is not None:
        if control_mean is None:
            raise ValidationError("a control variate needs its control_mean")
        y, _, correlation = control_variate(y, x, control_mean)
    return float(np.mean(y)), float(np.std(y, ddof=1) / math.sqrt(y.size)), correlation


def european_estimators(
    option_type: OptionType,
    *,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
    normals: np.ndarray,
    accrual: float = 0.0,
    duration: float = 0.0,
) -> dict[str, np.ndarray]:
    r"""Return, per path, the discounted payoff, its Greek estimators and the control.

    ``spot`` is the escrowed spot; ``accrual`` and ``duration`` are the escrowed dividends'
    :math:`\sum z D` and :math:`\sum t D`, which enter theta and rho as in
    :func:`qrlab.derivatives.black_scholes`. The keys are ``price``, ``delta``, ``gamma``
    (mixed), ``vega``, ``theta``, ``rho`` (pathwise), ``delta_lr``, ``gamma_lr``,
    ``vega_lr`` (likelihood ratio) and ``control``, the discounted terminal price, whose mean
    is ``spot e^{-qT}``.
    """
    z = np.asarray(normals, dtype=float)
    root = math.sqrt(time)
    sq = volatility * root
    d = math.exp(-rate * time)
    carry = rate - dividend_yield - 0.5 * volatility**2
    terminal = spot * np.exp(carry * time + sq * z)
    sign = 1.0 if option_type is OptionType.CALL else -1.0
    itm = np.asarray(sign * (terminal - strike) > 0, dtype=float)
    price = d * np.maximum(sign * (terminal - strike), 0.0)
    moves = d * sign * itm * terminal  # the discounted payoff's derivative times S_T
    delta = moves / spot
    d_time = -rate * price + moves * (carry + volatility * z / (2 * root))
    return {
        "price": price,
        "delta": delta,
        "gamma": moves / spot**2 * (z / sq - 1.0),
        "vega": moves * (root * z - volatility * time),
        "theta": -d_time - delta * accrual,
        "rho": -time * price + moves * (time + duration / spot),
        "delta_lr": price * z / (spot * sq),
        "gamma_lr": price * (z * z - 1.0 - z * sq) / (spot**2 * volatility**2 * time),
        "vega_lr": price * ((z * z - 1.0) / volatility - z * root),
        "control": d * terminal,
    }


# The dated value ----------------------------------------------------------------------------

_KEYS = ("price", "delta", "gamma", "vega", "theta", "rho")
_RATIO = ("delta", "gamma", "vega")


def check_settings(
    paths: object,
    generator: str,
    antithetic: bool,
    replications: int | None,
    dimensions: int = 1,
) -> int:
    """Refuse what :func:`monte_carlo_value` cannot use; return the scramblings (1: pseudo).

    ``dimensions`` is the normals per path: 1 for a European option, a path's dates (and a
    lookback's uniforms) for an exotic one (17.4b).
    """
    if generator not in ("pseudo", "sobol"):
        raise ValidationError(f'generator must be "pseudo" or "sobol", got {generator!r}')
    if isinstance(paths, bool) or not isinstance(paths, int) or paths < MIN_PATHS:
        raise ValidationError(f"Monte Carlo needs at least {MIN_PATHS} paths, got {paths!r}")
    if antithetic and paths % 2:
        raise ValidationError(f"antithetic pairs need an even number of paths, got {paths}")
    if generator == "pseudo":
        if replications is not None:
            raise ValidationError("replications are used only with Sobol points")
        _cells(paths, dimensions)
        return 1
    if paths & (paths - 1):
        raise ValidationError(f"Sobol paths must be a power of two, got {paths}")
    if replications is None:
        raise ValidationError(
            "Sobol points need replications: the scramblings' spread is the error"
        )
    if isinstance(replications, bool) or replications < MIN_REPLICATIONS:
        raise ValidationError(
            f"Sobol points need at least {MIN_REPLICATIONS} replications, got {replications!r}"
        )
    _cells(paths, dimensions, replications)
    return replications


def _streams(seed: int | np.random.SeedSequence, count: int) -> list[np.random.Generator]:
    root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(_seed(seed))
    return [
        np.random.default_rng(np.random.SeedSequence(root.entropy,
                                                     spawn_key=(*root.spawn_key, i)))
        for i in range(count)
    ]  # fmt: skip


def monte_carlo_value(
    contract: OptionContract,
    market: Market,
    *,
    paths: int,
    generator: Generator,
    antithetic: bool,
    control_variate: bool,
    replications: int | None,
    seed: int | np.random.SeedSequence,
) -> MonteCarloValue:
    """Return a dated European contract's Monte Carlo value and Greeks on one exact step.

    Parameters
    ----------
    contract, market
        A European contract without a barrier, and its market.
    paths
        Paths per value (per scrambling with Sobol, a power of two); at least
        :data:`MIN_PATHS`. With ``antithetic``, half are the mirror of the other half.
    generator
        ``"pseudo"`` (PCG64) or ``"sobol"`` (scrambled, randomised QMC).
    antithetic, control_variate
        The variance reduction, stated: antithetic pairs, and the discounted terminal price
        as a control (applied to the price and to every Greek, each with its own b).
    replications
        Sobol's scramblings (at least :data:`MIN_REPLICATIONS`); ``None`` with ``"pseudo"``.
    seed
        A non-negative integer or a :class:`numpy.random.SeedSequence` (see
        :func:`contract_seed`).
    """
    if contract.style is ExerciseStyle.AMERICAN:
        raise ValidationError(
            "American exercise needs a tree or a grid: Monte Carlo values European options"
        )
    require_vanilla(contract, "monte_carlo_value")
    if contract.barrier is not None:
        raise ValidationError(
            "a barrier option is valued by exotic_monte_carlo_value (or pde_value, "
            "exotic_value), not by monte_carlo_value"
        )
    count = check_settings(paths, generator, antithetic, replications)
    t = market.time_to(contract.expiry)
    if t <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {market.valuation_date}"
        )
    rates = market.rates
    flows = [(ti, a, rates.zero_rate(ti)) for ti, a in market.cash_flows(contract.expiry)]
    present = sum(a * math.exp(-z * ti) for ti, a, z in flows)
    spot = market.spot - present
    if spot <= 0:
        raise ValidationError(
            f"the spot {market.spot} minus the dividends' present value {present:.4f} must be "
            "above zero"
        )
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
    rate = rates.zero_rate(t)
    control_mean = spot * math.exp(-q * t)
    drawn = paths // 2 if antithetic else paths
    keys = (*_KEYS, *(f"{name}_lr" for name in _RATIO))
    raw: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    means: dict[str, list[float]] = {key: [] for key in keys}
    errors: dict[str, list[float]] = {key: [] for key in keys}
    correlations: list[float] = []
    for rng in _streams(seed, count):
        z = (pseudo_normals(rng, drawn, 1) if generator == "pseudo"
             else sobol_normals(rng, drawn, 1))[:, 0]  # fmt: skip
        if antithetic:
            z = np.concatenate([z, -z])
        per_path = european_estimators(
            contract.option_type, spot=spot, strike=contract.strike, time=t, rate=rate,
            dividend_yield=q, volatility=market.volatility, normals=z,
            accrual=sum(zj * a * math.exp(-zj * ti) for ti, a, zj in flows),
            duration=sum(ti * a * math.exp(-zj * ti) for ti, a, zj in flows),
        )  # fmt: skip
        control = per_path["control"] if control_variate else None
        for key in keys:
            mean, error, correlation = sample_estimate(
                per_path[key], antithetic=antithetic, control=control,
                control_mean=control_mean if control_variate else None,
            )  # fmt: skip
            raw[key].append(per_path[key])
            means[key].append(mean)
            errors[key].append(error)
            if key == "price" and correlation is not None:
                correlations.append(correlation)

    def estimate(key: str, estimator: str) -> Estimate:
        if generator == "pseudo":
            value, error, dof = means[key][0], errors[key][0], None
        else:
            spread = np.asarray(means[key])
            value = float(spread.mean())
            error = float(spread.std(ddof=1) / math.sqrt(count))
            dof = count - 1
        plain = float(np.var(np.concatenate(raw[key]), ddof=1))
        ratio = math.nan if error == 0 else plain / (paths * count * error**2)
        return Estimate(value, error, estimator, dof, ratio)

    return MonteCarloValue(
        price=estimate("price", "mean"),
        delta=estimate("delta", "pathwise"),
        gamma=estimate("gamma", "mixed"),
        vega=estimate("vega", "pathwise"),
        theta=estimate("theta", "pathwise"),
        rho=estimate("rho", "pathwise"),
        likelihood_ratio={name: estimate(f"{name}_lr", "likelihood_ratio") for name in _RATIO},
        time=t,
        paths=paths,
        generator=generator,
        antithetic=antithetic,
        control_variate=control_variate,
        replications=replications,
        days_per_year=market.day_count.days_per_year,
        control_correlation=float(np.mean(correlations)) if correlations else None,
    )
