r"""American options under Heston on paths: a low and a high estimate (note 21.2, part b).

The option is exercised on :math:`M` equal dates, the last at expiry and none today, on the
paths of :mod:`qrlab.derivatives.heston_monte_carlo`. Everything below holds for the simulated
model, whatever the scheme's own bias; :math:`H_i` is the payoff on date i, discounted.

**The rule** (Longstaff and Schwartz 2001). Backwards from expiry, the cash that waiting gives
is regressed, on the paths in the money, on the polynomials in the spot and the variance up to
total degree :data:`RULE_DEGREE`. Exercise where the payoff beats the fit. A date with fewer than
:data:`FEWEST_IN_THE_MONEY` such paths gets no fit and is never used to exercise.

**The low estimate** applies the rule to new paths. No rule earns more than the best one, so
its mean is at or below the value.

**The high estimate** rests on duality (Rogers 2002, Haugh and Kogan 2004, Andersen and Broadie
2004; as reviewed in Zhu, Ye and Zhou, arXiv:1305.4321v1, eqs. (2.4)-(2.8)). For any martingale
:math:`N` with :math:`N_0 = 0`, the value is at most :math:`E[\max_i(H_i - N_i)]`. After Andersen
and Broadie, :math:`N` is the martingale of the rule's own value :math:`L`,

.. math::

    N_i = N_{i-1} + L_i - E_{i-1}[L_i],

:math:`L_i` being the payoff where the rule exercises and the value of waiting elsewhere. The
values of waiting are means over new paths started from each outer path's state (the inner
paths). Three points, argued here and not quoted:

- *the inner paths' noise only raises the estimate:* given the outer path its mean is zero, and
  the mean of a maximum is at least the maximum of the means;
- *a date out of the money needs no inner paths:* the payoff is never below zero, so stopping
  only in the money or at expiry loses nothing, and the bound for those dates holds. Between
  two such dates :math:`L` waits, and its steps add up to one difference;
- *the first value of waiting* is the low estimate itself. An error there moves the high
  estimate by the same amount: the high estimate is the low one plus the **gap**, and its error
  holds both.

**The control.** A sum over the steps of functions of the state times functions of the step's
normals with mean zero is a martingale, exactly, in the simulated model (Belomestny, Bender and
Schoenmakers 2009 build their bound on such a sum). Here the state's functions are the
polynomials up to degree :data:`CONTROL_DEGREE`, the normals' the Hermite polynomials up to the
same degree, and the coefficients come from the rule's paths. It is too loose to be a bound of
its own, but taken away from the cash of the low estimate and of the inner paths it leaves their
means alone and removes most of their noise.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import ExerciseStyle, OptionContract, OptionType, require_vanilla
from qrlab.derivatives.heston import HestonParameters, heston
from qrlab.derivatives.heston_monte_carlo import SCHEMES, HestonStep, Scheme, heston_step
from qrlab.derivatives.market import CashDividends, DividendYield, FlatRate, Market
from qrlab.derivatives.monte_carlo import (
    Estimate,
    _streams,
    check_settings,
    sample_estimate,
)

__all__ = [
    "CONTROL_DEGREE",
    "FEWEST_IN_THE_MONEY",
    "MAX_INNER_PATHS",
    "MIN_NESTED_PATHS",
    "RULE_DEGREE",
    "ExerciseRule",
    "HestonLeastSquaresValue",
    "check_heston_least_squares",
    "dual_payoffs",
    "fit_exercise_rule",
    "heston_least_squares",
]

RULE_DEGREE = 3
"""The total degree of the polynomials that fit the value of waiting."""
CONTROL_DEGREE = 2
"""The total degree of the control's polynomials, in the state and in the normals."""
FEWEST_IN_THE_MONEY = 200
"""A date with fewer paths in the money gets no fit."""
MIN_NESTED_PATHS = 50
"""The fewest outer paths, and the fewest inner paths from each state."""
MAX_INNER_PATHS = 2**21
"""At most this many inner paths at once: outer times inner."""
_FAR = 6.0  # the regressors stop growing this many standard deviations from the mean

Array = NDArray[np.float64]
Flags = NDArray[np.bool_]


# --- the regression ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Polynomials:
    """The polynomials up to a total degree in standardised variables (one column each)."""

    centre: Array
    scale: Array
    degree: int

    @classmethod
    def around(cls, states: Array, degree: int) -> _Polynomials:
        scale = states.std(axis=0)
        return cls(states.mean(axis=0), np.where(scale > 0, scale, 1.0), degree)

    def __call__(self, states: Array) -> Array:
        z = np.clip((states - self.centre) / self.scale, -_FAR, _FAR)
        columns = [np.ones(z.shape[0])]
        for degree in range(1, self.degree + 1):
            for chosen in itertools.combinations_with_replacement(range(z.shape[1]), degree):
                columns.append(np.prod(z[:, chosen], axis=1))
        return np.column_stack(columns)


def _least_squares(design: Array, target: Array) -> Array:
    """Return the coefficients of ``target`` on ``design``, by scaled normal equations.

    A column that is zero, as a constant variance gives, gets a zero coefficient.
    """
    products = design.T @ design
    size = np.sqrt(np.diag(products))
    size = np.where(size > 0, size, 1.0)
    solution = np.linalg.lstsq(products / np.outer(size, size), design.T @ target / size,
                               rcond=1e-12)[0]  # fmt: skip
    return np.asarray(solution / size, dtype=np.float64)


@dataclass(frozen=True)
class _Fit:
    polynomials: _Polynomials
    coefficients: Array

    def __call__(self, states: Array) -> Array:
        return np.asarray(self.polynomials(states) @ self.coefficients, dtype=np.float64)


@dataclass(frozen=True)
class ExerciseRule:
    """When to exercise: the fitted value of waiting on each date, counted from 1.

    ``fits`` leaves out the dates never used to exercise. Values are discounted to today.
    """

    fits: Mapping[int, _Fit]

    def waiting(self, date: int, states: Array) -> Array:
        """Return the fitted value of waiting on a date that has a fit."""
        return self.fits[date](states)

    def exercises(self, date: int, states: Array, payoffs: Array) -> Flags:
        """Return which paths exercise on ``date``: in the money, and more than waiting."""
        out = np.asarray(payoffs > 0)
        if date not in self.fits:
            return np.zeros_like(out)
        out[out] = payoffs[out] > self.waiting(date, states[out])
        return out


def fit_exercise_rule(states: Sequence[Array], payoffs: Sequence[Array], *, degree: int,
                      fewest: int) -> tuple[ExerciseRule, Array]:  # fmt: skip
    """Return Longstaff and Schwartz's rule and the cash it gives on the paths it was fitted to.

    Parameters
    ----------
    states
        For each date but the last, the state variables: one row per path, one column each.
    payoffs
        For each date, the payoff of every path, discounted to today.
    degree
        The total degree of the polynomials.
    fewest
        The fewest paths in the money for a fit.

    Returns
    -------
    tuple
        The rule, and each path's discounted cash. The mean of that cash sees the paths' own
        future: value the option on other paths.
    """
    if len(states) != len(payoffs) - 1 or not payoffs:
        raise ValidationError(
            f"a rule needs the states on every date but the last: {len(payoffs)} dates of "
            f"payoffs, {len(states)} of states"
        )
    cash = np.asarray(payoffs[-1], dtype=np.float64).copy()
    fits: dict[int, _Fit] = {}
    for date in range(len(states), 0, -1):
        state, payoff = states[date - 1], payoffs[date - 1]
        inside = payoff > 0
        if int(inside.sum()) < fewest:
            continue
        polynomials = _Polynomials.around(state[inside], degree)
        fits[date] = _Fit(polynomials, _least_squares(polynomials(state[inside]), cash[inside]))
        now = ExerciseRule({date: fits[date]}).exercises(date, state, payoff)
        cash = np.where(now, payoff, cash)
    return ExerciseRule(fits), cash


def dual_payoffs(payoffs: Array, martingale: Array) -> Array:
    r"""Return :math:`\max_i(H_i - N_i)` on each path (one row per path, one column per date).

    Its mean is never below the option's value when ``martingale`` is one that starts at zero
    before the first column. A payoff of minus infinity leaves its date out.
    """
    if payoffs.shape != martingale.shape or payoffs.ndim != 2:
        raise ValidationError(
            f"payoffs and martingale need one row per path and one column per date, got shapes "
            f"{payoffs.shape} and {martingale.shape}"
        )
    return np.asarray((payoffs - martingale).max(axis=1), dtype=np.float64)


# --- the simulated model ----------------------------------------------------------------------


@dataclass(frozen=True)
class _Moment:
    """Every path at the start of a step, with the normals that drive it."""

    step: int
    log_spot: Array
    variance: Array
    z_variance: Array
    z_spot: Array

    @property
    def states(self) -> Array:
        return np.column_stack([np.exp(self.log_spot), self.variance])


@dataclass(frozen=True)
class _Simulation:
    """The contract, the model and the time grid of one valuation."""

    sign: float
    strike: float
    spot: float
    rate: float
    dividend_yield: float
    parameters: HestonParameters
    scheme: Scheme
    dates: int
    per_date: int
    step: float

    @property
    def steps(self) -> int:
        return self.dates * self.per_date

    def payoff(self, step: int, log_spot: Array) -> Array:
        """Return the payoff on time step ``step``, discounted to today."""
        gain = np.maximum(self.sign * (np.exp(log_spot) - self.strike), 0.0)
        return np.asarray(gain * math.exp(-self.rate * self.step * step), dtype=np.float64)

    def start(self, paths: int) -> tuple[Array, Array]:
        return np.full(paths, math.log(self.spot)), np.full(paths, self.parameters.v0)

    def moved(self, log_spot: Array, variance: Array, zv: Array, zx: Array) -> HestonStep:
        return heston_step(log_spot, variance, step=self.step,
                           drift=(self.rate - self.dividend_yield) * self.step,
                           parameters=self.parameters, scheme=self.scheme, z_variance=zv,
                           z_spot=zx)  # fmt: skip

    def walk(self, rng: np.random.Generator, paths: int,
             antithetic: bool) -> Iterator[_Moment]:  # fmt: skip
        """Yield the paths at the start of every step, and last at expiry with no normals."""
        x, v = self.start(paths)
        for n in range(self.steps):
            zv, zx = (_normals(rng, paths, antithetic) for _ in range(2))
            yield _Moment(n, x, v, zv, zx)
            after = self.moved(x, v, zv, zx)
            x, v = after.log_spot, after.variance
        yield _Moment(self.steps, x, v, np.empty(0), np.empty(0))


def _normals(rng: np.random.Generator, paths: int, antithetic: bool) -> Array:
    if not antithetic:
        return rng.standard_normal(paths)
    half = rng.standard_normal(paths // 2)
    return np.concatenate([half, -half])


def _hermite(zv: Array, zx: Array) -> list[Array]:
    """Return the products of Hermite polynomials up to :data:`CONTROL_DEGREE`, of mean zero."""
    root = math.sqrt(2.0)
    return [zv, zx, (zv * zv - 1.0) / root, zv * zx, (zx * zx - 1.0) / root]


@dataclass(frozen=True)
class _Control:
    """The martingale's step from each time step: state polynomials times Hermite's."""

    pieces: Mapping[int, tuple[_Polynomials, Array]]

    def increment(self, step: int, states: Array, zv: Array, zx: Array) -> Array:
        polynomials, coefficients = self.pieces[step]
        weights = polynomials(states) @ coefficients
        return np.asarray(sum(weights[:, k] * h for k, h in enumerate(_hermite(zv, zx))),
                          dtype=np.float64)  # fmt: skip


def _fit_control(model: _Simulation, moments: Sequence[_Moment], rule: ExerciseRule) -> _Control:
    """Return the control from the rule's paths, backwards.

    At each step the option's fitted value one step later is regressed on the state's
    polynomials alone and times each Hermite product; the latter part is the control's.
    """
    final = moments[-1]
    cash = model.payoff(final.step, final.log_spot)
    value = cash
    pieces = {}
    for moment in reversed(moments[:-1]):
        states = moment.states
        polynomials = _Polynomials.around(states, CONTROL_DEGREE)
        design = polynomials(states)
        products = [design * h[:, None] for h in _hermite(moment.z_variance, moment.z_spot)]
        found = _least_squares(np.concatenate([design, *products], axis=1), value)
        terms = design.shape[1]
        pieces[moment.step] = polynomials, found[terms:].reshape(-1, terms).T
        if moment.step == 0:
            break
        smooth = _Polynomials.around(states, RULE_DEGREE)(states)
        value = np.maximum(smooth @ _least_squares(smooth, cash), 0.0)
        if moment.step % model.per_date == 0:
            payoff = model.payoff(moment.step, moment.log_spot)
            now = rule.exercises(moment.step // model.per_date, states, payoff)
            cash, value = np.where(now, payoff, cash), np.where(now, payoff, value)
    return _Control(pieces)


# --- the two estimates ------------------------------------------------------------------------


@dataclass(frozen=True)
class _Low:
    cash: Array
    control: Array
    early: float
    european: Array


def _low(model: _Simulation, rule: ExerciseRule, control: _Control | None,
         rng: np.random.Generator, paths: int, antithetic: bool) -> _Low:  # fmt: skip
    """Return each new path's cash under the rule, and the control up to the exercise."""
    cash, taken = np.zeros(paths), np.zeros(paths)
    alive = np.ones(paths, dtype=bool)
    european = np.empty(0)
    early = 0
    for moment in model.walk(rng, paths, antithetic):
        n = moment.step
        if n == model.steps:
            european = model.payoff(n, moment.log_spot)
            cash[alive] = european[alive]
            break
        if n and n % model.per_date == 0:
            payoff = model.payoff(n, moment.log_spot)
            now = alive & rule.exercises(n // model.per_date, moment.states, payoff)
            cash[now] = payoff[now]
            alive &= ~now
            early += int(now.sum())
        if control is not None:
            moved = control.increment(n, moment.states, moment.z_variance, moment.z_spot)
            taken[alive] += moved[alive]
    return _Low(cash, taken, early / paths, european)


def _waiting(model: _Simulation, rule: ExerciseRule, control: _Control | None,
             rng: np.random.Generator, step: int, log_spot: Array, variance: Array,
             inner: int) -> Array:  # fmt: skip
    """Return the rule's discounted value of waiting from each state, a mean over inner paths."""
    x, v = np.repeat(log_spot, inner), np.repeat(variance, inner)
    own = np.arange(x.size)
    cash = np.zeros(x.size)
    for n in range(step, model.steps):
        zv, zx = rng.standard_normal(own.size), rng.standard_normal(own.size)
        if control is not None:
            cash[own] -= control.increment(n, np.column_stack([np.exp(x), v]), zv, zx)
        after = model.moved(x, v, zv, zx)
        x, v = after.log_spot, after.variance
        reached = n + 1
        if reached % model.per_date:
            continue
        payoff = model.payoff(reached, x)
        if reached == model.steps:
            cash[own] += payoff
            break
        now = rule.exercises(reached // model.per_date, np.column_stack([np.exp(x), v]), payoff)
        cash[own[now]] += payoff[now]
        x, v, own = x[~now], v[~now], own[~now]
        if own.size == 0:
            break
    return np.asarray(cash.reshape(-1, inner).mean(axis=1), dtype=np.float64)


def _high(model: _Simulation, rule: ExerciseRule, control: _Control | None,
          rng: np.random.Generator, first: float, outer: int, inner: int,
          antithetic: bool) -> Array:  # fmt: skip
    """Return the dual payoff of each outer path; ``first`` is today's value of waiting."""
    payoffs = np.full((outer, model.dates), -np.inf)
    martingale = np.zeros((outer, model.dates))
    level, waiting = np.zeros(outer), np.full(outer, first)
    states = [(m.log_spot, m.variance) for m in model.walk(rng, outer, antithetic)
              if m.step and m.step % model.per_date == 0]  # fmt: skip
    for date, (x, v) in enumerate(states, start=1):
        step = date * model.per_date
        payoff = model.payoff(step, x)
        if date == model.dates:
            level = level + payoff - waiting
            payoffs[:, -1], martingale[:, -1] = payoff, level
            break
        inside = np.flatnonzero(payoff > 0)
        if inside.size == 0:
            continue
        after = _waiting(model, rule, control, rng, step, x[inside], v[inside], inner)
        gain = payoff[inside]
        now = rule.exercises(date, np.column_stack([np.exp(x[inside]), v[inside]]), gain)
        level[inside] += np.where(now, gain, after) - waiting[inside]
        waiting[inside] = after
        payoffs[inside, date - 1], martingale[inside, date - 1] = gain, level[inside]
    return dual_payoffs(payoffs, martingale)


# --- the dated value --------------------------------------------------------------------------


@dataclass(frozen=True)
class HestonLeastSquaresValue:
    """An American contract's value on paths, exercised on dates: a range, not a number.

    - ``low``: the rule's value on new paths, with the control when one is used;
    - ``high``: ``low`` plus ``gap``, its standard error holding both;
    - ``gap``: the dual estimate's distance from the low one;
    - ``plain``: the low estimate without the control;
    - ``european``: the same new paths held to expiry, and ``vanilla`` its value by COS: their
      difference is noise and the scheme's bias;
    - ``early``: the share of the new paths exercised before expiry;
    - ``dates_without_rule``: the dates before expiry never used to exercise.
    """

    low: Estimate
    high: Estimate
    gap: Estimate
    plain: Estimate
    european: Estimate
    vanilla: float
    early: float
    dates_without_rule: int
    exercise_dates: int
    steps: int
    paths: int
    outer_paths: int
    inner_paths: int
    scheme: Scheme
    antithetic: bool
    control_variate: bool
    time: float

    def range_at(self, level: float) -> tuple[float, float]:
        """Return the low estimate less, and the high one plus, its error at ``level``."""
        return self.low.interval(level)[0], self.high.interval(level)[1]


def check_heston_least_squares(contract: OptionContract, market: Market, *, exercise_dates: int,
                               steps_per_date: int, paths: int, outer_paths: int,
                               inner_paths: int, scheme: Scheme,
                               antithetic: bool) -> None:  # fmt: skip
    """Refuse, with its reason, what :func:`heston_least_squares` does not value."""
    require_vanilla(contract, "least squares on Heston's paths")
    if contract.style is not ExerciseStyle.AMERICAN:
        raise ValidationError("least squares value an American option: a European one has COS")
    if contract.barrier is not None:
        raise ValidationError("an American option with a barrier is not valued under Heston")
    if isinstance(market.dividends, CashDividends):
        raise ValidationError(
            "cash dividends are refused under Heston: give a dividend yield, so that the "
            "forward is S e^(-qT) / D(T)"
        )
    if not isinstance(market.rates, FlatRate):
        raise ValidationError(
            "American exercise under Heston needs a flat rate: when to exercise depends on the "
            "rate's path"
        )
    if market.time_to(contract.expiry) <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {market.valuation_date}"
        )
    if scheme not in SCHEMES:
        raise ValidationError(f"the scheme must be one of {', '.join(SCHEMES)}, got {scheme!r}")
    counts: tuple[tuple[str, object, int], ...] = (
        ("exercise_dates", exercise_dates, 2),
        ("steps_per_date", steps_per_date, 1),
        ("outer_paths", outer_paths, MIN_NESTED_PATHS),
        ("inner_paths", inner_paths, MIN_NESTED_PATHS),
    )
    for name, value, fewest in counts:
        if isinstance(value, bool) or not isinstance(value, int) or value < fewest:
            raise ValidationError(f"{name} must be an integer of at least {fewest}, got {value!r}")
    check_settings(paths, "pseudo", antithetic, None, exercise_dates * steps_per_date)
    if antithetic and outer_paths % 2:
        raise ValidationError(f"antithetic pairs need an even number of outer paths: {outer_paths}")
    if outer_paths * inner_paths > MAX_INNER_PATHS:
        raise ValidationError(
            f"{outer_paths} outer x {inner_paths} inner paths is above the limit of "
            f"{MAX_INNER_PATHS}"
        )


def _estimate(values: Array, antithetic: bool, reference: Array | None = None) -> Estimate:
    """Return the mean and its error; the ratio is ``reference``'s plain variance over it."""
    mean, error, _ = sample_estimate(values, antithetic=antithetic)
    base = values if reference is None else reference
    plain = float(np.var(base, ddof=1)) / base.size
    return Estimate(mean, error, "mean", None, plain / error**2 if error > 0 else math.nan)


def heston_least_squares(
    contract: OptionContract,
    market: Market,
    parameters: HestonParameters,
    *,
    exercise_dates: int,
    steps_per_date: int,
    paths: int,
    outer_paths: int,
    inner_paths: int,
    scheme: Scheme,
    antithetic: bool,
    control_variate: bool,
    seed: int | np.random.SeedSequence,
) -> HestonLeastSquaresValue:
    """Return a low and a high estimate of an American contract's Heston value on paths.

    Parameters
    ----------
    contract, market
        An American call or put without a barrier, and its market with a flat rate; the
        Black-Scholes volatility is not used.
    parameters
        The model.
    exercise_dates
        Equal dates of exercise, the last at expiry and none today; at least 2. The value is
        that option's, a little below one exercised at any time.
    steps_per_date
        The scheme's time steps between two dates.
    paths
        The paths that fit the rule, and as many new ones that value it.
    outer_paths, inner_paths
        The paths of the high estimate, and those started from each of their states in the
        money.
    scheme, antithetic, control_variate
        As in :func:`~qrlab.derivatives.heston_monte_carlo`; the control is the module's.
    seed
        A non-negative integer or a :class:`numpy.random.SeedSequence`: the rule, the low and
        the high estimate each take a stream of their own.
    """
    check_heston_least_squares(contract, market, exercise_dates=exercise_dates,
                               steps_per_date=steps_per_date, paths=paths,
                               outer_paths=outer_paths, inner_paths=inner_paths, scheme=scheme,
                               antithetic=antithetic)  # fmt: skip
    t = market.time_to(contract.expiry)
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
    steps = exercise_dates * steps_per_date
    model = _Simulation(
        sign=1.0 if contract.option_type is OptionType.CALL else -1.0, strike=contract.strike,
        spot=market.spot, rate=market.rates.zero_rate(t), dividend_yield=q,
        parameters=parameters, scheme=scheme, dates=exercise_dates, per_date=steps_per_date,
        step=t / steps,
    )  # fmt: skip
    fitting, valuing, bounding = _streams(seed, 3)
    moments = list(model.walk(fitting, paths, antithetic))
    on_dates = moments[steps_per_date::steps_per_date]
    rule, _ = fit_exercise_rule([m.states for m in on_dates[:-1]],
                                [model.payoff(m.step, m.log_spot) for m in on_dates],
                                degree=RULE_DEGREE, fewest=FEWEST_IN_THE_MONEY)  # fmt: skip
    control = _fit_control(model, moments, rule) if control_variate else None
    del moments, on_dates
    found = _low(model, rule, control, valuing, paths, antithetic)
    plain = _estimate(found.cash, antithetic)
    low = _estimate(found.cash - found.control, antithetic, found.cash)
    dual = _high(model, rule, control, bounding, low.value, outer_paths, inner_paths, antithetic)
    gap = _estimate(dual - low.value, antithetic)
    high = Estimate(low.value + gap.value, math.hypot(low.standard_error, gap.standard_error),
                    "mean", None, math.nan)  # fmt: skip
    european = replace(contract, style=ExerciseStyle.EUROPEAN)
    return HestonLeastSquaresValue(
        low=low, high=high, gap=gap, plain=plain, european=_estimate(found.european, antithetic),
        vanilla=heston(european, market, parameters).price, early=found.early,
        dates_without_rule=exercise_dates - 1 - len(rule.fits), exercise_dates=exercise_dates,
        steps=steps, paths=paths, outer_paths=outer_paths, inner_paths=inner_paths,
        scheme=scheme, antithetic=antithetic, control_variate=control_variate, time=t,
    )  # fmt: skip
