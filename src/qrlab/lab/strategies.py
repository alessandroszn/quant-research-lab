r"""The backtest lab's rules: from the returns up to a month to target weights (step 22.10b).

Every rule is a small immutable object. :func:`decide` applies one to the returns known at a
decision date; :func:`targets` does it every so many months, each time on the returns up to
that month only, so no weight can depend on a later return. Returns are simple and monthly.
``docs/design/22.10b-backtest-lab.md`` has the conventions and the hand examples.

**Typed mixes.** :class:`FixedWeights` holds the weights as typed. :class:`VolatilityTarget`
holds :math:`x` of the mix and the rest in a defensive block, with :math:`x = \min(m, \tau / s)`:
:math:`s` is the mix's annualised volatility (``ddof=1``, times :math:`\sqrt{12}`) over the last
``lookback`` months and :math:`m \le 1` the stated maximum, so it never borrows.
:class:`Trend` keeps each block's weight while its signal is on and gives it to the defensive
block otherwise: the level is above the mean of the last ``lookback`` month-end levels, the
latest included, or the return over ``lookback`` months is positive.

**Ranked.** :class:`Momentum` holds the ``hold`` blocks with the best compound return over the
months :math:`t - L + 1, \dots, t - S` (``lookback`` :math:`L`, ``skip`` :math:`S`), equally
weighted. With a defensive block (dual momentum) a slot whose return does not beat that
block's, over the same months, goes to it. Ties keep the stated order.

**Estimated.** :class:`Estimated` applies inverse volatility, risk budgets, minimum variance,
maximum diversification, hierarchical risk parity or the maximum Sharpe ratio to a covariance
from the :class:`Estimation` window. The maximum Sharpe ratio uses mean excess returns shrunk
towards their average, :math:`(1-k)\,m_i + k\,\bar m`; when none is positive the rule holds the
minimum-variance portfolio and says so.

**Limits** bind the weights a rule chooses, not the ones typed. Minimum variance, maximum
diversification and the maximum Sharpe ratio are solved with them; the others move to the
nearest weights in least squares (:func:`nearest`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize

from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.core.series import NanPolicy
from qrlab.optimization import (
    TOLERANCE,
    Constraints,
    hierarchical_risk_parity,
    maximum_diversification,
    maximum_sharpe,
    minimum_variance,
    risk_budgeting,
)
from qrlab.optimization.constraints import solve
from qrlab.risk import (
    CovarianceEstimate,
    ewma_covariance,
    ledoit_wolf_covariance,
    sample_covariance,
)

__all__ = [
    "COVARIANCES",
    "ESTIMATED_METHODS",
    "TREND_SIGNALS",
    "Decision",
    "Estimated",
    "Estimation",
    "FixedWeights",
    "Limits",
    "Momentum",
    "Rule",
    "Trend",
    "VolatilityTarget",
    "decide",
    "nearest",
    "shrunk_means",
    "targets",
]

COVARIANCES = ("sample", "ledoit_wolf", "ewma")
"""The covariance estimators of :class:`Estimation`."""
TREND_SIGNALS = ("moving_average", "trailing_return")
"""The signals of :class:`Trend`."""
ESTIMATED_METHODS = (
    "inverse_volatility",
    "risk_budget",
    "minimum_variance",
    "maximum_diversification",
    "hrp",
    "maximum_sharpe",
)
"""The methods of :class:`Estimated`."""
_MONTHS = 12


@dataclass(frozen=True)
class Estimation:
    """The months a covariance is estimated on, and how.

    ``growing``: every month so far, at least ``months``. ``rolling``: the last ``months``.
    ``decay`` goes with ``ewma`` only.
    """

    window: str
    months: int
    covariance: str
    decay: float | None

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.window not in ("growing", "rolling"):
            raise ValidationError('the estimation window must be "growing" or "rolling"')
        _at_least("estimation months", self.months, 2)
        if self.covariance not in COVARIANCES:
            raise ValidationError(f"covariance must be one of {list(COVARIANCES)}")
        if (self.decay is not None) != (self.covariance == "ewma"):
            raise ValidationError("decay goes with the ewma covariance, and only with it")
        if self.decay is not None and not 0.0 < self.decay < 1.0:
            raise ValidationError("decay must be strictly between 0 and 1")

    def estimate(self, history: pd.DataFrame) -> CovarianceEstimate:
        """Return the covariance from the returns known so far."""
        used = self.used(history)
        kind, missing = ReturnKind.SIMPLE, NanPolicy.RAISE
        if self.decay is not None:
            return ewma_covariance(used, kind=kind, missing=missing, decay=self.decay, demean=True)
        fit = sample_covariance if self.covariance == "sample" else ledoit_wolf_covariance
        return fit(used, kind=kind, missing=missing)

    def used(self, history: pd.DataFrame) -> pd.DataFrame:
        """Return the months of ``history`` the window reads."""
        return history if self.window == "growing" else history.iloc[-self.months :]


@dataclass(frozen=True)
class Limits:
    """Limits on the weights a rule chooses.

    ``max_weight`` binds every block but a rule's defensive one; ``bounds`` are
    ``block -> (min, max)`` and ``groups`` ``name -> (blocks, min, max)``.
    """

    max_weight: float | None
    bounds: Mapping[str, tuple[float, float]]
    groups: Mapping[str, tuple[tuple[str, ...], float, float]]

    def __post_init__(self) -> None:
        """Validate the highest weight (the constraints check the rest)."""
        if self.max_weight is not None and not 0.0 < self.max_weight <= 1.0:
            raise ValidationError("max_weight must be in (0, 1]")

    def constraints(self, blocks: list[str], defensive: str | None) -> Constraints:
        """Return the limits on ``blocks`` alone; a minimum on any other block is refused."""
        for name, (low, _) in self.bounds.items():
            if name not in blocks and low > 0:
                raise ValidationError(f"the limits need at least {low:.0%} of {name}, never held")
        bounds: dict[str, tuple[float, float]] = {}
        for name in blocks:
            cap = 1.0 if self.max_weight is None or name == defensive else self.max_weight
            low, high = self.bounds.get(name, (0.0, 1.0))
            bounds[name] = (low, min(high, cap))
        groups = {}
        for name, (members, low, high) in self.groups.items():
            held = tuple(m for m in members if m in blocks)
            if held:
                groups[name] = (held, low, high)
            elif low > 0:
                raise ValidationError(f"the limits need at least {low:.0%} of {name}, never held")
        if all(b == (0.0, 1.0) for b in bounds.values()):
            bounds = {}
        return Constraints(
            long_only=True, bounds=bounds, groups=groups, turnover=None, current=None
        )


@dataclass(frozen=True)
class Decision:
    """A decision's weights on every column; ``fallback`` when a stated fallback was used."""

    weights: pd.Series
    fallback: bool = False


@dataclass(frozen=True)
class FixedWeights:
    """The typed weights, always.

    ``signed`` (a margin account, step 22.7): the weights may be negative and add up to
    anything, the rest being the account's cash; they are then held exactly as typed.
    """

    weights: Mapping[str, float]
    signed: bool = False

    def __post_init__(self) -> None:
        """Validate the weights."""
        if self.signed:
            values = list(self.weights.values())
            if not values or not all(math.isfinite(v) for v in values):
                raise ValidationError("weights must be given and finite")
            return
        _mix(self.weights)

    @property
    def blocks(self) -> tuple[str, ...]:
        """The blocks the rule may hold."""
        return tuple(self.weights)

    def needs(self, estimation: Estimation | None) -> int:
        """Return the months of returns the first decision needs."""
        return 1


@dataclass(frozen=True)
class VolatilityTarget:
    """A typed mix scaled to a target volatility, the rest in ``defensive``."""

    weights: Mapping[str, float]
    target: float
    lookback: int
    maximum: float
    defensive: str

    def __post_init__(self) -> None:
        """Validate the settings."""
        _mix(self.weights)
        if self.defensive in self.weights:
            raise ValidationError("the defensive block is what the mix moves to: not in the mix")
        if not (math.isfinite(self.target) and self.target > 0):
            raise ValidationError("the target volatility must be positive")
        _at_least("lookback", self.lookback, 2)
        if not 0.0 < self.maximum <= 1.0:
            raise ValidationError("maximum must be in (0, 1]: a strategy does not borrow")

    @property
    def blocks(self) -> tuple[str, ...]:
        """The blocks the rule may hold."""
        return (*self.weights, self.defensive)

    def needs(self, estimation: Estimation | None) -> int:
        """Return the months of returns the first decision needs."""
        return self.lookback


@dataclass(frozen=True)
class Trend:
    """A typed mix whose blocks are held only while their trend signal is on."""

    weights: Mapping[str, float]
    signal: str
    lookback: int
    defensive: str

    def __post_init__(self) -> None:
        """Validate the settings."""
        _mix(self.weights)
        if self.signal not in TREND_SIGNALS:
            raise ValidationError(f"signal must be one of {list(TREND_SIGNALS)}")
        _at_least("lookback", self.lookback, 2 if self.signal == "moving_average" else 1)

    @property
    def blocks(self) -> tuple[str, ...]:
        """The blocks the rule may hold."""
        return tuple(dict.fromkeys((*self.weights, self.defensive)))

    def needs(self, estimation: Estimation | None) -> int:
        """Return the months of returns the first decision needs."""
        return self.lookback - 1 if self.signal == "moving_average" else self.lookback


@dataclass(frozen=True)
class Momentum:
    """The blocks with the best trailing return, equally weighted."""

    universe: tuple[str, ...]
    lookback: int
    skip: int
    hold: int
    defensive: str | None

    def __post_init__(self) -> None:
        """Validate the settings."""
        _distinct(self.universe)
        _at_least("lookback", self.lookback, 1)
        _at_least("skip", self.skip, 0)
        _at_least("hold", self.hold, 1)
        if self.skip >= self.lookback:
            raise ValidationError("skip must be shorter than lookback")
        if self.hold > len(self.universe):
            raise ValidationError(
                f"hold is {self.hold} but the rule has {len(self.universe)} blocks to choose from"
            )
        if self.defensive in self.universe:
            raise ValidationError("the defensive block is where the rule goes when out: not ranked")

    @property
    def blocks(self) -> tuple[str, ...]:
        """The blocks the rule may hold."""
        return self.universe if self.defensive is None else (*self.universe, self.defensive)

    def needs(self, estimation: Estimation | None) -> int:
        """Return the months of returns the first decision needs."""
        return self.lookback


@dataclass(frozen=True)
class Estimated:
    """Weights from an estimated covariance, by ``method``."""

    method: str
    universe: tuple[str, ...]
    budgets: Mapping[str, float] | None = None
    shrinkage: float | None = None

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.method not in ESTIMATED_METHODS:
            raise ValidationError(f"method must be one of {list(ESTIMATED_METHODS)}")
        _distinct(self.universe)
        if (self.budgets is not None) != (self.method == "risk_budget"):
            raise ValidationError("budgets go with risk_budget, and only with it")
        if self.budgets is not None:
            if set(self.budgets) != set(self.universe):
                raise ValidationError("risk_budget needs one budget per block")
            if any(v <= 0 for v in self.budgets.values()):
                raise ValidationError("risk budgets must be positive")
            _mix(self.budgets, "risk budgets")
        if (self.shrinkage is not None) != (self.method == "maximum_sharpe"):
            raise ValidationError("shrinkage goes with maximum_sharpe, and only with it")
        if self.shrinkage is not None and not 0.0 <= self.shrinkage <= 1.0:
            raise ValidationError("shrinkage must be in [0, 1]")

    @property
    def blocks(self) -> tuple[str, ...]:
        """The blocks the rule may hold."""
        return self.universe

    def needs(self, estimation: Estimation | None) -> int:
        """Return the months of returns the first decision needs."""
        if estimation is None:
            raise ValidationError(f"{self.method} estimates a covariance: give estimation")
        return estimation.months


Rule = FixedWeights | VolatilityTarget | Trend | Momentum | Estimated


def decide(
    rule: Rule,
    history: pd.DataFrame,
    *,
    estimation: Estimation | None,
    limits: Limits,
    risk_free: str | None,
) -> Decision:
    """Return ``rule``'s weights on every column of ``history``, the returns known so far.

    ``risk_free`` names the column whose return is subtracted for the maximum Sharpe ratio.
    """
    if len(history) < rule.needs(estimation):
        raise ValidationError(
            f"the rule needs {rule.needs(estimation)} months of returns and has {len(history)}"
        )
    fallback = False
    if isinstance(rule, FixedWeights) and rule.signed:
        return Decision(
            pd.Series(rule.weights, dtype=float).reindex(history.columns, fill_value=0.0)
        )
    if isinstance(rule, FixedWeights):
        weights = pd.Series(rule.weights, dtype=float)
    elif isinstance(rule, VolatilityTarget):
        weights = _scaled(rule, history)
    elif isinstance(rule, Trend):
        weights = _trend(rule, history)
    elif isinstance(rule, Momentum):
        weights = nearest(_ranked(rule, history), limits, defensive=rule.defensive)
    else:
        assert estimation is not None  # needs() refuses it
        weights, fallback = _estimated(rule, history, estimation, limits, risk_free)
    full = weights.reindex(history.columns, fill_value=0.0).clip(lower=0.0)
    return Decision(full / float(full.sum()), fallback)


def targets(
    returns: pd.DataFrame,
    rule: Rule,
    *,
    first: int,
    every: int,
    estimation: Estimation | None,
    limits: Limits,
    risk_free: str | None,
) -> tuple[pd.DataFrame, int]:
    """Return the weights decided after ``first`` months and every ``every`` months from then.

    One row per decision, dated the month it was decided. The second value counts the decisions
    that used the rule's fallback. Each decision receives a copy of the returns up to its month.
    """
    _at_least("first", first, 1)
    _at_least("every", every, 1)
    needed = rule.needs(estimation)
    if first < needed:
        raise ValidationError(f"the rule needs {needed} months of returns before it decides")
    rows, days, fallbacks = [], [], 0
    for t in range(first, len(returns) + 1, every):
        made = decide(
            rule,
            returns.iloc[:t].copy(),
            estimation=estimation,
            limits=limits,
            risk_free=risk_free,
        )
        rows.append(made.weights.to_numpy(dtype=np.float64))
        days.append(returns.index[t - 1])
        fallbacks += made.fallback
    frame = pd.DataFrame(rows, index=pd.DatetimeIndex(days), columns=returns.columns, dtype=float)
    return frame, fallbacks


def shrunk_means(means: pd.Series, shrinkage: float) -> pd.Series:
    r"""Return :math:`(1-k)\,m_i + k\,\bar m`."""
    if shrinkage == 0.0:
        return means.copy()
    return (1.0 - shrinkage) * means + shrinkage * float(means.mean())


def nearest(weights: pd.Series, limits: Limits, *, defensive: str | None) -> pd.Series:
    r"""Return the weights :math:`v` within the limits with the least :math:`\sum(v_i-w_i)^2`.

    Weights that respect them are returned unchanged.
    """
    names = [str(n) for n in weights.index]
    constraints = limits.constraints(names, defensive)
    if _within(weights, constraints):
        return weights
    raw = weights.to_numpy(dtype=np.float64)
    try:
        outcome = solve(
            names,
            lambda w: float(np.sum((w - raw) ** 2)),
            lambda w: np.asarray(2.0 * (w - raw), dtype=np.float64),
            constraints,
        )
    except ValidationError as exc:
        raise ValidationError("no weights meet the limits") from exc
    return pd.Series(outcome.weights, index=weights.index)


def _within(weights: pd.Series, constraints: Constraints) -> bool:
    stated = [((name,), low, high) for name, (low, high) in constraints.bounds.items()]
    stated += list(constraints.groups.values())  # type: ignore[arg-type]
    return all(
        low - TOLERANCE <= float(weights[list(members)].sum()) <= high + TOLERANCE
        for members, low, high in stated
    )


def _scaled(rule: VolatilityTarget, history: pd.DataFrame) -> pd.Series:
    mix = pd.Series(rule.weights, dtype=float)
    recent = history[list(mix.index)].iloc[-rule.lookback :].to_numpy(dtype=np.float64)
    volatility = float(np.std(recent @ mix.to_numpy(), ddof=1)) * math.sqrt(_MONTHS)
    # written without a division first: a mix that never moved has no volatility
    calm = volatility * rule.maximum <= rule.target
    held = rule.maximum if calm else rule.target / volatility
    out = mix * held
    out[rule.defensive] = 1.0 - held
    return out


def _trend(rule: Trend, history: pd.DataFrame) -> pd.Series:
    out = pd.Series(0.0, index=list(rule.blocks))
    for name, weight in rule.weights.items():
        returns = history[name].to_numpy(dtype=np.float64)
        if rule.signal == "trailing_return":
            on = float(np.prod(1.0 + returns[-rule.lookback :])) > 1.0
        else:
            levels = np.concatenate([[1.0], np.cumprod(1.0 + returns[-(rule.lookback - 1) :])])
            on = float(levels[-1]) > float(levels.mean())
        out[name if on else rule.defensive] += weight
    return out


def _ranked(rule: Momentum, history: pd.DataFrame) -> pd.Series:
    t = len(history)
    window = history.iloc[t - rule.lookback : t - rule.skip]
    gains = {n: float(np.prod(1.0 + window[n].to_numpy(dtype=np.float64))) for n in rule.blocks}
    best = sorted(rule.universe, key=lambda n: -gains[n])[: rule.hold]  # stable: ties keep order
    out = pd.Series(0.0, index=list(rule.blocks))
    for name in best:
        slot = name
        if rule.defensive is not None and gains[name] <= gains[rule.defensive]:
            slot = rule.defensive
        out[slot] += 1.0 / rule.hold
    return out


def _estimated(
    rule: Estimated,
    history: pd.DataFrame,
    estimation: Estimation,
    limits: Limits,
    risk_free: str | None,
) -> tuple[pd.Series, bool]:
    blocks = list(rule.universe)
    known = history[blocks]
    covariance = estimation.estimate(known)
    volatilities = covariance.volatilities()
    still = [n for n in blocks if not float(volatilities[n]) > 0.0]
    if still:
        raise ValidationError(f"{', '.join(still)}: no variance in the estimation window")
    if rule.method == "inverse_volatility":
        raw = 1.0 / volatilities
        return nearest(raw / float(raw.sum()), limits, defensive=None), False
    if rule.budgets is not None:
        raw = risk_budgeting(covariance, pd.Series(rule.budgets, dtype=float)).weights
        return nearest(raw, limits, defensive=None), False
    if rule.method == "hrp":
        raw = hierarchical_risk_parity(covariance).weights
        return nearest(raw, limits, defensive=None), False
    constraints = limits.constraints(blocks, None)
    if rule.method == "maximum_diversification":
        return maximum_diversification(covariance, constraints=constraints).weights, False
    if rule.shrinkage is None:
        return minimum_variance(covariance, constraints).weights, False
    if risk_free is None:
        raise ValidationError("maximum_sharpe needs the risk-free block")
    excess = estimation.used(known.sub(history[risk_free], axis=0)).mean()
    expected = shrunk_means(excess, rule.shrinkage)
    if _best(expected, constraints) > 0.0:
        return maximum_sharpe(expected, covariance, constraints=constraints).weights, False
    return minimum_variance(covariance, constraints).weights, True


def _best(expected: pd.Series, constraints: Constraints) -> float:
    """Return the largest expected return of any weights within the limits (a linear program)."""
    names = [str(n) for n in expected.index]
    mu = expected.to_numpy(dtype=np.float64)
    rows, caps = [], []
    for members, low, high in constraints.groups.values():
        inside = np.array([float(n in members) for n in names])
        rows += [inside, -inside]
        caps += [high, -low]
    program = optimize.linprog(
        -mu,
        A_ub=np.array(rows) if rows else None,
        b_ub=np.array(caps) if caps else None,
        A_eq=np.ones((1, len(names))),
        b_eq=np.array([1.0]),
        bounds=[constraints.bounds.get(n, (0.0, 1.0)) for n in names],
        method="highs",
    )
    if program.status != 0:
        raise ValidationError("no weights meet the limits")
    return float(mu @ program.x)


def _mix(weights: Mapping[str, float], what: str = "weights") -> None:
    values = list(weights.values())
    if not values or not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValidationError(f"{what} must be given, finite and not negative")
    if abs(sum(values) - 1.0) > 1e-9:
        raise ValidationError(f"{what} must add up to 1, they add up to {sum(values):g}")


def _distinct(blocks: tuple[str, ...]) -> None:
    if not blocks or len(set(blocks)) != len(blocks):
        raise ValidationError("a rule needs at least one block, each listed once")


def _at_least(name: str, value: object, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValidationError(f"{name} must be a whole number >= {minimum}")
