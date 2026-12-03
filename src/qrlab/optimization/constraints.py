r"""Portfolio constraints, a feasibility check and the constrained solver.

Weights always sum to 1 (cash, if wanted, is an explicit asset). Optional constraints:

- ``long_only``: :math:`w_i \ge 0`;
- bounds per asset, :math:`l_i \le w_i \le u_i`;
- groups, :math:`L_g \le \sum_{i\in g} w_i \le U_g`;
- turnover from current weights, :math:`\sum_i |w_i - w_{0,i}| \le \tau`, made smooth with
  auxiliary variables :math:`u_i \ge |w_i - w_{0,i}|`.

Feasibility is checked with a linear program before solving. The solver is SciPy SLSQP; after
solving, every constraint is checked within ``TOLERANCE`` and a failure raises with the
solver's message.

SLSQP can stop with exit mode 8 ("positive directional derivative for linesearch") or 9
(iteration limit) at its optimum: ``ftol`` is at the rounding level of the objective, so near
the optimum no step lowers it by more than rounding. Such a stop is accepted only when the point
meets every constraint and passes a first-order (KKT) check: the gradient, less the best
combination of the equality gradients (free multipliers) and of the active inequality and bound
gradients (multipliers >= 0, active within ``ACTIVE``), leaves a residual of at most
``FIRST_ORDER`` relative to the largest gradient component. For a convex problem this is the
global optimum; otherwise a stationary point, as SLSQP's own success. The outcome then says
``verified_stop``; any other failure is refused with the solver's message.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

from qrlab.core.errors import ValidationError

__all__ = ["TOLERANCE", "Constraints", "SolverOutcome", "solve", "solve_ratio"]

TOLERANCE = 1e-8
SNAP = 1e-12
"""Weights this close to a bound are set exactly to it after solving."""
ACTIVE = 1e-7
"""A constraint or bound within this of its limit is active."""
FIRST_ORDER = 1e-5
"""Largest relative KKT residual at which a mode 8 or 9 stop is accepted (module note)."""


@dataclass(frozen=True)
class Constraints:
    r"""Explicit constraints; every field is required (use empty mappings and ``None``).

    Parameters
    ----------
    long_only
        Forbid negative weights.
    bounds
        ``asset -> (min, max)``; assets not listed are bounded only by ``long_only``.
    groups
        ``name -> (assets, min, max)`` on the sum of the group's weights.
    turnover
        Maximum :math:`\sum|w-w_0|`, or ``None``.
    current
        Current weights :math:`w_0` (required with ``turnover``), summing to 1.
    """

    long_only: bool
    bounds: Mapping[str, tuple[float, float]]
    groups: Mapping[str, tuple[tuple[str, ...], float, float]]
    turnover: float | None
    current: pd.Series | None

    def __post_init__(self) -> None:
        """Validate the constraint values (feasibility is checked against the assets later)."""
        if not isinstance(self.long_only, bool):
            raise ValidationError("long_only must be True or False")
        for asset, (low, high) in self.bounds.items():
            if not (math.isfinite(low) and math.isfinite(high)) or low > high:
                raise ValidationError(f"bounds of {asset} must be finite with min <= max")
        for name, (members, low, high) in self.groups.items():
            if not members or low > high:
                raise ValidationError(f"group {name} needs assets and min <= max")
        if (self.turnover is None) != (self.current is None):
            raise ValidationError("turnover and current weights go together")
        if self.turnover is not None and not (math.isfinite(self.turnover) and self.turnover >= 0):
            raise ValidationError("turnover must be a finite number >= 0")
        if self.current is not None and abs(float(self.current.sum()) - 1.0) > TOLERANCE:
            raise ValidationError("current weights must sum to 1")

    def describe(self) -> str:
        """Return a one-line description for reports."""
        parts = ["long-only" if self.long_only else "long-short", "fully invested"]
        if self.bounds:
            parts.append(f"{len(self.bounds)} asset bounds")
        if self.groups:
            parts.append(f"{len(self.groups)} groups")
        if self.turnover is not None:
            parts.append(f"turnover <= {self.turnover:.2%}")
        return ", ".join(parts)


@dataclass(frozen=True)
class SolverOutcome:
    """Weights found by the solver, with diagnostics.

    ``verified_stop`` is True when SLSQP stopped in exit mode 8 or 9 and the point was
    accepted by the first-order check (module note).
    """

    weights: np.ndarray
    objective: float
    iterations: int
    active: tuple[str, ...]
    verified_stop: bool = False


_CHECKED_STOPS = (8, 9)
"""SLSQP's exit modes for a failed line search and for the iteration limit."""


def _kkt_residual(
    x: np.ndarray,
    jac: Callable[[np.ndarray], np.ndarray],
    bounds: list[Any],
    constraints: list[Any],
) -> float:
    """Return the first-order residual at ``x``, relative to the largest gradient (module note).

    ``bounds`` and ``constraints`` are in SLSQP's form: ``(low, high)`` with None for no
    limit, and dicts with ``type`` ("eq" or "ineq", meaning ``fun(x) >= 0``), ``fun`` and
    ``jac``. A zero gradient is stationary.
    """
    g = np.asarray(jac(x), dtype=np.float64)
    scale = float(np.max(np.abs(g)))
    if scale == 0.0:
        return 0.0
    free: list[np.ndarray] = []
    signed: list[np.ndarray] = []
    for c in constraints:
        rows = np.atleast_2d(np.asarray(c["jac"](x), dtype=np.float64))
        if c["type"] == "eq":
            free.extend(rows)
        else:
            values = np.atleast_1d(np.asarray(c["fun"](x), dtype=np.float64))
            signed.extend(rows[values <= ACTIVE])
    for i, (low, high) in enumerate(bounds):
        unit = np.zeros(len(x))
        unit[i] = 1.0
        if low is not None and x[i] - low <= ACTIVE:
            signed.append(unit)
        if high is not None and high - x[i] <= ACTIVE:
            signed.append(-unit)
    if not free and not signed:
        return 1.0
    columns = np.array(free + signed).T
    fit = optimize.lsq_linear(
        columns,
        g,
        bounds=([-np.inf] * len(free) + [0.0] * len(signed), np.inf),
        method="bvls",
    )
    return float(np.max(np.abs(g - columns @ fit.x))) / scale


def _slsqp(
    fun: Callable[[np.ndarray], float],
    start: np.ndarray,
    meets_constraints: Callable[[np.ndarray], bool],
    *,
    jac: Callable[[np.ndarray], np.ndarray],
    bounds: list[Any],
    constraints: list[Any],
) -> tuple[Any, str | None, bool]:
    """Return SLSQP's result, why it is refused (None if not), and whether it was verified."""
    result = optimize.minimize(
        fun,
        start,
        jac=jac,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-15, "maxiter": 2000},
    )
    if result.success:
        return result, None, False
    refusal = f"optimisation failed: {result.message}"
    x = np.asarray(result.x, dtype=np.float64)
    if result.status not in _CHECKED_STOPS or not meets_constraints(x):
        return result, refusal, False
    residual = _kkt_residual(x, jac, bounds, constraints)
    if residual > FIRST_ORDER:
        return (
            result,
            f"{refusal}; first-order residual {residual:.1e} above {FIRST_ORDER:.0e}",
            False,
        )
    return result, None, True


def solve(
    assets: list[str],
    objective: Callable[[np.ndarray], float],
    gradient: Callable[[np.ndarray], np.ndarray],
    constraints: Constraints,
    *,
    equalities: tuple[tuple[np.ndarray, float], ...] = (),
) -> SolverOutcome:
    """Minimise ``objective(w)`` subject to ``constraints`` and extra ``a'w = b`` equalities."""
    n = len(assets)
    lower, upper = _bounds(assets, constraints)
    groups = _groups(assets, constraints)
    w0 = _current(assets, constraints)
    start = _feasible_point(n, lower, upper, groups, w0, constraints.turnover, equalities)
    extra = n if w0 is not None else 0

    def f(x: np.ndarray) -> float:
        return objective(x[:n])

    def g(x: np.ndarray) -> np.ndarray:
        return np.concatenate([gradient(x[:n]), np.zeros(extra)])

    cons: list[Any] = [
        {
            "type": "eq",
            "fun": lambda x: np.sum(x[:n]) - 1.0,
            "jac": lambda x: _pad(np.ones(n), extra),
        }
    ]
    for a, b in equalities:
        cons.append(
            {
                "type": "eq",
                "fun": lambda x, a=a, b=b: a @ x[:n] - b,
                "jac": lambda x, a=a: _pad(a, extra),
            }
        )
    for mask, low, high in groups:
        cons.append(
            {
                "type": "ineq",
                "fun": lambda x, m=mask, lo=low: m @ x[:n] - lo,
                "jac": lambda x, m=mask: _pad(m, extra),
            }
        )
        cons.append(
            {
                "type": "ineq",
                "fun": lambda x, m=mask, hi=high: hi - m @ x[:n],
                "jac": lambda x, m=mask: _pad(-m, extra),
            }
        )
    if w0 is not None:
        eye = np.eye(n)
        cons.append(
            {
                "type": "ineq",
                "fun": lambda x: x[n:] - (x[:n] - w0),
                "jac": lambda x: np.hstack([-eye, eye]),
            }
        )
        cons.append(
            {
                "type": "ineq",
                "fun": lambda x: x[n:] + (x[:n] - w0),
                "jac": lambda x: np.hstack([eye, eye]),
            }
        )
        tau = float(constraints.turnover or 0.0)
        cons.append(
            {
                "type": "ineq",
                "fun": lambda x: tau - np.sum(x[n:]),
                "jac": lambda x: np.concatenate([np.zeros(n), -np.ones(n)]),
            }
        )
    box = [
        (lo if math.isfinite(lo) else None, hi if math.isfinite(hi) else None)
        for lo, hi in zip(lower, upper, strict=True)
    ] + [(0.0, None)] * extra

    def checked(x: np.ndarray) -> tuple[np.ndarray, list[str]]:
        w = np.asarray(x[:n], dtype=np.float64)
        # snap solver noise (|w - bound| <= SNAP) onto the bound, so a weight meant to be 0 is 0
        w = np.where(np.abs(w - lower) <= SNAP, lower, w)
        w = np.where(np.abs(w - upper) <= SNAP, upper, w)
        return w, _violations(w, lower, upper, groups, w0, constraints.turnover, equalities)

    result, refusal, verified = _slsqp(
        f, start, lambda x: not checked(x)[1], jac=g, bounds=box, constraints=cons
    )
    w, problems = checked(result.x)
    if problems:
        raise ValidationError(f"optimisation failed: {result.message}; {problems}")
    if refusal is not None:
        raise ValidationError(refusal)
    active = tuple(
        a
        for a, wi, lo, hi in zip(assets, w, lower, upper, strict=True)
        if abs(wi - lo) <= ACTIVE or abs(wi - hi) <= ACTIVE
    )
    return SolverOutcome(w, float(objective(w)), int(result.nit), active, verified)


def solve_ratio(
    assets: list[str], mu: np.ndarray, sigma: np.ndarray, constraints: Constraints
) -> SolverOutcome:
    r"""Maximise :math:`\mu^\top w/\sqrt{w^\top\Sigma w}` under long-only bounds and groups.

    Charnes-Cooper: with :math:`y = \kappa w`, :math:`\kappa = \mathbf 1^\top y > 0` and
    :math:`\mu^\top y = 1`, the problem becomes :math:`\min y^\top\Sigma y` subject to
    :math:`y \ge 0` and the constraints made homogeneous: :math:`y_i - l_i\mathbf 1^\top y \ge 0`,
    :math:`u_i\mathbf 1^\top y - y_i \ge 0`, and likewise for each group. It is convex, and
    :math:`w = y/\mathbf 1^\top y`. The ratio's numerator must be positive for some feasible
    :math:`w`; a linear program finds the feasible :math:`w` with the largest :math:`\mu^\top w`,
    which is also the start. Turnover is not supported.
    """
    if not constraints.long_only:
        raise ValidationError("the ratio optimisers are long-only: set long_only")
    if constraints.turnover is not None:
        raise ValidationError("the ratio optimisers do not support a turnover limit")
    n = len(assets)
    lower, upper = _bounds(assets, constraints)
    groups = _groups(assets, constraints)
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    for mask, low, high in groups:
        a_ub += [-mask, mask]
        b_ub += [-low, high]
    box = [(lo, hi if math.isfinite(hi) else None) for lo, hi in zip(lower, upper, strict=True)]
    lp = optimize.linprog(
        -mu,
        A_ub=np.array(a_ub) if a_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.ones((1, n)),
        b_eq=np.array([1.0]),
        bounds=box,
        method="highs",
    )
    if lp.status != 0:
        raise ValidationError(f"constraints are infeasible: {lp.message}")
    best = float(mu @ lp.x)
    if not best > 0:
        raise ValidationError(
            "no portfolio within the constraints has a positive numerator (expected excess return)"
        )
    ones = np.ones(n)
    rows = []
    for i in range(n):
        unit = np.eye(n)[i]
        if lower[i] > 0:
            rows.append(unit - lower[i] * ones)
        if math.isfinite(upper[i]):
            rows.append(upper[i] * ones - unit)
    for mask, low, high in groups:
        rows += [mask - low * ones, high * ones - mask]
    homogeneous = np.array(rows)  # never empty: bounds are finite and a group gives two rows
    cons: list[Any] = [
        {"type": "eq", "fun": lambda y: mu @ y - 1.0, "jac": lambda y: mu},
        {"type": "ineq", "fun": lambda y: homogeneous @ y, "jac": lambda y: homogeneous},
    ]

    def variance(y: np.ndarray) -> float:
        return float(y @ sigma @ y)

    def gradient(y: np.ndarray) -> np.ndarray:
        return np.asarray(2.0 * sigma @ y, dtype=np.float64)

    def checked(x: np.ndarray) -> tuple[np.ndarray, list[str]]:
        y = np.clip(np.asarray(x, dtype=np.float64), 0.0, None)
        w = y / y.sum()
        w = np.where(np.abs(w - lower) <= SNAP, lower, w)
        w = np.where(np.abs(w - upper) <= SNAP, upper, w)
        return w, _violations(w, lower, upper, groups, None, None, ())

    result, refusal, verified = _slsqp(
        variance,
        np.asarray(lp.x, dtype=np.float64) / best,
        lambda x: not checked(x)[1],
        jac=gradient,
        bounds=[(0.0, None)] * n,
        constraints=cons,
    )
    w, problems = checked(result.x)
    if problems:
        raise ValidationError(f"optimisation failed: {result.message}; {problems}")
    if refusal is not None:
        raise ValidationError(refusal)
    active = tuple(
        a
        for a, wi, lo, hi in zip(assets, w, lower, upper, strict=True)
        if abs(wi - lo) <= ACTIVE or abs(wi - hi) <= ACTIVE
    )
    ratio = float(w @ mu / math.sqrt(w @ sigma @ w))
    return SolverOutcome(w, ratio, int(result.nit), active, verified)


def _pad(row: np.ndarray, extra: int) -> np.ndarray:
    return np.concatenate([row, np.zeros(extra)])


def _bounds(assets: list[str], c: Constraints) -> tuple[np.ndarray, np.ndarray]:
    unknown = sorted(set(c.bounds) - set(assets))
    if unknown:
        raise ValidationError(f"bounds for unknown assets {unknown}")
    floor = 0.0 if c.long_only else -math.inf
    lower = np.array([max(floor, c.bounds.get(a, (floor, math.inf))[0]) for a in assets])
    upper = np.array([c.bounds.get(a, (floor, math.inf))[1] for a in assets])
    if (lower > upper).any():
        raise ValidationError("bounds conflict with long_only")
    return lower, upper


def _groups(assets: list[str], c: Constraints) -> list[tuple[np.ndarray, float, float]]:
    out = []
    for name, (members, low, high) in c.groups.items():
        unknown = sorted(set(members) - set(assets))
        if unknown:
            raise ValidationError(f"group {name} names unknown assets {unknown}")
        out.append((np.array([1.0 if a in members else 0.0 for a in assets]), low, high))
    return out


def _current(assets: list[str], c: Constraints) -> np.ndarray | None:
    if c.current is None:
        return None
    if set(c.current.index) != set(assets):
        raise ValidationError("current weights must cover exactly the assets")
    return c.current.reindex(assets).to_numpy(dtype=np.float64)


def _feasible_point(
    n: int,
    lower: np.ndarray,
    upper: np.ndarray,
    groups: list[tuple[np.ndarray, float, float]],
    w0: np.ndarray | None,
    turnover: float | None,
    equalities: tuple[tuple[np.ndarray, float], ...],
) -> np.ndarray:
    """Solve a linear feasibility problem; raise if the constraints cannot all hold."""
    extra = n if w0 is not None else 0
    a_eq = [_pad(np.ones(n), extra)] + [_pad(a, extra) for a, _ in equalities]
    b_eq = [1.0] + [b for _, b in equalities]
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    for mask, low, high in groups:
        a_ub += [_pad(-mask, extra), _pad(mask, extra)]
        b_ub += [-low, high]
    if w0 is not None:
        eye = np.eye(n)
        a_ub += list(np.hstack([eye, -eye])) + list(np.hstack([-eye, -eye]))
        b_ub += list(w0) + list(-w0)
        a_ub.append(np.concatenate([np.zeros(n), np.ones(n)]))
        b_ub.append(float(turnover or 0.0))
    box = [
        (lo if math.isfinite(lo) else None, hi if math.isfinite(hi) else None)
        for lo, hi in zip(lower, upper, strict=True)
    ] + [(0.0, None)] * extra
    lp = optimize.linprog(
        np.zeros(n + extra),
        A_ub=np.array(a_ub) if a_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.array(a_eq),
        b_eq=np.array(b_eq),
        bounds=box,
        method="highs",
    )
    if lp.status != 0:
        raise ValidationError(f"constraints are infeasible: {lp.message}")
    return np.asarray(lp.x, dtype=np.float64)


def _violations(
    w: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    groups: list[tuple[np.ndarray, float, float]],
    w0: np.ndarray | None,
    turnover: float | None,
    equalities: tuple[tuple[np.ndarray, float], ...],
) -> list[str]:
    problems = []
    if abs(w.sum() - 1.0) > TOLERANCE:
        problems.append(f"weights sum to {w.sum()}")
    if (w < lower - TOLERANCE).any() or (w > upper + TOLERANCE).any():
        problems.append("bounds")
    for mask, low, high in groups:
        total = float(mask @ w)
        if total < low - TOLERANCE or total > high + TOLERANCE:
            problems.append("group bounds")
    if w0 is not None and float(np.abs(w - w0).sum()) > float(turnover or 0.0) + TOLERANCE:
        problems.append("turnover")
    for a, b in equalities:
        if abs(float(a @ w) - b) > TOLERANCE:
            problems.append("target")
    return problems
