r"""Risk contributions and portfolio construction on building blocks (design note 14.5b).

Everything here is estimated on one stated window of block returns, so every number is
**in-sample**. Conventions, explicit:

- returns are simple, one row per period; :math:`P` periods per year;
- annual figures are per-period means times :math:`P` and per-period volatilities times
  :math:`\sqrt P` (the mean-variance convention); a typed annual expected return or risk-free
  rate is divided by :math:`P`;
- the historical expected shortfall is per period, at the stated confidence;
- the stability check re-runs every method on stationary-bootstrap resamples of the window
  (Politis and Romano 1994), the same resamples for every method.

Methods: ``minimum_variance``, ``maximum_diversification`` and ``maximum_sharpe`` take the
stated constraints (bounds and groups); ``risk_parity`` (equal risk budgets), ``risk_budgeting``
(stated budgets) and ``hrp`` do not, and the weights they give are checked against the
constraints instead. A turnover limit from today's weights binds ``minimum_variance`` and the
frontier only; the other methods are computed without it and checked against it (note 22.10d).

Expected returns may come from Black-Litterman (He and Litterman 1999): the prior
:math:`\pi = \delta \Sigma w_{mkt}` is the excess return the market weights imply, the views'
uncertainty is :math:`\Omega = \mathrm{diag}(\tau P \Sigma P^\top)`, and the posterior is computed
per period and reported per year (it does not depend on the frequency).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize

from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.core.series import NanPolicy
from qrlab.optimization import (
    Constraints,
    OptimizationResult,
    black_litterman,
    efficient_frontier,
    hierarchical_risk_parity,
    maximum_diversification,
    maximum_sharpe,
    minimum_variance,
    risk_budgeting,
)
from qrlab.risk import (
    CovarianceEstimate,
    effective_number_of_bets,
    historical_es_contributions,
    ledoit_wolf_covariance,
    sample_covariance,
    volatility_contributions,
)
from qrlab.stats import stationary_bootstrap_indices

__all__ = [
    "CONSTRAINED",
    "CONSTRUCTION_METHODS",
    "ESTIMATORS",
    "TURNOVER_BOUND",
    "BlackLittermanReturns",
    "View",
    "black_litterman_returns",
    "black_litterman_table",
    "constraint_binding",
    "constraint_breaks",
    "construct",
    "estimate_covariance",
    "excess_returns",
    "frontier_table",
    "risk_table",
    "stability_table",
    "turnover",
    "window_moments",
]

CONSTRUCTION_METHODS = (
    "minimum_variance",
    "risk_parity",
    "risk_budgeting",
    "maximum_diversification",
    "hrp",
    "maximum_sharpe",
)
"""The construction methods, in the order they are reported."""
CONSTRAINED = frozenset({"minimum_variance", "maximum_diversification", "maximum_sharpe"})
"""The methods that take bounds and groups; the frontier takes them too."""
TURNOVER_BOUND = frozenset({"minimum_variance"})
"""The methods a turnover limit binds; the frontier too. The others are checked against it."""
ESTIMATORS = ("sample", "ledoit_wolf")
_TOLERANCE = 1e-8
_BINDING = 1e-7


def estimate_covariance(window: pd.DataFrame, estimator: str) -> CovarianceEstimate:
    """Return the window's covariance, ``sample`` or ``ledoit_wolf``; no missing values."""
    if estimator not in ESTIMATORS:
        raise ValidationError(f"covariance must be one of {list(ESTIMATORS)}, got {estimator!r}")
    if len(window) <= window.shape[1]:
        raise ValidationError(
            f"the window has {len(window)} periods; the covariance of {window.shape[1]} blocks "
            f"needs at least {window.shape[1] + 1}"
        )
    fit = sample_covariance if estimator == "sample" else ledoit_wolf_covariance
    return fit(window, kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE)


def window_moments(window: pd.DataFrame, *, periods_per_year: int) -> pd.DataFrame:
    r"""Return each block's annual mean, annual volatility and the standard error of the mean.

    The standard error is :math:`P\,s/\sqrt n`: how far the window's annual mean may be from
    the true one, the least reliable input of all.
    """
    n = len(window)
    mean = window.mean() * periods_per_year
    sd = window.std(ddof=1)
    out = pd.DataFrame(
        {
            "annual_mean": mean,
            "annual_volatility": sd * math.sqrt(periods_per_year),
            "standard_error_of_mean": sd / math.sqrt(n) * periods_per_year,
            "periods": float(n),
        }
    )
    out.index.name = "block"
    return out


def construct(
    method: str,
    covariance: CovarianceEstimate,
    *,
    constraints: Constraints,
    excess: pd.Series | None,
    budgets: pd.Series | None = None,
) -> OptimizationResult:
    """Return one method's weights; ``excess`` are per-period expected excess returns.

    ``constraints`` bind only the methods in :data:`CONSTRAINED`, and their turnover only those
    in :data:`TURNOVER_BOUND`; ``excess`` is needed by ``maximum_sharpe`` only, ``budgets``
    (risk shares summing to 1) by ``risk_budgeting`` only.
    """
    if method not in TURNOVER_BOUND:
        constraints = _without_turnover(constraints)
    if method == "minimum_variance":
        return minimum_variance(covariance, constraints)
    if method == "risk_parity":
        n = len(covariance.matrix)
        return risk_budgeting(covariance, pd.Series(1.0 / n, index=covariance.matrix.index))
    if method == "risk_budgeting":
        if budgets is None:
            raise ValidationError("risk_budgeting needs risk_budgets, a share per block")
        return risk_budgeting(covariance, budgets)
    if method == "maximum_diversification":
        return maximum_diversification(covariance, constraints=constraints)
    if method == "hrp":
        return hierarchical_risk_parity(covariance)
    if method == "maximum_sharpe":
        if excess is None:
            raise ValidationError("maximum_sharpe needs expected returns and a risk-free rate")
        return maximum_sharpe(excess, covariance, constraints=constraints)
    raise ValidationError(f"unknown method {method!r}; choose from {list(CONSTRUCTION_METHODS)}")


def _without_turnover(constraints: Constraints) -> Constraints:
    if constraints.turnover is None:
        return constraints
    return Constraints(
        long_only=constraints.long_only, bounds=constraints.bounds, groups=constraints.groups,
        turnover=None, current=None,
    )  # fmt: skip


def turnover(weights: pd.Series, constraints: Constraints) -> float | None:
    """Return the sum of all trades from the constraints' current weights, or ``None``."""
    if constraints.current is None:
        return None
    current = constraints.current.reindex(weights.index, fill_value=0.0)
    return float((weights.astype(float) - current.astype(float)).abs().sum())


def _stated(weights: pd.Series, constraints: Constraints) -> list[tuple[str, float, float, float]]:
    """Return every stated bound and group with the weights' value: (name, value, min, max)."""
    out = [
        (block, float(weights.get(block, 0.0)), low, high)
        for block, (low, high) in constraints.bounds.items()
    ]
    out += [
        (name, float(sum(float(weights.get(m, 0.0)) for m in members)), low, high)
        for name, (members, low, high) in constraints.groups.items()
    ]
    return out


def constraint_breaks(weights: pd.Series, constraints: Constraints) -> str:
    """Return the stated constraints the weights break, ``"; "``-separated (empty if none)."""
    found = [
        f"{name} {value:.1%} outside [{low:.0%}, {high:.0%}]"
        for name, value, low, high in _stated(weights, constraints)
        if value < low - _TOLERANCE or value > high + _TOLERANCE
    ]
    moved = turnover(weights, constraints)
    if moved is not None and moved > float(constraints.turnover or 0.0) + _TOLERANCE:
        found.append(f"turnover {moved:.1%} above {constraints.turnover:.0%}")
    return "; ".join(found)


def constraint_binding(weights: pd.Series, constraints: Constraints) -> str:
    """Return the stated constraints the weights sit on (within 1e-7), ``"; "``-separated."""
    found = []
    for name, value, low, high in _stated(weights, constraints):
        if abs(value - low) <= _BINDING:
            found.append(f"{name} at its min {low:.0%}")
        elif abs(value - high) <= _BINDING:
            found.append(f"{name} at its max {high:.0%}")
    moved = turnover(weights, constraints)
    if moved is not None and abs(moved - float(constraints.turnover or 0.0)) <= _BINDING:
        found.append(f"turnover at its max {constraints.turnover:.0%}")
    return "; ".join(found)


def risk_table(
    weights: pd.Series,
    covariance: CovarianceEstimate,
    window: pd.DataFrame,
    *,
    confidence: float,
    periods_per_year: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Return each block's share of the volatility and of the expected shortfall, and totals.

    Volatility contributions are Euler's and add up to the annual volatility; expected
    shortfall contributions are those of the window's worst periods and add up to the
    portfolio's historical expected shortfall per period.
    """
    full = weights.reindex(covariance.matrix.index, fill_value=0.0).astype(float)
    vol = volatility_contributions(covariance, full)
    es = historical_es_contributions(
        window, full, confidence=confidence, kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE
    )
    scale = math.sqrt(periods_per_year)
    table = pd.DataFrame(
        {
            "weight": full,
            "volatility_contribution": vol.component * scale,
            "volatility_share": vol.share,
            "es_contribution": es.component,
            "es_share": es.share,
        }
    )
    table.index.name = "block"
    totals = {
        "annual_volatility": vol.total * scale,
        "es_per_period": es.total,
        "effective_bets": effective_number_of_bets(covariance, full),
    }
    return table, totals


def _highest_expected(expected: pd.Series, constraints: Constraints) -> float:
    r"""Return the largest ``expected @ w`` over the long-only weights meeting the constraints.

    A turnover limit adds a variable per asset, :math:`u_i \ge |w_i - w_{0,i}|`, with
    :math:`\sum u_i \le \tau`.
    """
    assets = list(expected.index)
    n = len(assets)
    moves = constraints.current is not None
    width = 2 * n if moves else n
    box: list[tuple[float, float | None]] = [constraints.bounds.get(a, (0.0, 1.0)) for a in assets]
    box += [(0.0, None)] * (width - n)
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    for members, low, high in constraints.groups.values():
        mask = np.array([1.0 if a in members else 0.0 for a in assets] + [0.0] * (width - n))
        a_ub += [-mask, mask]
        b_ub += [-low, high]
    if constraints.current is not None:
        current = constraints.current.reindex(assets, fill_value=0.0).to_numpy(dtype=float)
        eye = np.eye(n)
        for i in range(n):  # w_i - u_i <= w0_i and -w_i - u_i <= -w0_i
            a_ub += [np.concatenate([eye[i], -eye[i]]), np.concatenate([-eye[i], -eye[i]])]
            b_ub += [float(current[i]), float(-current[i])]
        a_ub.append(np.concatenate([np.zeros(n), np.ones(n)]))
        b_ub.append(float(constraints.turnover or 0.0))
    lp = optimize.linprog(
        np.concatenate([-expected.to_numpy(dtype=float), np.zeros(width - n)]),
        A_ub=np.array(a_ub) if a_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.concatenate([np.ones(n), np.zeros(width - n)]).reshape(1, -1),
        b_eq=np.array([1.0]),
        bounds=box,
        method="highs",
    )
    assert lp.status == 0, lp.message  # minimum variance found a feasible point already
    return float(-np.asarray(lp.fun))


def frontier_table(
    expected: pd.Series,
    covariance: CovarianceEstimate,
    constraints: Constraints,
    *,
    points: int,
    periods_per_year: int,
) -> pd.DataFrame:
    """Return the constrained efficient frontier from minimum variance to the highest return.

    ``expected`` are per-period expected returns; the table is annual, one row per point with
    its target return, volatility and weights.
    """
    if points < 2:
        raise ValidationError("the frontier needs at least 2 points")
    expected = expected.reindex(covariance.matrix.index)
    lowest = minimum_variance(covariance, constraints).weights.to_numpy(dtype=float)
    low = float(lowest @ expected.to_numpy(dtype=float))
    high = _highest_expected(expected, constraints)
    targets = [low + (high - low) * k / (points - 1) for k in range(points)]
    # The end point is a vertex of the feasible set; stop a hair inside it for the solver.
    targets[-1] = high - 1e-9 * max(abs(high), 1e-12)
    results = efficient_frontier(expected, covariance, constraints, targets=targets)
    sigma = covariance.matrix.to_numpy(dtype=float)
    rows = []
    for k, result in enumerate(results):
        w = result.weights.to_numpy(dtype=float)
        rows.append(
            {
                "point": k + 1,
                "annual_return": float(w @ expected.to_numpy(dtype=float)) * periods_per_year,
                "annual_volatility": math.sqrt(float(w @ sigma @ w) * periods_per_year),
                **{str(block): float(v) for block, v in result.weights.items()},
            }
        )
    return pd.DataFrame(rows)


def stability_table(
    window: pd.DataFrame,
    methods: Sequence[str],
    *,
    estimator: str,
    constraints: Constraints,
    typed_expected: pd.Series | None,
    risk_free: float | None,
    resamples: int,
    mean_block_length: float,
    rng: np.random.Generator,
    budgets: pd.Series | None = None,
    expected_of: Callable[[CovarianceEstimate], pd.Series] | None = None,
) -> pd.DataFrame:
    """Re-run every method on the same stationary-bootstrap resamples of the window.

    Each resample re-estimates the covariance with ``estimator`` and, unless the expected
    returns are typed (per period), the means. Returns, per method and block, the 5th, 50th and
    95th percentiles of the weight over the resamples where the method succeeded, and how many
    failed (for instance, maximum Sharpe on a resample with no positive excess mean).
    ``expected_of`` recomputes the per-period expected returns from each resample's covariance
    (Black-Litterman: the views stay, the equilibrium moves with the window).
    """
    indices = stationary_bootstrap_indices(
        len(window), mean_block_length=mean_block_length, n_resamples=resamples, rng=rng
    )
    found: dict[str, list[np.ndarray]] = {m: [] for m in methods}
    failed = dict.fromkeys(methods, 0)
    for rows in indices:
        sample = window.iloc[rows].set_axis(window.index)  # order does not matter here
        covariance = estimate_covariance(sample, estimator)
        typed = typed_expected if expected_of is None else expected_of(covariance)
        excess = excess_returns(sample, typed, risk_free)
        for method in methods:
            try:
                result = construct(
                    method, covariance, constraints=constraints, excess=excess, budgets=budgets
                )
            except ValidationError:
                failed[method] += 1
                continue
            found[method].append(result.weights.to_numpy(dtype=float))
    out = []
    for method in methods:
        stack = np.array(found[method]) if found[method] else None
        for j, block in enumerate(window.columns):
            column = stack[:, j] if stack is not None else np.array([math.nan])
            p5, p50, p95 = np.percentile(column, [5, 50, 95])
            out.append(
                {
                    "method": method,
                    "block": str(block),
                    "p5": float(p5),
                    "p50": float(p50),
                    "p95": float(p95),
                    "spread": float(p95 - p5),
                    "resamples": resamples,
                    "failed": failed[method],
                }
            )
    return pd.DataFrame(out)


def excess_returns(
    window: pd.DataFrame, typed: pd.Series | None, risk_free: float | None
) -> pd.Series | None:
    """Return per-period expected excess returns (typed or the window's means), or None.

    Without a risk-free rate there is no excess return, and ``maximum_sharpe`` cannot run.
    """
    if risk_free is None:
        return None
    expected = typed if typed is not None else window.mean()
    return expected.reindex(window.columns) - risk_free


# ------------------------------------------------------------------------------ Black-Litterman
@dataclass(frozen=True)
class View:
    """A view: a combination of blocks (``weights``) and its annual excess return.

    Coefficients that sum to zero are a relative view (one block beats another); others are
    absolute.
    """

    weights: Mapping[str, float]
    excess: float


@dataclass(frozen=True)
class BlackLittermanReturns:
    """The prior and the posterior expected excess returns, per year."""

    prior: pd.Series
    posterior: pd.Series


def black_litterman_returns(
    covariance: CovarianceEstimate, *, market: pd.Series, risk_aversion: float, tau: float,
    views: Sequence[View], periods_per_year: int,
) -> BlackLittermanReturns:  # fmt: skip
    """Return Black-Litterman's prior and posterior annual excess returns.

    ``covariance`` is per period; ``market`` holds a weight per block, summing to 1. The views
    are annual and divided by ``periods_per_year``; the results are multiplied back.
    """
    blocks = [str(b) for b in covariance.matrix.index]
    if set(map(str, market.index)) != set(blocks):
        raise ValidationError("market needs a weight for every chosen block, and no other")
    if abs(float(market.sum()) - 1.0) > 1e-9:
        raise ValidationError(f"market weights must sum to 1, got {float(market.sum()):.6g}")
    rows = []
    for k, view in enumerate(views, start=1):
        unknown = sorted(set(view.weights) - set(blocks))
        if unknown:
            raise ValidationError(f"view {k} names blocks not chosen: {unknown}")
        if not any(float(c) != 0.0 for c in view.weights.values()):
            raise ValidationError(f"view {k} needs a coefficient other than zero")
        rows.append([float(view.weights.get(b, 0.0)) for b in blocks])
    p = pd.DataFrame(rows, columns=blocks, index=[f"view_{k}" for k in range(1, len(rows) + 1)])
    q = pd.Series([v.excess / periods_per_year for v in views], index=p.index, dtype=float)
    found = black_litterman(
        covariance, market_weights=market.rename(index=str).astype(float),
        risk_aversion=risk_aversion, tau=tau, views=p, view_returns=q, omega=None,
    )  # fmt: skip
    return BlackLittermanReturns(
        prior=found.prior.reindex(blocks) * periods_per_year,
        posterior=found.mean.reindex(blocks) * periods_per_year,
    )


def black_litterman_table(
    found: BlackLittermanReturns, *, market: pd.Series, views: Sequence[View], risk_free: float
) -> pd.DataFrame:
    """Return per block the market weight and the annual prior and posterior, then the views.

    Block rows: ``market_weight``, ``prior`` and ``posterior`` (excess), ``total_prior`` and
    ``total_posterior`` (plus ``risk_free``). View rows: ``target`` (the view's excess return)
    and ``posterior`` (what the posterior gives the same combination), and its prior.
    """
    blocks = list(found.prior.index)
    out = pd.DataFrame(
        {
            "market_weight": market.rename(index=str).reindex(blocks).astype(float),
            "prior": found.prior,
            "posterior": found.posterior,
            "total_prior": found.prior + risk_free,
            "total_posterior": found.posterior + risk_free,
            "target": math.nan,
        }
    )
    for k, view in enumerate(views, start=1):
        combination = pd.Series(view.weights, dtype=float).reindex(blocks, fill_value=0.0)
        out.loc[f"view_{k}"] = {
            "market_weight": math.nan,
            "prior": float(combination.to_numpy() @ found.prior.to_numpy()),
            "posterior": float(combination.to_numpy() @ found.posterior.to_numpy()),
            "total_prior": math.nan,
            "total_posterior": math.nan,
            "target": float(view.excess),
        }
    out.index.name = "row"
    return out
