r"""The future lab: candidates projected on the same simulated paths (design note 14.3a).

One **scenario** is simulated once and shared by every candidate (common random numbers), so a
difference between two candidates comes from their weights, not from different draws. A
scenario comes from exactly one of five methods, never mixed:

- ``estimated``: the mean and covariance of the log returns of the blocks (and of inflation)
  over a stated window (:func:`qrlab.simulation.log_moments`), then normal or Student-t
  draws;
- ``bootstrap``: whole rows of the window, in stationary-bootstrap blocks of a stated mean
  length (:func:`qrlab.simulation.bootstrap_returns`);
- ``typed``: the owner's annual mean log return, volatility and correlations, converted to a
  period of :math:`1/P` year as :math:`\mu/P` and :math:`\sigma/\sqrt{P}`, with a constant
  inflation;
- ``copula`` (16.3b): each block's and inflation's own values in the window, drawn by the
  inverse of their empirical distribution (each value with probability :math:`1/n`, so
  nothing beyond the window can happen), tied together by a Gaussian, Student-t or Clayton
  copula fitted to the window's ranks (:mod:`qrlab.risk.copula`). Each period is drawn
  independently of the last: there is no volatility clustering;
- ``regimes`` (16.4b): a two- or three-state Markov-switching normal model of the window's log
  returns, blocks and inflation jointly (:mod:`qrlab.risk.regimes`). A path starts from the
  window's last regime probabilities moved one step by the chain, then follows the chain, each
  period drawn from its regime: bad periods come in runs. Its volatility change does not apply
  (there is no single mean to stretch around without changing the draws).

With ``estimated``, ``bootstrap``, ``copula`` and ``regimes``, inflation is one more column
of the window, simulated jointly with the blocks: each path then has its own inflation
(``project(..., inflation_paths=)``).

With **estimation uncertainty** (22.14) ``estimated`` and ``bootstrap`` do not take the window's
estimate as a fact: each path draws its own moments, or its own resampled window, before its
returns. The bands widen with the horizon as they should; their centre does not move. Such a
bootstrap still falls short of its claim on short windows, where a few long blocks cannot show
how variable a window is.

The assumptions table states, per block, the annual mean log return and volatility and the
**standard error of the mean**, :math:`\sigma_{annual}/\sqrt{\text{years}}`: how little a
window says about the expected return.

**Sensitivity** (14.3b) changes one assumption at a time on **the same draws**: the scenario's
paths are transformed, not drawn again. Lowering every block's mean by :math:`s` a year
multiplies each period's gross return by :math:`e^{-s/P}`; raising volatility by 25 %
stretches each period's log return around its mean, :math:`\mu + 1.25(\ell - \mu)`; raising
inflation by one point multiplies each gross inflation by :math:`e^{0.01/P}` (or adds one
point to a constant inflation). For normal and Student-t draws this is exactly what drawing
again with the changed moments and the same seed gives, estimation uncertainty included (a
path's own mean is stretched with the rest). For the copula, the stretch keeps
every value's rank, so it is exactly a new draw, with the same seed, from the window stretched
the same way. The bootstrap has no mean to stretch around: its volatility change is listed as
not applicable.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.core.series import NanPolicy
from qrlab.risk.copula import MIN_OBSERVATIONS, CopulaFit, copula_uniforms, fit_copula
from qrlab.risk.copula import pseudo_observations as ranks
from qrlab.risk.regimes import RegimeFit, draw_regime_returns, fit_regimes
from qrlab.simulation import (
    LogMoments,
    Plan,
    Projection,
    ProjectionSummary,
    SimulatedReturns,
    bootstrap_returns,
    log_moments,
    normal_returns,
    project,
    student_t_returns,
    summarize,
)

__all__ = [
    "INFLATION",
    "METHODS",
    "SENSITIVITY",
    "Scenario",
    "candidate_table",
    "empirical_quantiles",
    "fan_table",
    "paired_table",
    "project_candidates",
    "sensitivity_table",
    "shifted_scenario",
    "simulate_bootstrap",
    "simulate_copula",
    "simulate_estimated",
    "simulate_regimes",
    "simulate_typed",
    "summaries",
    "typed_moments",
]

METHODS = ("estimated", "bootstrap", "typed", "copula", "regimes")
SENSITIVITY = (
    ("base", "as assumed"),
    ("mean_down", "every block's mean 1 point a year lower"),
    ("vol_up", "every block's volatility 25 % higher"),
    ("inflation_up", "inflation 1 point a year higher"),
    ("cost_up", "costs 0.5 point a year higher"),
)
"""The one-at-a-time changes of the sensitivity table: key and description."""
INFLATION = "inflation"
"""The window's column that holds inflation, simulated jointly with the blocks."""
WITH_ESTIMATION_ERROR = ", with its estimation error"
"""What the assumptions' source adds when each path has its own estimate (22.14)."""


@dataclass(frozen=True)
class Scenario:
    """Simulated block returns shared by every candidate, with how they were made.

    ``inflation`` is one rate per path and period, or ``None`` when the plan's constant
    inflation applies (``typed``). ``assumptions`` has one row per block (and one for
    inflation when it is simulated).
    """

    returns: SimulatedReturns
    inflation: np.ndarray | None
    method: str
    assumptions: pd.DataFrame
    correlation: pd.DataFrame
    period_means: pd.Series | None = None  # per-period mean log returns of the blocks
    copula: CopulaFit | None = None  # the copula method's fit to the window's ranks
    regimes: RegimeFit | None = None  # the regime method's fit to the window


def _assumptions(moments: LogMoments, ppy: int, source: str) -> pd.DataFrame:
    years = moments.n_obs / ppy
    variance = np.diag(moments.covariance.to_numpy(dtype=np.float64))
    annual_vol = np.sqrt(variance * ppy)
    frame = pd.DataFrame(
        {
            "annual_mean_log_return": moments.mean.to_numpy(dtype=np.float64) * ppy,
            "annual_volatility": annual_vol,
            "standard_error_of_mean": annual_vol / math.sqrt(years) if years > 0 else math.nan,
            "periods": moments.n_obs,
            "source": source,
        },
        index=pd.Index([str(c) for c in moments.mean.index], name="series"),
    )
    return frame


def _correlation(moments: LogMoments) -> pd.DataFrame:
    covariance = moments.covariance.to_numpy(dtype=np.float64)
    scale = np.sqrt(np.diag(covariance))
    with np.errstate(divide="ignore", invalid="ignore"):
        values = covariance / np.outer(scale, scale)
    return pd.DataFrame(values, index=moments.covariance.index, columns=moments.covariance.columns)


def _split(sim: SimulatedReturns, method: str, params: dict[str, float]) -> tuple[
    SimulatedReturns, np.ndarray | None
]:  # fmt: skip
    assets = list(sim.assets)
    if INFLATION not in assets:
        return replace(sim, params={**sim.params, **params}), None
    column = assets.index(INFLATION)
    keep = [i for i, name in enumerate(assets) if name != INFLATION]
    blocks = SimulatedReturns(
        sim.returns[:, :, keep], tuple(assets[i] for i in keep), sim.engine,
        {**sim.params, **params},
    )  # fmt: skip
    return blocks, sim.returns[:, :, column]


def _window(window: pd.DataFrame) -> pd.DataFrame:
    if len(window) < 2:
        raise ValidationError("the window needs at least two periods")
    if window.isna().any().any():
        first = pd.DatetimeIndex(window.index[window.isna().any(axis=1)])[0]
        raise ValidationError(f"the window has no value for {first.date()}")
    return window


def simulate_estimated(
    window: pd.DataFrame,
    *,
    engine: str,
    dof: float | None,
    paths: int,
    periods: int,
    rng: np.random.Generator,
    periods_per_year: int,
    max_cells: int,
    estimation_uncertainty: bool = False,
) -> Scenario:
    """Estimate the window's log moments and draw normal or Student-t paths from them.

    With ``estimation_uncertainty`` each path has its own moments, drawn from what the window
    leaves open (:func:`qrlab.simulation.draw_moments`).
    """
    frame = _window(window)
    moments = log_moments(frame, kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE)
    if engine == "normal":
        sim = normal_returns(
            moments, n_paths=paths, n_periods=periods, rng=rng, max_cells=max_cells,
            estimation_uncertainty=estimation_uncertainty,
        )  # fmt: skip
    elif engine == "student_t" and dof is not None:
        sim = student_t_returns(
            moments, dof=dof, n_paths=paths, n_periods=periods, rng=rng, max_cells=max_cells,
            estimation_uncertainty=estimation_uncertainty,
        )  # fmt: skip
    else:
        raise ValidationError('engine must be "normal", or "student_t" with dof')
    returns, inflation = _split(sim, "estimated", {})
    source = f"estimated from {_label(frame.index[0])} to {_label(frame.index[-1])}"
    if estimation_uncertainty:
        source += WITH_ESTIMATION_ERROR
    return Scenario(
        returns, inflation, "estimated", _assumptions(moments, periods_per_year, source),
        _correlation(moments), moments.mean.drop(INFLATION, errors="ignore"),
    )  # fmt: skip


def simulate_bootstrap(
    window: pd.DataFrame,
    *,
    mean_block_length: float,
    paths: int,
    periods: int,
    rng: np.random.Generator,
    periods_per_year: int,
    max_cells: int,
    estimation_uncertainty: bool = False,
) -> Scenario:
    """Resample whole rows of the window in stationary-bootstrap blocks.

    With ``estimation_uncertainty`` each path first resamples the window itself
    (:func:`qrlab.simulation.bootstrap_returns`).
    """
    frame = _window(window)
    if mean_block_length > len(frame):
        raise ValidationError(
            f"the mean block length {mean_block_length} is longer than the window "
            f"({len(frame)} periods)"
        )
    sim = bootstrap_returns(
        frame, kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE,
        mean_block_length=mean_block_length, n_paths=paths, n_periods=periods, rng=rng,
        max_cells=max_cells, estimation_uncertainty=estimation_uncertainty,
    )  # fmt: skip
    returns, inflation = _split(sim, "bootstrap", {"mean_block_length": float(mean_block_length)})
    moments = log_moments(frame, kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE)
    source = (
        f"resampled from {_label(frame.index[0])} to {_label(frame.index[-1])} in blocks of "
        f"{mean_block_length:g} periods on average"
    )
    if estimation_uncertainty:
        source += WITH_ESTIMATION_ERROR
    return Scenario(
        returns, inflation, "bootstrap", _assumptions(moments, periods_per_year, source),
        _correlation(moments),
    )  # fmt: skip


def empirical_quantiles(values: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Return the inverse empirical distribution of ``values`` at ``u``.

    The ``k``-th smallest value for ``u`` in ``[k/n, (k + 1)/n)``: every value is drawn with
    probability ``1/n`` and nothing outside them can be. A ``u`` of exactly 1 gives the largest.
    """
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    n = len(ordered)
    index = np.minimum(np.floor(np.asarray(u, dtype=np.float64) * n), n - 1).astype(np.int64)
    return np.asarray(ordered[index], dtype=np.float64)


def simulate_copula(
    window: pd.DataFrame,
    *,
    family: str,
    paths: int,
    periods: int,
    rng: np.random.Generator,
    periods_per_year: int,
    max_cells: int,
) -> Scenario:
    """Draw each column's own window values, tied by a copula fitted to the window's ranks.

    Raises
    ------
    ValidationError
        Fewer than :data:`~qrlab.risk.copula.MIN_OBSERVATIONS` periods, a gap, too many cells,
        or anything the copula fit refuses (for Clayton, a pair moving in opposite directions).
    """
    frame = _window(window)
    if len(frame) < MIN_OBSERVATIONS:
        raise ValidationError(
            f"{len(frame)} periods; the copula method needs at least {MIN_OBSERVATIONS}"
        )
    _check_cells(paths, periods, frame.shape[1], max_cells)
    fit = fit_copula(ranks(frame), family)
    u = copula_uniforms(fit, shape=(paths, periods), rng=rng)
    values = frame.to_numpy(dtype=np.float64)
    drawn = np.empty_like(u)
    for j in range(values.shape[1]):
        drawn[..., j] = empirical_quantiles(values[:, j], u[..., j])
    params = {"nu": fit.nu} if fit.nu is not None else {}
    if fit.theta is not None:
        params = {"theta": fit.theta}
    sim = SimulatedReturns(drawn, tuple(str(c) for c in frame.columns), "copula", params)
    returns, inflation = _split(sim, "copula", {})
    moments = log_moments(frame, kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE)
    source = (
        f"the window's own values from {_label(frame.index[0])} to {_label(frame.index[-1])}, "
        f"tied by a {family} copula"
    )
    return Scenario(
        returns, inflation, "copula", _assumptions(moments, periods_per_year, source),
        _correlation(moments), moments.mean.drop(INFLATION, errors="ignore"), fit,
    )  # fmt: skip


def _check_cells(paths: int, periods: int, columns: int, max_cells: int) -> None:
    for name, value in (("paths", paths), ("periods", periods), ("max_cells", max_cells)):
        if type(value) is not int or value < 1:
            raise ValidationError(f"{name} must be a positive int, got {value!r}")
    cells = paths * periods * columns
    if cells > max_cells:
        raise ValidationError(f"{cells} cells exceed max_cells={max_cells}")


def simulate_regimes(
    window: pd.DataFrame,
    *,
    regimes: int,
    starts: int,
    paths: int,
    periods: int,
    rng: np.random.Generator,
    periods_per_year: int,
    max_cells: int,
) -> Scenario:
    """Fit a regime model to the window and draw paths that switch between its regimes.

    ``rng`` seeds the fit's random starts first, then the paths.

    Raises
    ------
    ValidationError
        A gap, too many cells, or anything the fit refuses (too few periods for its
        parameters).
    """
    frame = _window(window)
    _check_cells(paths, periods, frame.shape[1], max_cells)
    logs = pd.DataFrame(np.log1p(frame.to_numpy(dtype=np.float64)), index=frame.index,
                        columns=frame.columns)  # fmt: skip
    fit = fit_regimes(logs, regimes=regimes, starts=starts, rng=rng)
    _, values = draw_regime_returns(
        fit, start=fit.next_probabilities, shape=(paths, periods), rng=rng
    )
    sim = SimulatedReturns(
        np.expm1(values), tuple(str(c) for c in frame.columns), "regimes",
        {"regimes": float(regimes)},
    )  # fmt: skip
    returns, inflation = _split(sim, "regimes", {})
    moments = log_moments(frame, kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE)
    source = (
        f"fitted with {regimes} regimes from {_label(frame.index[0])} to "
        f"{_label(frame.index[-1])}; the paths start from its last month's regimes"
    )
    return Scenario(
        returns, inflation, "regimes", _assumptions(moments, periods_per_year, source),
        _correlation(moments), None, None, fit,
    )  # fmt: skip


def typed_moments(
    means: pd.Series, volatilities: pd.Series, correlation: pd.DataFrame, *, periods_per_year: int
) -> LogMoments:
    r"""Return per-period log moments from annual ones: :math:`\mu/P` and :math:`\sigma/\sqrt P`."""
    names = list(means.index)
    if list(volatilities.index) != names:
        raise ValidationError("means and volatilities must name the same blocks")
    if list(correlation.index) != names or list(correlation.columns) != names:
        raise ValidationError(f"the correlation matrix must have rows and columns {names}")
    values = correlation.to_numpy(dtype=np.float64)
    if not np.allclose(np.diag(values), 1.0) or not np.allclose(values, values.T):
        raise ValidationError("the correlation matrix must be symmetric with ones on the diagonal")
    if (np.abs(values) > 1.0).any():
        raise ValidationError("correlations must lie between -1 and 1")
    vol = volatilities.to_numpy(dtype=np.float64)
    if not np.isfinite(vol).all() or (vol < 0).any():
        raise ValidationError("volatilities must be finite and not negative")
    period_vol = vol / math.sqrt(periods_per_year)
    covariance = values * np.outer(period_vol, period_vol)
    return LogMoments(
        mean=means.astype(float) / periods_per_year,
        covariance=pd.DataFrame(covariance, index=names, columns=names),
        n_obs=0,
    )


def simulate_typed(
    moments: LogMoments,
    *,
    engine: str,
    dof: float | None,
    paths: int,
    periods: int,
    rng: np.random.Generator,
    periods_per_year: int,
    max_cells: int,
) -> Scenario:
    """Draw normal or Student-t paths from the owner's moments (constant inflation)."""
    if engine == "normal":
        sim = normal_returns(
            moments, n_paths=paths, n_periods=periods, rng=rng, max_cells=max_cells
        )
    elif engine == "student_t" and dof is not None:
        sim = student_t_returns(
            moments, dof=dof, n_paths=paths, n_periods=periods, rng=rng, max_cells=max_cells
        )
    else:
        raise ValidationError('engine must be "normal", or "student_t" with dof')
    table = _assumptions(moments, periods_per_year, "typed by the owner")
    table["standard_error_of_mean"] = math.nan  # no sample: nothing estimated
    table["periods"] = 0
    return Scenario(sim, None, "typed", table, _correlation(moments), moments.mean)


def project_candidates(
    scenario: Scenario, candidates: Mapping[str, pd.Series], plan: Plan
) -> dict[str, Projection]:
    """Project ``plan`` with each candidate's weights on the scenario's paths."""
    assets = list(scenario.returns.assets)
    out = {}
    for name, weights in candidates.items():
        unknown = sorted(set(weights.index) - set(assets))
        if unknown:
            raise ValidationError(f"candidate {name}: weights for blocks not simulated {unknown}")
        full = weights.reindex(assets, fill_value=0.0).astype(float)
        out[name] = project(
            replace(plan, weights=full), scenario.returns, inflation_paths=scenario.inflation
        )
    return out


def shifted_scenario(scenario: Scenario, key: str, *, periods_per_year: int) -> Scenario | None:
    """Return the scenario with one assumption changed (see the module note), or ``None``.

    ``None`` means the change does not apply (the bootstrap's volatility). ``cost_up`` and a
    constant inflation's ``inflation_up`` change the plan, not the paths: the scenario is
    returned unchanged.
    """
    returns = scenario.returns.returns
    inflation = scenario.inflation
    if key == "mean_down":
        returns = (1.0 + returns) * math.exp(-0.01 / periods_per_year) - 1.0
    elif key == "vol_up":
        if scenario.period_means is None:
            return None
        mu = scenario.period_means.reindex(list(scenario.returns.assets)).to_numpy(np.float64)
        returns = np.expm1(mu + 1.25 * (np.log1p(returns) - mu))
    elif key == "inflation_up" and inflation is not None:
        inflation = (1.0 + inflation) * math.exp(0.01 / periods_per_year) - 1.0
    elif key not in ("base", "inflation_up", "cost_up"):
        raise ValidationError(f"unknown sensitivity {key!r}; known: {[k for k, _ in SENSITIVITY]}")
    return replace(
        scenario,
        returns=replace(scenario.returns, returns=returns),
        inflation=inflation,
    )


def sensitivity_table(
    scenario: Scenario,
    candidates: Mapping[str, pd.Series],
    plan: Plan,
    *,
    goal_real: float,
    derive: Callable[[Scenario, str], Scenario] | None = None,
) -> pd.DataFrame:
    """Return, per candidate and change, the goal probability and the median real wealth.

    ``derive`` (17.7b) adds derived blocks to each changed scenario, given the change's key:
    the experiment kind's protected sleeves, recomputed on the changed paths.
    """
    rows: list[dict[str, object]] = []
    for key, label in SENSITIVITY:
        changed = shifted_scenario(scenario, key, periods_per_year=plan.periods_per_year)
        if changed is None:
            rows.extend(
                {"candidate": name, "change": key, "description": label, "applicable": False}
                for name in candidates
            )
            continue
        if derive is not None:
            changed = derive(changed, key)
        changed_plan = plan
        if key == "cost_up":
            changed_plan = replace(plan, annual_cost=min(plan.annual_cost + 0.005, 0.999))
        elif key == "inflation_up" and scenario.inflation is None:
            changed_plan = replace(plan, inflation=plan.inflation + 0.01)
        for name, projection in project_candidates(changed, candidates, changed_plan).items():
            terminal = projection.real[:, -1]
            p = float((terminal >= goal_real).mean())
            rows.append(
                {
                    "candidate": name,
                    "change": key,
                    "description": label,
                    "applicable": True,
                    "p_goal": p,
                    "p_goal_se": math.sqrt(p * (1 - p) / len(terminal)),
                    "median_real": float(np.median(terminal)),
                }
            )
    columns = ["candidate", "change", "description", "applicable", "p_goal", "p_goal_se",
               "median_real"]  # fmt: skip
    return pd.DataFrame(rows).reindex(columns=columns)


def candidate_table(summaries: Mapping[str, ProjectionSummary]) -> pd.DataFrame:
    """Return one row per candidate: terminal percentiles, goal, depletion and sequence risk."""
    rows = {}
    for name, s in summaries.items():
        row: dict[str, object] = {}
        for level, real, nominal, after in zip(
            s.percentiles, s.terminal_real, s.terminal_nominal, s.terminal_after_tax, strict=True
        ):
            row[f"real_p{level:g}"] = real
            row[f"nominal_p{level:g}"] = nominal
            row[f"after_tax_p{level:g}"] = after
        row.update(
            mean_real=s.terminal_mean_real,
            mean_real_se=s.terminal_mean_real_se,
            p_goal=s.p_goal,
            p_goal_se=s.p_goal_se,
            p_depleted=s.p_depleted,
            p_depleted_se=s.p_depleted_se,
            median_depletion_period=math.nan
            if s.median_depletion_period is None
            else s.median_depletion_period,
            sequence_worst=s.sequence_worst,
            sequence_best=s.sequence_best,
        )
        rows[name] = row
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "candidate"
    return frame


def fan_table(summaries: Mapping[str, ProjectionSummary]) -> pd.DataFrame:
    """Return the real wealth percentiles of every candidate by date (one column each)."""
    columns = {}
    dates: tuple[date, ...] = ()
    for name, s in summaries.items():
        dates = s.dates
        for level, values in zip(s.percentiles, s.fan_real, strict=True):
            columns[f"{name}_p{level:g}"] = values
    frame = pd.DataFrame(columns, index=pd.DatetimeIndex(dates, name="date"))
    return frame


def paired_table(
    projections: Mapping[str, Projection], percentiles: Sequence[float]
) -> pd.DataFrame:
    """Compare every candidate with the first, path by path, on real terminal wealth.

    Columns: ``share_higher`` (paths where the candidate ends above the reference) with its
    Monte Carlo standard error, the mean difference with its standard error, and percentiles of
    the difference.
    """
    names = list(projections)
    reference = projections[names[0]].real[:, -1]
    rows = {}
    for name in names[1:]:
        difference = projections[name].real[:, -1] - reference
        n = len(difference)
        share = float((difference > 0).mean())
        row: dict[str, object] = {
            "reference": names[0],
            "share_higher": share,
            "share_higher_se": math.sqrt(share * (1 - share) / n),
            "mean_difference": float(difference.mean()),
            "mean_difference_se": float(difference.std(ddof=1) / math.sqrt(n)),
        }
        for level in percentiles:
            row[f"difference_p{level:g}"] = float(np.percentile(difference, level))
        rows[name] = row
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "candidate"
    return frame


def summaries(
    projections: Mapping[str, Projection],
    scenario: Scenario,
    *,
    start: date,
    goal_real: float,
    percentiles: Sequence[float],
    early_periods: int,
) -> dict[str, ProjectionSummary]:
    """Summarise every candidate's projection (fan chart, goal, depletion, sequence risk)."""
    return {
        name: summarize(
            projection,
            scenario.returns,
            start=start,
            goal_real=goal_real,
            percentiles=percentiles,
            early_periods=early_periods,
        )
        for name, projection in projections.items()
    }


def _label(day: object) -> str:
    return f"{pd.Timestamp(day):%Y-%m}"  # type: ignore[arg-type]
