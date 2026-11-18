r"""The future lab: candidates projected on the same simulated paths (design note 14.3a).

One **scenario** is simulated once and shared by every candidate (common random numbers), so a
difference between two candidates comes from their weights, not from different draws. A
scenario comes from exactly one of three methods, never mixed:

- ``estimated``: the mean and covariance of the log returns of the blocks (and of inflation)
  over a stated window (:func:`qrlab.simulation.log_moments`), then normal or Student-t
  draws;
- ``bootstrap``: whole rows of the window, in stationary-bootstrap blocks of a stated mean
  length (:func:`qrlab.simulation.bootstrap_returns`);
- ``typed``: the owner's annual mean log return, volatility and correlations, converted to a
  period of :math:`1/P` year as :math:`\mu/P` and :math:`\sigma/\sqrt{P}`, with a constant
  inflation.

With ``estimated`` and ``bootstrap``, inflation is one more column of the window, simulated
jointly with the blocks: each path then has its own inflation (``project(...,
inflation_paths=)``).

The assumptions table states, per block, the annual mean log return and volatility and the
**standard error of the mean**, :math:`\sigma_{annual}/\sqrt{\text{years}}`: how little a
window says about the expected return.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.core.series import NanPolicy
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
    "Scenario",
    "candidate_table",
    "fan_table",
    "paired_table",
    "project_candidates",
    "simulate_bootstrap",
    "simulate_estimated",
    "simulate_typed",
    "summaries",
    "typed_moments",
]

METHODS = ("estimated", "bootstrap", "typed")
INFLATION = "inflation"
"""The window's column that holds inflation, simulated jointly with the blocks."""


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
) -> Scenario:
    """Estimate the window's log moments and draw normal or Student-t paths from them."""
    frame = _window(window)
    moments = log_moments(frame, kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE)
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
    returns, inflation = _split(sim, "estimated", {})
    source = f"estimated from {_label(frame.index[0])} to {_label(frame.index[-1])}"
    return Scenario(
        returns, inflation, "estimated", _assumptions(moments, periods_per_year, source),
        _correlation(moments),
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
) -> Scenario:
    """Resample whole rows of the window in stationary-bootstrap blocks."""
    frame = _window(window)
    if mean_block_length > len(frame):
        raise ValidationError(
            f"the mean block length {mean_block_length} is longer than the window "
            f"({len(frame)} periods)"
        )
    sim = bootstrap_returns(
        frame, kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE,
        mean_block_length=mean_block_length, n_paths=paths, n_periods=periods, rng=rng,
        max_cells=max_cells,
    )  # fmt: skip
    returns, inflation = _split(sim, "bootstrap", {"mean_block_length": float(mean_block_length)})
    moments = log_moments(frame, kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE)
    source = (
        f"resampled from {_label(frame.index[0])} to {_label(frame.index[-1])} in blocks of "
        f"{mean_block_length:g} periods on average"
    )
    return Scenario(
        returns, inflation, "bootstrap", _assumptions(moments, periods_per_year, source),
        _correlation(moments),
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
    return Scenario(sim, None, "typed", table, _correlation(moments))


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
