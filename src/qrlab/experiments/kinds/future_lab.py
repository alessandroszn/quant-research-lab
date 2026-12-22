"""Experiment kind ``future_lab``: candidates projected on the same simulated paths (14.3a).

The third piece of the Portfolio Lab (``docs/design/14.3-future-lab.md``). Up to six candidate
weight sets over the chosen building blocks are projected with one plan (contributions,
withdrawals, costs, taxes) on **the same** simulated paths, so their differences come from the
weights. The paths come from exactly one method (:mod:`qrlab.lab.future`):

- ``estimated``: the log moments of the blocks and of inflation over a stated window, normal
  or Student-t draws;
- ``bootstrap``: the window's rows resampled in stationary-bootstrap blocks;
- ``typed``: the owner's annual moments and a constant inflation (no input files needed);
- ``copula`` (16.3b): each block's and inflation's own values in the window, tied by a
  Gaussian, Student-t or Clayton copula (``family``) fitted to the window's ranks; it adds
  ``copula_fit`` and ``copula_tail`` (each pair's Kendall's tau and tail dependence);
- ``regimes`` (16.4b): a two- or three-state Markov-switching model fitted to the window, blocks
  and inflation jointly; the paths start from the window's last regimes and switch between
  them. It adds the regime tables of the risk report (``regime_fit``, ``regime_moments``,
  ``regime_correlations``, ``regime_transition``, ``regime_probabilities`` over the window,
  ``regime_comparison``).

Outputs: ``assumptions`` and ``correlation`` (with the standard error of each mean),
``fan_real`` (real wealth percentiles of every candidate by date), ``candidates`` (terminal
percentiles, goal and depletion probabilities with their Monte Carlo errors, sequence risk)
and ``paired`` (every candidate against the first, path by path). ``estimated``,
``bootstrap``, ``copula`` and ``regimes`` results are tagged ``in_sample``, ``typed`` ones
``descriptive``.

14.3b: the plan may rebalance on a band (``rebalance_band``, ``band_to``) instead of a
calendar, and ``sensitivity = true`` adds the table ``sensitivity``: per candidate, the goal
probability and median real wealth with one assumption changed at a time, on the same draws
(:func:`qrlab.lab.sensitivity_table`).

17.7b (``docs/design/17.7-hedging-and-protection.md``): every run writes ``drawdowns``, per
candidate the 5th, 50th and 95th percentiles of the largest fall over the horizon and the
probability of a fall deeper than 20 % and 30 %, of one unit invested without flows or taxes,
net of the plan's annual cost, in real terms, so contributions do not hide a fall. And up to
three **protected sleeves** in ``[parameters.protection]``
(:mod:`qrlab.experiments.kinds._protection`): a block with puts or a collar rolled on it,
priced at a ``constant`` volatility or at a ratio times the block's ``assumed`` one, which
candidates may hold like a block, on the same paths as the unprotected ones. A rate from the
euro cash block uses its simulated return in the month ending at each roll, and at the start
its assumed mean log return. The sensitivity rows recompute the sleeves on their changed paths
(with the volatility 25 % higher, an ``assumed`` volatility rises with it).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from qrlab.blocks import NATIVE, NO_EURO_HISTORY, block_returns, needed_datasets, request_inflation
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency
from qrlab.derivatives.protection import cash_rate
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds import _protection as pr
from qrlab.experiments.kinds._frames import ADVICE, COPULA_FIT_COLUMNS, copula_row, regime_frames
from qrlab.experiments.kinds._params import (
    boolean,
    choice,
    day,
    estimation_uncertainty,
    loss_rules,
    number,
    table,
    text,
    whole,
)
from qrlab.experiments.kinds.projection import FLOWS, parse_flows
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import Field, FieldKind, KindSchema
from qrlab.lab import (
    INFLATION,
    PERIODS_PER_YEAR,
    Scenario,
    candidate_table,
    fan_table,
    paired_table,
    project_candidates,
    sensitivity_table,
    simulate_bootstrap,
    simulate_copula,
    simulate_estimated,
    simulate_regimes,
    simulate_typed,
    summaries,
    typed_moments,
)
from qrlab.risk.copula import FAMILIES as COPULA_FAMILIES
from qrlab.risk.copula import CopulaFit
from qrlab.risk.regimes import REGIMES as REGIME_COUNTS
from qrlab.simulation import MAX_CELLS, LogMoments, LossRules, Plan, Projection, TaxModel

__all__ = ["KIND", "SCHEMA"]

_NAME = "future_lab"
_NOTICES = {
    "estimated": (
        "Assumptions estimated from the stated window: the window's means, volatilities and "
        "correlations, drawn as {engine} log returns; serial dependence and regime changes are "
        "not kept."
    ),
    "bootstrap": (
        "Assumptions resampled from the stated window in blocks: its crises and fat tails are "
        "kept, nothing worse than the window can happen."
    ),
    "typed": "Assumptions typed by the owner, drawn as {engine} log returns, with a constant "
    "inflation.",
    "copula": (
        "Each block's and inflation's own values in the stated window, tied together by a "
        "{family} copula fitted to their ranks: nothing beyond the window's values can happen, "
        "and each period is drawn independently, with no volatility clustering."
    ),
    "regimes": (
        "A {regimes}-regime Markov-switching model fitted to the stated window: each path starts "
        "from the window's last regimes and switches between them, each month drawn as normal "
        "log returns of its regime, so bad months come in runs. The model is fitted in sample "
        "and easy to overfit; the model check judges it out of sample."
    ),
}
_COMMON = (
    "Every candidate is projected on the same simulated paths, so their differences come from "
    "their weights; probabilities carry their Monte Carlo standard errors."
)
_ESTIMATION = (
    "The standard error of each block's mean shows how little the window says about expected "
    "returns."
)
_UNCERTAIN = (
    "Each path draws its own estimate of the window first, so the bands count the window's "
    "estimation error; their centre is still the window's."
)
_NOT_A_FORECAST = "A distribution under the stated assumptions, not a forecast."


@dataclass(frozen=True)
class _Parameters:
    blocks: tuple[str, ...]
    currency: str
    candidates: Mapping[str, Mapping[str, float]]
    method: str
    window: tuple[date, date] | None
    engine: str | None
    dof: float | None
    block_length: float | None
    typed: LogMoments | None
    inflation: float
    plan: Plan
    horizon_years: int
    paths: int
    start: date
    goal: float
    percentiles: tuple[float, ...]
    early: int
    sensitivity: bool = False
    family: str | None = None
    regimes: int | None = None
    starts: int | None = None
    protection: tuple[pr.SleeveSpec, ...] = ()
    own: tuple[b.Own, ...] = ()
    uncertain: bool = False
    euro_before_1999: str = NO_EURO_HISTORY


_RULES = ("constant", "assumed")
_DEEPER = (0.20, 0.30)  # the drawdowns table's falls


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "candidates", "assumptions", "plan", "paths", "start",
                  "goal_real", "percentiles", "early_periods", "flows"},
        optional={"sensitivity", "protection", "own_series", "euro_before_1999"},
        where="[parameters]",
    )  # fmt: skip
    currency = text(parameters, "currency")
    assumptions = parameters["assumptions"]
    if not isinstance(assumptions, dict):
        raise ValidationError("assumptions must be a table")
    method = choice(assumptions, "method", {"estimated", "bootstrap", "typed", "copula", "regimes"})
    uncertain = estimation_uncertainty(assumptions, method, "assumptions")
    own = b.parse_own(parameters, spliced=True)
    if own and method == "typed":
        raise ValidationError(
            "the typed method reads no data, so it takes no own_series: type the moments "
            "under a block"
        )
    chosen = b.check_terms(parameters["blocks"], currency, method != "typed", own)
    countries = {c.id.rsplit("_", 1)[1] for c in chosen if c.frequency is Frequency.ANNUAL}
    if len(countries) > 1:
        raise ValidationError(f"a JST run uses one country's blocks: got {sorted(countries)}")
    if currency == NATIVE and len({c.currency for c in chosen}) > 1:
        raise ValidationError("the candidates share one currency: set currency")
    names = [c.id for c in chosen]
    columns = names + [o.key for o in own]
    protection = pr.parse_protection(parameters, columns=columns, rules=_RULES)
    if protection:
        if any(c.frequency is Frequency.ANNUAL for c in chosen):
            raise ValidationError("protection needs monthly blocks: a JST block is annual")
        if any(spec.rate is None for spec in protection):
            if pr.CASH not in names:
                raise ValidationError(
                    f"a rate from the euro cash block needs {pr.CASH!r} among the blocks"
                )
            if currency != "EUR":
                raise ValidationError(
                    'a rate from the euro cash block prices options in euros: set currency = "EUR"'
                )
    held = columns + [spec.name for spec in protection]
    candidates = b.parse_candidates(parameters["candidates"], held)
    window, engine, dof, length, typed, inflation = None, None, None, None, None, 0.0
    family, regimes, starts = None, None, None
    ppy = PERIODS_PER_YEAR[chosen[0].frequency]
    if method == "regimes":
        require_keys(assumptions,
                     required={"method", "regimes", "starts", "window_start", "window_end"},
                     optional=set(), where="assumptions")  # fmt: skip
        window = (day(assumptions, "window_start"), day(assumptions, "window_end"))
        if window[0] > window[1]:
            raise ValidationError("window_start must not be after window_end")
        regimes = whole(assumptions, "regimes", minimum=2)
        if regimes not in REGIME_COUNTS:
            raise ValidationError(f"assumptions.regimes must be 2 or 3, got {regimes}")
        starts = whole(assumptions, "starts", minimum=0)
    elif method == "copula":
        require_keys(assumptions, required={"method", "family", "window_start", "window_end"},
                     optional=set(), where="assumptions")  # fmt: skip
        window = (day(assumptions, "window_start"), day(assumptions, "window_end"))
        if window[0] > window[1]:
            raise ValidationError("window_start must not be after window_end")
        family = choice(assumptions, "family", set(COPULA_FAMILIES))
    elif method in ("estimated", "bootstrap"):
        keys = {"method", "window_start", "window_end"}
        keys |= {"engine"} if method == "estimated" else {"mean_block_length"}
        require_keys(assumptions, required=keys, optional={"dof", "estimation_uncertainty"},
                     where="assumptions")  # fmt: skip
        window = (day(assumptions, "window_start"), day(assumptions, "window_end"))
        if window[0] > window[1]:
            raise ValidationError("window_start must not be after window_end")
        if method == "estimated":
            engine, dof = _engine(assumptions)
        else:
            if "dof" in assumptions:
                raise ValidationError("the bootstrap takes no dof")
            length = number(assumptions, "mean_block_length")
            if length < 1:
                raise ValidationError("mean_block_length must be at least 1 period")
    else:
        require_keys(
            assumptions,
            required={"method", "means", "volatilities", "correlation", "engine", "inflation"},
            optional={"dof"},
            where="assumptions",
        )
        engine, dof = _engine(assumptions)
        typed = typed_moments(
            _per_block(assumptions, "means", names),
            _per_block(assumptions, "volatilities", names),
            _matrix(assumptions["correlation"], names),
            periods_per_year=ppy,
        )
        inflation = number(assumptions, "inflation")
        if not -1.0 < inflation < 1.0:
            raise ValidationError("inflation must be between -100 % and 100 % a year")
    plan_table = table(
        parameters,
        "plan",
        required={"initial_wealth", "flow_timing", "rebalance_every", "annual_cost",
                  "capital_gains_tax", "wealth_tax", "horizon_years"},
        optional={"losses", "rebalance_band", "band_to"},
    )  # fmt: skip
    losses = loss_rules(plan_table, where="[parameters.plan]", fund_assets=True)
    every = whole(plan_table, "rebalance_every", minimum=0)
    band = number(plan_table, "rebalance_band") if "rebalance_band" in plan_table else None
    if band is not None and every:
        raise ValidationError(
            "rebalance on a calendar or on a band: rebalance_every = 0 with a band"
        )
    if "band_to" in plan_table and band is None:
        raise ValidationError("band_to goes with rebalance_band")
    band_to = (
        choice(plan_table, "band_to", {"target", "band"}) if "band_to" in plan_table else "target"
    )
    code = currency if currency != NATIVE else chosen[0].currency
    first = next(iter(candidates.values()))
    plan = Plan(
        initial_wealth=number(plan_table, "initial_wealth"),
        currency=Currency(code),
        weights=pd.Series(first).reindex(held, fill_value=0.0),
        periods_per_year=ppy,
        flows=parse_flows(parameters["flows"]),
        flow_timing=choice(plan_table, "flow_timing", {"start", "end"}),
        rebalance_every=every or None,
        annual_cost=number(plan_table, "annual_cost"),
        inflation=inflation,
        taxes=TaxModel(
            number(plan_table, "capital_gains_tax"),
            number(plan_table, "wealth_tax"),
            losses=None if losses is None else LossRules(*losses),
        ),
        rebalance_band=band,
        band_to=band_to,
    )
    levels = parameters["percentiles"]
    if not isinstance(levels, list) or not all(type(x) in (int, float) for x in levels):
        raise ValidationError("percentiles must be a list of numbers")
    return _Parameters(
        blocks=tuple(names),
        currency=currency,
        candidates=candidates,
        method=method,
        window=window,
        engine=engine,
        dof=dof,
        block_length=length,
        typed=typed,
        inflation=inflation,
        plan=plan,
        horizon_years=whole(plan_table, "horizon_years", minimum=1),
        paths=whole(parameters, "paths", minimum=10),
        start=day(parameters, "start"),
        goal=number(parameters, "goal_real"),
        percentiles=tuple(float(x) for x in levels),
        early=whole(parameters, "early_periods", minimum=1),
        sensitivity=boolean(parameters, "sensitivity") if "sensitivity" in parameters else False,
        family=family,
        regimes=regimes,
        starts=starts,
        protection=protection,
        own=own,
        uncertain=uncertain,
        euro_before_1999=b.parse_euro_history(parameters),
    )


def _engine(assumptions: Mapping[str, object]) -> tuple[str, float | None]:
    engine = choice(assumptions, "engine", {"normal", "student_t"})
    if engine == "student_t":
        if "dof" not in assumptions:
            raise ValidationError("a student_t engine needs dof")
        dof = number(assumptions, "dof")
        if dof <= 2:
            raise ValidationError("dof must be above 2 (a finite variance)")
        return engine, dof
    if "dof" in assumptions:
        raise ValidationError("dof goes only with the student_t engine")
    return engine, None


def _per_block(assumptions: Mapping[str, object], key: str, names: list[str]) -> pd.Series:
    value = assumptions[key]
    if not isinstance(value, dict) or sorted(value) != sorted(names):
        raise ValidationError(f"assumptions.{key} must give one number per block: {names}")
    return pd.Series([number(value, n) for n in names], index=names)


def _matrix(value: object, names: list[str]) -> pd.DataFrame:
    rows = np.array(value, dtype=np.float64) if isinstance(value, list) else None
    if rows is None or rows.shape != (len(names), len(names)):
        raise ValidationError(
            f"assumptions.correlation must be a {len(names)} x {len(names)} matrix in the "
            "order of blocks"
        )
    return pd.DataFrame(rows, index=names, columns=names)


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    if parameters.method == "typed":
        return
    needed = needed_datasets(
        parameters.blocks,
        currency=parameters.currency,
        real=True,
        euro_before_1999=parameters.euro_before_1999,
    )
    needed = sorted({*needed, *b.against_datasets(parameters.own)})
    b.check_inputs(needed, given, parameters.own, _NAME)


def _scenario(
    p: _Parameters, context: RunContext, periods: int
) -> tuple[Scenario, tuple[str, ...]]:
    """Return the simulated paths and the own series' notices (none without own series)."""
    rng = np.random.default_rng(context.seed)
    ppy = p.plan.periods_per_year
    if p.method == "typed":
        assert p.typed is not None
        assert p.engine is not None
        return simulate_typed(
            p.typed, engine=p.engine, dof=p.dof, paths=p.paths, periods=periods, rng=rng,
            periods_per_year=ppy, max_cells=MAX_CELLS,
        ), ()  # fmt: skip
    assert p.window is not None
    data = b.run_data(
        context,
        p.blocks,
        p.own,
        currency=p.currency,
        real=True,
        kind=_NAME,
        euro_before_1999=p.euro_before_1999,
    )
    datasets = data.datasets
    history = block_returns(
        p.blocks, datasets, currency=p.currency, real=False, start=p.window[0], end=p.window[1],
        own=data.own, euro_before_1999=p.euro_before_1999,
    )  # fmt: skip
    window = history.returns.copy()
    window[INFLATION] = request_inflation(
        history.blocks,
        datasets,
        currency=history.currency,
        euro_before_1999=p.euro_before_1999,
    ).reindex(window.index)
    if p.method == "regimes":
        assert p.regimes is not None
        assert p.starts is not None
        return simulate_regimes(
            window, regimes=p.regimes, starts=p.starts, paths=p.paths, periods=periods, rng=rng,
            periods_per_year=ppy, max_cells=MAX_CELLS,
        ), data.notes  # fmt: skip
    if p.method == "copula":
        assert p.family is not None
        return simulate_copula(
            window, family=p.family, paths=p.paths, periods=periods, rng=rng,
            periods_per_year=ppy, max_cells=MAX_CELLS,
        ), data.notes  # fmt: skip
    if p.method == "estimated":
        assert p.engine is not None
        return simulate_estimated(
            window, engine=p.engine, dof=p.dof, paths=p.paths, periods=periods, rng=rng,
            periods_per_year=ppy, max_cells=MAX_CELLS, estimation_uncertainty=p.uncertain,
        ), data.notes  # fmt: skip
    assert p.block_length is not None
    return simulate_bootstrap(
        window, mean_block_length=p.block_length, paths=p.paths, periods=periods, rng=rng,
        periods_per_year=ppy, max_cells=MAX_CELLS, estimation_uncertainty=p.uncertain,
    ), data.notes  # fmt: skip


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    ppy = p.plan.periods_per_year
    periods = p.horizon_years * ppy
    if p.early > periods:
        raise ValidationError(f"early_periods ({p.early}) is longer than the horizon ({periods})")
    base, own_notes = _scenario(p, context, periods)
    scenario = _protect(base, p.protection, "base")
    weights = {name: pd.Series(w) for name, w in p.candidates.items()}
    projections = project_candidates(scenario, weights, p.plan)
    summary = summaries(
        projections, scenario, start=p.start, goal_real=p.goal, percentiles=p.percentiles,
        early_periods=p.early,
    )  # fmt: skip
    tag = "descriptive" if p.method == "typed" else "in_sample"
    assumptions = scenario.assumptions
    if p.method == "typed":  # the constant inflation is an assumption too
        inflation = pd.DataFrame(
            {"annual_mean_log_return": [p.inflation], "annual_volatility": [0.0],
             "standard_error_of_mean": [float("nan")], "periods": [0],
             "source": ["typed by the owner (a constant yearly rate, not a log return)"]},
            index=pd.Index([INFLATION], name="series"),
        )  # fmt: skip
        assumptions = pd.concat([assumptions, inflation])
    tables = {
        "assumptions": Tagged(assumptions, tag),
        "correlation": Tagged(scenario.correlation, tag),
        "fan_real": Tagged(fan_table(summary), tag),
        "candidates": Tagged(candidate_table(summary), tag),
        "drawdowns": Tagged(_drawdowns(project_candidates(scenario, weights, _unit(p.plan))), tag),
    }
    if len(projections) > 1:
        tables["paired"] = Tagged(paired_table(projections, p.percentiles), tag)
    if scenario.copula is not None:
        fit = scenario.copula
        fitted = pd.DataFrame([copula_row(fit)], index=pd.Index([fit.family], name="family"))
        tables["copula_fit"] = Tagged(fitted.reindex(columns=COPULA_FIT_COLUMNS), tag)
        tables["copula_tail"] = Tagged(_copula_pairs(fit), tag)
    if scenario.regimes is not None:
        frames = regime_frames(scenario.regimes, None, ppy)
        tables |= {name: Tagged(frame, tag) for name, frame in frames.items()}
    if p.sensitivity:
        tables["sensitivity"] = Tagged(
            sensitivity_table(
                base, weights, p.plan, goal_real=p.goal,
                derive=lambda changed, key: _protect(changed, p.protection, key),
            ),
            tag,
        )  # fmt: skip
    scalars = {
        "method": Tagged(p.method, tag),
        "paths": Tagged(float(p.paths), tag),
        "periods": Tagged(float(periods), tag),
    }
    for name, row in candidate_table(summary).iterrows():
        scalars[f"{name}_p_goal"] = Tagged(float(row["p_goal"]), tag)
        scalars[f"{name}_p_depleted"] = Tagged(float(row["p_depleted"]), tag)
    engine = "bootstrap" if p.engine is None else p.engine.replace("_", "-")
    notice = [_NOTICES[p.method].format(engine=engine, family=p.family, regimes=p.regimes), _COMMON]
    if p.method != "typed":
        notice.append(_ESTIMATION)
    if p.uncertain:
        notice.append(_UNCERTAIN)
    notice.extend(own_notes)
    if p.protection:
        notice.append(pr.notice(history=False))
    notice.extend((_NOT_A_FORECAST, ADVICE))
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


def _protect(scenario: Scenario, specs: tuple[pr.SleeveSpec, ...], key: str) -> Scenario:
    """Return the scenario with each sleeve as one more simulated block, for a change ``key``.

    An ``assumed`` volatility is the ratio times the block's annual volatility in the
    assumptions, 25 % higher for ``vol_up``. A rate from the euro cash block is its simulated
    return in the month ending at the date, and at the start its assumed mean log return.
    """
    if not specs:
        return scenario
    sim = scenario.returns
    assets = list(sim.assets)
    returns = sim.returns
    paths, periods = returns.shape[:2]
    columns = []
    for spec in specs:
        level = spec.level
        if spec.rule == "assumed":
            level *= float(
                scenario.assumptions["annual_volatility"].to_numpy()[_row(scenario, spec.block)]
            )
            if key == "vol_up":
                level *= 1.25
        if spec.rate is None:
            cash = returns[:, :, assets.index(pr.CASH)]
            first = float(
                scenario.assumptions["annual_mean_log_return"].to_numpy()[_row(scenario, pr.CASH)]
            )
            rates = np.concatenate(
                [np.full((paths, 1), first), cash_rate(cash, periods_per_year=pr.MONTHS)], axis=1
            )
        else:
            rates = np.full(periods + 1, spec.rate)
        sleeve = pr.sleeve(spec, returns[:, :, assets.index(spec.block)], rates,
                           np.full(periods + 1, level))  # fmt: skip
        columns.append(sleeve.returns)
    names = tuple(spec.name for spec in specs)
    extended = replace(
        sim, returns=np.concatenate([returns, np.stack(columns, axis=-1)], axis=-1),
        assets=(*sim.assets, *names),
    )  # fmt: skip
    return replace(scenario, returns=extended)


def _row(scenario: Scenario, name: str) -> int:
    """Return the assumptions table's row of a block."""
    return list(scenario.assumptions.index).index(name)


def _unit(plan: Plan) -> Plan:
    """Return one unit invested without flows or taxes, with the plan's cost and rebalancing."""
    return replace(plan, initial_wealth=1.0, flows=(), taxes=TaxModel(0.0, 0.0))


def _drawdowns(projections: Mapping[str, Projection]) -> pd.DataFrame:
    """Return each candidate's largest real fall over the horizon: percentiles and shares."""
    rows = {}
    for name, projection in projections.items():
        real = projection.real
        fall = (real / np.maximum.accumulate(real, axis=1) - 1.0).min(axis=1)
        n = len(fall)
        row: dict[str, float] = {
            "max_drawdown_p5": float(np.percentile(fall, 5)),
            "max_drawdown_p50": float(np.percentile(fall, 50)),
            "max_drawdown_p95": float(np.percentile(fall, 95)),
        }
        for depth in _DEEPER:
            share = float((fall < -depth).mean())
            row[f"p_deeper_{round(100 * depth)}"] = share
            row[f"p_deeper_{round(100 * depth)}_se"] = math.sqrt(share * (1 - share) / n)
        rows[name] = row
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "candidate"
    return frame


def _copula_pairs(fit: CopulaFit) -> pd.DataFrame:
    """Return each pair's Kendall's tau, correlation (elliptical families) and tail dependence."""
    rows = {}
    for a, b2 in itertools.combinations(fit.assets, 2):
        row = {"kendall_tau": fit.tau(a, b2)}
        if fit.correlation is not None:
            row["rho"] = fit.rho(a, b2)
        row["tail_dependence"] = fit.tail_dependence(a, b2)
        rows[f"{a} / {b2}"] = row
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "pair"
    return frame


_ENGINE_FIELD = s.choice(
    "engine",
    "The distribution of the log returns: normal or Student t.",
    "La distribuzione dei rendimenti logaritmici: normale o t di Student.",
    ("normal", "student_t"),
)
_DOF_FIELD = s.number(
    "dof",
    "Degrees of freedom of the Student t (above 2); only with student_t.",
    "Gradi di libertà della t di Student (sopra 2); solo con student_t.",
    minimum=2.0,
    open_minimum=True,
    required=False,
)
_FAMILY_FIELD = s.choice(
    "family",
    "The copula that ties the blocks together: gaussian; t (they fall together more often); "
    "clayton (lower tail only, for blocks that all move together).",
    "La copula che lega i blocchi: gaussian; t (cadono insieme più spesso); clayton (solo la "
    "coda bassa, per blocchi che si muovono tutti insieme).",
    COPULA_FAMILIES,
)
_REGIME_FIELDS = (
    s.integer(
        "regimes",
        "The number of regimes: 2 or 3 (at least 10 window periods per parameter).",
        "Il numero di regimi: 2 o 3 (almeno 10 periodi della finestra per parametro).",
        minimum=2,
        maximum=3,
    ),
    s.integer(
        "starts",
        "Random starts of the fit, on top of its two fixed ones; seeded by the run's seed.",
        "Partenze casuali della stima, oltre alle sue due fisse; dal seme della run.",
        minimum=0,
    ),
)
_WINDOW = (
    s.day("window_start", "First day of the window.", "Primo giorno della finestra."),
    s.day("window_end", "Last day of the window.", "Ultimo giorno della finestra."),
)


def _rate(key: str, en: str, it: str) -> Field:
    return s.number(key, en, it, minimum=0.0, maximum=1.0, open_maximum=True, unit="fraction")


SCHEMA = KindSchema(
    inputs=b.input_specs(),
    parameters=(
        b.BLOCKS_FIELD,
        b.CURRENCY_FIELD,
        b.EURO_BEFORE_1999_FIELD,
        b.CANDIDATES_FIELD,
        b.OWN_SERIES_SPLICED_FIELD,
        s.variant(
            "assumptions",
            "How the future paths are made, by method; never mixed.",
            "Come si costruiscono i percorsi futuri, per metodo; mai mescolati.",
            "method",
            {
                "estimated": (*_WINDOW, _ENGINE_FIELD, _DOF_FIELD, s.ESTIMATION_UNCERTAINTY),
                "bootstrap": (
                    *_WINDOW,
                    s.number(
                        "mean_block_length",
                        "Mean length of the resampled blocks.",
                        "Lunghezza media dei blocchi ricampionati.",
                        minimum=1.0,
                        unit="periods",
                    ),
                    s.ESTIMATION_UNCERTAINTY,
                ),
                "copula": (*_WINDOW, _FAMILY_FIELD),
                "regimes": (*_WINDOW, *_REGIME_FIELDS),
                "typed": (
                    s.mapping(
                        "means",
                        "Per block: the annual mean log return.",
                        "Per blocco: il rendimento logaritmico medio annuo.",
                        FieldKind.TEXT,
                        s.number("mean", "Annual mean.", "Media annua.", unit="fraction"),
                    ),
                    s.mapping(
                        "volatilities",
                        "Per block: the annual volatility of the log return.",
                        "Per blocco: la volatilità annua del rendimento logaritmico.",
                        FieldKind.TEXT,
                        s.number(
                            "volatility",
                            "Annual volatility.",
                            "Volatilità annua.",
                            minimum=0.0,
                            unit="fraction",
                        ),
                    ),
                    s.matrix(
                        "correlation",
                        "Correlations of the log returns, one row per block in the order of "
                        "blocks.",
                        "Correlazioni dei rendimenti logaritmici, una riga per blocco "
                        "nell'ordine di blocks.",
                    ),
                    _ENGINE_FIELD,
                    _DOF_FIELD,
                    s.number(
                        "inflation",
                        "The constant yearly inflation of the typed world.",
                        "L'inflazione annua costante delle ipotesi inserite.",
                        minimum=-1.0,
                        maximum=1.0,
                        open_minimum=True,
                        open_maximum=True,
                        unit="fraction",
                    ),
                ),
            },
        ),
        s.table(
            "plan",
            "The plan every candidate follows: wealth, timing, rebalancing, costs, taxes, horizon.",
            "Il piano che ogni candidato segue: patrimonio, tempi, ribilanciamento, costi, "
            "imposte, orizzonte.",
            (
                s.number(
                    "initial_wealth",
                    "Wealth at the start.",
                    "Patrimonio all'inizio.",
                    minimum=0.0,
                    unit="currency units",
                ),
                s.choice(
                    "flow_timing",
                    "Whether flows happen at the start or the end of each period.",
                    "Se i flussi avvengono all'inizio o alla fine di ogni periodo.",
                    ("start", "end"),
                ),
                s.integer(
                    "rebalance_every",
                    "Periods between two rebalancings to the weights; 0 means never.",
                    "Periodi tra due ribilanciamenti ai pesi; 0 significa mai.",
                    minimum=0,
                    unit="periods",
                ),
                _rate(
                    "annual_cost",
                    "Yearly cost as a fraction of wealth (fund costs: blocks have none).",
                    "Costo annuo come frazione del patrimonio (costi dei fondi: i blocchi non ne "
                    "hanno).",
                ),
                _rate(
                    "capital_gains_tax",
                    "Tax rate on realised gains; 0 means no tax.",
                    "Aliquota sulle plusvalenze realizzate; 0 significa nessuna imposta.",
                ),
                _rate(
                    "wealth_tax",
                    "Yearly tax rate on wealth; 0 means no tax.",
                    "Aliquota annua sul patrimonio; 0 significa nessuna imposta.",
                ),
                s.integer(
                    "horizon_years",
                    "Length of the projection in years.",
                    "Durata della proiezione in anni.",
                    minimum=1,
                    unit="years",
                ),
                s.number(
                    "rebalance_band",
                    "Optional: rebalance a path when a weight drifts more than this from its "
                    "target (then rebalance_every = 0).",
                    "Facoltativo: ribilancia un percorso quando un peso si scosta più di così "
                    "dal suo obiettivo (allora rebalance_every = 0).",
                    minimum=0.0,
                    maximum=1.0,
                    open_minimum=True,
                    open_maximum=True,
                    unit="fraction",
                    required=False,
                ),
                s.choice(
                    "band_to",
                    "With a band: trade back to the target (default) or to the band's edge.",
                    "Con una banda: torna all'obiettivo (predefinito) o al bordo della banda.",
                    ("target", "band"),
                    required=False,
                ),
            ),
        ),
        FLOWS,
        s.integer(
            "paths", "Number of simulated paths.", "Numero di percorsi simulati.", minimum=10
        ),
        s.day("start", "Date at the start of the projection.", "Data di inizio della proiezione."),
        s.number(
            "goal_real",
            "Target terminal wealth in today's money.",
            "Patrimonio finale obiettivo in moneta di oggi.",
            unit="currency units",
        ),
        s.listing(
            "percentiles",
            "Percentiles of wealth to report, increasing, between 0 and 100.",
            "Percentili del patrimonio da riportare, crescenti, tra 0 e 100.",
            s.number("percentile", "A percentile.", "Un percentile."),
        ),
        s.integer(
            "early_periods",
            "Periods of the early window, for sequence-of-returns risk.",
            "Periodi della finestra iniziale, per il rischio di sequenza.",
            minimum=1,
            unit="periods",
        ),
        s.boolean(
            "sensitivity",
            "Optional: one assumption changed at a time, on the same draws.",
            "Facoltativo: un'ipotesi cambiata alla volta, sulle stesse estrazioni.",
            required=False,
        ),
        pr.protection_field(_RULES),
    ),
)

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "Candidate allocations of building blocks projected on the same simulated paths, under "
        "assumptions estimated, bootstrapped, typed, tied by a copula or switching regimes"
    ),
    inputs=(),
    needs_seed=True,
    parameters=(
        "blocks",
        "currency",
        "candidates",
        "assumptions",
        "plan",
        "flows",
        "paths",
        "start",
        "goal_real",
        "percentiles",
        "early_periods",
    ),
    parse=_parse,
    run=_run,
    optional_inputs=tuple(b.INPUTS),
    optional_parameters=("sensitivity", "protection", "own_series", "euro_before_1999"),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)
