"""Experiment kind ``construction_lab``: risk contributions and construction (design note 14.5b).

On one stated window of building-block returns: where each candidate's risk comes from, what
the library's construction methods give under stated constraints, the constrained efficient
frontier, and how much each method's weights move when the window is resampled
(:mod:`qrlab.lab.construction`).

Outputs, tagged ``in_sample`` (``descriptive`` when the owner types the expected returns):

- ``inputs``: per block, the window's annual mean, volatility and the standard error of the
  mean, and the expected return used, with its source;
- ``portfolios``: per candidate and method, whether the constraints were imposed, which they
  break, the annual volatility, expected return and Sharpe ratio (when given), the historical
  expected shortfall per period and the effective number of bets;
- ``risk``: per portfolio and block, the weight and its contributions to volatility and to
  expected shortfall, which add up;
- ``frontier``: the constrained efficient frontier, when asked for;
- ``stability``: per method and block, the 5th, 50th and 95th percentiles of the weight over
  stationary-bootstrap resamples of the window.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from qrlab.blocks import NATIVE, block, block_returns, needed_datasets
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import boolean, choice, day, number, table, text, whole
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.lab import (
    CONSTRAINED,
    CONSTRUCTION_METHODS,
    ESTIMATORS,
    PERIODS_PER_YEAR,
    constraint_binding,
    constraint_breaks,
    construct,
    estimate_covariance,
    excess_returns,
    frontier_table,
    risk_table,
    stability_table,
    window_moments,
)
from qrlab.optimization import Constraints

__all__ = ["KIND", "SCHEMA"]

_NAME = "construction_lab"
_FRONTIER = "frontier"
_MIN_RESAMPLES = 100
_NOTICE = (
    "Every number is estimated on the stated window (in-sample). A constructed portfolio is a "
    "starting point for the history lab, the future lab and the model check, not a "
    "recommendation: optimisers magnify estimation error, and the stability table shows how "
    "much of each weight is the window's noise."
)
_WINDOW_MEANS = (
    "Expected returns are the window's means, the least reliable input of all (see the "
    "standard errors in inputs): maximum Sharpe and the frontier built on them chase the "
    "window's luck."
)
_TYPED = (
    "Expected returns were typed by the owner; the tables that use them are descriptive, and "
    "the covariance still comes from the window."
)
_UNCONSTRAINED = (
    "risk_parity and hrp do not take bounds or groups: the portfolios table names any stated "
    "constraint their weights break."
)


@dataclass(frozen=True)
class _Parameters:
    blocks: tuple[str, ...]
    currency: str
    real: bool
    window: tuple[date, date]
    estimator: str
    methods: tuple[str, ...]
    frontier: int | None
    candidates: Mapping[str, Mapping[str, float]]
    constraints: Constraints
    expected: str | Mapping[str, float] | None  # "window", typed annual returns, or none
    risk_free: float | None
    confidence: float
    resamples: int
    mean_block_length: float


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "real", "window_start", "window_end", "covariance",
                  "methods", "es_confidence", "stability"},
        optional={"candidates", "constraints", "expected", "risk_free", "frontier_points"},
        where="[parameters]",
    )  # fmt: skip
    currency = text(parameters, "currency")
    real = boolean(parameters, "real")
    chosen = b.check_terms(parameters["blocks"], currency, real, ())
    countries = {c.id.rsplit("_", 1)[1] for c in chosen if c.frequency is Frequency.ANNUAL}
    if len(countries) > 1:
        raise ValidationError(f"a JST run uses one country's blocks: got {sorted(countries)}")
    if currency == NATIVE and len({c.currency for c in chosen}) > 1:
        raise ValidationError("the blocks are published in several currencies: set currency")
    names = [c.id for c in chosen]
    window = (day(parameters, "window_start"), day(parameters, "window_end"))
    if window[0] > window[1]:
        raise ValidationError("window_start must not be after window_end")
    methods = _methods(parameters["methods"])
    candidates = (
        b.parse_candidates(parameters["candidates"], names) if "candidates" in parameters else {}
    )
    clash = sorted(set(candidates) & (set(CONSTRUCTION_METHODS) | {_FRONTIER}))
    if clash:
        raise ValidationError(f"candidates cannot be named like a method: {clash}")
    if not methods and not candidates:
        raise ValidationError("give at least one method or one candidate")
    needs_expected = "maximum_sharpe" in methods or _FRONTIER in methods
    expected = _expected(parameters, names) if "expected" in parameters else None
    if needs_expected and expected is None:
        raise ValidationError("maximum_sharpe and frontier need expected returns: set expected")
    if expected is not None and not needs_expected:
        raise ValidationError("expected is used by maximum_sharpe and frontier only")
    risk_free = number(parameters, "risk_free") if "risk_free" in parameters else None
    if "maximum_sharpe" in methods and risk_free is None:
        raise ValidationError("maximum_sharpe needs an annual risk_free rate")
    if risk_free is not None and expected is None:
        raise ValidationError("risk_free goes with expected returns")
    frontier = None
    if _FRONTIER in methods:
        if "frontier_points" not in parameters:
            raise ValidationError("frontier needs frontier_points")
        frontier = whole(parameters, "frontier_points", minimum=2)
    elif "frontier_points" in parameters:
        raise ValidationError("frontier_points goes with the frontier method")
    confidence = number(parameters, "es_confidence")
    if not 0.0 < confidence < 1.0:
        raise ValidationError("es_confidence must be between 0 and 1")
    stability = table(
        parameters, "stability", required={"resamples", "mean_block_length"}, optional=set()
    )
    length = number(stability, "mean_block_length")
    if length < 1:
        raise ValidationError("mean_block_length must be at least 1 period")
    return _Parameters(
        blocks=tuple(names),
        currency=currency,
        real=real,
        window=window,
        estimator=choice(parameters, "covariance", set(ESTIMATORS)),
        methods=methods,
        frontier=frontier,
        candidates=candidates,
        constraints=_constraints(parameters.get("constraints", {}), names),
        expected=expected,
        risk_free=risk_free,
        confidence=confidence,
        resamples=whole(stability, "resamples", minimum=_MIN_RESAMPLES),
        mean_block_length=length,
    )


def _methods(value: object) -> tuple[str, ...]:
    known = (*CONSTRUCTION_METHODS, _FRONTIER)
    if not isinstance(value, list) or not all(isinstance(m, str) for m in value):
        raise ValidationError(f"methods must be a list drawn from {list(known)}")
    unknown = sorted(set(value) - set(known))
    if unknown:
        raise ValidationError(f"unknown methods {unknown}; choose from {list(known)}")
    if len(set(value)) != len(value):
        raise ValidationError("methods: a method is listed twice")
    return tuple(m for m in known if m in value)


def _expected(parameters: Mapping[str, object], names: list[str]) -> str | dict[str, float]:
    value = parameters["expected"]
    if not isinstance(value, dict):
        raise ValidationError('expected must be a table: source = "window" or "typed"')
    source = choice(value, "source", {"window", "typed"})
    if source == "window":
        require_keys(value, required={"source"}, optional=set(), where="expected")
        return "window"
    require_keys(value, required={"source", "returns"}, optional=set(), where="expected")
    returns = value["returns"]
    if not isinstance(returns, dict):
        raise ValidationError("expected.returns must be a table block = annual return")
    typed = {str(k): number(returns, k) for k in returns}
    unknown = sorted(set(typed) - set(names))
    missing = sorted(set(names) - set(typed))
    if unknown or missing:
        raise ValidationError(
            f"expected returns must be typed for every chosen block (missing {missing}, "
            f"not chosen {unknown})"
        )
    return typed


def _pair(value: object, where: str) -> tuple[float, float]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(type(v) in (int, float) for v in value)
        or not 0.0 <= value[0] <= value[1] <= 1.0
    ):
        raise ValidationError(f"{where} must be [min, max] with 0 <= min <= max <= 1")
    return float(value[0]), float(value[1])


def _constraints(value: object, names: list[str]) -> Constraints:
    if not isinstance(value, dict):
        raise ValidationError("constraints must be a table")
    require_keys(value, required=set(), optional={"bounds", "classes", "groups"},
                 where="constraints")  # fmt: skip
    bounds: dict[str, tuple[float, float]] = {}
    groups: dict[str, tuple[tuple[str, ...], float, float]] = {}
    for key in value:
        if not isinstance(value[key], dict):
            raise ValidationError(f"constraints.{key} must be a table")
    for name, pair in value.get("bounds", {}).items():
        if name not in names:
            raise ValidationError(f"constraints.bounds: {name} is not a chosen block")
        bounds[name] = _pair(pair, f"constraints.bounds.{name}")
    for asset_class, pair in value.get("classes", {}).items():
        members = tuple(n for n in names if block(n).asset_class == asset_class)
        if not members:
            raise ValidationError(f"constraints.classes: no chosen block is {asset_class}")
        groups[f"{asset_class} (class)"] = (
            members,
            *_pair(pair, f"constraints.classes.{asset_class}"),
        )
    for name, spec in value.get("groups", {}).items():
        where = f"constraints.groups.{name}"
        if not isinstance(spec, dict):
            raise ValidationError(f"{where} must be a table")
        require_keys(spec, required={"blocks", "range"}, optional=set(), where=where)
        members = spec["blocks"]
        if not isinstance(members, list) or not members or not set(members) <= set(names):
            raise ValidationError(f"{where}.blocks must be a non-empty list of chosen blocks")
        groups[str(name)] = (tuple(members), *_pair(spec["range"], f"{where}.range"))
    return Constraints(long_only=True, bounds=bounds, groups=groups, turnover=None, current=None)


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    needed = needed_datasets(parameters.blocks, currency=parameters.currency, real=parameters.real)
    b.check_inputs(needed, given, (), _NAME)


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    needed = needed_datasets(p.blocks, currency=p.currency, real=p.real)
    datasets = {d: b.load(context.inputs[b.INPUT_OF[d]], d) for d in needed}
    history = block_returns(
        p.blocks, datasets, currency=p.currency, real=p.real, start=p.window[0], end=p.window[1]
    )
    window = history.returns
    ppy = PERIODS_PER_YEAR[history.frequency]
    covariance = estimate_covariance(window, p.estimator)
    typed = (
        pd.Series(p.expected, dtype=float).reindex(window.columns) / ppy
        if isinstance(p.expected, dict)
        else None
    )
    rf = None if p.risk_free is None else p.risk_free / ppy
    expected = None if p.expected is None else (typed if typed is not None else window.mean())
    excess = excess_returns(window, typed, rf)
    tag = "descriptive" if typed is not None else "in_sample"
    stated = bool(p.constraints.bounds or p.constraints.groups)

    portfolios, risk = [], []
    built = [(n, "candidate", pd.Series(w, dtype=float), "") for n, w in p.candidates.items()]
    for method in p.methods:
        if method == _FRONTIER:
            continue
        result = construct(method, covariance, constraints=p.constraints, excess=excess)
        binding = constraint_binding(result.weights, p.constraints) if method in CONSTRAINED else ""
        built.append((method, "method", result.weights, binding))
    for name, source, weights, binding in built:
        table_, totals = risk_table(
            weights, covariance, window, confidence=p.confidence, periods_per_year=ppy
        )
        annual = (
            float(table_["weight"].to_numpy() @ expected.reindex(table_.index).to_numpy()) * ppy
            if expected is not None
            else math.nan
        )
        sharpe = (
            (annual - p.risk_free) / totals["annual_volatility"]
            if p.risk_free is not None
            else math.nan
        )
        portfolios.append({
            "portfolio": name, "source": source,
            "constraints": _imposed(name, source, stated),
            "binding": binding, "breaks": constraint_breaks(weights, p.constraints),
            "annual_volatility": totals["annual_volatility"], "annual_return": annual,
            "sharpe": sharpe, "es_per_period": totals["es_per_period"],
            "effective_bets": totals["effective_bets"],
        })  # fmt: skip
        for block_id, row in table_.iterrows():
            risk.append({"portfolio": name, "block": block_id, **row.to_dict()})

    inputs = window_moments(window, periods_per_year=ppy)
    inputs.insert(0, "asset_class", [block(n).asset_class for n in inputs.index])
    inputs["expected_return"] = (
        expected.reindex(inputs.index) * ppy if expected is not None else math.nan
    )
    inputs["expected_source"] = (
        "" if p.expected is None else ("typed" if typed is not None else "window mean")
    )
    tables = {
        "inputs": Tagged(inputs.reset_index(), tag),
        "portfolios": Tagged(pd.DataFrame(portfolios), tag),
        "risk": Tagged(pd.DataFrame(risk), tag),
    }
    if p.frontier is not None:
        assert expected is not None
        frontier = frontier_table(
            expected, covariance, p.constraints, points=p.frontier, periods_per_year=ppy
        )
        tables["frontier"] = Tagged(frontier, tag)
    methods = [m for m in p.methods if m != _FRONTIER]
    if methods:
        stability = stability_table(
            window, methods, estimator=p.estimator, constraints=p.constraints,
            typed_expected=typed, risk_free=rf, resamples=p.resamples,
            mean_block_length=p.mean_block_length, rng=np.random.default_rng(context.seed),
        )  # fmt: skip
        tables["stability"] = Tagged(stability, tag)
    first, last = window.index[0], window.index[-1]
    annual = history.frequency is Frequency.ANNUAL
    unit, shown = ("years", "%Y") if annual else ("months", "%Y-%m")
    notice = [
        _NOTICE,
        f"Window: {first:{shown}} to {last:{shown}}, {len(window)} {unit}; covariance "
        f"{p.estimator}; {'real' if p.real else 'nominal'} returns in {_currency(p)}.",
        "Annual figures are per-period means times the periods per year and volatilities "
        f"times its square root; expected shortfall is per period, at {p.confidence:.0%}.",
    ]
    if p.expected == "window":
        notice.append(_WINDOW_MEANS)
    elif typed is not None:
        notice.append(_TYPED)
    if stated and {"risk_parity", "hrp"} & set(p.methods):
        notice.append(_UNCONSTRAINED)
    if methods:
        notice.append(
            f"Stability: every method re-run on {p.resamples} stationary-bootstrap resamples of "
            f"the window (mean block length {p.mean_block_length:g} periods), the same for "
            "every method; a wide 5-95 % range means the window cannot decide that weight."
        )
    interpolated = b.interpolated_years(history, datasets)
    notice.extend(b.block_notices(history, datasets, interpolated, own=False, cut_notes=[]))
    notice.append(ADVICE)
    scalars = {"window_periods": Tagged(float(len(window)), tag)}
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


def _imposed(name: str, source: str, stated: bool) -> str:
    if source == "candidate":
        return "a candidate: checked, not imposed"
    if not stated:
        return "none stated"
    return "imposed" if name in CONSTRAINED else "not taken by this method"


def _currency(p: _Parameters) -> str:
    return p.currency if p.currency != NATIVE else block(p.blocks[0]).currency


_RANGE = s.listing(
    "range", "[min, max], fractions between 0 and 1.", "[min, max], frazioni tra 0 e 1.",
    s.number("bound", "A bound.", "Un limite.", unit="fraction"),
)  # fmt: skip

SCHEMA = KindSchema(
    inputs=b.input_specs()[:-2],  # no own series, as in the future lab
    parameters=(
        b.BLOCKS_FIELD,
        b.CURRENCY_FIELD,
        s.boolean(
            "real",
            "Deflate by inflation before estimating.",
            "Deflaziona per l'inflazione prima di stimare.",
        ),
        s.day("window_start", "First day of the window.", "Primo giorno della finestra."),
        s.day("window_end", "Last day of the window.", "Ultimo giorno della finestra."),
        s.choice(
            "covariance", "The covariance estimator.", "Lo stimatore della covarianza.", ESTIMATORS
        ),
        s.listing(
            "methods",
            "Construction methods, and frontier for the efficient frontier.",
            "Metodi di costruzione, e frontier per la frontiera efficiente.",
            s.choice("method", "A method.", "Un metodo.", (*CONSTRUCTION_METHODS, _FRONTIER)),
            allow_empty=True,
        ),
        s.number(
            "es_confidence",
            "Confidence of the historical expected shortfall.",
            "Confidenza dell'expected shortfall storico.",
            minimum=0.0,
            maximum=1.0,
            open_minimum=True,
            open_maximum=True,
            unit="fraction",
        ),
        s.table(
            "stability",
            "Resampling of the window for the stability of the weights.",
            "Ricampionamento della finestra per la stabilità dei pesi.",
            (
                s.integer(
                    "resamples",
                    "Stationary-bootstrap resamples (at least 100).",
                    "Ricampionamenti stationary bootstrap (almeno 100).",
                    minimum=100,
                ),
                s.number(
                    "mean_block_length",
                    "Mean block length, in periods.",
                    "Lunghezza media dei blocchi, in periodi.",
                    minimum=1.0,
                    unit="periods",
                ),
            ),
        ),
        replace(b.CANDIDATES_FIELD, required=False),
        s.table(
            "constraints",
            "Long-only bounds and groups for the methods that take them.",
            "Limiti e gruppi (solo posizioni lunghe) per i metodi che li accettano.",
            (
                s.mapping(
                    "bounds",
                    "Per block, [min, max].",
                    "Per blocco, [min, max].",
                    FieldKind.TEXT,
                    _RANGE,
                    required=False,
                ),
                s.mapping(
                    "classes",
                    "Per asset class, [min, max] of its blocks together.",
                    "Per classe di attivo, [min, max] dei suoi blocchi insieme.",
                    FieldKind.TEXT,
                    _RANGE,
                    required=False,
                ),
                s.mapping(
                    "groups",
                    "Named groups of blocks with a [min, max] together.",
                    "Gruppi di blocchi con nome e un [min, max] insieme.",
                    FieldKind.TEXT,
                    s.table(
                        "group",
                        "One group.",
                        "Un gruppo.",
                        (
                            s.listing(
                                "blocks",
                                "The group's blocks.",
                                "I blocchi del gruppo.",
                                s.text("block", "A block.", "Un blocco."),
                            ),
                            _RANGE,
                        ),
                    ),
                    required=False,
                ),
            ),
            allow_empty=True,
            required=False,
        ),
        s.variant(
            "expected",
            "Expected returns, for maximum_sharpe and frontier only.",
            "Rendimenti attesi, solo per maximum_sharpe e frontier.",
            "source",
            {
                "window": (),
                "typed": (
                    s.mapping(
                        "returns",
                        "Per block, the expected annual return.",
                        "Per blocco, il rendimento annuo atteso.",
                        FieldKind.TEXT,
                        s.number(
                            "return",
                            "An annual return.",
                            "Un rendimento annuo.",
                            unit="fraction per year",
                        ),
                    ),
                ),
            },
            required=False,
        ),
        s.number(
            "risk_free",
            "Annual risk-free rate, for maximum Sharpe and Sharpe ratios.",
            "Tasso privo di rischio annuo, per il massimo Sharpe e gli indici di Sharpe.",
            unit="fraction per year",
            required=False,
        ),
        s.integer(
            "frontier_points",
            "Points on the frontier (at least 2).",
            "Punti della frontiera (almeno 2).",
            minimum=2,
            required=False,
        ),
    ),
)

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "Risk contributions of candidates and constructed portfolios of building blocks, the "
        "constrained frontier and the stability of the weights over resamples"
    ),
    inputs=(),
    needs_seed=True,
    parameters=("blocks", "currency", "real", "window_start", "window_end", "covariance",
                "methods", "es_confidence", "stability"),
    parse=_parse,
    run=_run,
    optional_inputs=tuple(b.INPUTS),
    optional_parameters=("candidates", "constraints", "expected", "risk_free",
                         "frontier_points"),
    check_inputs=_check_inputs,
    schema=SCHEMA,
)  # fmt: skip
