"""Experiment kind ``construction_lab``: risk contributions and construction (design note 14.5b).

On one stated window of building-block returns: where each candidate's risk comes from, what
the library's construction methods give under stated constraints, the constrained efficient
frontier, and how much each method's weights move when the window is resampled
(:mod:`qrlab.lab.construction`).

Outputs, tagged ``in_sample`` (``descriptive`` when the owner types the expected returns or
gives Black-Litterman's market weights and views):

- ``inputs``: per block, the window's annual mean, volatility and the standard error of the
  mean, and the expected return used, with its source;
- ``portfolios``: per candidate and method, whether the constraints were imposed, which they
  break, the annual volatility, expected return and Sharpe ratio (when given), the historical
  expected shortfall per period and the effective number of bets;
- ``risk``: per portfolio and block, the weight and its contributions to volatility and to
  expected shortfall, which add up;
- ``frontier``: the constrained efficient frontier, when asked for;
- ``stability``: per method and block, the 5th, 50th and 95th percentiles of the weight over
  stationary-bootstrap resamples of the window;
- ``black_litterman``: per block the market weight, the prior and the posterior annual excess
  return, and per view its target and what the prior and the posterior give it (note 22.10d).

Optional (note 22.10d): ``risk_budgets`` for the method ``risk_budgeting``, a ``turnover`` limit
from today's weights (it binds minimum variance and the frontier; the other methods are checked
against it), and expected returns by Black-Litterman.

Blocks that hold the same stocks (``japan_equity`` and ``world_ex_us_equity``, or a US industry and
``us_equity``) are highly correlated, so minimum-variance and maximum-Sharpe weights can jump
from one to the other with a small change of the window. Choose one of them, and read
``stability``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from qrlab.blocks import NATIVE, NO_EURO_HISTORY, block, block_returns, needed_datasets
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._limits import LIMIT_FIELDS, parse_limits
from qrlab.experiments.kinds._params import boolean, choice, day, number, table, text, whole
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.lab import (
    CONSTRAINED,
    CONSTRUCTION_METHODS,
    ESTIMATORS,
    PERIODS_PER_YEAR,
    TURNOVER_BOUND,
    View,
    black_litterman_returns,
    black_litterman_table,
    constraint_binding,
    constraint_breaks,
    construct,
    estimate_covariance,
    excess_returns,
    frontier_table,
    risk_table,
    stability_table,
    turnover,
    window_moments,
)
from qrlab.optimization import Constraints
from qrlab.risk import CovarianceEstimate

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
    "risk_parity, risk_budgeting and hrp do not take bounds or groups: the portfolios table "
    "names any stated constraint their weights break."
)
_BLACK_LITTERMAN = (
    "Expected returns by Black-Litterman: the prior is the excess return the market weights "
    "imply (risk aversion {aversion:g}), the views move it with He and Litterman's uncertainty "
    "(tau {tau:g}), and the risk-free rate is added back. The market weights and the views are "
    "the owner's, so the tables that use them are descriptive; the optimiser uses the window's "
    "covariance, and the stability resamples recompute the prior and the posterior."
)
_TURNOVER = (
    "Turnover, the sum of all trades from today's weights, is at most {most:.0%} for minimum "
    "variance and the frontier; the other methods are computed without it, and the portfolios "
    "table gives every turnover and names a limit broken."
)


@dataclass(frozen=True)
class _BlackLitterman:
    market: Mapping[str, float]
    risk_aversion: float
    tau: float
    views: tuple[View, ...]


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
    expected: str | Mapping[str, float] | _BlackLitterman | None  # "window", typed, BL, none
    budgets: Mapping[str, float] | None
    risk_free: float | None
    confidence: float
    resamples: int
    mean_block_length: float
    own: tuple[b.Own, ...] = ()
    euro_before_1999: str = NO_EURO_HISTORY


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "real", "window_start", "window_end", "covariance",
                  "methods", "es_confidence", "stability"},
        optional={"candidates", "constraints", "expected", "risk_free", "frontier_points",
                  "risk_budgets", "turnover", "own_series", "euro_before_1999"},
        where="[parameters]",
    )  # fmt: skip
    currency = text(parameters, "currency")
    real = boolean(parameters, "real")
    own = b.parse_own(parameters, spliced=True)
    b.refuse_native_own(currency, own)
    chosen = b.check_terms(parameters["blocks"], currency, real, own)
    countries = {c.id.rsplit("_", 1)[1] for c in chosen if c.frequency is Frequency.ANNUAL}
    if len(countries) > 1:
        raise ValidationError(f"a JST run uses one country's blocks: got {sorted(countries)}")
    if currency == NATIVE and len({c.currency for c in chosen}) > 1:
        raise ValidationError("the blocks are published in several currencies: set currency")
    names = [c.id for c in chosen] + [o.key for o in own]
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
    if isinstance(expected, _BlackLitterman) and risk_free is None:
        raise ValidationError("Black-Litterman's returns are excess returns: set risk_free")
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
    budgets = _budgets(parameters, names, "risk_budgeting" in methods)
    stability = table(
        parameters, "stability", required={"resamples", "mean_block_length"}, optional=set()
    )
    length = number(stability, "mean_block_length")
    if length < 1:
        raise ValidationError("mean_block_length must be at least 1 period")
    return _Parameters(
        blocks=tuple(c.id for c in chosen),
        currency=currency,
        real=real,
        window=window,
        estimator=choice(parameters, "covariance", set(ESTIMATORS)),
        methods=methods,
        frontier=frontier,
        candidates=candidates,
        constraints=_constraints(
            parameters.get("constraints", {}),
            names,
            parameters,
            {c.id: c.asset_class for c in chosen} | {o.key: o.asset_class for o in own},
        ),
        expected=expected,
        budgets=budgets,
        risk_free=risk_free,
        confidence=confidence,
        resamples=whole(stability, "resamples", minimum=_MIN_RESAMPLES),
        mean_block_length=length,
        own=own,
        euro_before_1999=b.parse_euro_history(parameters),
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


def _shares(value: object, names: list[str], key: str) -> dict[str, float]:
    """Return a weight per chosen block, each at least zero, summing to 1."""
    if not isinstance(value, dict):
        raise ValidationError(f"{key} must be a table block = share")
    shares = {str(k): number(value, k) for k in value}
    unknown = sorted(set(shares) - set(names))
    missing = sorted(set(names) - set(shares))
    if unknown or missing:
        raise ValidationError(
            f"{key} needs a share for every chosen block (missing {missing}, not chosen {unknown})"
        )
    if any(v < 0.0 for v in shares.values()):
        raise ValidationError(f"{key}: a share cannot be negative")
    if abs(sum(shares.values()) - 1.0) > 1e-9:
        raise ValidationError(f"{key} must sum to 1, got {sum(shares.values()):.6g}")
    return shares


def _budgets(
    parameters: Mapping[str, object], names: list[str], wanted: bool
) -> dict[str, float] | None:
    if "risk_budgets" not in parameters:
        if wanted:
            raise ValidationError("risk_budgeting needs risk_budgets, a share per block")
        return None
    if not wanted:
        raise ValidationError("risk_budgets goes with the method risk_budgeting")
    shares = _shares(parameters["risk_budgets"], names, "risk_budgets")
    if any(v <= 0.0 for v in shares.values()):
        raise ValidationError("risk_budgets: every share must be above zero")
    return shares


def _black_litterman(value: Mapping[str, object], names: list[str]) -> _BlackLitterman:
    require_keys(
        value, required={"source", "market", "risk_aversion", "tau", "views"}, optional=set(),
        where="expected",
    )  # fmt: skip
    market = _shares(value["market"], names, "expected.market")
    aversion, tau = number(value, "risk_aversion"), number(value, "tau")
    for key, level in (("risk_aversion", aversion), ("tau", tau)):
        if not level > 0.0:
            raise ValidationError(f"expected.{key} must be above zero")
    items = value["views"]
    if not isinstance(items, list):
        raise ValidationError("expected.views must be a list of tables")
    views = []
    for k, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValidationError(f"expected.views: view {k} must be a table")
        require_keys(item, required={"long", "excess"}, optional={"short"}, where=f"view {k}")
        long, short = text(item, "long"), (text(item, "short") if "short" in item else None)
        for name in (long, short):
            if name is not None and name not in names:
                raise ValidationError(f"view {k}: {name} is not chosen")
        if long == short:
            raise ValidationError(f"view {k}: long and short must be two blocks")
        weights = {long: 1.0} if short is None else {long: 1.0, short: -1.0}
        views.append(View(weights, number(item, "excess")))
    return _BlackLitterman(market, aversion, tau, tuple(views))


def _expected(
    parameters: Mapping[str, object], names: list[str]
) -> str | dict[str, float] | _BlackLitterman:
    value = parameters["expected"]
    if not isinstance(value, dict):
        raise ValidationError(
            'expected must be a table: source = "window", "typed" or "black_litterman"'
        )
    source = choice(value, "source", {"window", "typed", "black_litterman"})
    if source == "black_litterman":
        return _black_litterman(value, names)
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


def _constraints(
    value: object, names: list[str], parameters: Mapping[str, object], classes: Mapping[str, str]
) -> Constraints:
    stated = parse_limits(value, {n: classes[n] for n in names}, name="constraints")
    most, current = None, None
    if "turnover" in parameters:
        limit = table(parameters, "turnover", required={"from", "most"}, optional=set())
        most = number(limit, "most")
        if not most >= 0.0:
            raise ValidationError("turnover.most must be zero or more")
        current = pd.Series(_shares(limit["from"], names, "turnover.from"), dtype=float)
    return Constraints(
        long_only=True, bounds=stated.bounds, groups=stated.groups, turnover=most, current=current
    )


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    needed = needed_datasets(
        parameters.blocks,
        currency=parameters.currency,
        real=parameters.real,
        euro_before_1999=parameters.euro_before_1999,
    )
    needed = sorted({*needed, *b.against_datasets(parameters.own)})
    b.check_inputs(needed, given, parameters.own, _NAME)


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    data = b.run_data(
        context,
        p.blocks,
        p.own,
        currency=p.currency,
        real=p.real,
        kind=_NAME,
        euro_before_1999=p.euro_before_1999,
    )
    datasets = data.datasets
    history = block_returns(
        p.blocks, datasets, currency=p.currency, real=p.real, start=p.window[0], end=p.window[1],
        own=data.own, euro_before_1999=p.euro_before_1999,
    )  # fmt: skip
    window = history.returns
    ppy = PERIODS_PER_YEAR[history.frequency]
    covariance = estimate_covariance(window, p.estimator)
    rf = None if p.risk_free is None else p.risk_free / ppy
    budgets = None if p.budgets is None else pd.Series(p.budgets, dtype=float)
    views = p.expected if isinstance(p.expected, _BlackLitterman) else None
    expected_of = None if views is None else _expected_of(views, ppy, float(p.risk_free or 0.0))
    typed = (
        pd.Series(p.expected, dtype=float).reindex(window.columns) / ppy
        if isinstance(p.expected, dict)
        else None
        if expected_of is None
        else expected_of(covariance)
    )
    expected = None if p.expected is None else (typed if typed is not None else window.mean())
    excess = excess_returns(window, typed, rf)
    tag = "descriptive" if typed is not None else "in_sample"
    stated = bool(p.constraints.bounds or p.constraints.groups)
    limited = p.constraints.turnover is not None

    portfolios, risk = [], []
    built = [(n, "candidate", pd.Series(w, dtype=float), "") for n, w in p.candidates.items()]
    for method in p.methods:
        if method == _FRONTIER:
            continue
        result = construct(
            method, covariance, constraints=p.constraints, excess=excess, budgets=budgets
        )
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
            "constraints": _imposed(name, source, stated, limited),
            "binding": binding, "breaks": constraint_breaks(weights, p.constraints),
            **({"turnover": turnover(weights, p.constraints)} if limited else {}),
            "annual_volatility": totals["annual_volatility"], "annual_return": annual,
            "sharpe": sharpe, "es_per_period": totals["es_per_period"],
            "effective_bets": totals["effective_bets"],
        })  # fmt: skip
        for block_id, row in table_.iterrows():
            risk.append({"portfolio": name, "block": block_id, **row.to_dict()})

    inputs = window_moments(window, periods_per_year=ppy)
    classes = {item.id: item.asset_class for item in history.blocks}
    inputs.insert(0, "asset_class", [classes[n] for n in inputs.index])
    inputs["expected_return"] = (
        expected.reindex(inputs.index) * ppy if expected is not None else math.nan
    )
    inputs["expected_source"] = (
        "" if p.expected is None
        else "black-litterman" if views is not None
        else "typed" if typed is not None
        else "window mean"
    )  # fmt: skip
    tables = {
        "inputs": Tagged(inputs.reset_index(), tag),
        "portfolios": Tagged(pd.DataFrame(portfolios), tag),
        "risk": Tagged(pd.DataFrame(risk), tag),
    }
    if views is not None:
        found = black_litterman_returns(
            covariance, market=pd.Series(views.market, dtype=float),
            risk_aversion=views.risk_aversion, tau=views.tau, views=views.views,
            periods_per_year=ppy,
        )  # fmt: skip
        bl = black_litterman_table(
            found, market=pd.Series(views.market, dtype=float), views=views.views,
            risk_free=float(p.risk_free or 0.0),
        )  # fmt: skip
        tables["black_litterman"] = Tagged(bl.reset_index(), tag)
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
            budgets=budgets, expected_of=expected_of,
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
    elif views is not None:
        notice.append(_BLACK_LITTERMAN.format(aversion=views.risk_aversion, tau=views.tau))
    elif typed is not None:
        notice.append(_TYPED)
    if stated and {"risk_parity", "risk_budgeting", "hrp"} & set(p.methods):
        notice.append(_UNCONSTRAINED)
    if limited:
        notice.append(_TURNOVER.format(most=p.constraints.turnover))
    if methods:
        notice.append(
            f"Stability: every method re-run on {p.resamples} stationary-bootstrap resamples of "
            f"the window (mean block length {p.mean_block_length:g} periods), the same for "
            "every method; a wide 5-95 % range means the window cannot decide that weight."
        )
    interpolated = b.interpolated_years(history, datasets)
    notice.extend(b.block_notices(history, datasets, interpolated, own=False, cut_notes=[]))
    notice.extend(note for note in data.notes if note not in notice)
    notice.append(ADVICE)
    scalars = {"window_periods": Tagged(float(len(window)), tag)}
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


def _imposed(name: str, source: str, stated: bool, limited: bool) -> str:
    if source == "candidate":
        return "a candidate: checked, not imposed"
    if not (stated or limited):
        return "none stated"
    if name not in CONSTRAINED:
        return "not taken by this method"
    return "imposed" if not limited or name in TURNOVER_BOUND else "imposed, turnover checked only"


def _expected_of(
    views: _BlackLitterman, ppy: int, risk_free: float
) -> Callable[[CovarianceEstimate], pd.Series]:
    """Return per-period expected returns from a covariance: risk-free plus the posterior."""
    market = pd.Series(views.market, dtype=float)

    def expected(covariance: CovarianceEstimate) -> pd.Series:
        found = black_litterman_returns(
            covariance, market=market, risk_aversion=views.risk_aversion, tau=views.tau,
            views=views.views, periods_per_year=ppy,
        )  # fmt: skip
        return (found.posterior + risk_free) / ppy

    return expected


def _currency(p: _Parameters) -> str:
    return p.currency if p.currency != NATIVE else block(p.blocks[0]).currency


SCHEMA = KindSchema(
    inputs=b.input_specs(),
    parameters=(
        b.BLOCKS_FIELD,
        b.CURRENCY_FIELD,
        b.EURO_BEFORE_1999_FIELD,
        b.OWN_SERIES_SPLICED_FIELD,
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
            LIMIT_FIELDS,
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
                "black_litterman": (
                    s.mapping(
                        "market",
                        "Per block, the market weight; they sum to 1.",
                        "Per blocco, il peso di mercato; la somma è 1.",
                        FieldKind.TEXT,
                        s.number("weight", "A weight.", "Un peso.", minimum=0.0, unit="fraction"),
                    ),
                    s.number(
                        "risk_aversion",
                        "The market's risk aversion: the prior is it times the covariance times "
                        "the market weights.",
                        "L'avversione al rischio del mercato: il rendimento di partenza è essa per "
                        "la covarianza per i pesi di mercato.",
                        minimum=0.0,
                        open_minimum=True,
                    ),
                    s.number(
                        "tau",
                        "How uncertain the prior is, relative to the covariance (often 0.025 to "
                        "0.05).",
                        "Quanto è incerto il rendimento di partenza rispetto alla covarianza "
                        "(spesso da 0,025 a 0,05).",
                        minimum=0.0,
                        open_minimum=True,
                    ),
                    s.records(
                        "views",
                        "The views: a block's annual excess return, or how much it beats another.",
                        "Le opinioni: il rendimento annuo in eccesso di un blocco, o di quanto "
                        "batte un altro.",
                        (
                            s.text(
                                "long",
                                "The block the view is about.",
                                "Il blocco di cui parla l'opinione.",
                            ),
                            s.text(
                                "short",
                                "The block it beats (leave out for an absolute view).",
                                "Il blocco che batte (vuoto per un'opinione assoluta).",
                                required=False,
                            ),
                            s.number(
                                "excess",
                                "The annual excess return, or the difference.",
                                "Il rendimento annuo in eccesso, o la differenza.",
                                unit="fraction per year",
                            ),
                        ),
                        allow_empty=True,
                    ),
                ),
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
        s.mapping(
            "risk_budgets",
            "For risk_budgeting: per block, its share of the risk; above zero, summing to 1.",
            "Per risk_budgeting: per blocco, la sua quota del rischio; sopra zero, somma 1.",
            FieldKind.TEXT,
            s.number(
                "share", "A share.", "Una quota.", minimum=0.0, open_minimum=True, unit="fraction"
            ),
            required=False,
        ),
        s.table(
            "turnover",
            "A limit on the trades from today's weights, for minimum variance and the frontier.",
            "Un limite agli scambi dai pesi di oggi, per la varianza minima e la frontiera.",
            (
                s.mapping(
                    "from",
                    "Today's weights, per block; they sum to 1.",
                    "I pesi di oggi, per blocco; la somma è 1.",
                    FieldKind.TEXT,
                    s.number("weight", "A weight.", "Un peso.", minimum=0.0, unit="fraction"),
                ),
                s.number(
                    "most",
                    "The largest sum of all trades (0.2: 10 % sold and 10 % bought).",
                    "La somma massima di tutti gli scambi (0,2: 10 % venduto e 10 % comprato).",
                    minimum=0.0,
                    unit="fraction",
                ),
            ),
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
                         "frontier_points", "risk_budgets", "turnover", "own_series",
                         "euro_before_1999"),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)  # fmt: skip
