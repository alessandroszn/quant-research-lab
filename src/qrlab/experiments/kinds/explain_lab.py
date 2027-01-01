"""Experiment kind ``explain_lab``: three questions on a portfolio's results (design note 22.19).

One to four portfolios of fixed weights and one reference, held month by month over the months
they all have (:mod:`qrlab.lab.explain`). Each question is a table of settings; at least one is
needed:

- ``factors``: what do they depend on? Each portfolio's return above cash is regressed on share
  factors (Kenneth French's, turned from dollars into the run's currency) and on factors built
  from blocks, as the block minus cash. Without ``blocks`` the kind adds bonds and gold when a
  portfolio holds them, because leaving them out makes luck look like skill;
- ``attribution``: why did they do better or worse than the reference? The difference in return
  split into weights, choices inside each asset class, currency and costs, adding up exactly;
- ``difference``: is the difference real, or luck? Ledoit and Wolf's bootstrap test on the two
  Sharpe ratios, its interval, and how many years of data an answer would take.

Outputs, all tagged ``in_sample``:

- ``summary`` and ``growth``: every portfolio and the reference, after the yearly cost typed;
- ``exposures``, ``unexplained`` and ``rolling`` (with ``window``): the sensitivities, what the
  factors do not explain, and the sensitivities over moving windows;
- ``attribution``: one row per part, with the total;
- ``difference`` and ``other_block_lengths``: the test, and the same with other block lengths;
- ``warnings``: what makes a result of this run weak or trivial, when something does.

Trading costs and taxes are not modelled: ``backtest_lab`` does that. Short positions, margin
accounts, hedged and annual blocks are refused.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

import pandas as pd

from qrlab.backtest.engine import BacktestResult, Policy
from qrlab.blocks import (
    CATALOGUE,
    NATIVE,
    NO_EURO_HISTORY,
    BlockHistory,
    BuildingBlock,
    block_returns,
)
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.data.provenance import Dataset
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _explain_questions as q
from qrlab.experiments.kinds import _factor_files as ff
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import day, number, text
from qrlab.experiments.kinds._strategy_schema import POLICIES
from qrlab.experiments.kinds.backtest_lab import parse_policy
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.lab import hold
from qrlab.lab.explain import (
    MIN_MONTHS,
    attribution_table,
    net_of_cost,
)
from qrlab.metrics import (
    annualised_arithmetic_return,
    annualised_geometric_return,
    annualised_volatility,
    max_drawdown,
)
from qrlab.optimization.rebalancing import CostModel

__all__ = ["KIND", "MAX_PORTFOLIOS", "REFERENCE", "SCHEMA"]

_NAME = "explain_lab"
REFERENCE = "reference"
"""The reference's name in the tables: no portfolio may have it."""
MAX_PORTFOLIOS = 4

_NOTICE = (
    "Every number describes the past months it was computed on: a sensitivity is not a forecast "
    "and an unexplained return is not skill. Trading costs and taxes are not modelled."
)
_ATTRIBUTION = (
    "The attribution uses each month's starting weights and adds up exactly in every month; over "
    "the whole period the months are linked with Carino's method. A class the reference does "
    "not hold has all its effect in the weights. The currency part is the exchange rate's "
    "effect on the currency each block is published in: world shares published in dollars count "
    "as dollars, whatever their countries, and the interest that a hedge would earn or cost is not "
    "separated."
)


@dataclass(frozen=True)
class _Parameters:
    blocks: tuple[str, ...]  # the chosen ones
    own: tuple[b.Own, ...]
    currency: str
    candidates: Mapping[str, Mapping[str, float]]
    reference: Mapping[str, float]
    policy: Policy | None
    costs: Mapping[str, float]
    confidence: float
    risk_free: str | None
    start: date | None
    end: date | None
    factors: q.Factors | None
    classes: Mapping[str, str] | None  # the owner's groups; None: no attribution asked
    difference: q.Difference | None
    needs: ff.Needs
    euro_before_1999: str = NO_EURO_HISTORY


# ------------------------------------------------------------------------------- parsing
def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "candidates", "reference", "policy", "confidence"},
        optional={*q.QUESTIONS, "costs", "risk_free", "start", "end", "own_series",
                  "euro_before_1999"},
        where="[parameters]",
    )  # fmt: skip
    asked = q.asked(parameters)
    currency = text(parameters, "currency")
    if currency == NATIVE:
        raise ValidationError("the comparison is in one currency: set currency to an ISO code")
    own = b.parse_own(parameters, spliced=True)
    chosen = b.check_terms(parameters["blocks"], currency, False, own)
    names = [c.id for c in chosen] + [o.key for o in own]
    candidates = b.parse_candidates(parameters["candidates"], names)
    if len(candidates) > MAX_PORTFOLIOS:
        raise ValidationError(f"at most {MAX_PORTFOLIOS} candidates, got {len(candidates)}")
    if REFERENCE in candidates:
        raise ValidationError(f"a candidate cannot be called {REFERENCE!r}")
    reference = b.parse_candidates({REFERENCE: parameters["reference"]}, names)[REFERENCE]
    costs = _costs(parameters, [*candidates, REFERENCE])
    if asked != ["factors"]:
        for name, weights in candidates.items():
            if _same(weights, reference) and costs.get(name) == costs.get(REFERENCE):
                raise ValidationError(
                    f"{name} is the reference itself: there is no difference to explain or test"
                )
    needs = ff.needs(parameters)
    factors = q.parse_factors(parameters, needs.factor_blocks)
    risk_free = q.parse_risk_free(parameters, currency)
    if risk_free is None and ("factors" in parameters or "difference" in parameters):
        raise ValidationError(
            "factors and difference work on returns above cash: set risk_free to a cash block"
        )
    confidence = q.parse_confidence(parameters)
    difference = q.parse_difference(parameters, confidence)
    policy = parameters["policy"]
    if isinstance(policy, dict) and policy.get("type") == "trade_on_signal":
        raise ValidationError("the portfolios hold fixed weights: there is no signal to trade on")
    start = day(parameters, "start") if "start" in parameters else None
    end = day(parameters, "end") if "end" in parameters else None
    if start is not None and end is not None and start > end:
        raise ValidationError("start must not be after end")
    return _Parameters(
        blocks=tuple(c.id for c in chosen),
        own=own,
        currency=currency,
        candidates=candidates,
        reference=reference,
        policy=parse_policy(policy, "policy"),
        costs=costs,
        confidence=confidence,
        risk_free=risk_free,
        start=start,
        end=end,
        factors=factors,
        classes=q.parse_classes(parameters, names),
        difference=difference,
        needs=needs,
        euro_before_1999=b.parse_euro_history(parameters),
    )


def _same(one: Mapping[str, float], other: Mapping[str, float]) -> bool:
    return all(
        abs(one.get(k, 0.0) - other.get(k, 0.0)) < 1e-12 for k in dict.fromkeys([*one, *other])
    )


def _costs(parameters: Mapping[str, object], names: list[str]) -> dict[str, float]:
    value = parameters.get("costs", {})
    if not isinstance(value, dict):
        raise ValidationError("costs must be a table: portfolio = yearly cost")
    costs = {str(k): number(value, k) for k in value}
    if unknown := sorted(set(costs) - set(names)):
        raise ValidationError(f"costs: {unknown} are not portfolios; choose from {names}")
    if any(not 0.0 <= c < 1.0 for c in costs.values()):
        raise ValidationError("costs: a yearly cost is a fraction from 0 to less than 1")
    return {k: c for k, c in costs.items() if c}


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    needed = sorted({*parameters.needs.datasets, *b.against_datasets(parameters.own)})
    b.check_inputs(needed, given, parameters.own, _NAME)
    missing = [ff.INPUT_OF[d] for d in parameters.needs.files if ff.INPUT_OF[d] not in given]
    if missing:
        raise ValidationError(f"[inputs] for {_NAME}: the share factors need {missing}")


# ------------------------------------------------------------------------------- running
@dataclass(frozen=True)
class _Held:
    """The portfolios and the reference over the months of the run, after their costs."""

    returns: pd.DataFrame  # months by portfolio, the reference last
    weights: Mapping[str, pd.DataFrame]  # at the start of each month
    cash: pd.Series | None

    @property
    def excess(self) -> pd.DataFrame:
        assert self.cash is not None  # the parser asks for a cash block
        return self.returns.sub(self.cash, axis=0)


def _hold(p: _Parameters, returns: pd.DataFrame) -> _Held:
    names = [*p.blocks, *(o.key for o in p.own)]
    held = returns[names]
    if (held <= -1.0).any().any():
        raise ValidationError("a block lost everything in a month: the results cannot be compared")
    net, weights = {}, {}
    for name, wanted in {**p.candidates, REFERENCE: p.reference}.items():
        full = pd.Series({k: wanted.get(k, 0.0) for k in names}, dtype=float)
        result = hold(
            held, full, policy=p.policy, costs=CostModel(0.0, 0.0), tax=None,
            initial_value=Money.of("1", p.currency),
        )  # fmt: skip
        weights[name] = _at_the_start(result, full, held)
        net[name] = net_of_cost(result.gross_returns, p.costs.get(name, 0.0))
    cash = None if p.risk_free is None else returns[p.risk_free]
    return _Held(pd.DataFrame(net), weights, cash)


def _at_the_start(result: BacktestResult, first: pd.Series, returns: pd.DataFrame) -> pd.DataFrame:
    """Return the weights each month begins with: the engine records those it ends with."""
    weights = result.weights.shift(1)
    weights.iloc[0] = first.to_numpy()
    earned = (weights * returns).sum(axis=1)
    gap = float((earned - result.gross_returns).abs().max())
    if gap > 1e-12:  # pragma: no cover - the engine's own identity
        raise ValidationError(f"the starting weights do not give the returns (gap {gap})")
    return weights


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    needs = p.needs
    data = b.run_data(
        context, needs.blocks, p.own, currency=p.currency, real=False, kind=_NAME,
        extra=needs.datasets, euro_before_1999=p.euro_before_1999,
    )  # fmt: skip
    datasets = dict(data.datasets)
    datasets |= {d: b.load(context.inputs[ff.INPUT_OF[d]], d) for d in needs.files}
    own, published = list(data.own), None
    if p.factors is not None and p.factors.region is not None:
        published = ff.share_factors(datasets, p.factors.region, p.factors.shares)
        own.append(ff.dollars(pd.DatetimeIndex(published.index)))
    history = block_returns(
        needs.blocks, datasets, currency=p.currency, real=False, start=p.start, end=p.end,
        own=own, euro_before_1999=p.euro_before_1999,
    )  # fmt: skip
    months = pd.DatetimeIndex(history.returns.index)
    _enough(history, months)
    held = _hold(p, history.returns)

    tables = {
        "summary": _summary(p, held),
        "growth": (1.0 + held.returns).cumprod(),
    }
    warnings = _left_out(p, history)
    notice = [
        f"{months[0]:%Y-%m} to {months[-1]:%Y-%m}, {len(months)} months, nominal returns in "
        f"{p.currency}.",
        _NOTICE,
    ]
    if p.factors is not None:
        assert held.cash is not None  # the parser asks for a cash block
        returns = history.returns
        factors = q.factor_returns(
            p.factors,
            returns,
            published,
            exchange=None if published is None else returns[ff.DOLLARS],
            cash=held.cash,
        )
        warnings += _missing_factors(p, p.factors)
        more, found = q.explain(
            held.excess.drop(columns=REFERENCE), factors, p.factors, confidence=p.confidence
        )
        tables |= more
        warnings += [("", said) for said in found]
        notice.append(q.factors_notice(p.factors))
    if p.classes is not None:
        tables["attribution"] = _attribution(p, p.classes, held, history, datasets, data.own)
        notice.append(_ATTRIBUTION)
    if p.difference is not None:
        assert context.seed is not None  # the runner requires it (seed_needed)
        more, said = q.sharpe_test(
            held.excess.drop(columns=REFERENCE), held.excess[REFERENCE], p.difference,
            confidence=p.confidence, seed=context.seed,
        )  # fmt: skip
        tables |= more
        notice.append(said)
    if len(p.candidates) > 1 and (p.factors is not None or p.difference is not None):
        notice.append(
            f"The corrected p-values allow for {len(p.candidates)} portfolios (Holm); a choice "
            "made among more portfolios before this run is not counted."
        )
    if warnings:
        tables["warnings"] = pd.DataFrame(warnings, columns=["portfolio", "warning"])
        notice.extend(
            f"{name}: {said}." if name else f"{said[0].upper()}{said[1:]}."
            for name, said in warnings
        )
    shown = replace(history, blocks=tuple(x for x in history.blocks if x.id != ff.DOLLARS))
    notice.extend(b.block_notices(shown, datasets, {}, own=False, cut_notes=[]))
    notice.extend(note for note in data.notes if note not in notice)
    notice.append(ADVICE)
    return ExperimentOutput(
        tables={name: Tagged(frame, "in_sample") for name, frame in tables.items()},
        scalars={"months": Tagged(float(len(months)), "in_sample")},
        notice=" ".join(notice),
    )


def _enough(history: BlockHistory, months: pd.DatetimeIndex) -> None:
    if len(months) >= MIN_MONTHS:
        return
    spans = ", ".join(
        f"{name} {history.first[name]:%Y-%m} to {history.last[name]:%Y-%m}"
        for name in history.returns.columns
    )
    raise ValidationError(
        f"only {len(months)} months in common, at least {MIN_MONTHS} are needed: {spans}"
    )


def _summary(p: _Parameters, held: _Held) -> pd.DataFrame:
    rows = []
    for name in held.returns.columns:
        returns = held.returns[name]
        volatility = annualised_volatility(returns, periods_per_year=12)
        row: dict[str, object] = {
            "portfolio": name,
            "annualised_return": annualised_geometric_return(returns, periods_per_year=12),
            "annualised_volatility": volatility,
        }
        if held.cash is not None:
            above = returns - held.cash
            row["sharpe"] = annualised_arithmetic_return(above, periods_per_year=12) / (
                annualised_volatility(above, periods_per_year=12)
            )
        row["max_drawdown"] = max_drawdown(returns)
        row["yearly_cost"] = p.costs.get(str(name), 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def _left_out(p: _Parameters, history: BlockHistory) -> list[tuple[str, str]]:
    """Say when the factor files, not the blocks, limit the months."""
    if ff.DOLLARS not in history.first:
        return []
    first = max(v for k, v in history.first.items() if k != ff.DOLLARS)
    last = min(v for k, v in history.last.items() if k != ff.DOLLARS)
    start, end = history.first[ff.DOLLARS], history.last[ff.DOLLARS]
    if (p.start is None and start > first) or (p.end is None and end < last):
        return [("", f"the factor files run from {start:%Y-%m} to {end:%Y-%m}: "
                     "the portfolios' other months are left out")]  # fmt: skip
    return []


def _missing_factors(p: _Parameters, spec: q.Factors) -> list[tuple[str, str]]:
    """Say when a portfolio holds what no factor stands for, or nothing but factors."""
    classes = {name: CATALOGUE[name].asset_class for name in p.blocks}
    classes |= {o.key: o.asset_class for o in p.own}
    same = {*(spec.blocks or ()), p.risk_free}
    if spec.region is not None and "market" in spec.shares:
        block = ff.MARKET_BLOCKS.get(spec.region)  # a single country's shares may have none
        same |= {block} if block is not None else set()
    out = []
    for name, weights in p.candidates.items():
        held = {k for k, w in weights.items() if w > 0.0}
        kinds = {classes[k] for k in held}
        out += [(name, said) for said in q.missing_factors(kinds, spec.blocks)]
        if held <= same:
            out.append((name, "it holds only blocks used as factors: its sensitivities are its "
                              "weights by construction"))  # fmt: skip
    return out


def _attribution(
    p: _Parameters,
    groups: Mapping[str, str],
    held: _Held,
    history: BlockHistory,
    datasets: Mapping[str, Dataset],
    own: tuple[BuildingBlock, ...],
) -> pd.DataFrame:
    names = list(held.weights[REFERENCE].columns)
    index = history.returns.index
    local = block_returns(
        p.blocks, datasets, currency=NATIVE, real=False, start=index[0].date(),
        end=index[-1].date(), own=own,
    ).returns[names]  # fmt: skip
    exchange = (1.0 + history.returns[names]) / (1.0 + local) - 1.0
    items = {item.id: item for item in history.blocks if item.id in names}
    home = [name for name in names if items[name].currency == p.currency]
    exchange[home] = 0.0  # not the rounding of a division
    local[home] = history.returns[home]  # a block in an old currency before the euro
    return attribution_table(
        {k: w for k, w in held.weights.items() if k != REFERENCE},
        held.weights[REFERENCE],
        local,
        exchange,
        classes={name: groups.get(name, items[name].asset_class) for name in names},
        currencies={name: items[name].currency for name in names},
        costs=p.costs,
        reference_cost=p.costs.get(REFERENCE, 0.0),
    )


# -------------------------------------------------------------------------------- schema
_WEIGHT = s.number(
    "weight", "A block's weight.", "Il peso di un blocco.", minimum=0.0, maximum=1.0,
    unit="fraction",
)  # fmt: skip

SCHEMA = KindSchema(
    inputs=(*b.input_specs(), *ff.input_specs()),
    parameters=(
        b.BLOCKS_FIELD,
        replace(b.CURRENCY_FIELD, also=()),
        b.EURO_BEFORE_1999_FIELD,
        b.OWN_SERIES_SPLICED_FIELD,
        s.mapping(
            "candidates",
            "One to four portfolios by name, each a table block = weight adding up to 1.",
            "Da uno a quattro portafogli per nome, ognuno una tabella blocco = peso con somma 1.",
            FieldKind.TEXT,
            s.mapping(
                "weights",
                "The portfolio's weight of each block.",
                "Il peso di ogni blocco nel portafoglio.",
                FieldKind.TEXT,
                _WEIGHT,
            ),
        ),
        s.mapping(
            "reference",
            "The weights they are compared with, block = weight adding up to 1.",
            "I pesi con cui confrontarli, blocco = peso con somma 1.",
            FieldKind.TEXT,
            _WEIGHT,
        ),
        s.variant(
            "policy",
            "When every portfolio, and the reference, goes back to its weights.",
            "Quando ogni portafoglio, e il riferimento, torna ai suoi pesi.",
            "type",
            {name: fields for name, fields in POLICIES.items() if name != "trade_on_signal"},
        ),
        s.mapping(
            "costs",
            "Optional yearly cost of holding a portfolio, by its name; reference for the "
            "reference's.",
            "Costo annuo facoltativo di ogni portafoglio, per nome; reference per quello del "
            "riferimento.",
            FieldKind.TEXT,
            s.number("cost", "A yearly cost.", "Un costo annuo.", minimum=0.0, maximum=1.0,
                     open_maximum=True, unit="fraction per year"),
            allow_empty=True,
            required=False,
        ),
        q.CONFIDENCE_FIELD,
        q.RISK_FREE_FIELD,
        b.START_FIELD,
        b.END_FIELD,
        q.FACTORS_FIELD,
        s.table(
            "attribution",
            "Why did they do better or worse? The difference in return split into its parts.",
            "Perché sono andati meglio o peggio? La differenza di rendimento divisa in parti.",
            (
                s.mapping(
                    "classes",
                    "Optional: put blocks in groups of your own, block = group; the others keep "
                    "their asset class.",
                    "Facoltativo: metti i blocchi in gruppi tuoi, blocco = gruppo; gli altri "
                    "tengono la loro classe.",
                    FieldKind.TEXT,
                    s.text("group", "The group's name.", "Il nome del gruppo."),
                    allow_empty=True,
                    required=False,
                ),
            ),
            allow_empty=True,
            required=False,
        ),
        q.DIFFERENCE_FIELD,
    ),
)  # fmt: skip

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "What portfolios of building blocks depend on, why they did better or worse than a "
        "reference, and whether the difference may be luck"
    ),
    inputs=(),
    needs_seed=False,
    seed_needed=lambda parameters: getattr(parameters, "difference", None) is not None,
    seed_when="with difference",
    parameters=("blocks", "currency", "candidates", "reference", "policy", "confidence"),
    parse=_parse,
    run=_run,
    optional_inputs=(*b.INPUTS, *ff.INPUTS),
    optional_parameters=("costs", "risk_free", "start", "end", *q.QUESTIONS, "own_series",
                         "euro_before_1999"),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)  # fmt: skip
