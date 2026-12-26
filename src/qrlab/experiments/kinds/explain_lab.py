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
    block,
    block_returns,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.data.provenance import Dataset
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _factor_files as ff
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import choice, day, number, table, text, whole
from qrlab.experiments.kinds._strategy_schema import POLICIES
from qrlab.experiments.kinds.backtest_lab import parse_policy
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.lab import hold
from qrlab.lab.explain import (
    BLOCK_LENGTHS,
    MIN_MONTHS,
    POWER,
    attribution_table,
    close_factors,
    exposures,
    net_of_cost,
    rolling_exposures,
    sharpe_differences,
)
from qrlab.metrics import (
    annualised_arithmetic_return,
    annualised_geometric_return,
    annualised_volatility,
    max_drawdown,
)
from qrlab.optimization.rebalancing import CostModel
from qrlab.stats import factors_in_currency

__all__ = ["KIND", "MAX_PORTFOLIOS", "REFERENCE", "SCHEMA"]

_NAME = "explain_lab"
REFERENCE = "reference"
"""The reference's name in the tables: no portfolio may have it."""
MAX_PORTFOLIOS = 4
_MAX_FACTORS = 12
_PER_COEFFICIENT = 10  # months wanted for each coefficient
_TOGETHER = 0.9  # correlation beyond which two factors are hard to tell apart
_THE_SAME = 1.0 - 1e-9  # one factor twice: the regression has no answer
_MIN_RESAMPLES = 199
_QUESTIONS = ("factors", "attribution", "difference")
_DOLLARS = "share_factors"  # the factors' months and currency, among the blocks' returns

_NOTICE = (
    "Every number describes the past months it was computed on: a sensitivity is not a forecast "
    "and an unexplained return is not skill. Trading costs and taxes are not modelled."
)
_FACTORS = (
    "The share factors are Kenneth French's, published in dollars and before costs, turned into "
    "the run's currency: the market as an investment above the run's cash, the others as the "
    "profit of a position that invests nothing. A factor built from a block is the block's "
    "return minus cash. Errors are robust to autocorrelation (Newey-West, {lags} lags)."
)
_ATTRIBUTION = (
    "The attribution uses each month's starting weights and adds up exactly in every month; over "
    "the whole period the months are linked with Carino's method. A class the reference does "
    "not hold has all its effect in the weights. The currency part is the exchange rate's "
    "effect on the currency each block is published in: world shares published in dollars count "
    "as dollars, whatever their countries, and the interest that a hedge would earn or cost is not "
    "separated."
)
_DIFFERENCE = (
    "The test is Ledoit and Wolf's (2008), with {resamples} bootstrap samples of blocks of "
    "{length} months. A high p-value does not say that the two are equal: it says that these data "
    "cannot tell them apart. The smallest visible difference is the one this many months would "
    "find {power:.0%} of the time. The years needed assume that the years to come look like these."
)


@dataclass(frozen=True)
class _Factors:
    region: str | None
    shares: tuple[str, ...]
    blocks: tuple[str, ...]
    hac_lags: int
    window: int | None


@dataclass(frozen=True)
class _Difference:
    block_length: int
    hac_lags: int
    resamples: int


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
    factors: _Factors | None
    classes: Mapping[str, str] | None  # the owner's groups; None: no attribution asked
    difference: _Difference | None
    needs: ff.Needs
    euro_before_1999: str = NO_EURO_HISTORY


# ------------------------------------------------------------------------------- parsing
def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "candidates", "reference", "policy", "confidence"},
        optional={*_QUESTIONS, "costs", "risk_free", "start", "end", "own_series",
                  "euro_before_1999"},
        where="[parameters]",
    )  # fmt: skip
    asked = [name for name in _QUESTIONS if name in parameters]
    if not asked:
        raise ValidationError(f"ask at least one question: a table among {list(_QUESTIONS)}")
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
    factors = _factors(parameters, needs) if "factors" in parameters else None
    risk_free = _risk_free(parameters, currency)
    if risk_free is None and ("factors" in parameters or "difference" in parameters):
        raise ValidationError(
            "factors and difference work on returns above cash: set risk_free to a cash block"
        )
    difference = None
    if "difference" in parameters:
        spec = table(
            parameters, "difference", required={"block_length", "hac_lags", "resamples"},
            optional=set(),
        )  # fmt: skip
        difference = _Difference(
            block_length=whole(spec, "block_length", minimum=1),
            hac_lags=whole(spec, "hac_lags", minimum=0),
            resamples=whole(spec, "resamples", minimum=_MIN_RESAMPLES),
        )
    confidence = number(parameters, "confidence")
    if not 0.0 < confidence < 1.0:
        raise ValidationError("confidence must be between 0 and 1")
    if difference is not None and (difference.resamples + 1) * (1.0 - confidence) < 1.0 - 1e-9:
        raise ValidationError(f"{difference.resamples} resamples are too few for {confidence:.4g}")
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
        classes=_classes(parameters, names) if "attribution" in parameters else None,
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


def _risk_free(parameters: Mapping[str, object], currency: str) -> str | None:
    if "risk_free" not in parameters:
        return None
    item = block(text(parameters, "risk_free"))
    wanted = ("cash", currency, Frequency.MONTHLY)
    if (item.asset_class, item.currency, item.frequency) != wanted:
        cash = [
            k for k, c in CATALOGUE.items() if (c.asset_class, c.currency, c.frequency) == wanted
        ]
        raise ValidationError(
            f"risk_free must be cash in {currency}, not {item.id}; choose from {cash}"
        )
    return item.id


def _factors(parameters: Mapping[str, object], needs: ff.Needs) -> _Factors:
    spec = table(
        parameters, "factors", required={"shares", "hac_lags"},
        optional={"region", "blocks", "window"},
    )  # fmt: skip
    shares = _names(spec["shares"], "factors.shares", list(ff.SHARES))
    region = choice(spec, "region", set(ff.REGIONS)) if "region" in spec else None
    if shares and region is None:
        raise ValidationError(f"factors.region is needed: one of {sorted(ff.REGIONS)}")
    if region is not None and not shares:
        raise ValidationError("factors.region goes with share factors: choose some in shares")
    if "blocks" in spec:
        _names(spec["blocks"], "factors.blocks", list(CATALOGUE))
    for name in needs.factor_blocks:
        if block(name).asset_class in ("cash", "inflation"):
            raise ValidationError(f"factors.blocks: {name} is not a risk to be explained by")
        if block(name).frequency is Frequency.ANNUAL:
            raise ValidationError(f"factors.blocks: {name} is annual, the factors are monthly")
    if not shares and not needs.factor_blocks:
        raise ValidationError("factors: choose at least one share factor or one block")
    if len(shares) + len(needs.factor_blocks) > _MAX_FACTORS:
        raise ValidationError(f"factors: at most {_MAX_FACTORS} together")
    return _Factors(
        region=region,
        shares=tuple(k for k in ff.SHARES if k in shares),
        blocks=needs.factor_blocks,
        hac_lags=whole(spec, "hac_lags", minimum=0),
        window=whole(spec, "window", minimum=MIN_MONTHS) if "window" in spec else None,
    )


def _names(value: object, where: str, known: list[str]) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValidationError(f"{where} must be a list of names")
    if unknown := sorted(set(value) - set(known)):
        raise ValidationError(f"{where}: unknown {unknown}")
    if len(set(value)) != len(value):
        raise ValidationError(f"{where}: a name is listed twice")
    return value


def _classes(parameters: Mapping[str, object], names: list[str]) -> dict[str, str]:
    spec = table(parameters, "attribution", required=set(), optional={"classes"})
    value = spec.get("classes", {})
    if not isinstance(value, dict):
        raise ValidationError("attribution.classes must be a table: block = group")
    if unknown := sorted(set(value) - set(names)):
        raise ValidationError(f"attribution.classes: {unknown} are not chosen blocks")
    groups = {str(k): text(value, k).strip() for k in value}
    if not all(groups.values()):
        raise ValidationError("attribution.classes: a group needs a name")
    return groups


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
        factors = _factor_returns(p.factors, history, published, held)
        more, found = _explain(p, p.factors, held, factors)
        tables |= more
        warnings += found
        notice.append(_FACTORS.format(lags=p.factors.hac_lags))
    if p.classes is not None:
        tables["attribution"] = _attribution(p, p.classes, held, history, datasets, data.own)
        notice.append(_ATTRIBUTION)
    if p.difference is not None:
        assert context.seed is not None  # the runner requires it (seed_needed)
        excess = held.excess
        result = sharpe_differences(
            excess.drop(columns=REFERENCE), excess[REFERENCE],
            block_length=p.difference.block_length, hac_lags=p.difference.hac_lags,
            resamples=p.difference.resamples, confidence=p.confidence, seed=context.seed,
        )  # fmt: skip
        tables["difference"], tables["other_block_lengths"] = result.table, result.by_length
        notice.append(
            _DIFFERENCE.format(
                resamples=p.difference.resamples, length=p.difference.block_length, power=POWER
            )
        )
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
    shown = replace(history, blocks=tuple(x for x in history.blocks if x.id != _DOLLARS))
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
    if _DOLLARS not in history.first:
        return []
    first = max(v for k, v in history.first.items() if k != _DOLLARS)
    last = min(v for k, v in history.last.items() if k != _DOLLARS)
    start, end = history.first[_DOLLARS], history.last[_DOLLARS]
    if (p.start is None and start > first) or (p.end is None and end < last):
        return [("", f"the factor files run from {start:%Y-%m} to {end:%Y-%m}: "
                     "the portfolios' other months are left out")]  # fmt: skip
    return []


def _factor_returns(
    spec: _Factors, history: BlockHistory, published: pd.DataFrame | None, held: _Held
) -> pd.DataFrame:
    """Return every factor by month, in the run's currency, named as in the config."""
    assert held.cash is not None  # the parser asks for a cash block
    columns: dict[str, pd.Series] = {}
    if published is not None:
        returns = history.returns
        converted = factors_in_currency(
            published.loc[returns.index], exchange=returns[_DOLLARS], cash=held.cash
        )
        columns |= {name: converted[ff.SHARES[name]] for name in spec.shares}
    columns |= {name: history.returns[name] - held.cash for name in spec.blocks}
    return pd.DataFrame(columns)


def _explain(
    p: _Parameters, spec: _Factors, held: _Held, factors: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], list[tuple[str, str]]]:
    excess = held.excess.drop(columns=REFERENCE)
    for one, other, _ in close_factors(factors, above=_THE_SAME):
        raise ValidationError(f"{one} and {other} are the same factor here: leave one out")
    found, rest = exposures(excess, factors, hac_lags=spec.hac_lags, confidence=p.confidence)
    tables = {"exposures": found, "unexplained": rest}
    warnings = _missing_factors(p, spec)
    n, k = len(factors), factors.shape[1] + 1
    if n < _PER_COEFFICIENT * k:
        warnings.append(("", f"{n} months for {k} coefficients: fewer than ten for each"))
    for one, other, value in close_factors(factors, above=_TOGETHER):
        warnings.append(
            ("", f"{one} and {other} move almost together (correlation {value:.2f}): "
                 "their two sensitivities are hard to tell apart")
        )  # fmt: skip
    if spec.window is None:
        return tables, warnings
    if spec.window >= n:
        warnings.append(("", f"no moving windows: they need more than {spec.window} months, "
                             f"there are {n}"))  # fmt: skip
        return tables, warnings
    tables["rolling"] = rolling_exposures(
        excess, factors, window=spec.window, hac_lags=spec.hac_lags, confidence=p.confidence
    )
    if spec.window < _PER_COEFFICIENT * k:
        warnings.append(("", f"the moving windows have {spec.window} months for {k} coefficients: "
                             "fewer than ten for each"))  # fmt: skip
    return tables, warnings


def _missing_factors(p: _Parameters, spec: _Factors) -> list[tuple[str, str]]:
    """Say when a portfolio holds what no factor stands for, or nothing but factors."""
    classes = {name: CATALOGUE[name].asset_class for name in p.blocks}
    classes |= {o.key: o.asset_class for o in p.own}
    covered = {block(name).asset_class for name in spec.blocks}
    same = {*spec.blocks, p.risk_free}
    if spec.region is not None and "market" in spec.shares:
        same.add(ff.MARKET_BLOCKS[spec.region])
    out = []
    for name, weights in p.candidates.items():
        held = {k for k, w in weights.items() if w > 0.0}
        kinds = {classes[k] for k in held}
        for what, there, wanted in (
            ("bonds and no factor stands for them: their",
             kinds & ff.BONDS, covered & ff.BONDS),
            ("gold and no factor stands for it: its", kinds & {ff.GOLD}, covered & {ff.GOLD}),
        ):  # fmt: skip
            if there and not wanted:
                out.append((name, f"it holds {what} return ends up in the unexplained part"))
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
        s.number(
            "confidence",
            "Confidence of every interval; a test says luck when its p-value is above 1 minus it.",
            "Confidenza di ogni intervallo; un test dice fortuna se il p-value supera 1 meno essa.",
            minimum=0.0, maximum=1.0, open_minimum=True, open_maximum=True, unit="fraction",
        ),
        s.text(
            "risk_free",
            "The cash block of the run's currency; the questions on factors and on luck need it.",
            "La liquidità nella valuta dell'analisi; serve alle domande su fattori e fortuna.",
            required=False,
        ),
        b.START_FIELD,
        b.END_FIELD,
        s.table(
            "factors",
            "What do they depend on? The return above cash explained by factors.",
            "Da cosa dipendono? Il rendimento oltre la liquidità spiegato dai fattori.",
            (
                s.listing(
                    "shares",
                    "Share factors, by Fama and French; may be empty.",
                    "Fattori azionari, di Fama e French; può essere vuoto.",
                    s.choice("share", "A factor.", "Un fattore.", tuple(ff.SHARES)),
                    allow_empty=True,
                ),
                s.choice(
                    "region",
                    "The markets the share factors are built on; needed with share factors.",
                    "I mercati su cui sono costruiti i fattori azionari; serve se ce ne sono.",
                    tuple(ff.REGIONS),
                    required=False,
                ),
                s.listing(
                    "blocks",
                    "Factors built from blocks, as the block minus cash; absent, ten-year bonds "
                    "and gold are added when a portfolio holds bonds or gold.",
                    "Fattori costruiti dai blocchi, come blocco meno liquidità; se assente, titoli "
                    "di Stato a dieci anni e oro si aggiungono se un portafoglio ha obbligazioni o "
                    "oro.",
                    s.choice("block", "A building block.", "Un blocco.", tuple(sorted(CATALOGUE))),
                    allow_empty=True,
                    required=False,
                ),
                s.integer(
                    "hac_lags",
                    "Months of autocorrelation the errors allow for (Newey-West).",
                    "Mesi di autocorrelazione di cui tengono conto gli errori (Newey-West).",
                    minimum=0,
                    unit="months",
                ),
                s.integer(
                    "window",
                    "Optional: repeat over moving windows this long, usually 36 or 60 months.",
                    "Facoltativo: ripeti su finestre mobili così lunghe, di solito 36 o 60 mesi.",
                    minimum=MIN_MONTHS,
                    unit="months",
                    required=False,
                ),
            ),
            required=False,
        ),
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
        s.table(
            "difference",
            "Is the difference real, or luck? A test on the two Sharpe ratios.",
            "La differenza è vera o è fortuna? Un test sui due indici di Sharpe.",
            (
                s.integer(
                    "block_length",
                    f"Months drawn together; the test is repeated with "
                    f"{', '.join(map(str, BLOCK_LENGTHS))}.",
                    f"Mesi estratti insieme; il test è ripetuto con "
                    f"{', '.join(map(str, BLOCK_LENGTHS))}.",
                    minimum=1,
                    unit="months",
                ),
                s.integer(
                    "hac_lags",
                    "Months of autocorrelation the error allows for (Newey-West).",
                    "Mesi di autocorrelazione di cui tiene conto l'errore (Newey-West).",
                    minimum=0,
                    unit="months",
                ),
                s.integer(
                    "resamples",
                    f"Bootstrap samples (at least {_MIN_RESAMPLES}).",
                    f"Campioni bootstrap (almeno {_MIN_RESAMPLES}).",
                    minimum=_MIN_RESAMPLES,
                ),
            ),
            required=False,
        ),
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
    optional_parameters=("costs", "risk_free", "start", "end", *_QUESTIONS, "own_series",
                         "euro_before_1999"),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)  # fmt: skip
