"""Experiment kind ``backtest_lab``: strategies on building blocks, side by side (step 22.10b).

One to six strategies and an optional benchmark go through the same months of building blocks
(or of the owner's own series), with the same lag, costs, yearly fees, taxes and cash flows.
The rules are :mod:`qrlab.lab.strategies`', the runs and figures :mod:`qrlab.lab.strategy_runs`'.
Conventions and hand examples: ``docs/design/22.10b-backtest-lab.md``. Monthly blocks only; the
older kind ``backtest`` runs one strategy on a CSV of returns of any frequency.

**Timing.** A decision reads the returns up to its month, trades ``execution_lag`` months later
and earns from the month after. Every portfolio opens on the same day, already holding its
first decision. Without ``start`` that is as soon as every strategy, grid cell and variation has
its history; with it, the months before ``start`` still feed the rules.

Outputs:

- ``summary``: per strategy, returns gross and net (and real), volatility, Sharpe ratio, worst
  drawdown, worst twelve months, final value, its value if sold, turnover, costs, fees, taxes;
- ``net_values``, ``gross_values`` (and ``real_values``): the portfolios month by month;
  ``drawdowns``: the distance from the last peak of the time-weighted net returns;
- ``weights``: month by month, what each strategy holds; ``trades``: every rebalancing;
- ``years``: the net return of each calendar year;
- ``benchmark``: with a benchmark, each strategy's difference from it, tested (Ledoit-Wolf, HAC)
  and corrected for their number (Holm);
- ``subperiods``, ``sensitivity`` and ``grid``: when asked for;
- ``luck``: the best strategy's, and the best cell's, Sharpe ratio against the one the luckiest of
  as many trials would show (the deflated Sharpe ratio). Every run of the config is a trial,
  failed ones and the owner's ``earlier_trials`` included;
- ``choice``: with ``choose_until``, the cell that was best up to that day, judged after it.

**Sample.** Rules with typed numbers are ``in_sample``: the numbers may have been chosen after
seeing the same history. A rule that estimates everything on past months is
``out_of_sample``. A table takes the second tag only when every strategy in it deserves it;
``choice`` is out of sample by construction.

**A margin account** (22.7, ``docs/design/22.7-short-positions.md``): with
``[parameters.financing]`` the ``fixed`` rule's weights may be negative (shorts) and add up to
anything, the rest being the account's cash (:mod:`qrlab.experiments.kinds._financing`); the
other rules stay long only and fully invested. The summary gains the exposure, fees, interest,
margin call and debt; ``borrow_sensitivity`` reruns every strategy with a short at other
borrowing fees. Not with a plan or trade limits.

**Hedged blocks** (22.8): ``[parameters.hedging]`` hedges chosen blocks in another currency into
the portfolio's with one-month forwards priced from the two currencies' cash blocks, for every
rule and the benchmark alike (:mod:`qrlab.experiments.kinds._hedging`); ``hedging`` gives each
hedge's parts a year.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from qrlab.backtest import BacktestResult, Financing, TradeOnSignal
from qrlab.backtest.engine import Policy
from qrlab.blocks import (
    NATIVE,
    NO_EURO_HISTORY,
    Hedge,
    block_returns,
    needed_datasets,
    request_inflation,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _financing as fi
from qrlab.experiments.kinds import _hedging as hd
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._limits import parse_limits
from qrlab.experiments.kinds._params import (
    boolean,
    choice,
    day,
    loss_rules,
    number,
    table,
    text,
    whole,
)
from qrlab.experiments.kinds._strategy_schema import RULES, SCHEMA
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.lab import Plan, price_index
from qrlab.lab.strategies import (
    ESTIMATED_METHODS,
    Estimated,
    Estimation,
    FixedWeights,
    Limits,
    Momentum,
    Rule,
    Trend,
    VolatilityTarget,
    nearest,
)
from qrlab.lab.strategy_runs import (
    HAC_LAGS,
    Strategy,
    StrategyRun,
    Terms,
    Trial,
    against_benchmark,
    attempt,
    calendar_years,
    choice_after,
    deflated,
    grid_table,
    grid_trials,
    opening,
    run_strategy,
    sensitivity_trials,
    sharpe,
    subperiod_table,
    summary_table,
)
from qrlab.optimization.rebalancing import (
    CalendarPolicy,
    CostModel,
    ThresholdPolicy,
    TradeLimits,
)
from qrlab.simulation.losses import LossRules
from qrlab.simulation.plan import TaxModel

__all__ = ["GRID_KEYS", "KIND", "SCHEMA", "Outline", "grid_settings", "outline", "parse_policy"]

_NAME = "backtest_lab"
BENCHMARK = "benchmark"
MAX_STRATEGIES = 6
_COLUMNS = frozenset({"date", "months", "year"})
"""Columns of the tables with one column per strategy."""
MAX_CELLS = 200
"""The most combinations a grid may hold."""
GRID_KEYS = frozenset({"lookback", "skip", "hold", "target", "maximum", "shrinkage",
                       "decide_every", "estimation_months"})  # fmt: skip
_REQUIRED = ("blocks", "currency", "real", "strategies", "decide_every", "execution_lag",
             "policy", "costs", "capital_gains_tax", "initial_value")  # fmt: skip
_OPTIONAL = ("start", "end", "own_series", "benchmark", "risk_free", "estimation", "limits",
             "trading", "fees", "losses", "plan", "validation", "euro_before_1999", fi.KEY,
             hd.KEY)  # fmt: skip
_NOTICE = (
    "One historical path per strategy, with the stated lag, costs, fees and taxes. Past results "
    "are not a forecast, and the best of several strategies looks better than it is: read the "
    "luck table before the summary."
)
_TIMING = (
    "Every portfolio opens on the same day holding its first decision. That first purchase is "
    "not charged, and gains still open at the end are not taxed, except in value_if_sold. The "
    "only costs, fees and taxes are those stated in the config."
)


@dataclass(frozen=True)
class _Validation:
    subperiods: int | None
    vary_by: tuple[float, ...]
    earlier_trials: int
    grid_strategy: str | None
    grid: Mapping[str, tuple[float, ...]]
    choose_until: date | None


@dataclass(frozen=True)
class _Parameters:
    blocks: tuple[str, ...]
    own: tuple[b.Own, ...]
    currency: str
    real: bool
    strategies: tuple[Strategy, ...]
    benchmark: Strategy | None
    every: int
    lag: int
    estimation: Estimation | None
    limits: Limits
    risk_free: str | None
    costs: CostModel
    trading: TradeLimits | None
    tax: TaxModel | None
    fees: Mapping[str, float]
    initial_value: float
    plan: Plan | None
    start: date | None
    end: date | None
    validation: _Validation
    financing: fi.FinancingSpec | None = None
    hedging: hd.HedgingSpec | None = None
    euro_before_1999: str = NO_EURO_HISTORY

    @property
    def hedges(self) -> dict[str, Hedge]:
        """The hedged blocks' hedges (none without a hedging table)."""
        return hd.hedges(self.hedging)

    @property
    def held(self) -> tuple[str, ...]:
        """The blocks whose history the run reads: the chosen ones and the account's cash."""
        if self.financing is None:
            return self.blocks
        return (*self.blocks, self.financing.cash)

    def terms(self, currency: str, financing: Financing | None = None) -> Terms:
        """Return what every strategy shares, with the run's currency."""
        return Terms(
            every=self.every, lag=self.lag, estimation=self.estimation, limits=self.limits,
            risk_free=self.risk_free, costs=self.costs, trade_limits=self.trading, tax=self.tax,
            yearly_fees=self.fees, initial=Money.of(str(self.initial_value), currency),
            plan=self.plan, financing=financing,
        )  # fmt: skip


# ------------------------------------------------------------------------------ reading
def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(parameters, required=set(_REQUIRED), optional=set(_OPTIONAL), where="[parameters]")
    own = b.parse_own(parameters, spliced=True)
    currency = text(parameters, "currency")
    real = boolean(parameters, "real")
    chosen = b.check_terms(parameters["blocks"], currency, real, own)
    if any(c.frequency is Frequency.ANNUAL for c in chosen):
        raise ValidationError("the backtest lab decides month by month: JST blocks are annual")
    if currency == NATIVE and len({c.currency for c in chosen}) > 1:
        raise ValidationError(
            "a portfolio has one currency: set currency, or choose blocks published in one"
        )
    classes = {c.id: c.asset_class for c in chosen} | {o.key: o.asset_class for o in own}
    names = list(classes)
    if "strategy" in names:
        raise ValidationError("own_series: 'strategy' is a column of the weights table")
    estimation = _estimation(parameters)
    limits = _limits(parameters, classes)
    risk_free = text(parameters, "risk_free") if "risk_free" in parameters else None
    if risk_free is not None:
        _chosen([risk_free], names, "risk_free")
    policy = parse_policy(parameters["policy"], "policy")
    hedging = hd.parse_hedging(
        parameters, blocks=[c.id for c in chosen], currency=currency, with_cost=True
    )
    financing = fi.parse_financing(parameters, currency=currency)
    if financing is not None:
        for key, what in (("plan", "a plan"), ("trading", "trade limits")):
            if key in parameters:
                raise ValidationError(f"{what} is not modelled with a margin account (financing)")
        if financing.cash in names:
            raise ValidationError(
                f"financing.cash: {financing.cash} is the account's cash; leave it out of blocks"
            )
        _chosen(list(financing.by_block), names, "financing.borrow_fee.by_block")
    strategies = _strategies(parameters["strategies"], names, policy, financing)
    for strategy in strategies:
        _check_strategy(strategy, estimation, limits, risk_free)
    benchmark = None
    if "benchmark" in parameters:
        spec = table(parameters, "benchmark", required={"weights"}, optional={"policy"})
        weights = FixedWeights(_weights(spec, "weights", names, "benchmark"))
        own_policy = (
            parse_policy(spec["policy"], "benchmark.policy") if "policy" in spec else policy
        )
        benchmark = Strategy(BENCHMARK, weights, own_policy)
    start = day(parameters, "start") if "start" in parameters else None
    end = day(parameters, "end") if "end" in parameters else None
    if start is not None and end is not None and start > end:
        raise ValidationError("start must not be after end")
    initial_value = number(parameters, "initial_value")
    if initial_value <= 0:
        raise ValidationError("initial_value must be positive")
    return _Parameters(
        blocks=tuple(c.id for c in chosen),
        own=own,
        currency=currency,
        real=real,
        strategies=strategies,
        benchmark=benchmark,
        every=whole(parameters, "decide_every", minimum=1),
        lag=whole(parameters, "execution_lag", minimum=1),
        estimation=estimation,
        limits=limits,
        risk_free=risk_free,
        costs=_costs(parameters, names),
        trading=_trading(parameters),
        tax=_tax(parameters, names),
        fees=_fees(parameters, classes),
        initial_value=initial_value,
        plan=_plan(parameters, real),
        start=start,
        end=end,
        validation=_validation(parameters, strategies),
        financing=financing,
        hedging=hedging,
        euro_before_1999=b.parse_euro_history(parameters),
    )


def _chosen(wanted: list[str], names: list[str], where: str) -> None:
    unknown = sorted(set(wanted) - set(names))
    if unknown:
        raise ValidationError(f"{where}: {unknown} are not chosen blocks; choose from {names}")


def _weights(
    spec: Mapping[str, object], key: str, names: list[str], where: str
) -> dict[str, float]:
    value = spec[key]
    if not isinstance(value, dict) or not value:
        raise ValidationError(f"{where}: {key} must be a table block = number")
    weights = {str(k): number(value, k) for k in value}
    _chosen(list(weights), names, f"{where}.{key}")
    return weights


def parse_policy(value: object, where: str) -> Policy | None:
    """Read when a portfolio trades; ``None`` is buy and hold."""
    if not isinstance(value, dict):
        raise ValidationError(f"{where} must be a table")
    kind = choice(value, "type", {"trade_on_signal", "calendar", "threshold", "buy_and_hold"})
    if kind == "calendar":
        require_keys(value, required={"type", "every"}, optional=set(), where=where)
        return CalendarPolicy(whole(value, "every", minimum=1))
    if kind == "threshold":
        require_keys(value, required={"type", "band", "to"}, optional={"relative"}, where=where)
        relative = boolean(value, "relative") if "relative" in value else False
        to = choice(value, "to", {"target", "band"})
        return ThresholdPolicy(number(value, "band"), to, relative)
    require_keys(value, required={"type"}, optional=set(), where=where)
    return TradeOnSignal() if kind == "trade_on_signal" else None


def _strategies(
    value: object, names: list[str], policy: Policy | None, financing: fi.FinancingSpec | None
) -> tuple[Strategy, ...]:
    if not isinstance(value, dict) or not value:
        raise ValidationError("strategies must hold one table per strategy")
    if len(value) > MAX_STRATEGIES:
        raise ValidationError(f"at most {MAX_STRATEGIES} strategies, got {len(value)}")
    if BENCHMARK in value:
        raise ValidationError(f"a strategy cannot be named {BENCHMARK!r}: it has its own table")
    if taken := sorted(_COLUMNS & set(value)):
        raise ValidationError(f"a strategy cannot be named {taken[0]!r}: a table's column has it")
    out = []
    for name, spec in value.items():
        where = f"strategies.{name}"
        if not isinstance(spec, dict):
            raise ValidationError(f"{where} must be a table")
        rule = choice(spec, "rule", set(RULES))
        keys = {f.key for f in RULES[rule]}
        require_keys(spec, required={"rule", *keys}, optional={"policy"}, where=where)
        own = parse_policy(spec["policy"], f"{where}.policy") if "policy" in spec else policy
        try:
            out.append(Strategy(str(name), _rule(rule, spec, names, where, financing), own))
        except ValidationError as exc:
            message = str(exc)
            known = message.startswith((where, f"strategy {name}"))
            raise ValidationError(message if known else f"{where}: {message}") from None
    return tuple(out)


def _rule(
    rule: str,
    spec: Mapping[str, object],
    names: list[str],
    where: str,
    financing: fi.FinancingSpec | None = None,
) -> Rule:
    if "defensive" in spec:
        _chosen([text(spec, "defensive")], names, f"{where}.defensive")
    if rule == "fixed" and financing is not None:
        weights = _weights(spec, "weights", names, where)
        fi.check_signed_weights(weights, replace(financing, by_block={}), where=f"{where}.weights")
        return FixedWeights(weights, signed=True)
    if rule == "fixed":
        return FixedWeights(_weights(spec, "weights", names, where))
    if rule == "volatility_target":
        return VolatilityTarget(
            _weights(spec, "weights", names, where), number(spec, "target"),
            whole(spec, "lookback", minimum=2), number(spec, "maximum"), text(spec, "defensive"),
        )  # fmt: skip
    if rule == "trend":
        return Trend(
            _weights(spec, "weights", names, where), text(spec, "signal"),
            whole(spec, "lookback", minimum=1), text(spec, "defensive"),
        )  # fmt: skip
    if rule == "risk_budget":
        budgets = _weights(spec, "budgets", names, where)
        return Estimated(rule, tuple(budgets), budgets=budgets)
    universe = spec["blocks"]
    if not isinstance(universe, list) or not all(isinstance(x, str) for x in universe):
        raise ValidationError(f"{where}: blocks must be a list of chosen blocks")
    _chosen(universe, names, f"{where}.blocks")
    if rule in ESTIMATED_METHODS:
        shrinkage = number(spec, "shrinkage") if "shrinkage" in spec else None
        return Estimated(rule, tuple(universe), shrinkage=shrinkage)
    return Momentum(
        tuple(universe), whole(spec, "lookback", minimum=1), whole(spec, "skip", minimum=0),
        whole(spec, "hold", minimum=1), str(spec["defensive"]) if "defensive" in spec else None,
    )  # fmt: skip


def _check_strategy(
    strategy: Strategy, estimation: Estimation | None, limits: Limits, risk_free: str | None
) -> None:
    """Check what ties a strategy to the run's settings, before any data are read."""
    rule, where = strategy.rule, f"strategies.{strategy.name}"
    if isinstance(rule, Estimated):
        if estimation is None:
            raise ValidationError(
                f"{where}: {rule.method} estimates a covariance: give [parameters.estimation]"
            )
        if estimation.months <= len(rule.universe):
            raise ValidationError(
                f"{where}: {len(rule.universe)} blocks need more than {estimation.months} months "
                "of estimation"
            )
        if rule.method == "maximum_sharpe" and risk_free is None:
            raise ValidationError(f"{where}: maximum_sharpe needs risk_free")
        if risk_free in rule.universe and rule.method == "maximum_sharpe":
            raise ValidationError(f"{where}: leave the risk-free block out of its blocks")
    if isinstance(rule, Estimated | Momentum):
        blocks = list(rule.blocks)
        defensive = rule.defensive if isinstance(rule, Momentum) else None
        equal = pd.Series(1.0 / len(blocks), index=blocks)
        try:
            nearest(equal, limits, defensive=defensive)
        except ValidationError as exc:
            raise ValidationError(f"{where}: {exc}") from None


def _estimation(parameters: Mapping[str, object]) -> Estimation | None:
    if "estimation" not in parameters:
        return None
    spec = table(parameters, "estimation", required={"window", "months", "covariance"},
                 optional={"decay"})  # fmt: skip
    return Estimation(
        text(spec, "window"),
        whole(spec, "months", minimum=2),
        text(spec, "covariance"),
        number(spec, "decay") if "decay" in spec else None,
    )


def _limits(parameters: Mapping[str, object], classes: Mapping[str, str]) -> Limits:
    value = parameters.get("limits", {})
    stated = parse_limits(value, classes, name="limits", also=frozenset({"max_weight"}))
    assert isinstance(value, dict)  # parse_limits checked it
    most = number(value, "max_weight") if "max_weight" in value else None
    return Limits(most, stated.bounds, stated.groups)


def _costs(parameters: Mapping[str, object], names: list[str]) -> CostModel:
    spec = table(parameters, "costs", required={"proportional", "fixed"}, optional={"by_block"})
    by_block = _weights(spec, "by_block", names, "costs") if spec.get("by_block") else None
    return CostModel(number(spec, "proportional"), number(spec, "fixed"), by_block)


def _trading(parameters: Mapping[str, object]) -> TradeLimits | None:
    if "trading" not in parameters:
        return None
    spec = table(parameters, "trading", required=set(), optional={"max_turnover", "min_trade"})
    return TradeLimits(
        number(spec, "max_turnover") if "max_turnover" in spec else None,
        number(spec, "min_trade") if "min_trade" in spec else 0.0,
    )


def _tax(parameters: Mapping[str, object], names: list[str]) -> TaxModel | None:
    rate = number(parameters, "capital_gains_tax")
    if not 0.0 <= rate < 1.0:
        raise ValidationError("capital_gains_tax must be in [0, 1)")
    losses = loss_rules(parameters, where="[parameters]", fund_assets=True)
    if losses is not None:
        _chosen(list(losses[1]), names, "losses.fund_assets")
    if rate == 0.0:
        return None
    return TaxModel(rate, 0.0, losses=None if losses is None else LossRules(*losses))


def _fees(parameters: Mapping[str, object], classes: Mapping[str, str]) -> dict[str, float]:
    if "fees" not in parameters:
        return {}
    spec = table(parameters, "fees", required=set(), optional={"by_block", "cash"})
    fees = _weights(spec, "by_block", list(classes), "fees") if spec.get("by_block") else {}
    if "cash" in spec:
        kept = number(spec, "cash")
        cash = [n for n, c in classes.items() if c == "cash"]
        if not cash:
            raise ValidationError("fees.cash: no chosen block is cash")
        for name in cash:
            if name in fees:
                raise ValidationError(f"fees: {name} has a fee of its own and the cash one")
            fees[name] = kept
    for name, fee in fees.items():
        if not 0.0 <= fee < 1.0:
            raise ValidationError(f"fees: the yearly fee of {name} must be in [0, 1)")
    return fees


def _plan(parameters: Mapping[str, object], real: bool) -> Plan | None:
    if "plan" not in parameters:
        return None
    spec = table(parameters, "plan", required={"flow", "indexed"}, optional=set())
    plan = Plan(number(spec, "flow"), boolean(spec, "indexed"))
    if plan.indexed and not real:
        raise ValidationError("an indexed plan follows the price index: set real = true")
    return plan


def _validation(parameters: Mapping[str, object], strategies: tuple[Strategy, ...]) -> _Validation:
    if "validation" not in parameters:
        return _Validation(None, (), 0, None, {}, None)
    spec = table(parameters, "validation", required=set(),
                 optional={"subperiods", "vary_by", "earlier_trials", "grid"})  # fmt: skip
    factors = _numbers(spec, "vary_by") if "vary_by" in spec else ()
    if any(f <= 0 or f == 1.0 for f in factors):
        raise ValidationError("validation.vary_by: factors are above 0 and not 1")
    strategy, values, until = None, {}, None
    if "grid" in spec:
        grid = table(spec, "grid", required={"strategy"}, optional={*GRID_KEYS, "choose_until"})
        strategy = text(grid, "strategy")
        if strategy not in {s.name for s in strategies}:
            raise ValidationError(f"validation.grid: no strategy is named {strategy!r}")
        values = {k: _numbers(grid, k) for k in grid if k in GRID_KEYS}
        if not values:
            raise ValidationError("validation.grid: give values for at least one setting")
        cells = math.prod(len(v) for v in values.values())
        if cells > MAX_CELLS:
            raise ValidationError(f"validation.grid: {cells} combinations, at most {MAX_CELLS}")
        until = day(grid, "choose_until") if "choose_until" in grid else None
    return _Validation(
        subperiods=whole(spec, "subperiods", minimum=2) if "subperiods" in spec else None,
        vary_by=factors,
        earlier_trials=whole(spec, "earlier_trials", minimum=0) if "earlier_trials" in spec else 0,
        grid_strategy=strategy,
        grid=values,
        choose_until=until,
    )


def _numbers(spec: Mapping[str, object], key: str) -> tuple[float, ...]:
    value = spec[key]
    if (
        not isinstance(value, list)
        or not value
        or not all(type(v) in (int, float) and math.isfinite(v) for v in value)
        or len(set(value)) != len(value)
    ):
        raise ValidationError(f"validation: {key} must be a list of different numbers")
    return tuple(value)


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    needed = needed_datasets(
        parameters.held, currency=parameters.currency, real=parameters.real,
        hedged=parameters.hedges, euro_before_1999=parameters.euro_before_1999,
    )  # fmt: skip
    needed = sorted({*needed, *b.against_datasets(parameters.own)})
    b.check_inputs(needed, given, parameters.own, _NAME)
    if parameters.validation.grid_strategy is not None:
        _grid(parameters, parameters.terms("EUR"))  # refuses settings the rule does not have


# ------------------------------------------------------------------------------ running
@dataclass(frozen=True)
class _Data:
    """The monthly returns every rule may read, and what the notices say of them."""

    returns: pd.DataFrame
    inflation: pd.Series | None
    currency: str
    notices: tuple[str, ...]
    cash: pd.Series | None = None  # the margin account's cash block (22.7), not held
    hedging: pd.DataFrame | None = None  # each hedge's parts a year (22.8)


def _load(context: RunContext, p: _Parameters) -> _Data:
    own, cut_notes = b.own_blocks(context, p.own)
    needed = needed_datasets(
        p.held,
        currency=p.currency,
        real=p.real,
        own=own,
        hedged=p.hedges,
        euro_before_1999=p.euro_before_1999,
    )
    needed = sorted({*needed, *b.splice_datasets(p.own, own, euro_before_1999=p.euro_before_1999)})
    if own:
        currencies = sorted({o.currency for o in own})
        b.missing_inputs(needed, set(context.inputs), f"the own series (in {currencies})", _NAME)
    datasets = {d: b.load(context.inputs[b.INPUT_OF[d]], d) for d in needed}
    own, _, splice_notes = b.splice_own(
        p.own, own, datasets, p.currency, euro_before_1999=p.euro_before_1999
    )
    first, last = None, p.end
    if p.real:  # the months real values exist for
        months = block_returns(
            p.held, datasets, currency=p.currency, real=True, end=p.end, own=own,
            hedged=p.hedges, euro_before_1999=p.euro_before_1999,
        ).returns.index  # fmt: skip
        first, last = months[0].date(), months[-1].date()
    history = block_returns(
        p.held, datasets, currency=p.currency, real=False, start=first, end=last, own=own,
        hedged=p.hedges, euro_before_1999=p.euro_before_1999,
    )  # fmt: skip
    returns, cash = history.returns, None
    if p.financing is not None:
        cash = returns[p.financing.cash]
        returns = returns.drop(columns=[p.financing.cash])
    in_use = {item.currency for item in history.blocks}
    if p.currency == NATIVE and len(in_use) > 1:
        raise ValidationError(
            f"a portfolio has one currency: the blocks are in {sorted(in_use)}; set currency"
        )
    notices = b.block_notices(history, datasets, {}, own=bool(own), cut_notes=cut_notes,
                              splice_notes=splice_notes)  # fmt: skip
    return _Data(
        returns=returns,
        inflation=request_inflation(
            history.blocks, datasets, currency=history.currency, euro_before_1999=p.euro_before_1999
        )
        if p.real
        else None,
        currency=p.currency if p.currency != NATIVE else in_use.pop(),
        notices=tuple(notices),
        cash=cash,
        hedging=None if p.hedging is None else hd.hedging_table(history, 12),
    )


def _grid(p: _Parameters, terms: Terms) -> list[Trial]:
    if p.validation.grid_strategy is None:
        return []
    base = next(s for s in p.strategies if s.name == p.validation.grid_strategy)
    return grid_trials(base, terms, p.validation.grid)


def _varied(p: _Parameters, terms: Terms) -> list[tuple[str, str, float, Trial]]:
    """Return every variation: the strategy's name, the setting, its value and the run."""
    return [
        (strategy.name, setting, value, trial)
        for strategy in p.strategies
        if p.validation.vary_by
        for setting, value, trial in sensitivity_trials(strategy, terms, p.validation.vary_by)
    ]


def grid_settings(rule: str) -> frozenset[str]:
    """Return the settings of the grid that a rule has."""
    own = {f.key for f in RULES.get(rule, ())}
    estimated = {"estimation_months"} if rule in ESTIMATED_METHODS else set()
    return GRID_KEYS & (own | estimated | {"decide_every"})


@dataclass(frozen=True)
class Outline:
    """What a config is about to run: counts only, read from the settings."""

    strategies: int
    benchmark: bool
    trials: int  # different runs of the strategies, and the earlier ones declared
    learning_months: int  # months read before the first one that earns, at the least


def outline(parameters: Mapping[str, object]) -> Outline:
    """Return the outline of a config's ``[parameters]``; raise if they are not valid yet."""
    p = _parse(parameters)
    terms = p.terms("EUR")  # the currency changes no count
    main = [(s, terms) for s in p.strategies]
    tried = [*_grid(p, terms), *(v[3] for v in _varied(p, terms))]
    also = [(t.strategy, t.terms) for t in tried]
    both = [*main, *([] if p.benchmark is None else [(p.benchmark, terms)])]
    waited = both if p.start is not None else [*both, *also]
    return Outline(
        strategies=len(p.strategies),
        benchmark=p.benchmark is not None,
        trials=len({_key(s, t) for s, t in [*main, *also]}) + p.validation.earlier_trials,
        learning_months=max(s.rule.needs(t.estimation) + t.lag for s, t in waited),
    )


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    data = _load(context, p)
    financed = None
    if p.financing is not None and data.cash is not None:
        financed = fi.financing(p.financing, data.cash, list(data.returns.columns), 12)
    terms = p.terms(data.currency, financed)
    cells, varied = _grid(p, terms), _varied(p, terms)
    months = pd.DatetimeIndex(data.returns.index)
    main = [*p.strategies, *([] if p.benchmark is None else [p.benchmark])]
    trials = [*cells, *(v[3] for v in varied)]
    opened = opening(
        [(s, terms) for s in main], months, start=p.start,
        also=[(t.strategy, t.terms) for t in trials],
    )  # fmt: skip
    tested = months[opened:]
    index = None if data.inflation is None else price_index(data.inflation, tested)
    until = p.validation.choose_until
    if until is not None and not (tested[0].date() < until < tested[-1].date()):
        raise ValidationError(
            f"choose_until must fall inside the test, {tested[0]:%Y-%m} to {tested[-1]:%Y-%m}"
        )
    runs = [_named(s, data, terms, opened, index) for s in p.strategies]
    benchmark = None if p.benchmark is None else _named(p.benchmark, data, terms, opened, index)
    everyone = [*runs, *([] if benchmark is None else [benchmark])]
    risk_free = None if p.risk_free is None else data.returns[p.risk_free]
    known: dict[str, StrategyRun] = {_key(r.strategy, terms): r for r in runs}

    def tried(trial: Trial) -> StrategyRun:
        key = _key(trial.strategy, trial.terms)
        if key not in known:
            known[key] = attempt(trial, data.returns, opened=opened, price_index=index)
        return known[key]

    cell_runs = [tried(t) for t in cells]
    varied_runs = [tried(v[3]) for v in varied]
    count = len(known) + p.validation.earlier_trials
    tag = (
        "out_of_sample" if all(isinstance(s.rule, Estimated) for s in p.strategies) else "in_sample"
    )
    summary = summary_table(everyone, terms, risk_free=risk_free, price_index=index)
    tables = {"summary": Tagged(summary, tag)} | {
        name: Tagged(frame, tag) for name, frame in _paths(everyone, index).items()
    }
    tables["years"] = Tagged(calendar_years(everyone), tag)
    if benchmark is not None:
        compared = against_benchmark(runs, benchmark, risk_free=risk_free)
        tables["benchmark"] = Tagged(compared, tag)
    if p.validation.subperiods is not None:
        parts = subperiod_table(everyone, p.validation.subperiods, risk_free=risk_free)
        tables["subperiods"] = Tagged(parts, tag)
    if varied:
        frame = _sensitivity(varied, varied_runs, summary, risk_free)
        tables["sensitivity"] = Tagged(frame, "in_sample")
    grid = None
    if cells:
        grid = grid_table(cells, cell_runs, risk_free=risk_free, until=until)
        tables["grid"] = Tagged(grid, "in_sample")
    if p.financing is not None and data.cash is not None:
        borrowed = _borrow_sensitivity(p, data, terms, runs, opened, index)
        if borrowed is not None:
            tables["borrow_sensitivity"] = Tagged(borrowed, tag)
    if data.hedging is not None:
        tables["hedging"] = Tagged(data.hedging, tag)
    luck = _luck(runs, cells, cell_runs, risk_free, list(known.values()), count)
    tables["luck"] = Tagged(luck, "in_sample")
    best = str(luck["name"].iloc[0])
    scalars: dict[str, Tagged] = {
        "months": Tagged(float(len(tested)), tag),
        "first_month": Tagged(f"{tested[0]:%Y-%m}", tag),
        "last_month": Tagged(f"{tested[-1]:%Y-%m}", tag),
        "trials": Tagged(float(count), tag),
        "best_strategy": Tagged(best, "in_sample"),
        "best_net_return": Tagged(_cell(summary, best, "net_return"), "in_sample"),
        "best_gross_return": Tagged(_cell(summary, best, "gross_return"), "in_sample"),
        "best_max_drawdown": Tagged(_cell(summary, best, "max_drawdown"), "in_sample"),
        "deflated_probability": Tagged(float(luck["probability"].iloc[0]), "in_sample"),
    }
    if benchmark is not None:
        kept = _cell(summary, BENCHMARK, "net_return")
        scalars["benchmark_net_return"] = Tagged(kept, tag)
    chosen = None if grid is None or until is None else choice_after(grid)
    if grid is not None and chosen is not None:
        tables["choice"] = Tagged(_choice(chosen, cells, until), "out_of_sample")
    notice = [
        *data.notices,
        _NOTICE,
        _TIMING,
        f"The test runs from {tested[0]:%Y-%m} to {tested[-1]:%Y-%m}, {len(tested)} months; the "
        f"{opened} months before it only feed the rules.",
        "Sharpe ratios are in excess of " + (p.risk_free or "zero: no risk-free block was chosen")
        + ".",
        f"{count} trials stand behind the luck table, counted as independent: the cautious side.",
    ]  # fmt: skip
    if benchmark is not None:
        notice.append(
            f"The benchmark pays the same costs, fees and taxes. The Sharpe ratio's difference is "
            f"tested with {HAC_LAGS} lags, and the p-values are Holm's over the strategies."
        )
    if p.plan is not None:
        notice.append(
            "With a plan, returns are time-weighted and describe the strategy; the money-weighted "
            "return describes the plan. The two are never mixed."
        )
    fallen = {r.strategy.name: r.fallbacks for r in runs if r.fallbacks}
    for name, times in fallen.items():
        notice.append(
            f"{name}: no block was expected to beat the risk-free one at {times} decisions, so it "
            "held the minimum-variance portfolio."
        )
    if p.financing is not None:
        notice.append(fi.NOTICE)
    if p.hedging is not None:
        notice.append(hd.NOTICE)
    if p.limits != Limits(None, {}, {}):
        notice.append("The limits bind the weights the rules choose, not the typed ones.")
    notice.append(ADVICE)
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


def _borrow_sensitivity(
    p: _Parameters,
    data: _Data,
    terms: Terms,
    runs: list[StrategyRun],
    opened: int,
    index: pd.Series | None,
) -> pd.DataFrame | None:
    """Return each strategy with a short at the fees multiplied, or ``None`` with no short."""
    assert p.financing is not None
    assert data.cash is not None
    frames = []
    for run in runs:
        rule = run.strategy.rule
        if not (isinstance(rule, FixedWeights) and fi.has_short(rule.weights)):
            continue

        def rerun(multiplier: float, strategy: Strategy = run.strategy) -> BacktestResult:
            assert p.financing is not None
            assert data.cash is not None
            changed = fi.financing(
                p.financing, data.cash, list(data.returns.columns), 12, multiplier=multiplier
            )
            result = _named(strategy, data, replace(terms, financing=changed), opened, index)
            assert result.result is not None
            return result.result

        frame = fi.sensitivity_table(rerun, p.financing, 12, lambda d: f"{d:%Y-%m}")
        frame.insert(0, "strategy", run.strategy.name)
        frames.append(frame.reset_index())
    if not frames:
        return None
    return pd.concat(frames).set_index("strategy")


def _key(strategy: Strategy, terms: Terms) -> str:
    """Return what makes two runs the same run, whatever they are called."""
    return repr((strategy.rule, strategy.policy, terms))


def _named(
    strategy: Strategy, data: _Data, terms: Terms, opened: int, index: pd.Series | None
) -> StrategyRun:
    """Run one of the config's strategies; a failure names it."""
    try:
        run = run_strategy(strategy, data.returns, terms, opened=opened, price_index=index)
    except ValidationError as exc:
        raise ValidationError(f"strategy {strategy.name}: {exc}") from None
    if len(run.net) < 2:
        raise ValidationError(f"strategy {strategy.name}: the plan empties it at once")
    return run


def _paths(runs: list[StrategyRun], index: pd.Series | None) -> dict[str, pd.DataFrame]:
    """Return the month-by-month tables: values, drawdowns, weights and trades."""
    net, gross, falls, weights, trades = {}, {}, {}, [], []
    for run in runs:
        name, result = run.strategy.name, run.result
        assert result is not None
        net[name], gross[name] = result.net_values, result.gross_values
        wealth = (1.0 + result.net_returns).cumprod()
        falls[name] = wealth / wealth.cummax().clip(lower=1.0) - 1.0
        held = result.weights.copy()
        held.insert(0, "strategy", name)
        weights.append(held)
        trades += [
            (name, e.executed, e.decided, e.turnover, e.traded, e.cost, e.tax, e.trades)
            for e in result.executions
        ]
    tables = {"net_values": pd.DataFrame(net), "gross_values": pd.DataFrame(gross)}
    if index is not None:
        levels = np.concatenate([[1.0], index.to_numpy(dtype=np.float64)])
        tables["real_values"] = tables["net_values"].div(levels, axis=0)
    tables["drawdowns"] = pd.DataFrame(falls)
    tables["weights"] = pd.concat(weights)
    for frame in tables.values():
        frame.index.name = "date"
    tables["trades"] = pd.DataFrame(
        trades,
        columns=["strategy", "executed", "decided", "turnover", "traded", "cost", "tax", "trades"],
    ).set_index("strategy")
    return tables


def _cell(table_: pd.DataFrame, row: str, column: str) -> float:
    return float(table_[column].to_dict()[row])


def _sensitivity(
    varied: list[tuple[str, str, float, Trial]],
    runs: list[StrategyRun],
    summary: pd.DataFrame,
    risk_free: pd.Series | None,
) -> pd.DataFrame:
    """Return, per strategy, setting and value, the figures and their change from the typed run."""
    rows = []
    for (name, setting, value, trial), run in zip(varied, runs, strict=True):
        cell = grid_table([trial], [run], risk_free=risk_free, until=None).iloc[0]
        rows.append(
            {
                "strategy": name,
                "setting": setting,
                "value": value,
                "net_return": cell["net_return"],
                "sharpe": cell["sharpe"],
                "max_drawdown": cell["max_drawdown"],
                "return_change": float(cell["net_return"]) - _cell(summary, name, "net_return"),
                "sharpe_change": float(cell["sharpe"]) - _cell(summary, name, "sharpe"),
                "problem": cell["problem"],
            }
        )
    return pd.DataFrame(rows).set_index("strategy")


def _luck(
    runs: list[StrategyRun],
    cells: list[Trial],
    cell_runs: list[StrategyRun],
    risk_free: pd.Series | None,
    tried: list[StrategyRun],
    count: int,
) -> pd.DataFrame:
    """Return the best strategy and the best cell against the luckiest of ``count`` trials."""
    sharpes = [sharpe(r.net, risk_free) for r in tried]
    best = max(runs, key=lambda r: _or_lowest(sharpe(r.net, risk_free)))
    rows = [("strategy", best.strategy.name, best)]
    if cells:
        pairs = list(zip(cells, cell_runs, strict=True))
        cell, run = max(pairs, key=lambda c: _or_lowest(sharpe(c[1].net, risk_free)))
        rows.append(("grid cell", _cell_text(cell), run))
    out = [
        {"best": what, "name": name}
        | deflated(run.net, risk_free=risk_free, trial_sharpes=sharpes, trials=count)
        for what, name, run in rows
    ]
    return pd.DataFrame(out).set_index("best")


def _choice(chosen: Mapping[str, float], cells: list[Trial], until: date | None) -> pd.DataFrame:
    assert until is not None
    row = {"until": f"{until:%Y-%m}", "settings": _cell_text(cells[int(chosen["cell"]) - 1])}
    return pd.DataFrame([row | dict(chosen)]).set_index("until")


def _cell_text(trial: Trial) -> str:
    return ", ".join(f"{k} {v:g}" for k, v in trial.settings.items())


def _or_lowest(value: float) -> float:
    return value if math.isfinite(value) else -math.inf


KIND = ExperimentKind(
    name=_NAME,
    description=(
        "Up to six strategies and a benchmark on building blocks, with costs, limits, cash flows, "
        "sub-periods, sensitivity, a grid and the deflated Sharpe ratio"
    ),
    inputs=(),
    needs_seed=False,
    parameters=_REQUIRED,
    parse=_parse,
    run=_run,
    optional_inputs=tuple(b.INPUTS),
    input_groups=b.GROUPS,
    optional_parameters=_OPTIONAL,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)
