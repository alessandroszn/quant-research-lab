"""Experiment kind ``history_lab``: an allocation of building blocks through history (14.2a).

The second piece of the Portfolio Lab (``docs/design/14.2-history-lab.md``). A portfolio of
building blocks with fixed weights is held through the history the blocks share, bought and
held or rebalanced on a calendar or when a weight leaves its band, with proportional and fixed
costs and capital-gains tax, by the library's backtest engine (:mod:`qrlab.lab`). It writes:

- ``path``: per period, the gross and net value, nominal and real, the net returns and the
  weights;
- ``summary``: total and annualised return, volatility, worst drawdown and final value, gross
  and net, nominal and real;
- ``rolling``: per horizon in years, the worst, 5th percentile, median and best annualised
  return over every window of that length, and the share of windows below zero;
- ``episodes``: the named episodes of :mod:`qrlab.lab.episodes`, covered or not, with the
  portfolio's return, worst drawdown and time to recover; ``episode_blocks``: each block's
  return over each covered episode;
- ``drawdowns``: every drawdown deeper than 10 %, from the data themselves;
- ``trades``: every rebalancing of the net ledger.

**A plan** (14.2b, ``[parameters.plan]``): the same flow at the start of every period,
positive to contribute and negative to withdraw, optionally indexed to the price index. The
returns are then time-weighted (flows removed) and the money-weighted return of the investor's
flows is reported apart; ``flows`` lists every flow made. With ``cohort_years``, the plan is
run from every start date whose horizon lies inside the data: ``cohorts`` and
``cohort_summary``. A withdrawal larger than the value depletes the portfolio.

The rolling windows, episodes and drawdowns use real values when ``real`` is true. Every table
is tagged ``descriptive``: one historical path, nothing estimated. The inputs, own series and
rules for currency and real terms are ``asset_history``'s (:mod:`qrlab.experiments.kinds._blocks`);
a JST portfolio uses one country's blocks.

**An own series continued by its blocks** (15.4b,
``docs/design/15.4-real-funds-against-their-blocks.md``): with ``against = { block = share }``
and ``before = "blocks"``, a fund's series is its blocks' mix, rebalanced monthly, before the
fund's first month, and the fund's own from it, so the lab reaches episodes before the fund
existed. Nothing is adjusted in the blocks' months (no costs, no measured difference); the
fund needs 36 months of its own. ``episodes`` then has a ``source`` column (``fund``,
``blocks`` or ``both``) and the notice says where each series' blocks end. The blocks named in
``against`` need their inputs, not a place in ``blocks``.

**Protection** (17.7b, ``docs/design/17.7-hedging-and-protection.md``): up to three protected
sleeves in ``[parameters.protection]``, each a block with puts or a collar rolled on it and
priced by a stated rule (:mod:`qrlab.experiments.kinds._protection`). A sleeve is a derived
block the weights may hold; a block held only through a sleeve may be left out of the weights.
The run then starts at the sleeves' first roll, when the volatility window and the rate have
their months; with ``start``, the window and the rate read the months before it (17.7d), so the
run begins at ``start`` when the data before it suffice. It writes three more tables, and the
path's value without protection (``net_without``, ``net_real_without``): ``protection`` (the
portfolio with and without its sleeves, each sleeve replaced by its block: returns,
volatility, drawdowns, worst windows, episodes, and each sleeve's cost a year), ``rolls``
(every roll's strikes, volatilities, rate, premiums and payoffs) and ``protection_sensitivity``
(the comparison at the volatility ratio less and plus 0.2 and with no skew). Protection needs
monthly blocks.

**A margin account** (22.7, ``docs/design/22.7-short-positions.md``): with
``[parameters.financing]`` the weights may be negative (shorts) and add up to anything, the rest
being the account's cash, which earns or pays a cash block's return with stated spreads; shorts
pay a stated borrowing fee and a maintenance margin closes everything when the equity is too
small (:mod:`qrlab.experiments.kinds._financing`). The path gains ``exposure`` and
``cash_weight``; ``borrow_sensitivity`` reruns the net ledger at other borrowing fees when there
is a short. Not with a plan or protection.

**Hedged blocks** (22.8, ``docs/design/22.8-swaps-and-hedging.md``): ``[parameters.hedging]``
hedges chosen blocks in another currency into the portfolio's with one-month forwards priced from
the two currencies' cash blocks, at a stated ratio and cost a year
(:mod:`qrlab.experiments.kinds._hedging`); ``hedging`` gives each hedge's parts a year and the
block with and without it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from qrlab.backtest import BacktestSummary, LedgerSummary, summarize_backtest
from qrlab.backtest.engine import BacktestResult, Financing, Policy
from qrlab.blocks import (
    NATIVE,
    NO_EURO_HISTORY,
    BlockHistory,
    BuildingBlock,
    Hedge,
    Splice,
    block_returns,
    needed_datasets,
    request_inflation,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.data.provenance import Dataset
from qrlab.derivatives.protection import Sleeve
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds import _financing as fi
from qrlab.experiments.kinds import _hedging as hd
from qrlab.experiments.kinds import _protection as pr
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import boolean, choice, day, number, table, text, whole
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.lab import (
    EPISODES,
    PERIODS_PER_YEAR,
    Episode,
    Plan,
    check_weights,
    cohort_summary,
    cohorts,
    deep_drawdowns,
    episode,
    episode_block_returns,
    episode_table,
    hold,
    label,
    money_weighted,
    period_starts,
    plan_flows,
    plan_records,
    price_index,
    rolling_table,
)
from qrlab.metrics import annualised_geometric_return, annualised_volatility, max_drawdown
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.optimization.rebalancing import CalendarPolicy, CostModel, ThresholdPolicy
from qrlab.simulation.plan import TaxModel

__all__ = ["KIND", "SCHEMA"]

_NAME = "history_lab"
_HORIZONS = (1, 3, 5, 10, 20)
_LAB_NOTICE = (
    "One historical path of a fixed allocation, gross and net of the stated costs and taxes. "
    "Rolling windows and episodes overlap: their counts and shares describe the past and are "
    "not probabilities. The histories are those of markets and countries that survived and "
    "kept records."
)
_BUY_AND_HOLD_NOTICE = "Buy and hold: no trade after the start, so no costs or taxes are paid."
_PLAN_NOTICE = (
    "With a plan, the returns are time-weighted (the flows removed) and describe the "
    "allocation; the money-weighted return is the internal rate of return of the investor's "
    "flows and describes the plan. The two are never mixed."
)
_COHORT_NOTICE = (
    "Cohorts start at every period whose horizon lies inside the data and overlap heavily: "
    "their shares and percentiles describe the past and are not probabilities."
)


@dataclass(frozen=True)
class _Parameters:
    blocks: tuple[str, ...]
    weights: Mapping[str, float]
    currency: str
    real: bool
    policy: Policy | None
    costs: CostModel
    tax: TaxModel | None
    initial_value: float
    start: date | None
    end: date | None
    horizons: tuple[int, ...]
    episodes: tuple[str, ...]
    own: tuple[b.Own, ...]
    plan: Plan | None = None
    cohort_years: int | None = None
    protection: tuple[pr.SleeveSpec, ...] = ()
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
        if self.financing is None or self.financing.cash in self.blocks:
            return self.blocks
        return (*self.blocks, self.financing.cash)


_RULES = ("constant", "realised")


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "weights", "currency", "real", "policy", "costs",
                  "capital_gains_tax", "initial_value"},
        optional={"start", "end", "horizons", "episodes", "own_series", "plan", "protection",
                  "euro_before_1999", fi.KEY, hd.KEY},
        where="[parameters]",
    )  # fmt: skip
    own = b.parse_own(parameters, spliced=True)
    currency = text(parameters, "currency")
    real = boolean(parameters, "real")
    chosen = b.check_terms(parameters["blocks"], currency, real, own)
    countries = {c.id.rsplit("_", 1)[1] for c in chosen if c.frequency is Frequency.ANNUAL}
    if len(countries) > 1:
        raise ValidationError(
            f"a JST portfolio uses one country's blocks (they are never converted): got "
            f"{sorted(countries)}"
        )
    if currency == NATIVE and len({c.currency for c in chosen}) > 1:
        raise ValidationError(
            "a portfolio has one currency: set currency, or choose blocks published in one"
        )
    hedging = hd.parse_hedging(
        parameters, blocks=[c.id for c in chosen], currency=currency, with_cost=True
    )
    raw_weights = parameters["weights"]
    if not isinstance(raw_weights, dict) or not raw_weights:
        raise ValidationError("weights must be a table: block = weight")
    weights = {str(k): number(raw_weights, k) for k in raw_weights}
    columns = [c.id for c in chosen] + [o.key for o in own]
    protection = pr.parse_protection(parameters, columns=columns, rules=_RULES)
    if protection:
        if any(c.frequency is Frequency.ANNUAL for c in chosen):
            raise ValidationError("protection needs monthly blocks: a JST block is annual")
        if any(spec.rate is None for spec in protection) and currency != "EUR":
            raise ValidationError(
                'a rate from the euro cash block prices options in euros: set currency = "EUR"'
            )
        for spec in protection:  # a block held only through its sleeve needs no weight
            weights.setdefault(spec.block, 0.0)
    financing = fi.parse_financing(parameters, currency=currency)
    if financing is not None:
        if "plan" in parameters:
            raise ValidationError("a plan is not modelled with a margin account (financing)")
        if protection:
            raise ValidationError("protection is not modelled with a margin account (financing)")
        if financing.cash in columns:
            raise ValidationError(
                f"financing.cash: {financing.cash} is the account's cash; leave it out of blocks"
            )
        frequencies = {c.frequency for c in chosen}
        if frequencies and frequencies != {fi.cash_frequency(financing)}:
            raise ValidationError(
                f"financing.cash: {financing.cash} has another frequency than the blocks"
            )
        fi.check_signed_weights(weights, financing)
    check_weights(
        weights, columns + [spec.name for spec in protection], signed=financing is not None
    )
    start = day(parameters, "start") if "start" in parameters else None
    end = day(parameters, "end") if "end" in parameters else None
    if start is not None and end is not None and start > end:
        raise ValidationError("start must not be after end")
    tax_rate = number(parameters, "capital_gains_tax")
    if not 0.0 <= tax_rate < 1.0:
        raise ValidationError("capital_gains_tax must be in [0, 1)")
    initial_value = number(parameters, "initial_value")
    if initial_value <= 0:
        raise ValidationError("initial_value must be positive")
    costs = table(parameters, "costs", required={"proportional", "fixed"}, optional=set())
    plan, cohort_years = _plan(parameters, real)
    return _Parameters(
        blocks=tuple(c.id for c in chosen),
        weights=weights,
        currency=currency,
        real=real,
        policy=_policy(parameters["policy"]),
        costs=CostModel(number(costs, "proportional"), number(costs, "fixed")),
        tax=None if tax_rate == 0.0 else TaxModel(tax_rate, 0.0),
        initial_value=initial_value,
        start=start,
        end=end,
        horizons=_horizons(parameters),
        episodes=_episodes(parameters),
        own=own,
        plan=plan,
        cohort_years=cohort_years,
        protection=protection,
        financing=financing,
        hedging=hedging,
        euro_before_1999=b.parse_euro_history(parameters),
    )


def _plan(parameters: Mapping[str, object], real: bool) -> tuple[Plan | None, int | None]:
    if "plan" not in parameters:
        return None, None
    spec = table(parameters, "plan", required={"flow", "indexed"}, optional={"cohort_years"})
    plan = Plan(number(spec, "flow"), boolean(spec, "indexed"))
    if plan.indexed and not real:
        raise ValidationError("an indexed plan follows the price index: set real = true")
    years = whole(spec, "cohort_years", minimum=1) if "cohort_years" in spec else None
    return plan, years


def _policy(value: object) -> Policy | None:
    if not isinstance(value, dict):
        raise ValidationError("policy must be a table")
    kind = choice(value, "type", {"buy_and_hold", "calendar", "threshold"})
    if kind == "buy_and_hold":
        require_keys(value, required={"type"}, optional=set(), where="policy")
        return None
    if kind == "calendar":
        require_keys(value, required={"type", "every"}, optional=set(), where="policy")
        return CalendarPolicy(whole(value, "every", minimum=1))
    require_keys(value, required={"type", "band", "to"}, optional=set(), where="policy")
    return ThresholdPolicy(number(value, "band"), choice(value, "to", {"target", "band"}))


def _horizons(parameters: Mapping[str, object]) -> tuple[int, ...]:
    if "horizons" not in parameters:
        return _HORIZONS
    value = parameters["horizons"]
    if (
        not isinstance(value, list)
        or not value
        or not all(type(h) is int and h >= 1 for h in value)
        or len(set(value)) != len(value)
    ):
        raise ValidationError("horizons must be a list of distinct whole years >= 1")
    return tuple(sorted(value))


def _episodes(parameters: Mapping[str, object]) -> tuple[str, ...]:
    if "episodes" not in parameters:
        return tuple(EPISODES)
    value = parameters["episodes"]
    if not isinstance(value, list) or not value or not all(isinstance(e, str) for e in value):
        raise ValidationError("episodes must be a non-empty list of episode names")
    for name in value:
        episode(name)
    if len(set(value)) != len(value):
        raise ValidationError("episodes: an episode is listed twice")
    return tuple(value)


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    needed = needed_datasets(
        parameters.held, currency=parameters.currency, real=parameters.real,
        hedged=parameters.hedges, euro_before_1999=parameters.euro_before_1999,
    )  # fmt: skip
    needed = sorted({*needed, *b.against_datasets(parameters.own), *_cash_datasets(parameters)})
    b.check_inputs(needed, given, parameters.own, _NAME)


def _cash_datasets(p: _Parameters) -> list[str]:
    """Return the euro cash block's datasets when a sleeve's rate comes from it."""
    if any(spec.rate is None for spec in p.protection):
        return list(needed_datasets((pr.CASH,), currency="EUR", real=False))
    return []


def _dates(index: pd.Index) -> pd.DatetimeIndex:
    """Return a monthly history's month ends: the one before its first return, then each."""
    months = pd.DatetimeIndex(index)
    return pd.DatetimeIndex([months[0] - pd.offsets.MonthEnd(1), *months])


@dataclass(frozen=True)
class _Protected:
    """The sleeves of a run: how to build them, and the run's dates from the first roll."""

    build: Callable[[str], dict[str, Sleeve] | None]
    labels: tuple[str, ...]


def _protect(
    p: _Parameters, datasets: Mapping[str, Dataset], history: BlockHistory,
    real_history: BlockHistory | None, own: Sequence[BuildingBlock],
) -> tuple[BlockHistory, BlockHistory | None, _Protected]:  # fmt: skip
    """Price the sleeves on the full history and start the run at their first roll.

    With a ``start``, the sleeves' windows and rates read the months before it (past data
    only, design note 17.7c, step 17.7d), so the run begins at ``start`` whenever the data
    before it fill the window; the first roll is never before ``start``.
    """
    full = history.returns
    before = full
    if p.start is not None:  # the blocks' history before the start, to the same end
        last = pd.Timestamp(full.index[-1]).date()
        before = block_returns(p.blocks, datasets, currency=p.currency, real=False, end=last,
                               own=own, hedged=p.hedges,
                               euro_before_1999=p.euro_before_1999).returns  # fmt: skip
    offset = before.index.get_loc(full.index[0])
    assert isinstance(offset, int)
    cash = None
    if _cash_datasets(p):
        series = block_returns((pr.CASH,), datasets, currency="EUR", real=False).returns[pr.CASH]
        cash = series.reindex(_dates(before.index)).to_numpy(dtype=np.float64)
    inputs = {}
    for spec in p.protection:
        rates, vol = pr.history_inputs(spec, before[spec.block].to_numpy(dtype=np.float64), cash)
        inputs[spec.name] = (rates[offset:], vol[offset:])  # the dates from the start on
    first = pr.first_date(list(inputs.values()), len(full) + 1)
    window = {"currency": p.currency, "start": pd.Timestamp(full.index[first]).date(),
              "end": pd.Timestamp(full.index[-1]).date(), "own": own,
              "hedged": p.hedges}  # fmt: skip
    if real_history is not None:
        real_history = block_returns(p.blocks, datasets, real=True, **window)  # type: ignore[arg-type]
    history = block_returns(p.blocks, datasets, real=False, **window)  # type: ignore[arg-type]
    assert history.returns.index.equals(full.index[first:])

    def build(key: str) -> dict[str, Sleeve] | None:
        out = {}
        for spec in p.protection:
            scale = pr.sensitivity_scale(spec, key)
            if scale is None:
                return None
            rates, vol = inputs[spec.name]
            out[spec.name] = pr.sleeve(
                spec, full[spec.block].to_numpy(dtype=np.float64)[first:], rates[first:],
                vol[first:], scale=scale, skew=key != "no_skew",
            )  # fmt: skip
        return out

    labels = tuple(label(d, Frequency.MONTHLY) for d in _dates(history.returns.index))
    return history, real_history, _Protected(build, labels)


def _with_sleeves(
    frame: pd.DataFrame, sleeves: Mapping[str, Sleeve], specs: tuple[pr.SleeveSpec, ...],
    nominal: pd.DataFrame | None = None,
) -> pd.DataFrame:  # fmt: skip
    """Return ``frame`` with each sleeve as a column; real terms deflate it like its block."""
    out = frame.copy()
    for spec in specs:
        values = sleeves[spec.name].returns
        if nominal is not None:
            block = spec.block
            values = (1.0 + values) / (1.0 + nominal[block].to_numpy()) * (
                1.0 + frame[block].to_numpy()
            ) - 1.0
        out[spec.name] = values
    return out


def _unprotected(weights: pd.Series, specs: tuple[pr.SleeveSpec, ...]) -> pd.Series:
    """Return the same weights with each sleeve replaced by its block."""
    out = weights.copy()
    for spec in specs:
        out[spec.block] += out[spec.name]
        out[spec.name] = 0.0
    return out


def _sources(episodes: pd.DataFrame, splices: Mapping[str, Splice]) -> pd.DataFrame:
    """Add where each covered episode's months come from: the funds, their blocks or both."""
    sources: list[str | None] = []
    for first, last, covered in zip(
        episodes["window_first"], episodes["window_last"], episodes["covered"], strict=True
    ):
        if not covered:
            sources.append(None)
            continue
        found = {s.source(pd.Timestamp(first), pd.Timestamp(last)) for s in splices.values()}
        sources.append(found.pop() if len(found) == 1 else "both")
    out = episodes.copy()
    out.insert(list(out.columns).index("covered") + 1, "source", sources)
    return out


def _ledger_row(
    values: pd.Series, returns: pd.Series, ppy: int, *, flows: bool = False
) -> dict[str, float]:
    """One ledger's figures; with flows the total return chains the time-weighted returns."""
    try:
        volatility = annualised_volatility(returns, periods_per_year=ppy)
    except UndefinedMetricError:
        volatility = float("nan")
    total = (
        float(np.prod(1.0 + returns.to_numpy(dtype=np.float64))) - 1.0
        if flows
        else float(values.iloc[-1] / values.iloc[0]) - 1.0
    )
    return {
        "total_return": total,
        "annualised_return": annualised_geometric_return(returns, periods_per_year=ppy),
        "annualised_volatility": volatility,
        "max_drawdown": max_drawdown(returns),
        "final_value": float(values.iloc[-1]),
    }


def _path(
    result: BacktestResult, index: pd.Series | None, frequency: Frequency, *, flows: bool
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series | None]:
    """Return the path table, the gross and net real values (or nominal), and net real returns.

    The first row is the starting value, dated the end of the period before the first return.
    With flows the real returns are the time-weighted returns deflated, not value changes.
    """
    columns: dict[str, pd.Series] = {"gross": result.gross_values, "net": result.net_values}
    net_real_returns = None
    if index is not None:
        level = pd.concat([pd.Series([1.0], index=result.net_values.index[:1]), index])
        columns["gross_real"] = result.gross_values / level.to_numpy()
        columns["net_real"] = result.net_values / level.to_numpy()
        if flows:
            net_real_returns = _deflate(result.net_returns, index).rename("net_real")
        else:
            net_real_returns = columns["net_real"].pct_change().iloc[1:].rename("net_real")
    frame = pd.DataFrame(columns)
    if flows:
        made = {pd.Timestamp(record.period): record.made for record in result.flows}
        frame["flow"] = pd.Series(made, dtype=float).reindex(
            result.net_returns.index, fill_value=0.0
        )
    frame["net_return"] = result.net_returns
    if net_real_returns is not None:
        frame["net_real_return"] = net_real_returns
    for name in result.weights.columns:
        frame[f"weight_{name}"] = result.weights[name]
    dates = pd.DatetimeIndex(frame.index)
    offset = pd.offsets.YearEnd(1) if frequency is Frequency.ANNUAL else pd.offsets.MonthEnd(1)
    frame.index = pd.DatetimeIndex([dates[1] - offset, *dates[1:]], name="date")
    gross = columns.get("gross_real", result.gross_values)
    net = columns.get("net_real", result.net_values)
    return frame, gross, net, net_real_returns


def _living(values: pd.Series) -> pd.Series:
    """Return the period returns of ``values`` while they live: empty after a value of 0."""
    previous = values.shift(1).iloc[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = values.iloc[1:] / previous - 1.0
    return returns[previous.to_numpy() > 0.0]


def _deflate(returns: pd.Series, index: pd.Series) -> pd.Series:
    """Return :math:`(1 + r_t) / (I_t / I_{t-1}) - 1`, with :math:`I = 1` before the first."""
    previous = np.concatenate([[1.0], index.to_numpy(dtype=np.float64)[:-1]])
    inflation = index.to_numpy(dtype=np.float64) / previous
    return pd.Series(
        (1.0 + returns.to_numpy(dtype=np.float64)) / inflation - 1.0, index=returns.index
    )


def _currency_code(p: _Parameters, history: BlockHistory) -> str:
    """Return the portfolio's one currency; without one in the config, the blocks' own."""
    in_use = {item.currency for item in history.blocks}
    if p.currency == NATIVE and len(in_use) > 1:
        raise ValidationError(
            f"a portfolio has one currency: the blocks are in {sorted(in_use)}; set currency"
        )
    return p.currency if p.currency != NATIVE else in_use.pop()


def _ledgers(
    result: BacktestResult, gross_terms: pd.Series, net_terms: pd.Series,
    net_real_returns: pd.Series | None, index: pd.Series | None, ppy: int, *, flows: bool,
) -> dict[str, dict[str, float]]:  # fmt: skip
    """Return the figures of each ledger: gross and net, nominal and (with an index) real.

    With flows the real returns are the time-weighted ones, deflated. Without, after a
    wipe-out (22.7), the returns are empty: the real rows read the living periods.
    """
    gross, net = result.gross_returns.dropna(), result.net_returns.dropna()
    rows = {
        "gross_nominal": _ledger_row(result.gross_values, gross, ppy, flows=flows),
        "net_nominal": _ledger_row(result.net_values, net, ppy, flows=flows),
    }
    if index is None or net_real_returns is None:
        return rows
    if flows:
        gross_real = _deflate(result.gross_returns, index).dropna()
        net_real = net_real_returns.dropna()
    else:
        gross_real, net_real = _living(gross_terms), _living(net_terms)
    rows["gross_real"] = _ledger_row(gross_terms, gross_real, ppy, flows=flows)
    rows["net_real"] = _ledger_row(net_terms, net_real, ppy, flows=flows)
    return rows


def _plan_scalars(
    result: BacktestResult, index: pd.Series | None, frequency: Frequency
) -> dict[str, float | str]:
    """Return what a plan of flows adds: its money-weighted returns, costs, taxes and end."""
    starts = period_starts(pd.DatetimeIndex(result.net_returns.index), frequency)
    found: dict[str, float | str] = {"money_weighted_return": money_weighted(result, starts)}
    if index is not None:
        found["money_weighted_real_return"] = money_weighted(result, starts, index=index)
    found["flow_costs"] = sum(r.cost for r in result.flows)
    found["flow_taxes"] = sum(r.tax for r in result.flows)
    found["depleted_on"] = (
        "never" if result.depleted is None else label(pd.Timestamp(result.depleted), frequency)
    )
    return found


def _own_notices(p: _Parameters) -> list[str]:
    """Return the history lab's notices for a run's settings, in their fixed order."""
    said = (
        (True, _LAB_NOTICE),
        (p.policy is None, _BUY_AND_HOLD_NOTICE),
        (p.plan is not None, _PLAN_NOTICE),
        (p.cohort_years is not None, _COHORT_NOTICE),
        (p.financing is not None, fi.NOTICE),
        (p.hedging is not None, hd.NOTICE),
    )
    return [notice for applies, notice in said if applies]


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    own, cut_notes = b.own_blocks(context, p.own)
    needed = needed_datasets(
        p.held,
        currency=p.currency,
        real=p.real,
        own=own,
        hedged=p.hedges,
        euro_before_1999=p.euro_before_1999,
    )
    needed = sorted(
        {
            *needed,
            *b.splice_datasets(p.own, own, euro_before_1999=p.euro_before_1999),
            *_cash_datasets(p),
        }
    )
    if own:
        currencies = sorted({o.currency for o in own})
        b.missing_inputs(needed, set(context.inputs), f"the own series (in {currencies})", _NAME)
    datasets = {d: b.load(context.inputs[b.INPUT_OF[d]], d) for d in needed}
    own, splices, splice_notes = b.splice_own(
        p.own, own, datasets, p.currency, euro_before_1999=p.euro_before_1999
    )
    start, end = p.start, p.end
    real_history = None
    if p.real:
        real_history = block_returns(
            p.held, datasets, currency=p.currency, real=True, start=start, end=end, own=own,
            hedged=p.hedges, euro_before_1999=p.euro_before_1999,
        )  # fmt: skip
        start = real_history.returns.index[0].date()
        end = real_history.returns.index[-1].date()
    history = block_returns(
        p.held, datasets, currency=p.currency, real=False, start=start, end=end, own=own,
        hedged=p.hedges, euro_before_1999=p.euro_before_1999,
    )  # fmt: skip
    protected = None
    if p.protection:
        history, real_history, protected = _protect(p, datasets, history, real_history, own)
    frame = history.returns
    real_frame = None if real_history is None else real_history.returns
    sleeves = None if protected is None else protected.build("base")
    if sleeves is not None:
        frame = _with_sleeves(history.returns, sleeves, p.protection)
        if real_frame is not None:
            real_frame = _with_sleeves(real_frame, sleeves, p.protection, history.returns)
    code = _currency_code(p, history)
    cash_returns = None
    if p.financing is not None:  # the account's cash is read, not held
        cash_returns = frame[p.financing.cash]
        frame = frame.drop(columns=[p.financing.cash])
        if real_frame is not None:
            real_frame = real_frame.drop(columns=[p.financing.cash])
    weights = check_weights(p.weights, list(frame.columns), signed=p.financing is not None)
    frequency = history.frequency
    ppy = PERIODS_PER_YEAR[frequency]

    def financed(multiplier: float = 1.0) -> Financing | None:
        if p.financing is None or cash_returns is None:
            return None
        return fi.financing(
            p.financing, cash_returns, list(frame.columns), ppy, multiplier=multiplier
        )

    periods = pd.DatetimeIndex(frame.index)
    inflation = (
        request_inflation(
            history.blocks, datasets, currency=history.currency, euro_before_1999=p.euro_before_1999
        )
        if p.real
        else None
    )
    index = None if inflation is None else price_index(inflation, periods)
    initial = Money.of(str(p.initial_value), code)
    flows = None if p.plan is None else plan_flows(periods, p.plan, index)
    result = hold(
        frame,
        weights,
        policy=p.policy,
        costs=p.costs,
        tax=p.tax,
        initial_value=initial,
        flows=flows,
        financing=financed(),
    )
    planned = flows is not None
    path, gross_terms, net_terms, net_real_returns = _path(result, index, frequency, flows=planned)
    alive = result.net_returns.dropna()
    if alive.empty:
        raise ValidationError("the plan empties the portfolio in its first period")
    rows = _ledgers(result, gross_terms, net_terms, net_real_returns, index, ppy, flows=planned)
    summary = pd.DataFrame.from_dict(rows, orient="index")
    summary.index.name = "ledger"
    real_alive = None if net_real_returns is None else net_real_returns.dropna()
    lab_returns = real_alive if real_alive is not None else alive
    chosen = [EPISODES[name] for name in p.episodes]
    episodes = episode_table(alive, real_alive, chosen, frequency)
    if splices:
        episodes = _sources(episodes, splices)
    block_terms = frame if real_frame is None else real_frame
    trades = pd.DataFrame(
        [(e.executed, e.turnover, e.traded, e.cost, e.tax, e.trades) for e in result.executions],
        columns=["executed", "turnover", "traded", "cost", "tax", "trades"],
    )
    tag = "descriptive"
    tables = {
        "path": Tagged(path, tag),
        "summary": Tagged(summary, tag),
        "rolling": Tagged(
            rolling_table(lab_returns, horizons=p.horizons, frequency=frequency), tag
        ),
        "episodes": Tagged(episodes, tag),
        "episode_blocks": Tagged(episode_block_returns(block_terms, chosen, frequency), tag),
        "drawdowns": Tagged(deep_drawdowns(lab_returns, frequency), tag),
        "trades": Tagged(trades, tag),
    }
    if planned:
        tables["flows"] = Tagged(plan_records(result, frequency), tag)
    if p.hedging is not None:
        tables["hedging"] = Tagged(hd.hedging_table(history, ppy), tag)
    if p.financing is not None:
        path = path.copy()
        for name, values in fi.path_columns(result).items():
            path[name] = np.concatenate([[np.nan], values])
        tables["path"] = Tagged(path, tag)
        if fi.has_short(p.weights):

            def rerun(multiplier: float) -> BacktestResult:
                return hold(frame, weights, policy=p.policy, costs=p.costs, tax=p.tax,
                            initial_value=initial, financing=financed(multiplier))  # fmt: skip

            tables["borrow_sensitivity"] = Tagged(
                fi.sensitivity_table(rerun, p.financing, ppy, lambda d: label(d, frequency)), tag
            )
    if p.plan is not None and p.cohort_years is not None:
        table_ = cohorts(
            frame, weights, policy=p.policy, costs=p.costs, tax=p.tax,
            initial_value=initial, plan=p.plan, horizon_years=p.cohort_years,
            frequency=frequency, inflation=inflation,
        )  # fmt: skip
        tables["cohorts"] = Tagged(table_, tag)
        tables["cohort_summary"] = Tagged(cohort_summary(table_, real=p.real), tag)
    activity = _activity(result, ppy)
    unit = "year" if frequency is Frequency.ANNUAL else "month"
    returns_index = pd.DatetimeIndex(frame.index)
    scalars = {
        f"{unit}s": Tagged(float(len(returns_index)), tag),
        f"first_{unit}": Tagged(label(returns_index[0], frequency), tag),
        f"last_{unit}": Tagged(label(returns_index[-1], frequency), tag),
        "net_annualised_return": Tagged(rows["net_nominal"]["annualised_return"], tag),
        "net_max_drawdown": Tagged(rows["net_nominal"]["max_drawdown"], tag),
        "costs_paid": Tagged(activity.costs_paid, tag),
        "taxes_paid": Tagged(activity.taxes_paid, tag),
        "annual_turnover": Tagged(activity.annual_turnover, tag),
    }
    if index is not None:
        scalars["net_real_annualised_return"] = Tagged(rows["net_real"]["annualised_return"], tag)
        scalars["net_real_max_drawdown"] = Tagged(rows["net_real"]["max_drawdown"], tag)
    if p.financing is not None:
        scalars |= {
            name: Tagged(value, tag)
            for name, value in fi.scalars(result, lambda d: label(d, frequency)).items()
        }
    if planned:
        found = _plan_scalars(result, index, frequency)
        scalars |= {name: Tagged(value, tag) for name, value in found.items()}
    interpolated = b.interpolated_years(history, datasets)
    notice = b.block_notices(
        history, datasets, interpolated, own=bool(own), cut_notes=cut_notes,
        splice_notes=splice_notes,
    )  # fmt: skip
    notice.extend(_own_notices(p))
    if protected is not None and sleeves is not None:
        run = _Run(frame, weights, p, initial, flows, index, frequency, planned, chosen)
        extra, more, without = _protection_tables(run, protected, sleeves)
        unprotected, _, _, _ = _path(without, index, frequency, flows=planned)
        path = path.copy()
        path["net_without"] = unprotected["net"]
        if "net_real" in unprotected:
            path["net_real_without"] = unprotected["net_real"]
        tables["path"] = Tagged(path, tag)
        tables |= {name: Tagged(table_, tag) for name, table_ in extra.items()}
        scalars |= {name: Tagged(value, tag) for name, value in more.items()}
        notice.append(pr.notice(history=True))
    notice.append(ADVICE)
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


@dataclass(frozen=True)
class _Run:
    """What the protection tables rerun: the frame, the weights and the plan."""

    frame: pd.DataFrame
    weights: pd.Series
    p: _Parameters
    initial: Money
    flows: pd.Series | None
    index: pd.Series | None
    frequency: Frequency
    planned: bool
    episodes: list[Episode]

    def hold(self, frame: pd.DataFrame, weights: pd.Series) -> BacktestResult:
        """Hold ``weights`` through ``frame`` with the run's policy, costs, taxes and flows."""
        p = self.p
        return hold(frame, weights, policy=p.policy, costs=p.costs, tax=p.tax,
                    initial_value=self.initial, flows=self.flows)  # fmt: skip

    def terms(self, result: BacktestResult) -> tuple[pd.Series, pd.Series | None]:
        """Return the living periods' net nominal returns, and net real ones in a real run."""
        _, _, _, real = _path(result, self.index, self.frequency, flows=self.planned)
        return result.net_returns.dropna(), None if real is None else real.dropna()


def _measures(run: _Run, result: BacktestResult, *, full: bool) -> dict[str, tuple[str, float]]:
    """Return the comparison's measures of one run, group and value, in the run's terms."""
    nominal, real = run.terms(result)
    lab = nominal if real is None else real
    ppy = PERIODS_PER_YEAR[run.frequency]
    try:
        volatility = annualised_volatility(lab, periods_per_year=ppy)
    except UndefinedMetricError:
        volatility = math.nan
    out = {
        "annualised_return": ("portfolio", annualised_geometric_return(lab, periods_per_year=ppy)),
        "annualised_volatility": ("portfolio", volatility),
        "max_drawdown": ("portfolio", max_drawdown(lab)),
    }
    if not full:
        return out
    rolling = rolling_table(lab, horizons=run.p.horizons, frequency=run.frequency)
    for years, row in rolling.iterrows():
        out[f"worst_{years}y"] = ("portfolio", float(row["worst"]))
    episodes = episode_table(nominal, real, run.episodes, run.frequency)
    for name, row in episodes.iterrows():
        if row["covered"]:
            terms = row["nominal_return"] if real is None else row["real_return"]
            out[f"{name}_return"] = ("episode", float(terms))
            out[f"{name}_worst_drawdown"] = ("episode", float(row["worst_drawdown"]))
    return out


def _protection_tables(
    run: _Run, protected: _Protected, sleeves: Mapping[str, Sleeve]
) -> tuple[dict[str, pd.DataFrame], dict[str, float | str], BacktestResult]:
    """Return the three protection tables, their scalars, and the run without protection."""
    specs = run.p.protection
    unprotected = run.hold(run.frame, _unprotected(run.weights, specs))
    without = _measures(run, unprotected, full=True)
    with_ = _measures(run, run.hold(run.frame, run.weights), full=True)
    rows = {
        key: {"group": group, "without": value, "with": with_[key][1],
              "difference": with_[key][1] - value}
        for key, (group, value) in without.items()
        if key in with_
    }  # fmt: skip
    for spec in specs:
        cost = pr.cost_rows(spec.name, sleeves[spec.name], spec.strategy.roll_every)
        for key, value in cost.items():
            rows[key] = {"group": "cost", "without": math.nan, "with": value,
                         "difference": math.nan}  # fmt: skip
    protection = pd.DataFrame.from_dict(rows, orient="index")
    protection.index.name = "measure"
    rolls = pd.concat(
        [pr.rolls_frame(spec.name, sleeves[spec.name], protected.labels) for spec in specs],
        ignore_index=True,
    )
    rolls.index = pd.RangeIndex(1, len(rolls) + 1, name="roll")
    sensitivity = []
    for key, description in pr.SENSITIVITY:
        built = protected.build(key)
        row: dict[str, object] = {"change": key, "description": description,
                                  "applicable": built is not None}  # fmt: skip
        if built is not None:
            frame = _with_sleeves(run.frame.drop(columns=[s.name for s in specs]), built, specs)
            measured = _measures(run, run.hold(frame, run.weights), full=False)
            for name, (_, value) in measured.items():
                row[name] = value
            row["return_difference"] = (
                measured["annualised_return"][1] - without["annualised_return"][1]
            )
            row["drawdown_difference"] = measured["max_drawdown"][1] - without["max_drawdown"][1]
        sensitivity.append(row)
    columns = ["change", "description", "applicable", "annualised_return",
               "annualised_volatility", "max_drawdown", "return_difference",
               "drawdown_difference"]  # fmt: skip
    table = pd.DataFrame(sensitivity).reindex(columns=columns).set_index("change")
    scalars: dict[str, float | str] = {
        "protection_first_roll": protected.labels[0],
        "protected_max_drawdown": with_["max_drawdown"][1],
        "unprotected_max_drawdown": without["max_drawdown"][1],
        "protection_return_difference": with_["annualised_return"][1]
        - without["annualised_return"][1],
    }
    tables = {"protection": protection, "rolls": rolls, "protection_sensitivity": table}
    return tables, scalars, unprotected


def _activity(result: BacktestResult, ppy: int) -> BacktestSummary:
    """Trading activity; with flows or a margin account the summary's own ledgers are not used."""
    if not result.flows and result.financing is None:
        return summarize_backtest(result, periods_per_year=ppy)
    years = len(result.net_returns) / ppy
    turnover = sum(e.turnover for e in result.executions)
    empty = LedgerSummary(math.nan, None, None, math.nan, math.nan)
    return BacktestSummary(
        gross=empty,
        net=empty,
        periods=len(result.net_returns),
        periods_per_year=ppy,
        trades=sum(e.trades for e in result.executions),
        executions=len(result.executions),
        annual_turnover=turnover / years,
        costs_paid=result.costs_paid,
        taxes_paid=result.taxes_paid,
    )


SCHEMA = KindSchema(
    inputs=b.input_specs(),
    parameters=(
        b.BLOCKS_FIELD,
        s.mapping(
            "weights",
            "The weight of each block (and own series), adding up to 1; long only, unless a "
            "financing table makes the portfolio a margin account.",
            "Il peso di ogni blocco (e serie tua), con somma 1; solo posizioni lunghe, salvo che "
            "una tabella financing faccia del portafoglio un conto con margine.",
            FieldKind.TEXT,
            s.number("weight", "Weight of the block.", "Peso del blocco.", unit="fraction"),
        ),
        b.CURRENCY_FIELD,
        b.EURO_BEFORE_1999_FIELD,
        s.boolean(
            "real",
            "Also in real terms: the currency's price index (euro, dollar or pound), or a JST "
            "country's own CPI.",
            "Anche in termini reali: l'indice dei prezzi della valuta (euro, dollaro o "
            "sterlina), o l'inflazione JST del paese.",
        ),
        s.variant(
            "policy",
            "When the portfolio trades back to its weights, chosen by type.",
            "Quando il portafoglio torna ai suoi pesi, scelto per tipo.",
            "type",
            {
                "buy_and_hold": (),
                "calendar": (
                    s.integer(
                        "every",
                        "Periods between two rebalancings.",
                        "Periodi tra due ribilanciamenti.",
                        minimum=1,
                        unit="periods",
                    ),
                ),
                "threshold": (
                    s.number(
                        "band",
                        "Drift of a weight from its target that triggers a trade.",
                        "Scostamento di un peso dal suo obiettivo che fa scattare un'operazione.",
                        minimum=0.0,
                        open_minimum=True,
                        unit="fraction",
                    ),
                    s.choice(
                        "to",
                        "Where a trade goes: back to the target, or to the edge of the band.",
                        "Dove porta un'operazione: di nuovo all'obiettivo o al bordo della banda.",
                        ("target", "band"),
                    ),
                ),
            },
        ),
        s.table(
            "costs",
            "Transaction costs of each trade.",
            "Costi di transazione di ogni operazione.",
            (
                s.number(
                    "proportional",
                    "Cost as a fraction of the traded value.",
                    "Costo come frazione del controvalore scambiato.",
                    minimum=0.0,
                    unit="fraction",
                ),
                s.number(
                    "fixed",
                    "Fixed cost of each trade.",
                    "Costo fisso di ogni operazione.",
                    minimum=0.0,
                    unit="currency units",
                ),
            ),
        ),
        s.number(
            "capital_gains_tax",
            "Tax rate on realised gains; 0 means no tax.",
            "Aliquota sulle plusvalenze realizzate; 0 significa nessuna imposta.",
            minimum=0.0,
            maximum=1.0,
            open_maximum=True,
            unit="fraction",
        ),
        s.number(
            "initial_value",
            "Starting value of the portfolio.",
            "Valore iniziale del portafoglio.",
            minimum=0.0,
            open_minimum=True,
            unit="currency units",
        ),
        b.START_FIELD,
        b.END_FIELD,
        s.listing(
            "horizons",
            "Rolling-window lengths in whole years; absent: 1, 3, 5, 10 and 20.",
            "Lunghezze delle finestre mobili in anni interi; se assente: 1, 3, 5, 10 e 20.",
            s.integer("years", "A horizon in years.", "Un orizzonte in anni.", minimum=1),
            required=False,
        ),
        s.listing(
            "episodes",
            "The named episodes to report; absent: all of them.",
            "Gli episodi con nome da riportare; se assente: tutti.",
            s.choice("episode", "A named episode.", "Un episodio con nome.", tuple(EPISODES)),
            required=False,
        ),
        b.OWN_SERIES_SPLICED_FIELD,
        pr.protection_field(_RULES),
        fi.FIELD,
        hd.FIELD,
        s.table(
            "plan",
            "Optional: the same flow at the start of every period, and cohorts.",
            "Facoltativo: lo stesso flusso all'inizio di ogni periodo, e le coorti.",
            (
                s.number(
                    "flow",
                    "Per period: positive to contribute, negative to withdraw.",
                    "Per periodo: positivo per versare, negativo per prelevare.",
                    unit="currency units",
                ),
                s.boolean(
                    "indexed",
                    "Whether the flow follows the price index (needs real = true).",
                    "Se il flusso segue l'indice dei prezzi (richiede real = true).",
                ),
                s.integer(
                    "cohort_years",
                    "Optional: run the plan from every start date for this many years.",
                    "Facoltativo: esegue il piano da ogni data di partenza per questi anni.",
                    minimum=1,
                    unit="years",
                    required=False,
                ),
            ),
            required=False,
        ),
    ),
)

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "An allocation of building blocks through history: rebalancing, costs and taxes, "
        "worst periods and named episodes"
    ),
    inputs=(),
    needs_seed=False,
    parameters=(
        "blocks",
        "weights",
        "currency",
        "real",
        "policy",
        "costs",
        "capital_gains_tax",
        "initial_value",
    ),
    parse=_parse,
    run=_run,
    optional_inputs=tuple(b.INPUTS),
    optional_parameters=(
        "start",
        "end",
        "horizons",
        "episodes",
        "own_series",
        "plan",
        "protection",
        "euro_before_1999",
        fi.KEY,
        hd.KEY,
    ),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)
