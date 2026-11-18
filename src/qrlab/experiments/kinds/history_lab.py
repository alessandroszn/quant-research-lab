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

The rolling windows, episodes and drawdowns use real values when ``real`` is true. Every table
is tagged ``descriptive``: one historical path, nothing estimated. The inputs, own series and
rules for currency and real terms are ``asset_history``'s (:mod:`qrlab.experiments.kinds._blocks`);
a JST portfolio uses one country's blocks.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import pandas as pd

from qrlab.backtest import summarize_backtest
from qrlab.backtest.engine import BacktestResult, Policy
from qrlab.blocks import NATIVE, block_returns, needed_datasets, request_inflation
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import boolean, choice, day, number, table, text, whole
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.lab import (
    EPISODES,
    PERIODS_PER_YEAR,
    check_weights,
    deep_drawdowns,
    episode,
    episode_block_returns,
    episode_table,
    hold,
    label,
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


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "weights", "currency", "real", "policy", "costs",
                  "capital_gains_tax", "initial_value"},
        optional={"start", "end", "horizons", "episodes", "own_series"},
        where="[parameters]",
    )  # fmt: skip
    own = b.parse_own(parameters)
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
    raw_weights = parameters["weights"]
    if not isinstance(raw_weights, dict) or not raw_weights:
        raise ValidationError("weights must be a table: block = weight")
    weights = {str(k): number(raw_weights, k) for k in raw_weights}
    check_weights(weights, [c.id for c in chosen] + [o.key for o in own])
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
    )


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
    needed = needed_datasets(parameters.blocks, currency=parameters.currency, real=parameters.real)
    b.check_inputs(needed, given, parameters.own, _NAME)


def _ledger_row(values: pd.Series, returns: pd.Series, ppy: int) -> dict[str, float]:
    try:
        volatility = annualised_volatility(returns, periods_per_year=ppy)
    except UndefinedMetricError:
        volatility = float("nan")
    return {
        "total_return": float(values.iloc[-1] / values.iloc[0]) - 1.0,
        "annualised_return": annualised_geometric_return(returns, periods_per_year=ppy),
        "annualised_volatility": volatility,
        "max_drawdown": max_drawdown(returns),
        "final_value": float(values.iloc[-1]),
    }


def _path(
    result: BacktestResult, index: pd.Series | None, frequency: Frequency
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series | None]:
    """Return the path table, the gross and net real values (or nominal), and net real returns.

    The first row is the starting value, dated the end of the period before the first return.
    """
    columns: dict[str, pd.Series] = {"gross": result.gross_values, "net": result.net_values}
    net_real_returns = None
    if index is not None:
        level = pd.concat([pd.Series([1.0], index=result.net_values.index[:1]), index])
        columns["gross_real"] = result.gross_values / level.to_numpy()
        columns["net_real"] = result.net_values / level.to_numpy()
        net_real_returns = columns["net_real"].pct_change().iloc[1:].rename("net_real")
    frame = pd.DataFrame(columns)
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


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    own, cut_notes = b.own_blocks(context, p.own)
    needed = needed_datasets(p.blocks, currency=p.currency, real=p.real, own=own)
    if own:
        currencies = sorted({o.currency for o in own})
        b.missing_inputs(needed, set(context.inputs), f"the own series (in {currencies})", _NAME)
    datasets = {d: b.load(context.inputs[b.INPUT_OF[d]], d) for d in needed}
    start, end = p.start, p.end
    real_history = None
    if p.real:
        real_history = block_returns(
            p.blocks, datasets, currency=p.currency, real=True, start=start, end=end, own=own
        )
        start = real_history.returns.index[0].date()
        end = real_history.returns.index[-1].date()
    history = block_returns(
        p.blocks, datasets, currency=p.currency, real=False, start=start, end=end, own=own
    )
    in_use = {item.currency for item in history.blocks}
    if p.currency == NATIVE and len(in_use) > 1:
        raise ValidationError(
            f"a portfolio has one currency: the blocks are in {sorted(in_use)}; set currency"
        )
    code = p.currency if p.currency != NATIVE else in_use.pop()
    weights = check_weights(p.weights, list(history.returns.columns))
    result = hold(
        history.returns,
        weights,
        policy=p.policy,
        costs=p.costs,
        tax=p.tax,
        initial_value=Money.of(str(p.initial_value), code),
    )
    frequency = history.frequency
    ppy = PERIODS_PER_YEAR[frequency]
    index = (
        price_index(
            request_inflation(history.blocks, datasets), pd.DatetimeIndex(history.returns.index)
        )
        if p.real
        else None
    )
    path, gross_terms, net_terms, net_real_returns = _path(result, index, frequency)
    rows = {
        "gross_nominal": _ledger_row(result.gross_values, result.gross_returns, ppy),
        "net_nominal": _ledger_row(result.net_values, result.net_returns, ppy),
    }
    if index is not None:
        rows["gross_real"] = _ledger_row(gross_terms, gross_terms.pct_change().iloc[1:], ppy)
        rows["net_real"] = _ledger_row(net_terms, net_terms.pct_change().iloc[1:], ppy)
    summary = pd.DataFrame.from_dict(rows, orient="index")
    summary.index.name = "ledger"
    lab_returns = net_real_returns if net_real_returns is not None else result.net_returns
    chosen = [EPISODES[name] for name in p.episodes]
    episodes = episode_table(result.net_returns, net_real_returns, chosen, frequency)
    block_terms = history.returns if real_history is None else real_history.returns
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
    activity = summarize_backtest(result, periods_per_year=ppy)
    unit = "year" if frequency is Frequency.ANNUAL else "month"
    returns_index = pd.DatetimeIndex(history.returns.index)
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
    interpolated = b.interpolated_years(history, datasets)
    notice = b.block_notices(history, datasets, interpolated, own=bool(own), cut_notes=cut_notes)
    notice.append(_LAB_NOTICE)
    if p.policy is None:
        notice.append(_BUY_AND_HOLD_NOTICE)
    notice.append(ADVICE)
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


SCHEMA = KindSchema(
    inputs=b.input_specs(),
    parameters=(
        b.BLOCKS_FIELD,
        s.mapping(
            "weights",
            "The weight of each block (and own series), adding up to 1; long only.",
            "Il peso di ogni blocco (e serie tua), con somma 1; solo posizioni lunghe.",
            FieldKind.TEXT,
            s.number("weight", "Weight of the block.", "Peso del blocco.", unit="fraction"),
        ),
        b.CURRENCY_FIELD,
        s.boolean(
            "real",
            "Also in real terms: the euro-area HICP, or a JST country's own CPI.",
            "Anche in termini reali: l'HICP dell'area euro, o l'inflazione JST del paese.",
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
        b.OWN_SERIES_FIELD,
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
    optional_parameters=("start", "end", "horizons", "episodes", "own_series"),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)
