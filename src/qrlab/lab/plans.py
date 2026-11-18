r"""Plans with contributions or withdrawals, and cohorts at every start date (design 14.2b).

A plan adds the same flow at the start of every period, positive to contribute and negative to
withdraw, optionally **indexed** to the price index of the run's terms so that it keeps its
real value: the flow of period :math:`t` is :math:`c \, I_{t-1}`, with :math:`I = 1` before the
first period.

Two returns, never mixed: the engine's **time-weighted** returns (flows removed) describe the
allocation; the **money-weighted** return is the internal rate of return of the investor's own
flows, the initial value and the final value (:func:`qrlab.portfolio.xirr`, ACT/365).

A **cohort** is the same plan started at one period and held for a fixed horizon. Cohorts start
at every period whose horizon lies inside the data, so they overlap heavily: their shares and
percentiles describe the past and are not probabilities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd

from qrlab.backtest.engine import BacktestResult, Policy
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.lab.history import PERIODS_PER_YEAR, hold, label, price_index
from qrlab.metrics import max_drawdown
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.optimization.rebalancing import CostModel
from qrlab.portfolio.performance import xirr
from qrlab.simulation.plan import TaxModel

__all__ = [
    "Plan",
    "cohort_summary",
    "cohorts",
    "money_weighted",
    "period_starts",
    "plan_flows",
    "plan_records",
]

_PERCENTILES = (5, 25, 50, 75, 95)


@dataclass(frozen=True)
class Plan:
    """The flow added at the start of every period (+ in, - out) and whether it is indexed."""

    flow: float
    indexed: bool

    def __post_init__(self) -> None:
        """Validate the flow."""
        if type(self.flow) not in (int, float) or not math.isfinite(self.flow):
            raise ValidationError("the plan's flow must be a finite number")


def period_starts(periods: pd.DatetimeIndex, frequency: Frequency) -> pd.DatetimeIndex:
    """Return the date each period starts on: the end of the period before."""
    offset = pd.offsets.YearEnd(1) if frequency is Frequency.ANNUAL else pd.offsets.MonthEnd(1)
    return pd.DatetimeIndex([periods[0] - offset, *periods[:-1]])


def plan_flows(periods: pd.DatetimeIndex, plan: Plan, index: pd.Series | None) -> pd.Series:
    """Return the plan's flow for each period, indexed to ``index`` (the price index)."""
    if plan.indexed:
        if index is None:
            raise ValidationError("an indexed plan needs a price index (real terms)")
        levels = np.concatenate([[1.0], index.reindex(periods).to_numpy(dtype=np.float64)[:-1]])
    else:
        levels = np.ones(len(periods))
    return pd.Series(plan.flow * levels, index=periods, name="flow")


def money_weighted(
    result: BacktestResult,
    starts: pd.DatetimeIndex,
    *,
    index: pd.Series | None = None,
) -> float:
    """Return the money-weighted annual return of the investor's flows, NaN when undefined.

    The initial value is paid in at ``starts[0]``; each flow at the start of its period; the
    final net value is received at the last period. With ``index`` every amount is first
    divided by the price level of its date, which gives the real money-weighted return.
    """
    periods = pd.DatetimeIndex(result.net_returns.index)
    level = pd.Series(1.0, index=[starts[0]])
    if index is not None:
        level = pd.concat([level, index.reindex(periods)])
    position = {p: i for i, p in enumerate(periods)}
    amounts: list[tuple[date, Decimal]] = [
        (starts[0].date(), Decimal(repr(-float(result.net_values.iloc[0]))))
    ]
    for record in result.flows:
        day = starts[position[pd.Timestamp(record.period)]]
        real = -record.made / float(level.get(day, 1.0))
        amounts.append((day.date(), Decimal(repr(real))))
    final = float(result.net_values.iloc[-1]) / float(level.get(periods[-1], 1.0))
    amounts.append((periods[-1].date(), Decimal(repr(final))))
    try:
        return xirr(amounts).rate
    except UndefinedMetricError:
        return math.nan


def cohorts(
    returns: pd.DataFrame,
    weights: pd.Series,
    *,
    policy: Policy | None,
    costs: CostModel,
    tax: TaxModel | None,
    initial_value: Money,
    plan: Plan,
    horizon_years: int,
    frequency: Frequency,
    inflation: pd.Series | None,
) -> pd.DataFrame:
    """Run the plan from every start whose horizon lies inside ``returns``; one row each.

    Columns: ``start`` and ``end`` (period labels), ``final_value``, ``final_real_value``,
    ``paid_in_real`` (the initial value and the contributions made, in real terms),
    ``taken_out_real`` (the withdrawals received, in real terms), ``money_weighted_return``,
    ``money_weighted_real_return``, ``worst_real_drawdown`` (of the time-weighted real
    returns, before any depletion), ``depleted`` and ``depleted_on``. The real columns are
    empty without ``inflation``.
    """
    if type(horizon_years) is not int or horizon_years < 1:
        raise ValidationError("the cohort horizon must be a whole number of years >= 1")
    n = horizon_years * PERIODS_PER_YEAR[frequency]
    rows = []
    for first in range(0, len(returns) - n + 1):
        window = returns.iloc[first : first + n]
        periods = pd.DatetimeIndex(window.index)
        index = None if inflation is None else price_index(inflation, periods)
        flows = plan_flows(periods, plan, index)
        result = hold(
            window, weights, policy=policy, costs=costs, tax=tax, initial_value=initial_value,
            flows=flows,
        )  # fmt: skip
        starts = period_starts(periods, frequency)
        rows.append(_cohort_row(result, starts, periods, index, frequency))
    columns = ["start", "end", "final_value", "final_real_value", "paid_in_real",
               "taken_out_real", "money_weighted_return", "money_weighted_real_return",
               "worst_real_drawdown", "depleted", "depleted_on"]  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


def _cohort_row(
    result: BacktestResult,
    starts: pd.DatetimeIndex,
    periods: pd.DatetimeIndex,
    index: pd.Series | None,
    frequency: Frequency,
) -> dict[str, object]:
    level = {starts[0]: 1.0}
    if index is not None:
        level.update(
            zip(
                pd.DatetimeIndex(index.index),
                index.to_numpy(dtype=np.float64).tolist(),
                strict=True,
            )
        )
    position = {p: i for i, p in enumerate(periods)}
    paid_in = float(result.net_values.iloc[0])
    taken_out = 0.0
    for record in result.flows:
        deflate = level.get(starts[position[pd.Timestamp(record.period)]], math.nan)
        if record.made > 0:
            paid_in += record.made / deflate
        else:
            taken_out += -record.made / deflate
    twr = result.net_returns.dropna()
    if index is not None:
        twr = (1.0 + twr) / (1.0 + index.pct_change().fillna(index.iloc[0] - 1.0)) - 1.0
        twr = twr.dropna()
    final = float(result.net_values.iloc[-1])
    real = index is not None
    return {
        "start": label(starts[0], frequency),
        "end": label(periods[-1], frequency),
        "final_value": final,
        "final_real_value": final / float(index.iloc[-1]) if real else math.nan,  # type: ignore[union-attr]
        "paid_in_real": paid_in if real else math.nan,
        "taken_out_real": taken_out if real else math.nan,
        "money_weighted_return": money_weighted(result, starts),
        "money_weighted_real_return": money_weighted(result, starts, index=index)
        if real
        else math.nan,
        "worst_real_drawdown": max_drawdown(twr) if real and len(twr) else math.nan,
        "depleted": result.depleted is not None,
        "depleted_on": ""
        if result.depleted is None
        else label(pd.Timestamp(result.depleted), frequency),
    }


def cohort_summary(table: pd.DataFrame, *, real: bool) -> pd.DataFrame:
    """Summarise the cohorts: their number, percentiles of the final value, worst and best start.

    The final value is real when ``real``. ``share_depleted`` is the share of cohorts that ran
    out; ``share_lost`` the share whose final value plus the withdrawals received is below what
    was paid in (real terms only). Cohorts overlap: a description, not a probability.
    """
    column = "final_real_value" if real else "final_value"
    values = table[column].to_numpy(dtype=np.float64)
    row: dict[str, object] = {"cohorts": len(table), "measure": column}
    if len(table) == 0:
        row["note"] = "no cohort: the horizon is longer than the data"
        return pd.DataFrame([row]).set_index("measure")
    for p in _PERCENTILES:
        row[f"p{p}"] = float(np.percentile(values, p))
    row["worst_start"] = str(table["start"].iloc[int(np.argmin(values))])
    row["best_start"] = str(table["start"].iloc[int(np.argmax(values))])
    row["share_depleted"] = float(table["depleted"].mean())
    if real:
        outcome = table["final_real_value"] + table["taken_out_real"]
        row["share_lost"] = float((outcome < table["paid_in_real"]).mean())
    row["note"] = "overlapping cohorts: a description of the past, not a probability"
    return pd.DataFrame([row]).set_index("measure")


def plan_records(result: BacktestResult, frequency: Frequency) -> pd.DataFrame:
    """Return the flows the engine made: period, asked for, made, cost and tax."""
    return pd.DataFrame(
        [
            (label(pd.Timestamp(r.period), frequency), r.requested, r.made, r.cost, r.tax)
            for r in result.flows
        ],
        columns=["period", "requested", "made", "cost", "tax"],
    )
