r"""Several strategies through the same months, side by side (step 22.10b).

:func:`run_strategy` turns a :class:`Strategy` (a rule of :mod:`qrlab.lab.strategies` and when
it trades) into a backtest with the run's common :class:`Terms`. Everything is monthly.

**One window for all.** A decision after :math:`d` months trades at the close of month
:math:`d + L` (execution lag :math:`L \ge 1`). :func:`opening` is the first month in which every
strategy has the history its rule needs and its lag behind it. Every ledger opens there,
already holding its first decision, and decides again every ``every`` months. The first
purchase is not charged.

**Figures.** Returns are time-weighted and net unless a column says gross. The Sharpe ratio is
the mean over the standard deviation (``ddof=1``) of the returns in excess of the risk-free
block, times :math:`\sqrt{12}`; without one, of the returns themselves. A yearly fee :math:`F`
leaves the net ledger as :math:`1-(1-F)^{1/12}` a month. ``value_if_sold`` is the final value
less the cost and the capital-gains tax of selling everything, without loss offsets.

**Many looks at the same history.** Every run is a trial: :func:`deflated` compares the best
Sharpe ratio with the one expected from the luckiest of that many trials (Bailey and Lopez de
Prado 2014), counting correlated trials as independent, which is the cautious side. A grid can
also be judged on months its best cell was not chosen on (:func:`choice_after`).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import date

import numpy as np
import pandas as pd

from qrlab.backtest import BacktestResult, Financing, TradeOnSignal, run_backtest_targets
from qrlab.backtest.engine import Policy
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.lab.plans import Plan, money_weighted, period_starts, plan_flows
from qrlab.lab.strategies import Estimated, Estimation, FixedWeights, Limits, Rule, targets
from qrlab.metrics import (
    annualised_geometric_return,
    annualised_volatility,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    max_drawdown,
    probabilistic_sharpe_ratio,
    sharpe_difference_hac,
    tracking_error,
)
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.optimization import CostModel, TradeLimits
from qrlab.simulation.plan import TaxModel
from qrlab.stats import Correction, adjust_pvalues

__all__ = [
    "GRID_SETTINGS",
    "HAC_LAGS",
    "MIN_MONTHS",
    "Strategy",
    "StrategyRun",
    "Terms",
    "Trial",
    "against_benchmark",
    "attempt",
    "calendar_years",
    "choice_after",
    "deflated",
    "grid_table",
    "grid_trials",
    "monthly_fee",
    "opening",
    "run_strategy",
    "sensitivity_trials",
    "sharpe",
    "subperiod_table",
    "summary_table",
]

GRID_SETTINGS = (
    "lookback",
    "skip",
    "hold",
    "target",
    "maximum",
    "shrinkage",
    "decide_every",
    "estimation_months",
)
"""The numbers a grid may change, where the strategy's rule has them."""
HAC_LAGS = 6
"""Lags of the test of the Sharpe ratio's difference: half a year of monthly returns."""
MIN_MONTHS = 12
"""The fewest months a ledger, or a part of it, is measured on."""
_YEAR = 12


@dataclass(frozen=True)
class Strategy:
    """A named rule and when it trades; ``policy`` ``None`` holds the first weights for good."""

    name: str
    rule: Rule
    policy: Policy | None

    def __post_init__(self) -> None:
        """Refuse a rule that decides and never trades."""
        if self.policy is None and not isinstance(self.rule, FixedWeights):
            raise ValidationError(
                f"strategy {self.name}: never rebalancing goes with fixed weights only"
            )


@dataclass(frozen=True)
class Terms:
    """What every strategy of a run shares."""

    every: int
    lag: int
    estimation: Estimation | None
    limits: Limits
    risk_free: str | None
    costs: CostModel
    trade_limits: TradeLimits | None
    tax: TaxModel | None
    yearly_fees: Mapping[str, float]
    initial: Money
    plan: Plan | None
    financing: Financing | None = None  # a margin account (step 22.7)


@dataclass(frozen=True)
class StrategyRun:
    """One strategy's backtest, or why it could not be run."""

    strategy: Strategy
    result: BacktestResult | None
    fallbacks: int = 0
    problem: str = ""

    @property
    def net(self) -> pd.Series:
        """The net monthly returns while the portfolio lives."""
        if self.result is None:
            return pd.Series(dtype=float)
        return self.result.net_returns.dropna()


@dataclass(frozen=True)
class Trial:
    """One changed run: what was changed, to what, and the strategy and terms to run."""

    settings: Mapping[str, float]
    strategy: Strategy
    terms: Terms


def monthly_fee(yearly: float) -> float:
    r"""Return :math:`1-(1-F)^{1/12}`: twelve of them take exactly :math:`F`."""
    if not 0.0 <= yearly < 1.0:
        raise ValidationError("a yearly fee must be in [0, 1)")
    return 1.0 - float((1.0 - yearly) ** (1.0 / _YEAR))


def opening(
    runs: Sequence[tuple[Strategy, Terms]],
    months: pd.DatetimeIndex,
    *,
    start: date | None,
    also: Sequence[tuple[Strategy, Terms]] = (),
) -> int:
    """Return after how many months of data every ledger opens.

    A run needs its rule's history and its lag. Without ``start`` the ledgers open when the
    slowest of ``runs`` and ``also`` is ready. With ``start``, the first month they earn, every
    one of ``runs`` must be ready; those in ``also`` may turn out not to be.
    """

    def ready(item: tuple[Strategy, Terms]) -> int:
        strategy, terms = item
        return strategy.rule.needs(terms.estimation) + terms.lag

    slowest = max(runs if start is not None else [*runs, *also], key=ready)
    most, name = ready(slowest), slowest[0].name
    opened = most
    if start is not None:
        opened = int(np.sum(months < pd.Timestamp(start.year, start.month, 1)))
        if opened < most:
            hint = (
                f"the first possible start is {months[most]:%Y-%m}"
                if most < len(months)
                else "the data are too short for it"
            )
            raise ValidationError(
                f"strategy {name} needs {most} months before {start:%Y-%m}, its history and the "
                f"lag, and the data have {opened}: {hint}"
            )
    left = max(len(months) - opened, 0)
    if left < MIN_MONTHS:
        raise ValidationError(
            f"{left} months are left to test after the {opened} that strategy {name} needs "
            f"first: at least {MIN_MONTHS} are needed"
        )
    return opened


def run_strategy(
    strategy: Strategy,
    returns: pd.DataFrame,
    terms: Terms,
    *,
    opened: int,
    price_index: pd.Series | None = None,
) -> StrategyRun:
    """Run one strategy; its ledger opens after ``opened`` months (:func:`opening`).

    ``price_index`` (1 before the ledger's first month) is needed by an indexed plan.
    """
    ready = strategy.rule.needs(terms.estimation) + terms.lag
    if opened < ready:
        raise ValidationError(f"it needs {ready} months before the test opens, there are {opened}")
    decided, fallbacks = targets(
        returns,
        strategy.rule,
        first=opened - terms.lag,
        every=terms.every,
        estimation=terms.estimation,
        limits=terms.limits,
        risk_free=terms.risk_free,
    )
    months = pd.DatetimeIndex(returns.index[opened:])
    fees = pd.Series(
        {c: monthly_fee(terms.yearly_fees.get(str(c), 0.0)) for c in returns.columns}, dtype=float
    )
    result = run_backtest_targets(
        returns,
        decided.iloc[:0] if strategy.policy is None else decided,
        execution_lag=terms.lag,
        policy=TradeOnSignal() if strategy.policy is None else strategy.policy,
        costs=terms.costs,
        taxes=terms.tax,
        initial_weights=decided.iloc[0],
        initial_value=terms.initial,
        long_only=terms.financing is None,
        flows=None if terms.plan is None else plan_flows(months, terms.plan, price_index),
        begin=months[0].date(),
        trade_limits=terms.trade_limits,
        ongoing_fees=fees,
        financing=terms.financing,
    )
    return StrategyRun(strategy, result, fallbacks)


def attempt(
    trial: Trial,
    returns: pd.DataFrame,
    *,
    opened: int,
    price_index: pd.Series | None = None,
) -> StrategyRun:
    """Run a trial; one that cannot be run keeps its reason and still counts."""
    try:
        return run_strategy(
            trial.strategy, returns, trial.terms, opened=opened,
            price_index=price_index,
        )  # fmt: skip
    except ValidationError as exc:
        return StrategyRun(trial.strategy, None, problem=str(exc))


def sharpe(returns: pd.Series, risk_free: pd.Series | None) -> float:
    """Return the annual Sharpe ratio, NaN when it is undefined."""
    excess = _excess(returns, risk_free)
    if len(excess) < 2:
        return math.nan
    spread = float(np.std(excess.to_numpy(), ddof=1))
    if not spread > 1e-15:
        return math.nan
    return float(excess.mean()) / spread * math.sqrt(_YEAR)


def summary_table(
    runs: Sequence[StrategyRun],
    terms: Terms,
    *,
    risk_free: pd.Series | None,
    price_index: pd.Series | None,
) -> pd.DataFrame:
    """Return one row of figures per strategy, gross and net side by side."""
    rows = {}
    for run in runs:
        result = run.result
        assert result is not None
        net, gross = run.net, result.gross_returns.dropna()
        row: dict[str, object] = {
            "sample": "out_of_sample" if isinstance(run.strategy.rule, Estimated) else "in_sample",
            "gross_return": _growth(gross),
            "net_return": _growth(net),
        }
        if price_index is not None:
            real = _deflated(net, price_index)
            row["net_real_return"] = _growth(real)
        row |= {
            "volatility": _volatility(net),
            "sharpe": sharpe(net, risk_free),
            "max_drawdown": max_drawdown(net),
            "worst_year": _worst_year(net),
            "final_value": float(result.net_values.iloc[-1]),
        }
        if price_index is not None:
            row["final_real_value"] = float(result.net_values.iloc[-1] / price_index.iloc[-1])
        row["value_if_sold"] = _if_sold(result, terms)
        if terms.plan is not None:
            starts = period_starts(pd.DatetimeIndex(result.net_returns.index), Frequency.MONTHLY)
            row["money_weighted_return"] = money_weighted(result, starts)
            row["depleted_on"] = "" if result.depleted is None else f"{result.depleted:%Y-%m}"
        years = len(result.net_returns) / _YEAR
        row |= {
            "annual_turnover": sum(e.turnover for e in result.executions) / years,
            "rebalances": sum(1 for e in result.executions if e.trades),
            "costs_paid": result.costs_paid + sum(f.cost for f in result.flows),
            "fees_paid": result.fees_paid,
            "taxes_paid": result.taxes_paid + sum(f.tax for f in result.flows),
            "fallbacks": run.fallbacks,
        }
        record = result.financing
        if record is not None:
            living = record.exposure.dropna()
            row |= {
                "mean_exposure": float(living.mean()) if len(living) else math.nan,
                "borrow_fees_paid": record.borrow_fees_paid,
                "interest_paid": record.interest_paid,
                "interest_earned": record.interest_earned,
                "margin_call": "" if record.margin_call is None else f"{record.margin_call:%Y-%m}",
                "owed": record.owed,
            }
        rows[run.strategy.name] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "strategy"
    return table


def against_benchmark(
    runs: Sequence[StrategyRun], benchmark: StrategyRun, *, risk_free: pd.Series | None
) -> pd.DataFrame:
    """Return each strategy's difference with the benchmark, net, with Holm's correction."""
    rows = {}
    base = benchmark.net
    for run in runs:
        together = pd.concat([run.net, base], axis=1, join="inner")
        own, other = together.iloc[:, 0], together.iloc[:, 1]
        row = {
            "return_difference": _growth(own) - _growth(other),
            "tracking_error": tracking_error(own, other, periods_per_year=_YEAR),
            "months_ahead": float((own > other).mean()),
            "sharpe_difference": sharpe(own, risk_free) - sharpe(other, risk_free),
            "pvalue": math.nan,
        }
        error = row["tracking_error"]
        row["information_ratio"] = (
            float((own - other).mean()) * _YEAR / error if error > 1e-12 else math.nan
        )
        if error > 1e-12 and len(own) > HAC_LAGS:
            test = sharpe_difference_hac(
                _excess(own, risk_free), _excess(other, risk_free), hac_lags=HAC_LAGS
            )
            row["pvalue"] = test.pvalue
        rows[run.strategy.name] = row
    table = pd.DataFrame.from_dict(rows, orient="index")[
        ["return_difference", "tracking_error", "information_ratio", "months_ahead",
         "sharpe_difference", "pvalue"]
    ]  # fmt: skip
    tested = table["pvalue"].dropna()
    table["adjusted_pvalue"] = math.nan
    if len(tested):
        holm = adjust_pvalues(tested, method=Correction.HOLM, alpha=0.05)
        table["adjusted_pvalue"] = holm.adjusted.reindex(table.index)
    table.index.name = "strategy"
    return table


def calendar_years(runs: Sequence[StrategyRun]) -> pd.DataFrame:
    """Return the net return of each calendar year and the months of it the test covers."""
    columns: dict[str, pd.Series] = {}
    for run in runs:
        years = pd.DatetimeIndex(run.net.index).year
        columns[run.strategy.name] = (1.0 + run.net).groupby(years).prod() - 1.0
    table = pd.DataFrame(columns)
    assert runs[0].result is not None
    everything = pd.DatetimeIndex(runs[0].result.net_returns.index)
    table.insert(0, "months", pd.Series(everything.year).value_counts().reindex(table.index))
    table.index.name = "year"
    return table


def subperiod_table(
    runs: Sequence[StrategyRun], parts: int, *, risk_free: pd.Series | None
) -> pd.DataFrame:
    """Return every strategy's figures in ``parts`` equal stretches, the first ones longer."""
    assert runs[0].result is not None
    months = pd.DatetimeIndex(runs[0].result.net_returns.index)
    if len(months) // parts < MIN_MONTHS:
        raise ValidationError(
            f"{parts} sub-periods of {len(months)} months are shorter than {MIN_MONTHS} months"
        )
    rows = []
    for number, stretch in enumerate(np.array_split(np.arange(len(months)), parts), start=1):
        window = months[stretch]
        for run in runs:
            net = run.net.reindex(window).dropna()
            alive = len(net) >= 2
            rows.append(
                {
                    "part": number,
                    "from": f"{window[0]:%Y-%m}",
                    "to": f"{window[-1]:%Y-%m}",
                    "strategy": run.strategy.name,
                    "net_return": _growth(net) if alive else math.nan,
                    "volatility": _volatility(net) if alive else math.nan,
                    "sharpe": sharpe(net, risk_free),
                    "max_drawdown": max_drawdown(net) if alive else math.nan,
                }
            )
    return pd.DataFrame(rows).set_index("part")


# --- trials


def _numbers(strategy: Strategy, terms: Terms) -> dict[str, float]:
    """Return the numbers of a strategy that a grid or a sensitivity may change."""
    out: dict[str, float] = {}
    for item in fields(strategy.rule):
        value = getattr(strategy.rule, item.name)
        if item.name in GRID_SETTINGS and value is not None:
            out[item.name] = value
    if isinstance(strategy.rule, Estimated):
        assert terms.estimation is not None
        out["estimation_months"] = terms.estimation.months
    if strategy.policy is not None:
        out["decide_every"] = terms.every
    return out


def _changed(
    strategy: Strategy, terms: Terms, settings: Mapping[str, float]
) -> tuple[Strategy, Terms]:
    base = _numbers(strategy, terms)
    unknown = sorted(set(settings) - set(base))
    if unknown:
        raise ValidationError(
            f"strategy {strategy.name} has no setting {unknown}; it has {sorted(base)}"
        )
    rule: dict[str, float] = {}
    for name, value in settings.items():
        whole = type(base[name]) is int
        if whole and value != int(value):
            raise ValidationError(f"{name} takes whole numbers, got {value}")
        number = int(value) if whole else float(value)
        if name == "decide_every":
            if number < 1:
                raise ValidationError("decide_every must be at least 1")
            terms = replace(terms, every=int(number))
        elif name == "estimation_months":
            assert terms.estimation is not None
            terms = replace(terms, estimation=replace(terms.estimation, months=int(number)))
        else:
            rule[name] = number
    return replace(strategy, rule=replace(strategy.rule, **rule)), terms  # type: ignore[arg-type]


def grid_trials(
    strategy: Strategy, terms: Terms, values: Mapping[str, Sequence[float]]
) -> list[Trial]:
    """Return one trial per combination of ``values``, in the order they are listed.

    A combination the rule refuses (``skip`` not shorter than ``lookback``) is refused here:
    it would not be a strategy.
    """
    names = list(values)
    out = []
    for cell in itertools.product(*(values[n] for n in names)):
        settings = dict(zip(names, cell, strict=True))
        changed, own = _changed(strategy, terms, settings)
        out.append(Trial(settings, changed, own))
    return out


def sensitivity_trials(
    strategy: Strategy, terms: Terms, factors: Sequence[float]
) -> list[tuple[str, float, Trial]]:
    """Return (setting, value, trial) with one number at a time multiplied by each factor.

    Whole numbers are rounded to the nearest, halves up. A value the rule cannot take, or equal
    to the present one, is left out. Then the costs are multiplied by each factor, and the lag
    is one month longer.
    """
    out: list[tuple[str, float, Trial]] = []
    for name, base in _numbers(strategy, terms).items():
        seen = {base}
        for factor in factors:
            value = float(math.floor(base * factor + 0.5)) if type(base) is int else base * factor
            if value in seen:
                continue
            seen.add(value)
            try:
                changed, own = _changed(strategy, terms, {name: value})
            except ValidationError:
                continue
            out.append((name, value, Trial({name: value}, changed, own)))
    if strategy.policy is not None:
        costs = terms.costs
        if costs.proportional or costs.fixed or costs.by_asset:
            for factor in factors:
                by_asset = {k: v * factor for k, v in (costs.by_asset or {}).items()}
                dearer = CostModel(costs.proportional * factor, costs.fixed * factor, by_asset)
                trial = Trial({"costs": factor}, strategy, replace(terms, costs=dearer))
                out.append(("costs", factor, trial))
        slower = replace(terms, lag=terms.lag + 1)
        out.append(("execution_lag", slower.lag, Trial({}, strategy, slower)))
    return out


def grid_table(
    trials: Sequence[Trial],
    runs: Sequence[StrategyRun],
    *,
    risk_free: pd.Series | None,
    until: date | None,
) -> pd.DataFrame:
    """Return one row per cell: its settings, its net figures and why it failed, if it did.

    With ``until``, the Sharpe ratio is also given up to that month and after it.
    """
    rows = []
    for trial, run in zip(trials, runs, strict=True):
        net = run.net
        ran = run.result is not None
        row: dict[str, object] = dict(trial.settings)
        row |= {
            "net_return": _growth(net) if ran else math.nan,
            "volatility": _volatility(net) if ran else math.nan,
            "sharpe": sharpe(net, risk_free),
            "max_drawdown": max_drawdown(net) if ran else math.nan,
        }
        if until is not None:
            before, after = _split(net, until)
            row |= {
                "sharpe_before": sharpe(before, risk_free),
                "sharpe_after": sharpe(after, risk_free),
            }
        row["problem"] = run.problem
        rows.append(row)
    table = pd.DataFrame(rows)
    table.index = pd.RangeIndex(1, len(table) + 1, name="cell")
    return table


def choice_after(table: pd.DataFrame) -> dict[str, float] | None:
    """Return the cell that was best before the date and how it did after it.

    ``cell``, ``sharpe_before``, ``sharpe_after``, the cells' ``median_after``, the chosen
    cell's ``rank_after`` (1 is best) and the number of ``cells`` ranked. ``None`` when no cell
    has both Sharpe ratios.
    """
    usable = table.dropna(subset=["sharpe_before", "sharpe_after"])
    if usable.empty:
        return None
    before = usable["sharpe_before"].to_numpy(dtype=np.float64)
    after = usable["sharpe_after"].to_numpy(dtype=np.float64)
    best = int(np.argmax(before))  # the first of equal cells
    return {
        "cell": float(usable.index.to_numpy()[best]),
        "sharpe_before": float(before[best]),
        "sharpe_after": float(after[best]),
        "median_after": float(np.median(after)),
        "rank_after": float((after > after[best]).sum() + 1),
        "cells": float(len(usable)),
    }


def deflated(
    returns: pd.Series,
    *,
    risk_free: pd.Series | None,
    trial_sharpes: Sequence[float],
    trials: int,
) -> dict[str, float]:
    r"""Return the Sharpe ratio, the trials, the bar luck sets and the deflated probability.

    ``trial_sharpes`` are annual, one per run that has one; ``trials`` counts every run, failed
    and earlier ones included. With a single trial the bar is 0 and the probability is the
    probabilistic Sharpe ratio's.
    """
    monthly = np.array([v for v in trial_sharpes if math.isfinite(v)]) / math.sqrt(_YEAR)
    excess = _excess(returns, risk_free)
    out = {
        "sharpe": sharpe(returns, risk_free),
        "trials": float(trials),
        "sharpe_by_luck": math.nan,
        "probability": math.nan,
    }
    try:
        if trials < 2:
            out["sharpe_by_luck"] = 0.0
            out["probability"] = probabilistic_sharpe_ratio(excess, benchmark=0.0).probability
        elif len(monthly) >= 2:
            variance = float(np.var(monthly, ddof=1))
            bar = expected_max_sharpe(n_trials=trials, variance=variance)
            out["sharpe_by_luck"] = bar * math.sqrt(_YEAR)
            out["probability"] = deflated_sharpe_ratio(
                excess, n_trials=trials, trial_sharpes=None, variance=variance
            ).probability
    except UndefinedMetricError:
        pass
    return out


def _split(returns: pd.Series, until: date) -> tuple[pd.Series, pd.Series]:
    months = pd.DatetimeIndex(returns.index)
    before = months <= pd.Timestamp(until.year, until.month, 1) + pd.offsets.MonthEnd(0)
    return returns[before], returns[~before]


def _excess(returns: pd.Series, risk_free: pd.Series | None) -> pd.Series:
    if risk_free is None:
        return returns
    return returns - risk_free.reindex(returns.index)


def _growth(returns: pd.Series) -> float:
    return annualised_geometric_return(returns, periods_per_year=_YEAR)


def _volatility(returns: pd.Series) -> float:
    return annualised_volatility(returns, periods_per_year=_YEAR)


def _worst_year(returns: pd.Series) -> float:
    """Return the worst return over twelve months in a row, NaN with fewer."""
    if len(returns) < _YEAR:
        return math.nan
    wealth = np.concatenate([[1.0], np.cumprod(1.0 + returns.to_numpy(dtype=np.float64))])
    return float((wealth[_YEAR:] / wealth[:-_YEAR]).min()) - 1.0


def _deflated(returns: pd.Series, price_index: pd.Series) -> pd.Series:
    levels = price_index.to_numpy(dtype=np.float64)
    inflation = pd.Series(levels / np.concatenate([[1.0], levels[:-1]]), index=price_index.index)
    return (1.0 + returns) / inflation.reindex(returns.index) - 1.0


def _if_sold(result: BacktestResult, terms: Terms) -> float:
    """Return the final value less the cost and tax of closing every position, long or short."""
    value = float(result.net_values.iloc[-1])
    if result.depleted is not None or value <= 0.0:
        return 0.0
    holdings = result.weights.iloc[-1].to_numpy(dtype=np.float64) * value
    gains = np.clip(holdings - result.final_basis.to_numpy(dtype=np.float64), 0.0, None)
    tax = 0.0 if terms.tax is None else terms.tax.capital_gains_rate * float(gains.sum())
    rates = terms.costs.rates([str(c) for c in result.weights.columns])
    traded = np.abs(holdings)
    cost = (
        terms.costs.proportional * float(traded.sum()) if rates is None else float(rates @ traded)
    )
    return value - tax - cost - terms.costs.fixed * int((holdings != 0.0).sum())
