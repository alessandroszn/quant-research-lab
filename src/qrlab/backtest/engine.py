r"""The backtest engine: signals -> targets -> trades (policy, lag) -> drifting weights -> returns.

**Timing.** :math:`r_t` runs from the close of :math:`t-1` to the close of :math:`t`. A
decision at the close of :math:`t` sees only returns up to :math:`t`. With ``execution_lag``
:math:`L \ge 1` (required; 0 is refused) the trade executes at the close of :math:`t+L`, so new
weights earn :math:`r_{t+L+1}` onward. A decision whose execution falls after the last period
is recorded as not executed.

**Strategy API (default).** ``strategy(history)`` receives a fresh copy of the returns
truncated at :math:`t`, so it cannot index the future; it returns target weights or ``None``
(keep the previous target). A closure that captured the full frame before the run can still
leak: that cannot be enforced, only documented. Precomputed targets indexed by decision date
use :func:`run_backtest_targets`, with the same lag, and the result records that they were
precomputed.

**Each period.** Holdings grow with their returns (weights drift). A target due for execution
becomes the current target. The rebalancing policy (4.2, or :class:`TradeOnSignal`) decides
whether and to what to trade, judged on the net portfolio and applied to both ledgers. Costs
(:class:`~qrlab.optimization.CostModel`) and capital-gains tax on realised gains (average cost
basis per asset; :class:`~qrlab.simulation.TaxModel`, wealth tax ignored) are paid pro rata from
the net ledger after the trade. The gross ledger has neither.

**Cash flows** (14.2b, :func:`run_backtest_targets` only, optional). A flow labelled with
period :math:`t` happens at the start of that period, before its return. A contribution buys
at the current target weights; a withdrawal sells pro rata of the holdings, so its realised
gains are taxed. Both pay the proportional cost (no fixed fee), from the net ledger. A
withdrawal at least as large as the value empties the portfolio: it is **depleted**, the
investor receives what is left after tax and cost, and later flows are not made. The gross
ledger, which pays no costs or taxes, keeps its own flows and rebalancing until it runs out
too, so the two stay comparable. With flows,
the returns are **time-weighted**: :math:`r_t = V_t / (V_{t-1} + c_t) - 1`, empty after
depletion. Without flows nothing changes.

**Optional settings** (step 22.10b, :func:`run_backtest_targets` only). Without them nothing
changes:

- ``begin``: the ledgers open at the close of the period before it, holding the initial
  weights. Earlier returns are not earned; a target decided before ``begin`` still trades when
  its execution falls inside the ledger;
- ``trade_limits``: a cap on each trade and a smallest move per asset
  (:class:`~qrlab.optimization.TradeLimits`), judged on the net portfolio like the policy;
- ``ongoing_fees``: per asset, the fraction of the holding that leaves the net ledger at the
  end of every period, after its return;
- a :class:`~qrlab.optimization.CostModel` may give named assets their own rate.

**A margin account** (step 22.7, ``financing``, :func:`run_backtest_targets` only; design note
``docs/design/22.7-short-positions.md``). The weights may be negative (shorts) and add up to
anything: what they leave out, :math:`1-\sum w_i`, is the account's cash. Each period, in order:
the cash earns the cash block's return less ``credit_spread / periods_per_year`` when it is
positive, or pays it plus ``debit_spread / periods_per_year`` when it is negative; the positions
earn their returns; each short pays ``fee / periods_per_year`` of its value at the start of the
period, out of the cash; ongoing fees are charged on longs only; then the margin is checked.
With exposure :math:`E=\sum|h_i|` and equity :math:`V`, :math:`V < m E` (``maintenance_margin``)
closes every position at that close, with its costs and taxes, and the rest stays in cash to the
end; an equity that is zero or less after closing wipes the account out: its value is 0 from
then on and ``owed`` records the debt. Otherwise the policy judges the block weights
:math:`h_i/V` (a threshold's band edge leaves the residual to the cash) and a trade's costs and
taxes are paid pro rata from the whole account, cash included, as without financing. Every
target's gross exposure :math:`\sum|w_i|` must be at most ``1 / initial_margin``. The gross
ledger earns and pays the cash block's return with no spread and pays no fee, cost or tax; its
margin is checked on its own. Cash flows and trade limits are refused with a margin account.
Without ``financing`` nothing changes.

**Shorts and taxes.** The average cost basis of a short is the (negative) value it was opened at:
closing a share :math:`s` of a position :math:`h` with basis :math:`B` realises
:math:`s(h-B)`, as for a long. A trade that turns a long into a short (or back) closes the whole
position and opens the rest with a new basis.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.core.series import NanPolicy, validate_frame
from qrlab.optimization.rebalancing import (
    _MIN_TRADE,
    CalendarPolicy,
    CostModel,
    ThresholdPolicy,
    TradeLimits,
)
from qrlab.simulation.losses import LossBalance, fund_mask, realised_tax
from qrlab.simulation.plan import TaxModel

__all__ = [
    "BacktestResult",
    "Execution",
    "Financing",
    "FinancingRecord",
    "FlowRecord",
    "Strategy",
    "TradeOnSignal",
    "run_backtest",
    "run_backtest_targets",
]

Strategy = Callable[[pd.DataFrame], pd.Series | None]
"""Maps the returns up to the decision date to target weights, or ``None`` to keep them."""


@dataclass(frozen=True)
class TradeOnSignal:
    """Trade to each new target on its execution date, and never in between."""

    def describe(self) -> str:
        """Return a short description."""
        return "trade on each new signal"


Policy = TradeOnSignal | CalendarPolicy | ThresholdPolicy


@dataclass(frozen=True)
class Execution:
    """One executed trade, as seen in the net ledger."""

    executed: date
    decided: date | None
    turnover: float
    traded: float
    cost: float
    tax: float
    trades: int
    margin_call: bool = False  # the trade that closed everything on a margin call (22.7)


@dataclass(frozen=True)
class Financing:
    """A margin account (step 22.7): the cash's rate, the borrowing fees and the margins.

    ``cash_returns`` holds the cash block's simple return per period, on the returns' dates;
    the spreads and fees are yearly rates, split evenly over ``periods_per_year``;
    ``borrow_fees`` gives every asset its fee (0 for one never shorted).
    """

    cash_returns: pd.Series
    credit_spread: float
    debit_spread: float
    borrow_fees: pd.Series
    initial_margin: float
    maintenance_margin: float
    periods_per_year: int

    def __post_init__(self) -> None:
        """Validate the rates and margins."""
        for name in ("credit_spread", "debit_spread"):
            value = getattr(self, name)
            if not (isinstance(value, int | float) and math.isfinite(value) and 0 <= value < 1):
                raise ValidationError(f"{name} must be a yearly rate in [0, 1), got {value}")
        if not len(self.borrow_fees):
            raise ValidationError("borrow fees must be a non-empty Series, per asset")
        fees = self.borrow_fees.to_numpy(dtype=np.float64)
        if not (np.isfinite(fees).all() and (fees >= 0).all() and (fees < 1).all()):
            raise ValidationError("borrow fees must be yearly rates in [0, 1)")
        initial, maintenance = self.initial_margin, self.maintenance_margin
        if type(initial) not in (int, float) or not 0 < initial <= 1:
            raise ValidationError(f"initial_margin must be in (0, 1], got {initial}")
        if type(maintenance) not in (int, float) or not 0 < maintenance <= initial:
            raise ValidationError(
                f"maintenance_margin must be in (0, initial_margin], got {maintenance}"
            )
        if type(self.periods_per_year) is not int or self.periods_per_year < 1:
            raise ValidationError("periods_per_year must be a positive int")
        if not isinstance(self.cash_returns.index, pd.DatetimeIndex):
            raise ValidationError("cash_returns must be a Series on dates")

    @property
    def most_exposure(self) -> float:
        """The largest gross exposure a target may have: ``1 / initial_margin``."""
        return 1.0 / self.initial_margin


@dataclass(frozen=True)
class FinancingRecord:
    """What a margin account did (net ledger, currency units), and when its margin was called."""

    borrow_fees_paid: float
    interest_paid: float
    interest_earned: float
    margin_call: date | None
    gross_margin_call: date | None
    wiped_out: bool
    owed: float  # what the investor owes after a wipe-out, costs and taxes of closing included
    exposure: pd.Series  # net gross exposure sum |h| / V at each close (NaN once wiped out)
    cash: pd.Series  # the net account's cash weight at each close


@dataclass(frozen=True)
class FlowRecord:
    """One cash flow of the net ledger: asked for, made (signed, + in, - out), cost and tax."""

    period: date
    requested: float
    made: float
    cost: float
    tax: float


@dataclass(frozen=True)
class BacktestResult:
    """Gross and net paths of one backtest, with its trades and settings."""

    gross_values: pd.Series
    net_values: pd.Series
    gross_returns: pd.Series
    net_returns: pd.Series
    weights: pd.DataFrame
    executions: tuple[Execution, ...]
    not_executed: tuple[date, ...]
    settings: dict[str, str | float]
    currency: str
    final_basis: pd.Series  # net-ledger cost basis per asset at the end (average cost)
    flows: tuple[FlowRecord, ...] = ()
    depleted: date | None = None  # the period whose withdrawal emptied the net ledger
    fees_paid: float = 0.0  # ongoing fees of the net ledger (currency units)
    financing: FinancingRecord | None = None  # the margin account, when there is one (22.7)

    @property
    def costs_paid(self) -> float:
        """Total transaction costs (net ledger, currency units)."""
        return float(sum(e.cost for e in self.executions))

    @property
    def taxes_paid(self) -> float:
        """Total capital-gains tax (net ledger, currency units)."""
        return float(sum(e.tax for e in self.executions))


def run_backtest(
    returns: pd.DataFrame,
    strategy: Strategy,
    *,
    decide_every: int,
    execution_lag: int,
    policy: Policy,
    costs: CostModel,
    taxes: TaxModel | None,
    initial_weights: pd.Series,
    initial_value: Money,
    long_only: bool,
) -> BacktestResult:
    """Run ``strategy`` on ``returns``; it decides every ``decide_every`` periods."""
    frame = _returns(returns)
    _positive("decide_every", decide_every)
    targets: dict[int, pd.Series] = {}
    for t in range(1, len(frame) + 1):
        if t % decide_every:
            continue
        decision = strategy(frame.iloc[:t].copy())
        if decision is not None:
            targets[t] = _weights(
                decision, frame.columns, long_only, f"decision {frame.index[t - 1].date()}"
            )
    settings: dict[str, str | float] = {"targets": "strategy", "decide_every": float(decide_every)}
    return _run(
        frame,
        targets,
        execution_lag,
        policy,
        costs,
        taxes,
        initial_weights,
        initial_value,
        long_only,
        settings,
    )


def run_backtest_targets(
    returns: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    execution_lag: int,
    policy: Policy,
    costs: CostModel,
    taxes: TaxModel | None,
    initial_weights: pd.Series,
    initial_value: Money,
    long_only: bool,
    flows: pd.Series | None = None,
    begin: date | None = None,
    trade_limits: TradeLimits | None = None,
    ongoing_fees: pd.Series | None = None,
    financing: Financing | None = None,
) -> BacktestResult:
    """Run precomputed target weights, indexed by the date each was decided.

    ``flows`` (optional, 14.2b): cash flows by period date, positive in and negative out,
    made at the start of their period. ``begin``, ``trade_limits`` and ``ongoing_fees``
    (optional, 22.10b), and ``financing`` (optional, 22.7): see the module note.
    """
    frame = _returns(returns)
    opened = _opening(frame.index, begin)
    if not isinstance(targets.index, pd.DatetimeIndex) or not targets.index.isin(frame.index).all():
        raise ValidationError("target dates must be dates of the returns index")
    found = frame.index.get_indexer(targets.index)
    positions = {d: int(i) + 1 for d, i in zip(targets.index, found, strict=True)}
    settings: dict[str, str | float] = {"targets": "precomputed"}
    if financing is not None:
        if flows is not None:
            raise ValidationError("cash flows are not modelled with a margin account")
        if trade_limits is not None:
            raise ValidationError("trade limits are not modelled with a margin account")
        signed = {
            positions[d]: _signed_weights(
                targets.loc[d], frame.columns, long_only, financing, f"target {d.date()}"
            )
            for d in targets.index
        }
        return _run_financed(
            frame, signed, execution_lag, policy, costs, taxes, initial_weights, initial_value,
            long_only, settings, financing, opened,
            None if ongoing_fees is None else _fee_array(ongoing_fees, frame.columns),
        )  # fmt: skip
    decided = {
        positions[d]: _weights(targets.loc[d], frame.columns, long_only, f"target {d.date()}")
        for d in targets.index
    }
    return _run(
        frame,
        decided,
        execution_lag,
        policy,
        costs,
        taxes,
        initial_weights,
        initial_value,
        long_only,
        settings,
        None if flows is None else _flow_array(flows, frame.index[opened:]),
        opened,
        trade_limits,
        None if ongoing_fees is None else _fee_array(ongoing_fees, frame.columns),
    )


def _run(
    frame: pd.DataFrame,
    decisions: dict[int, pd.Series],
    lag: int,
    policy: Policy,
    costs: CostModel,
    taxes: TaxModel | None,
    initial_weights: pd.Series,
    initial_value: Money,
    long_only: bool,
    settings: dict[str, str | float],
    flow_values: np.ndarray | None = None,
    opened: int = 0,
    limits: TradeLimits | None = None,
    fees: np.ndarray | None = None,
) -> BacktestResult:
    if type(lag) is not int or lag < 1:
        raise ValidationError(
            "execution_lag must be an int >= 1 (trading on the signal's close leaks)"
        )
    if not isinstance(policy, TradeOnSignal | CalendarPolicy | ThresholdPolicy):
        raise ValidationError("policy must be TradeOnSignal, CalendarPolicy or ThresholdPolicy")
    value = float(initial_value.amount)
    if not (math.isfinite(value) and value > 0):
        raise ValidationError("initial_value must be positive")
    assets = frame.columns
    whole = frame.index
    frame = frame.iloc[opened:]
    rates = costs.rates([str(a) for a in assets])
    w0 = _weights(initial_weights, assets, long_only, "initial weights").to_numpy()
    rate = 0.0 if taxes is None else taxes.capital_gains_rate
    losses = None
    if taxes is not None and taxes.losses is not None:
        first_year = int(frame.index[0].year)
        losses = (
            fund_mask(taxes.losses, [str(a) for a in assets]),
            LossBalance(
                paths=1,
                years=int(frame.index[-1].year) - first_year + 1,
                carry_years=taxes.losses.carry_years,
            ),
            first_year,
        )
    gross = w0 * value
    net = w0 * value
    basis = net.copy()
    target = pd.Series(w0, index=assets)
    pending: dict[int, tuple[pd.Series, int]] = {}
    not_executed = []
    for when, weights in decisions.items():  # ``when`` counts from the data's first period
        if when + lag > len(whole):
            not_executed.append(whole[when - 1].date())
        elif when + lag > opened:
            pending[when + lag - opened] = (weights, when)
    values_gross, values_net, realised = [], [], []
    executions: list[Execution] = []
    records: list[FlowRecord] = []
    starts_gross: list[float] = []
    starts_net: list[float] = []
    depleted: date | None = None
    fees_paid = 0.0
    r = frame.to_numpy()
    for t in range(1, len(frame) + 1):
        if flow_values is not None:
            amount = float(flow_values[t - 1])
            if amount != 0.0 and gross.sum() > 0.0:
                gross = _flow_gross(gross, amount, target.to_numpy(dtype=np.float64))
            # The period starts with V(t-1) + c(t): a flow's cost and tax count against the
            # period's return, as every other cost does.
            begin = float(net.sum()) + amount if depleted is None else 0.0
            if amount != 0.0 and depleted is None:
                year = int(frame.index[t - 1].year)
                net, basis, record, empty = _flow_net(
                    net, basis, amount, target.to_numpy(dtype=np.float64), costs, rate,
                    losses, year, frame.index[t - 1].date(), rates,
                )  # fmt: skip
                records.append(record)
                if empty:
                    depleted = frame.index[t - 1].date()
                    begin = 0.0
            starts_gross.append(float(gross.sum()))
            starts_net.append(begin)
        gross *= 1.0 + r[t - 1]
        net *= 1.0 + r[t - 1]
        if fees is not None:
            charged = np.clip(net, 0.0, None) * fees  # a short neither pays nor earns them
            net = net - charged
            fees_paid += float(charged.sum())
        new_signal = t in pending
        decided_at: int | None = None
        if new_signal:
            target, decided_at = pending[t]
        if depleted is not None:
            gross = _gross_alone(gross, policy, t, target, assets)
            values_gross.append(float(gross.sum()))
            values_net.append(0.0)
            realised.append(np.full(len(assets), np.nan))
            continue
        current = pd.Series(net / net.sum(), index=assets)
        if isinstance(policy, TradeOnSignal):
            due, destination = new_signal, target
        else:
            due = policy.due(t, current, target)
            destination = policy.destination(current, target) if due else target
        if due and limits is not None:
            reached = limits.apply(current, destination.reindex(assets))
            due = bool((reached != current).any()) or destination.reindex(assets).equals(current)
            destination = reached
        if due:
            d = destination.reindex(assets).to_numpy(dtype=np.float64)
            gross = d * gross.sum()
            year = int(frame.index[t - 1].year)
            (turnover, traded, cost, tax, count), net, basis = _trade_net(
                net, basis, d, costs, rate, losses, year, rates
            )
            executions.append(
                Execution(
                    executed=frame.index[t - 1].date(),
                    decided=None if decided_at is None else whole[decided_at - 1].date(),
                    turnover=turnover,
                    traded=traded,
                    cost=cost,
                    tax=tax,
                    trades=count,
                )
            )
        values_gross.append(float(gross.sum()))
        values_net.append(float(net.sum()))
        realised.append(net / net.sum())
    index = frame.index
    if opened:
        start = whole[opened - 1]
    elif len(index) > 1:
        start = index[0] - (index[1] - index[0])
    else:
        start = index[0] - pd.Timedelta(days=1)
    gross_values = pd.Series([value, *values_gross], index=[start, *index], name="gross")
    net_values = pd.Series([value, *values_net], index=[start, *index], name="net")
    if flow_values is None:
        gross_returns = gross_values.pct_change().iloc[1:].rename("gross")
        net_returns = net_values.pct_change().iloc[1:].rename("net")
    else:
        gross_returns = _time_weighted(values_gross, starts_gross, index, "gross")
        net_returns = _time_weighted(values_net, starts_net, index, "net")
    settings.update(
        {
            "execution_lag": float(lag),
            "policy": _describe(policy),
            "proportional_cost": costs.proportional,
            "fixed_cost": costs.fixed,
            "capital_gains_tax": rate,
        }
    )
    return BacktestResult(
        gross_values=gross_values,
        net_values=net_values,
        gross_returns=gross_returns,
        net_returns=net_returns,
        weights=pd.DataFrame(realised, index=index, columns=assets),
        executions=tuple(executions),
        not_executed=tuple(not_executed),
        settings=settings,
        currency=initial_value.currency.code,
        final_basis=pd.Series(basis, index=assets, name="basis"),
        flows=tuple(records),
        depleted=depleted,
        fees_paid=fees_paid,
    )


def _run_financed(
    frame: pd.DataFrame,
    decisions: dict[int, pd.Series],
    lag: int,
    policy: Policy,
    costs: CostModel,
    taxes: TaxModel | None,
    initial_weights: pd.Series,
    initial_value: Money,
    long_only: bool,
    settings: dict[str, str | float],
    financing: Financing,
    opened: int,
    fees: np.ndarray | None,
) -> BacktestResult:
    """Run a margin account (step 22.7, module note): signed positions and one cash balance."""
    if type(lag) is not int or lag < 1:
        raise ValidationError(
            "execution_lag must be an int >= 1 (trading on the signal's close leaks)"
        )
    if not isinstance(policy, TradeOnSignal | CalendarPolicy | ThresholdPolicy):
        raise ValidationError("policy must be TradeOnSignal, CalendarPolicy or ThresholdPolicy")
    value = float(initial_value.amount)
    if not (math.isfinite(value) and value > 0):
        raise ValidationError("initial_value must be positive")
    assets = frame.columns
    whole = frame.index
    frame = frame.iloc[opened:]
    cash_returns = _cash_returns(financing, frame.index)
    borrow = _borrow_array(financing, assets) / financing.periods_per_year
    ppy = financing.periods_per_year
    credit, debit = financing.credit_spread / ppy, financing.debit_spread / ppy
    mm = financing.maintenance_margin
    rates = costs.rates([str(a) for a in assets])
    w0 = _signed_weights(initial_weights, assets, long_only, financing, "initial weights")
    target = w0.to_numpy(dtype=np.float64)
    rate = 0.0 if taxes is None else taxes.capital_gains_rate
    losses = None
    if taxes is not None and taxes.losses is not None:
        first_year = int(frame.index[0].year)
        losses = (
            fund_mask(taxes.losses, [str(a) for a in assets]),
            LossBalance(
                paths=1,
                years=int(frame.index[-1].year) - first_year + 1,
                carry_years=taxes.losses.carry_years,
            ),
            first_year,
        )
    net = target * value
    cash = value * (1.0 - float(target.sum()))
    basis = net.copy()
    gross = net.copy()
    gross_cash = cash
    pending: dict[int, tuple[np.ndarray, int]] = {}
    not_executed = []
    for when, weights in decisions.items():
        if when + lag > len(whole):
            not_executed.append(whole[when - 1].date())
        elif when + lag > opened:
            pending[when + lag - opened] = (weights.to_numpy(dtype=np.float64), when)
    state, gross_state = "open", "open"
    margin_call: date | None = None
    gross_call: date | None = None
    owed = 0.0
    fees_paid = borrow_paid = interest_paid = interest_earned = 0.0
    values_gross, values_net, realised, exposure, cash_weights = [], [], [], [], []
    executions: list[Execution] = []
    r = frame.to_numpy()
    for t in range(1, len(frame) + 1):
        day = frame.index[t - 1].date()
        base = float(cash_returns[t - 1])
        new_signal = t in pending
        decided_at: int | None = None
        if new_signal:
            target, decided_at = pending[t]
        # the gross ledger grows: the cash block's rate, no spread, no fee, no cost, no tax
        if gross_state != "wiped":
            gross_cash *= 1.0 + base
            gross = gross * (1.0 + r[t - 1])
            gross_value = float(gross.sum()) + gross_cash
            if gross_state == "open" and gross_value < mm * float(np.abs(gross).sum()):
                gross_call, gross_state = day, "called"
                gross, gross_cash = np.zeros_like(gross), max(gross_value, 0.0)
                if gross_value <= 0.0:
                    gross_state = "wiped"
        traded_now: np.ndarray | None = None
        if state == "wiped":
            values_net.append(0.0)
            realised.append(np.full(len(assets), np.nan))
            exposure.append(np.nan)
            cash_weights.append(np.nan)
        elif state == "called":
            change = cash * (base - credit)
            interest_earned += change
            cash += change
            values_net.append(cash)
            realised.append(np.zeros(len(assets)))
            exposure.append(0.0)
            cash_weights.append(1.0)
        else:
            change = cash * (base + (-credit if cash >= 0.0 else debit))
            if cash >= 0.0:
                interest_earned += change
            else:
                interest_paid -= change
            cash += change
            shorts = np.clip(-net, 0.0, None)
            net = net * (1.0 + r[t - 1])
            fee = float(borrow @ shorts)
            cash -= fee
            borrow_paid += fee
            if fees is not None:
                charged = np.clip(net, 0.0, None) * fees
                net = net - charged
                fees_paid += float(charged.sum())
            equity = float(net.sum()) + cash
            if equity < mm * float(np.abs(net).sum()):
                (cost, tax, count, traded) = _closing(net, basis, costs, rates, rate, losses,
                                                      int(day.year))  # fmt: skip
                executions.append(
                    Execution(day, None, traded / equity if equity > 0.0 else math.nan, traded,
                              cost, tax, count, margin_call=True)
                )  # fmt: skip
                margin_call = day
                cash = equity - cost - tax
                net, basis = np.zeros_like(net), np.zeros_like(basis)
                if cash <= 0.0:
                    owed, cash, state = -cash, 0.0, "wiped"
                    values_net.append(0.0)
                    realised.append(np.full(len(assets), np.nan))
                    exposure.append(np.nan)
                    cash_weights.append(np.nan)
                else:
                    state = "called"
                    values_net.append(cash)
                    realised.append(np.zeros(len(assets)))
                    exposure.append(0.0)
                    cash_weights.append(1.0)
            else:
                due, destination = _financed_due(policy, t, net / equity, target, new_signal)
                if due:
                    delta = destination * equity - net
                    delta[np.abs(delta) < 1e-12 * max(equity, 1.0)] = 0.0
                    traded = float(np.abs(delta).sum())
                    count = int((delta != 0).sum())
                    cost = _proportional(costs, rates, delta) + costs.fixed * count
                    gains, basis = _realised(net, basis, delta)
                    tax = _tax(gains, rate, losses, int(day.year))
                    keep = 1.0 - (cost + tax) / equity
                    net = destination * equity * keep
                    cash = (1.0 - float(destination.sum())) * equity * keep
                    basis = basis * keep
                    decided = None if decided_at is None else whole[decided_at - 1].date()
                    executions.append(
                        Execution(day, decided, traded / equity, traded, cost, tax, count)
                    )
                    traded_now = destination
                equity = float(net.sum()) + cash
                values_net.append(equity)
                realised.append(net / equity)
                exposure.append(float(np.abs(net).sum()) / equity)
                cash_weights.append(cash / equity)
        # the gross ledger trades with the net one while it is open, else on its own weights
        if gross_state == "open":
            gross_value = float(gross.sum()) + gross_cash
            destination_gross = traded_now
            if state != "open" and gross_value > 0.0:
                due, chosen = _financed_due(policy, t, gross / gross_value, target, new_signal)
                destination_gross = chosen if due else None
            if destination_gross is not None:
                gross = destination_gross * gross_value
                gross_cash = (1.0 - float(destination_gross.sum())) * gross_value
        values_gross.append(float(gross.sum()) + gross_cash)
    index = frame.index
    if opened:
        start = whole[opened - 1]
    elif len(index) > 1:
        start = index[0] - (index[1] - index[0])
    else:
        start = index[0] - pd.Timedelta(days=1)
    gross_values = pd.Series([value, *values_gross], index=[start, *index], name="gross")
    net_values = pd.Series([value, *values_net], index=[start, *index], name="net")
    with np.errstate(divide="ignore", invalid="ignore"):
        gross_returns = (gross_values / gross_values.shift(1) - 1.0).iloc[1:].rename("gross")
        net_returns = (net_values / net_values.shift(1) - 1.0).iloc[1:].rename("net")
    gross_returns[gross_values.shift(1).iloc[1:].to_numpy() <= 0.0] = np.nan
    net_returns[net_values.shift(1).iloc[1:].to_numpy() <= 0.0] = np.nan
    settings.update(
        {
            "execution_lag": float(lag),
            "policy": _describe(policy),
            "proportional_cost": costs.proportional,
            "fixed_cost": costs.fixed,
            "capital_gains_tax": rate,
            "credit_spread": financing.credit_spread,
            "debit_spread": financing.debit_spread,
            "initial_margin": financing.initial_margin,
            "maintenance_margin": financing.maintenance_margin,
        }
    )
    record = FinancingRecord(
        borrow_fees_paid=borrow_paid,
        interest_paid=interest_paid,
        interest_earned=interest_earned,
        margin_call=margin_call,
        gross_margin_call=gross_call,
        wiped_out=state == "wiped",
        owed=owed,
        exposure=pd.Series(exposure, index=index, name="exposure", dtype=float),
        cash=pd.Series(cash_weights, index=index, name="cash", dtype=float),
    )
    return BacktestResult(
        gross_values=gross_values,
        net_values=net_values,
        gross_returns=gross_returns,
        net_returns=net_returns,
        weights=pd.DataFrame(realised, index=index, columns=assets),
        executions=tuple(executions),
        not_executed=tuple(not_executed),
        settings=settings,
        currency=initial_value.currency.code,
        final_basis=pd.Series(basis, index=assets, name="basis"),
        fees_paid=fees_paid,
        financing=record,
    )


def _trade_net(
    holdings: np.ndarray,
    basis: np.ndarray,
    destination: np.ndarray,
    costs: CostModel,
    rate: float,
    losses: tuple[np.ndarray, LossBalance, int] | None = None,
    year: int = 0,
    rates: np.ndarray | None = None,
) -> tuple[tuple[float, float, float, float, int], np.ndarray, np.ndarray]:
    value = float(holdings.sum())
    new = destination * value
    delta = new - holdings
    delta[np.abs(delta) < 1e-12 * max(value, 1.0)] = 0.0
    traded = float(np.abs(delta).sum())
    count = int((delta != 0).sum())
    by_rate = costs.proportional * traded if rates is None else float(rates @ np.abs(delta))
    cost = by_rate + costs.fixed * count
    gains, basis = _realised(holdings, basis, delta)
    tax = _tax(gains, rate, losses, year)
    keep = 1.0 - (cost + tax) / value
    turnover = traded / value
    return (
        (turnover, traded, cost, tax, count),
        new * keep,
        basis * keep,
    )


def _realised(
    holdings: np.ndarray, basis: np.ndarray, delta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the gains realised by trading ``delta``, and the new average cost basis.

    A trade against a position's sign closes the share ``-delta / holdings`` of it (all of it
    when the position changes sign, the rest opening with its own basis); a trade with it adds
    to the basis. For long positions this is the sale rule of 4.3, to the last digit.
    """
    after = holdings + delta
    against = (holdings != 0.0) & (np.sign(delta) == -np.sign(holdings))
    crossing = against & (np.sign(after) == -np.sign(holdings))
    share = np.where(against, -delta / np.where(holdings != 0.0, holdings, 1.0), 0.0)
    closed = np.where(crossing, 1.0, share)
    gains = closed * (holdings - basis)
    added = np.where(crossing, after, np.where(against, 0.0, delta))
    return gains, basis * (1.0 - closed) + added


def _tax(
    gains: np.ndarray,
    rate: float,
    losses: tuple[np.ndarray, LossBalance, int] | None,
    year: int,
) -> float:
    """Return the capital-gains tax on ``gains``, with the Italian loss rules when given."""
    if losses is None:
        return rate * float(np.clip(gains, 0.0, None).sum())
    funds, balance, first_year = losses
    return float(realised_tax(gains[None, :], rate, funds, balance, year - first_year)[0])


def _proportional(costs: CostModel, rates: np.ndarray | None, delta: np.ndarray) -> float:
    """Return the proportional cost of trading ``delta`` (bought or sold, long or short)."""
    if rates is None:
        return costs.proportional * float(np.abs(delta).sum())
    return float(rates @ np.abs(delta))


def _closing(
    holdings: np.ndarray,
    basis: np.ndarray,
    costs: CostModel,
    rates: np.ndarray | None,
    rate: float,
    losses: tuple[np.ndarray, LossBalance, int] | None,
    year: int,
) -> tuple[float, float, int, float]:
    """Return the cost, tax, trade count and amount of closing every position."""
    count = int((holdings != 0.0).sum())
    cost = _proportional(costs, rates, holdings) + costs.fixed * count
    gains, _ = _realised(holdings, basis, -holdings)
    return cost, _tax(gains, rate, losses, year), count, float(np.abs(holdings).sum())


def _financed_due(
    policy: Policy, period: int, current: np.ndarray, target: np.ndarray, new_signal: bool
) -> tuple[bool, np.ndarray]:
    """Return whether a margin account trades and to which block weights; cash is the rest.

    The policies' own rules on the block weights alone: a calendar every ``every`` periods; a
    threshold when a block's weight leaves its band, to the target or to the band's edge (the
    cash takes the residual).
    """
    if isinstance(policy, TradeOnSignal):
        return new_signal, target
    if isinstance(policy, CalendarPolicy):
        return period % policy.every == 0, target
    deviation = current - target
    band = policy.band * np.abs(target) if policy.relative else np.full(len(target), policy.band)
    margin = _MIN_TRADE if policy.relative else 0.0
    if not bool((np.abs(deviation) > band + margin).any()):
        return False, target
    if policy.to == "target":
        return True, target
    return True, target + np.clip(deviation, -band, band)


def _cash_returns(financing: Financing, index: pd.Index) -> np.ndarray:
    """Return the cash block's return on every period of the ledger."""
    values = financing.cash_returns.reindex(index)
    missing = values.isna()
    if missing.any():
        first = pd.Timestamp(values.index[missing.to_numpy()][0])
        raise ValidationError(f"no cash return for {first.date()}: the account's cash needs one")
    out = values.to_numpy(dtype=np.float64)
    if (out <= -1.0).any():
        raise ValidationError("cash returns must be above -1")
    return out


def _borrow_array(financing: Financing, assets: pd.Index) -> np.ndarray:
    """Return each asset's yearly borrowing fee."""
    if set(financing.borrow_fees.index) != set(assets):
        raise ValidationError(f"borrow fees must cover exactly the assets {list(assets)}")
    return financing.borrow_fees.reindex(assets).to_numpy(dtype=np.float64)


def _signed_weights(
    weights: object, assets: pd.Index, long_only: bool, financing: Financing, where: str
) -> pd.Series:
    """Return weights of a margin account: finite, any sum, within the initial margin."""
    if not isinstance(weights, pd.Series):
        raise ValidationError(f"{where}: weights must be a pandas Series")
    if set(weights.index) != set(assets):
        raise ValidationError(f"{where}: weights must cover exactly the assets {list(assets)}")
    values = weights.reindex(assets).astype("float64")
    if not np.all(np.isfinite(values.to_numpy())):
        raise ValidationError(f"{where}: weights must be finite")
    if long_only and (values < 0).any():
        raise ValidationError(f"{where}: negative weights with long_only")
    gross = float(values.abs().sum())
    if gross > financing.most_exposure + 1e-9:
        raise ValidationError(
            f"{where}: gross exposure {gross:g} breaks the initial margin "
            f"{financing.initial_margin:g}: it may be at most {financing.most_exposure:g}"
        )
    return values


def _opening(index: pd.Index, begin: date | None) -> int:
    """Return how many periods end before ``begin``: the ledgers open after them."""
    if begin is None:
        return 0
    opened = int(np.sum(pd.DatetimeIndex(index) < pd.Timestamp(begin)))
    if opened >= len(index):
        raise ValidationError(f"begin {begin} is after the last period {index[-1].date()}")
    return opened


def _fee_array(fees: pd.Series, assets: pd.Index) -> np.ndarray:
    """Return the per-period fee of each asset, a fraction of its holding in [0, 1)."""
    if set(fees.index) != set(assets):
        raise ValidationError(f"ongoing_fees must cover exactly the assets {list(assets)}")
    values = fees.reindex(assets).to_numpy(dtype=np.float64)
    if not ((values >= 0.0) & (values < 1.0)).all():
        raise ValidationError("ongoing_fees must be fractions in [0, 1)")
    return values


def _flow_array(flows: pd.Series, index: pd.Index) -> np.ndarray:
    """Return the flows on ``index`` (0 where absent); every flow date must be a period."""
    if not isinstance(flows.index, pd.DatetimeIndex) or not flows.index.isin(index).all():
        raise ValidationError("flow dates must be dates of the returns index")
    if flows.index.has_duplicates:
        raise ValidationError("flow dates must be unique")
    values = flows.reindex(index, fill_value=0.0).to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValidationError("flows must be finite numbers")
    return values


def _flow_gross(holdings: np.ndarray, amount: float, target: np.ndarray) -> np.ndarray:
    """Apply a flow to the gross ledger: no cost, no tax."""
    if amount > 0:
        return holdings + amount * target
    value = float(holdings.sum())
    if -amount >= value:
        return np.zeros_like(holdings)
    return holdings * (1.0 + amount / value)


def _flow_net(
    holdings: np.ndarray,
    basis: np.ndarray,
    amount: float,
    target: np.ndarray,
    costs: CostModel,
    rate: float,
    losses: tuple[np.ndarray, LossBalance, int] | None,
    year: int,
    period: date,
    rates: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, FlowRecord, bool]:
    """Apply a flow to the net ledger; return holdings, basis, the record and depletion."""
    if amount > 0:
        holdings = holdings + amount * target
        basis = basis + amount * target
        cost = (costs.proportional if rates is None else float(rates @ target)) * amount
        keep = 1.0 - cost / float(holdings.sum())
        return holdings * keep, basis * keep, FlowRecord(period, amount, amount, cost, 0.0), False
    wanted = -amount
    value = float(holdings.sum())
    share = min(wanted / value, 1.0) if value > 0 else 1.0
    gains = share * (holdings - basis)
    if losses is None:
        tax = rate * float(np.clip(gains, 0.0, None).sum())
    else:
        funds, balance, first_year = losses
        tax = float(realised_tax(gains[None, :], rate, funds, balance, year - first_year)[0])
    rate_sold = costs.proportional
    if rates is not None and value > 0:
        rate_sold = float(rates @ np.abs(holdings)) / value
    cost = rate_sold * min(wanted, value)
    left = value * (1.0 - share) - tax - cost
    if share >= 1.0 or left <= 0.0:
        received = max(value - tax - cost, 0.0) if share >= 1.0 else wanted + left
        empty = np.zeros_like(holdings)
        return empty, empty.copy(), FlowRecord(period, amount, -received, cost, tax), True
    remaining = holdings * (1.0 - share)
    keep = left / float(remaining.sum())
    record = FlowRecord(period, amount, amount, cost, tax)
    return remaining * keep, basis * (1.0 - share) * keep, record, False


def _gross_alone(
    gross: np.ndarray, policy: Policy, period: int, target: pd.Series, assets: pd.Index
) -> np.ndarray:
    """Rebalance the gross ledger on its own weights once the net ledger is empty."""
    value = float(gross.sum())
    if isinstance(policy, TradeOnSignal) or value <= 0.0:
        return gross
    current = pd.Series(gross / value, index=assets)
    if not policy.due(period, current, target):
        return gross
    destination = policy.destination(current, target).reindex(assets).to_numpy(dtype=np.float64)
    return destination * value


def _time_weighted(
    values: list[float], starts: list[float], index: pd.Index, name: str
) -> pd.Series:
    """Return :math:`V_t / (V_{t-1} + c_t) - 1`, empty where the period started at zero."""
    ends = np.array(values, dtype=np.float64)
    begins = np.array(starts, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.where(begins > 0, ends / begins - 1.0, np.nan)
    return pd.Series(returns, index=index, name=name)


def _returns(returns: pd.DataFrame) -> pd.DataFrame:
    frame = validate_frame(returns, nan_policy=NanPolicy.RAISE, name="returns")
    if frame.shape[1] == 0 or len(frame) < 1:
        raise ValidationError("returns need at least one period and one asset")
    if (frame.to_numpy() <= -1.0).any():
        raise ValidationError("simple returns must be above -1")
    return frame


def _weights(weights: object, assets: pd.Index, long_only: bool, where: str) -> pd.Series:
    if not isinstance(weights, pd.Series):
        raise ValidationError(f"{where}: weights must be a pandas Series")
    if set(weights.index) != set(assets):
        raise ValidationError(f"{where}: weights must cover exactly the assets {list(assets)}")
    values = weights.reindex(assets).astype("float64")
    if not np.all(np.isfinite(values.to_numpy())):
        raise ValidationError(f"{where}: weights must be finite")
    if abs(float(values.sum()) - 1.0) > 1e-9:
        raise ValidationError(f"{where}: weights must sum to 1, got {values.sum()}")
    if long_only and (values < 0).any():
        raise ValidationError(f"{where}: negative weights with long_only")
    return values


def _positive(name: str, value: object) -> None:
    if type(value) is not int or value < 1:
        raise ValidationError(f"{name} must be a positive int")


def _describe(policy: Policy) -> str:
    if isinstance(policy, TradeOnSignal):
        return policy.describe()
    if isinstance(policy, CalendarPolicy):
        return f"calendar every {policy.every} periods"
    kind = "relative band" if policy.relative else "band"
    return f"threshold {kind} {policy.band:.2%} to {policy.to}"
