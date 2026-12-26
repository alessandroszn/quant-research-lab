r"""What each holding added to a portfolio's return, period by period and month by month.

Between two valuation dates the capital at work is :math:`C_t`: the value before plus the
external flow, or the value before alone, as the time-weighted return takes it
(:class:`~qrlab.portfolio.performance.FlowTiming`). The period's return splits exactly into

- each security's gain over :math:`C_t`: its change in value, less what was bought, plus what
  was sold and the income it paid, at the traded prices and before the charges;
- each cash currency's gain: its interest and the change of its exchange rate;
- the costs, negative: fees and taxes, on trades or on their own, and what a currency
  conversion lost against the reference rate.

Over a month the periods are chained: each contribution is multiplied by the growth from the
month's start, because :math:`\prod_t(1+r_t)-1=\sum_t r_t\prod_{s<t}(1+r_s)`. The parts still
add up to the month's return exactly (design note 22.19b).

:func:`holding_returns` gives what each holding held at a month's start did over that month,
whatever was traded meanwhile; the difference between a contribution and the starting weight
times that return is what the trades and the flows of the month did.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from itertools import pairwise

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency, Money
from qrlab.instruments.identifiers import Isin
from qrlab.portfolio.ledger import LedgerHistory, ToBase
from qrlab.portfolio.performance import FlowTiming, external_flows_by_date
from qrlab.portfolio.transactions import Transaction, TransactionKind
from qrlab.portfolio.valuation import PriceSeries, Valuation

__all__ = [
    "COSTS",
    "Contributions",
    "holding_returns",
    "monthly_contributions",
    "period_contributions",
]

COSTS = "costs"
"""The column of the costs, among the holdings'."""
_ZERO = Decimal(0)


@dataclass(frozen=True)
class Contributions:
    """A portfolio's returns and what each holding added to them.

    Attributes
    ----------
    returns
        The time-weighted return of each period, by its last date.
    parts
        Periods by holdings, then :data:`COSTS`: each row adds up to the period's return. A
        security is named by its ISIN, summed over the accounts, and cash by its currency code.
    weights
        Every holding's share of the value at the end of **every** valuation date; all zero on a
        date the portfolio is worth nothing.
    opening
        The weights before the first period; ``None`` when it opens with nothing.
    """

    returns: pd.Series
    parts: pd.DataFrame
    weights: pd.DataFrame
    opening: pd.Series | None = None


def period_contributions(
    history: LedgerHistory, valuation: Valuation, to_base: ToBase, *, flow_timing: FlowTiming
) -> Contributions:
    """Split the return between consecutive valuation dates into its holdings' parts.

    The returns are those of :func:`~qrlab.portfolio.performance.time_weighted_returns`; a period
    whose starting capital is zero is left out, as there.
    """
    dates = list(valuation.totals)
    flows = external_flows_by_date(history)
    if any(day not in valuation.totals for day in flows):
        raise ValidationError("every external flow must be on a valuation date")
    gains = _gains(history, valuation, to_base, dates)
    held = [_held(history, valuation, to_base, day) for day in dates]
    names = [*sorted({name for row in (*gains, *held) for name in row} - {COSTS}), COSTS]
    returns, parts, weights, kept = [], [], [], []
    previous = _ZERO
    for day, gain, holds in zip(dates, gains, held, strict=True):
        value, flow = valuation.totals[day], flows.get(day, _ZERO)
        capital = previous + flow if flow_timing is FlowTiming.START_OF_DAY else previous
        previous = value
        weights.append([float(holds.get(n, _ZERO) / value) if value else 0.0 for n in names[:-1]])
        if capital == 0:
            continue
        kept.append(pd.Timestamp(day))
        row = [float(gain.get(name, _ZERO) / capital) for name in names]
        returns.append(float(sum(gain.values(), _ZERO) / capital))
        parts.append(row)
    index, days = pd.DatetimeIndex(kept), pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    return Contributions(
        returns=pd.Series(returns, index=index, name="TWR", dtype="float64"),
        parts=pd.DataFrame(parts, index=index, columns=names, dtype="float64"),
        weights=pd.DataFrame(weights, index=days, columns=names[:-1], dtype="float64"),
    )


def monthly_contributions(found: Contributions, closes: Sequence[date]) -> Contributions:
    """Chain the periods between consecutive ``closes`` (the months' last valuation dates).

    The result has one row for each close after the first; its ``weights`` are those at each
    month's **end** and ``opening`` those at the first close, so that a month starts with the
    row before.
    """
    if len(closes) < 2 or any(b <= a for a, b in pairwise(closes)):
        raise ValidationError("monthly contributions need two closes or more, in date order")
    index = pd.DatetimeIndex([pd.Timestamp(d) for d in closes])
    if missing := [d for d in index if d not in found.weights.index]:
        raise ValidationError(f"{missing[0].date()} is not a valuation date")
    worth = found.weights.sum(axis=1) > 0.5
    returns, parts = [], []
    stamps = pd.DatetimeIndex(found.returns.index)
    for before, after in pairwise(index):
        inside = (stamps > before) & (stamps <= after)
        period = found.returns.to_numpy()[inside]
        grown = np.concatenate([[1.0], np.cumprod(1.0 + period)])
        if not worth[(worth.index >= before) & (worth.index <= after)].all():
            raise ValidationError(
                f"the portfolio was emptied between {before.date()} and {after.date()}: months "
                "before and after cannot be linked"
            )
        returns.append(float(grown[-1]) - 1.0)
        parts.append(grown[:-1] @ found.parts.to_numpy()[inside])
    return Contributions(
        returns=pd.Series(returns, index=index[1:], name="TWR", dtype="float64"),
        parts=pd.DataFrame(parts, index=index[1:], columns=found.parts.columns, dtype="float64"),
        weights=found.weights.loc[index[1:]],
        opening=found.weights.iloc[int(found.weights.index.get_indexer(index[:1])[0])],
    )


def holding_returns(
    found: Contributions,
    history: LedgerHistory,
    transactions: Iterable[Transaction],
    prices: Mapping[Isin, PriceSeries],
    to_base: ToBase,
    *,
    max_price_age_days: int,
) -> pd.DataFrame:
    """Return what each holding held at a month's start did until the month's end.

    ``found`` is the result of :func:`monthly_contributions`. A security's return is its price's
    in the base currency plus the income received per unit, not reinvested, so that a month
    without trades and flows leaves no difference with its contribution. A security sold during
    the month keeps its price's return until the end, or until its last price. Cash earns its
    interest over the starting balance and its exchange rate's return. A holding not held at the
    start has 0.
    """
    assert found.opening is not None  # monthly_contributions sets it
    starts = [found.opening, *(found.weights.iloc[i] for i in range(len(found.weights) - 1))]
    days = [pd.Timestamp(str(found.opening.name)).date(), *(d.date() for d in found.weights.index)]
    splits = [t for t in transactions if t.kind is TransactionKind.SPLIT]
    out = np.zeros_like(found.weights.to_numpy())
    for row, ((a, b), start) in enumerate(zip(pairwise(days), starts, strict=True)):
        for column, name in enumerate(found.weights.columns):
            if start[name] == 0.0:
                continue
            if len(name) == 3:
                out[row, column] = _cash_return(history, to_base, Currency(name), a, b)
                continue
            isin = Isin(name)
            series = prices[isin]
            first = _unit_value(series, to_base, a, max_price_age_days)
            last = _last_unit_value(series, to_base, a, b, max_price_age_days)
            ratio, paid = _units(history, splits, isin, a, b)
            out[row, column] = float((last * ratio + paid) / first) - 1.0
    return pd.DataFrame(out, index=found.weights.index, columns=found.weights.columns)


# --------------------------------------------------------------------------- the gains
def _bucket(dates: Sequence[date], day: date) -> int | None:
    """Return the period a day falls in: the first valuation date on or after it."""
    at = int(np.searchsorted(np.array(dates, dtype="datetime64[D]"), np.datetime64(day)))
    return at if at < len(dates) else None


def _gains(
    history: LedgerHistory, valuation: Valuation, to_base: ToBase, dates: Sequence[date]
) -> list[dict[str, Decimal]]:
    """Return each period's gain in the base currency by holding, and the costs (negative)."""
    rows: list[dict[str, Decimal]] = [defaultdict(lambda: _ZERO) for _ in dates]

    def add(day: date, name: str, amount: Decimal) -> None:
        if (at := _bucket(dates, day)) is not None:
            rows[at][name] += amount

    # Unrealised gains, before the charges their cost basis includes.
    before: dict[str, Decimal] = {}
    for at, day in enumerate(dates):
        state = history.state_on(day)
        now: dict[str, Decimal] = defaultdict(lambda: _ZERO)
        for key, value in valuation.positions[day].items():
            now[key[1].code] += value - state.positions[key].cost_base
        for name in {*before, *now}:
            rows[at][name] += now.get(name, _ZERO) - before.get(name, _ZERO)
        before = dict(now)
    for gain in history.realised:
        add(gain.trade_date, gain.isin.code, gain.gain_base)
    for charge in history.trade_charges:
        add(charge.trade_date, charge.isin.code, charge.amount_base)
        add(charge.trade_date, COSTS, -charge.amount_base)
    for transfer in history.transfers:
        out = transfer.kind is TransactionKind.TRANSFER_OUT
        add(transfer.trade_date, transfer.isin.code, transfer.gain_base * (1 if out else -1))
    for cost in history.costs:
        add(cost.trade_date, COSTS, -cost.amount_base)
    interest = _interest(history)
    for income in history.income:
        if income.isin is not None:
            add(income.trade_date, income.isin.code, income.net_base)
    for (day, currency), amount in interest.items():
        add(day, currency.code, amount)
    _revalue(history, to_base, dates, rows)
    return [dict(row) for row in rows]


def _interest(history: LedgerHistory) -> dict[tuple[date, Currency], Decimal]:
    """Return the interest by day and currency.

    An interest booking says its value in the base currency; the currency is the one of the cash
    movement it made on the same day in the same account.
    """
    found: dict[tuple[date, Currency], Decimal] = defaultdict(lambda: _ZERO)
    for income in history.income:
        if income.isin is None:
            found[income.trade_date, income.currency] += income.net_base
    return dict(found)


def _unit(to_base: ToBase, currency: Currency, day: date) -> Decimal:
    return to_base(Money(Decimal(1), currency), day).amount


def _revalue(
    history: LedgerHistory,
    to_base: ToBase,
    dates: Sequence[date],
    rows: list[dict[str, Decimal]],
) -> None:
    """Add what the exchange rates did to the cash: on the balance held and on each movement."""
    foreign = {m.currency for m in history.cash_movements if m.currency != history.base}
    for currency in foreign:
        moved: dict[int, list[tuple[date, Decimal]]] = defaultdict(list)
        for movement in history.cash_movements:
            at = _bucket(dates, movement.trade_date)
            if movement.currency == currency and at is not None:
                moved[at].append((movement.trade_date, movement.amount))
        balance = _ZERO
        for at, day in enumerate(dates):
            if not balance and at not in moved:
                continue
            end = _unit(to_base, currency, day)
            gain = _ZERO
            if balance:
                gain += balance * (end - _unit(to_base, currency, dates[at - 1]))
            for on, amount in moved.get(at, []):
                gain += amount * (end - _unit(to_base, currency, on))
                balance += amount
            rows[at][currency.code] += gain


def _held(
    history: LedgerHistory, valuation: Valuation, to_base: ToBase, day: date
) -> dict[str, Decimal]:
    """Return every holding's value in the base currency."""
    out: dict[str, Decimal] = defaultdict(lambda: _ZERO)
    for (_, isin), value in valuation.positions[day].items():
        out[isin.code] += value
    for (_, currency), balance in history.state_on(day).cash.items():
        if balance:
            out[currency.code] += to_base(Money(balance, currency), day).amount
    return out


# --------------------------------------------------------------------------- the returns
def _unit_value(series: PriceSeries, to_base: ToBase, day: date, max_age: int) -> Decimal:
    price, _ = series.price_on(day, max_age)
    return to_base(Money(price, series.currency), day).amount


def _last_unit_value(
    series: PriceSeries, to_base: ToBase, start: date, day: date, max_age: int
) -> Decimal:
    """Return the unit's value on ``day``, or on its last price's day when the file stops."""
    known = series.prices.dropna()
    known = known[(known.index > pd.Timestamp(start)) & (known.index <= pd.Timestamp(day))]
    if len(known) == 0:
        return _unit_value(series, to_base, start, max_age)
    last = known.index[-1].date()
    on = day if (day - last).days <= max_age else last
    return _unit_value(series, to_base, on, max_age)


def _units(
    history: LedgerHistory, splits: Sequence[Transaction], isin: Isin, start: date, end: date
) -> tuple[Decimal, Decimal]:
    """Return how many units one has become, and the income it received, over ``(start, end]``."""
    ratio, paid = Decimal(1), _ZERO
    done: set[date] = set()
    changes = {
        t.trade_date: t.quantity
        for t in splits
        if t.isin == isin and t.quantity is not None and start < t.trade_date <= end
    }
    income: dict[date, Decimal] = defaultdict(lambda: _ZERO)
    for item in history.income:
        if item.isin == isin and start < item.trade_date <= end:
            income[item.trade_date] += item.net_base
    for day in sorted({*changes, *income}):
        if day in changes and day not in done:
            ratio *= changes[day]
            done.add(day)
        if day in income:
            held = sum(
                (p.quantity for (_, i), p in history.state_on(day).positions.items() if i == isin),
                _ZERO,
            )
            if held:
                paid += ratio * income[day] / held
    return ratio, paid


def _cash_return(
    history: LedgerHistory, to_base: ToBase, currency: Currency, start: date, end: date
) -> float:
    balance = sum((b for (_, c), b in history.state_on(start).cash.items() if c == currency), _ZERO)
    opening = to_base(Money(balance, currency), start).amount
    earned = sum(
        (
            amount
            for (day, c), amount in _interest(history).items()
            if c == currency and start < day <= end
        ),
        _ZERO,
    )
    rate = _unit(to_base, currency, end) / _unit(to_base, currency, start) - 1
    return float(rate + earned / opening)
