"""Italian stamp duty and IVAFE: analytics, not tax advice (design notes 11.3 and 20.1).

The rules for a natural person, as checked on 1 January 2027. Years up to 2026 follow the
articles named first; from 2027 the testo unico D.Lgs. 123/2025 (art. 205, as moved by D.L.
200/2025, art. 4, comma 5) says the same in the articles in brackets:

- **Imposta di bollo on financial products** held through an Italian intermediary (D.P.R.
  642/1972, tariffa parte I, art. 13, comma 2-ter and nota 3-ter [annex 3, tariffa, art. 9,
  comma 4]): 2 per mille a year from 2014 (L. 147/2013, art. 1, comma 581, which also abolished
  the €34.20 minimum), on the market value at the end of each statement period (D.M. 24 May
  2012, art. 3), by the days of the period over those of the year. It is rounded to the cent
  and then to €0.10, down for a fraction up to €0.05, with a minimum of €1 per statement
  (D.P.R. 642/1972, art. 3 [art. 141]; the worked examples of circolare 48/E of 21 December
  2012, which divide 2012 by 366). The €14,000 cap concerns clients other than natural persons.
- **Imposta di bollo on current accounts** (art. 13, comma 2-bis, lett. a, and nota 3-bis [art.
  9, comma 3, lett. a, and nota 1]): €34.20 a year, by statement period, not due when the
  average balances of the period, summed over the client's accounts with the same bank, do not
  exceed €5,000. An account with a negative average neither pays nor counts (circolare 48/E).
- **IVAFE** on financial products held abroad (D.L. 201/2011, art. 19, commi 18-22 [art. 168]):
  0.20 % a year, 0.40 % in states with a privileged tax regime from 2024 (L. 213/2023, art. 1,
  comma 91), on the quoted value on 31 December or at the end of the holding period, by the days
  held and the ownership share, units matched last in, first out. Foreign values use the
  monthly average rate (instructions *Redditi PF 2026*, quadro RW) of the month of that date.
- **IVAFE on current accounts:** the same fixed €34.20, by days and ownership share, with the
  same €5,000 limit on the owner's share of the average balances per bank.
- **Foreign wealth tax:** what was paid abroad is deducted from the IVAFE, never below zero. The
  balance is not paid when it is €12 or less.

A year is computed once it is complete. Years before 2014 (other rates) and after 2027 (not
checked) are listed and not computed. A whole year on yearly statements counts as exactly one
year.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency, Money
from qrlab.data.errors import DataNotFoundError
from qrlab.instruments.identifiers import Isin
from qrlab.portfolio.ledger import LedgerHistory, ToBase
from qrlab.portfolio.transactions import Transaction, TransactionKind
from qrlab.portfolio.valuation import EcbConverter, PriceSeries

__all__ = [
    "CASH_DUTY",
    "CASH_EXEMPTION",
    "FIRST_YEAR",
    "IVAFE_PAYMENT_THRESHOLD",
    "LAST_YEAR",
    "WEALTH_RULES_CHECKED_ON",
    "WEALTH_SOURCES",
    "WEALTH_SOURCES_IT",
    "CashAccount",
    "Custody",
    "HeldLot",
    "Statements",
    "WealthItem",
    "WealthTaxes",
    "WealthYear",
    "Where",
    "lifo_lots",
    "parse_custody",
    "round_stamp_duty",
    "wealth_taxes",
]

WEALTH_RULES_CHECKED_ON = date(2027, 1, 1)
FIRST_YEAR, LAST_YEAR = 2014, 2027
STAMP_RATE = Decimal("0.002")
IVAFE_RATE = Decimal("0.002")
IVAFE_PRIVILEGED_RATE = Decimal("0.004")  # from 2024
IVAFE_PAYMENT_THRESHOLD = Decimal(12)
CASH_DUTY = Decimal("34.20")  # a year, on one current account of a natural person
CASH_EXEMPTION = Decimal(5000)  # average balances of one bank, included
_PRIVILEGED_FROM = 2024
_CENT, _TEN_CENTS, _HALF_TEN = Decimal("0.01"), Decimal("0.10"), Decimal("0.05")
_EUR = Currency("EUR")
_K = TransactionKind
WEALTH_SOURCES = (
    "D.P.R. 642/1972, tariffa parte I, art. 13, commi 2-bis and 2-ter, note 3-bis and 3-ter; "
    "art. 3 (stamp duty)",
    "L. 147/2013, art. 1, comma 581 (2 per mille from 2014)",
    "D.M. 24/05/2012, art. 3; Circolare AdE 48/E del 21/12/2012",
    "D.L. 201/2011, art. 19, commi 18-22 (IVAFE); L. 213/2023, art. 1, comma 91 (0.40 %)",
    "Circolare AdE 28/E del 02/07/2012 (accounts abroad, credit for foreign wealth taxes)",
    "Istruzioni Redditi PF 2026, quadro RW (LIFO, days held, monthly average rates, credit, "
    "€12 threshold)",
    "D.Lgs. 123/2025, artt. 141, 168, 205 and annex 3, tariffa, art. 9; D.L. 200/2025, art. 4, "
    "comma 5 (testo unico from 1/1/2027)",
    "L. 242/2026, art. 1, commi 160-161 (from 2027 only the duty of companies changes)",
)
WEALTH_SOURCES_IT = (
    "D.P.R. 642/1972, tariffa parte I, art. 13, commi 2-bis e 2-ter, note 3-bis e 3-ter; "
    "art. 3 (bollo)",
    "L. 147/2013, art. 1, comma 581 (2 per mille dal 2014)",
    "D.M. 24/05/2012, art. 3; Circolare AdE 48/E del 21/12/2012",
    "D.L. 201/2011, art. 19, commi 18-22 (IVAFE); L. 213/2023, art. 1, comma 91 (0,40 %)",
    "Circolare AdE 28/E del 02/07/2012 (conti all'estero, credito per patrimoniali estere)",
    "Istruzioni Redditi PF 2026, quadro RW (LIFO, giorni di detenzione, cambi medi mensili, "
    "credito, soglia di 12 €)",
    "D.Lgs. 123/2025, artt. 141, 168, 205 e allegato 3, tariffa, art. 9; D.L. 200/2025, art. 4, "
    "comma 5 (testo unico dal 1/1/2027)",
    "L. 242/2026, art. 1, commi 160-161 (dal 2027 cambia solo il bollo delle società)",
)


class Where(Enum):
    """Where an account's securities are held, which decides the tax."""

    ITALY = "italy"  # an Italian intermediary: stamp duty
    ABROAD = "abroad"  # IVAFE at 0.20 %
    ABROAD_PRIVILEGED = "abroad_privileged"  # IVAFE at 0.40 % from 2024 (D.M. 4 May 1999 list)


class Statements(Enum):
    """How often an Italian intermediary sends statements (the stamp duty's periods)."""

    YEAR = "year"
    QUARTER = "quarter"
    MONTH = "month"


@dataclass(frozen=True)
class CashAccount:
    """The current account of an account: its bank, and how often it reports (Italy only).

    ``bank`` joins the accounts whose average balances are summed for the €5,000 limit.
    """

    bank: str
    statements: Statements | None


@dataclass(frozen=True)
class Custody:
    """One account: where it is held, its statements (Italy) or the owner's share (abroad).

    ``cash`` is given when the account is also a current account; ``foreign_wealth_tax`` holds
    the (year, euro) wealth taxes paid abroad on it.
    """

    where: Where
    statements: Statements | None
    share: Decimal | None
    cash: CashAccount | None = None
    foreign_wealth_tax: tuple[tuple[int, Decimal], ...] = ()


@dataclass(frozen=True)
class HeldLot:
    """Units of one purchase or transfer in, from ``acquired`` until ``disposed`` (or held).

    ``units`` gives the units from each date on: the first entry is the acquisition, later
    ones follow splits.
    """

    account: str
    isin: Isin
    acquired: date
    disposed: date | None
    units: tuple[tuple[date, Decimal], ...]

    def units_on(self, day: date) -> Decimal:
        """Units of the lot on ``day`` (after that day's splits)."""
        return [u for d, u in self.units if d <= day][-1]


@dataclass(frozen=True)
class WealthItem:
    """One stamp-duty statement period, one holding's IVAFE or one account's cash in a year.

    For cash, ``value`` is the account's average balance over ``days`` and ``rate`` is ``None``:
    the tax is a fixed amount. A period that pays nothing is listed with an ``amount`` of 0.
    """

    year: int
    account: str
    tax: str  # "stamp_duty", "ivafe", "stamp_duty_cash" or "ivafe_cash"
    holding: Isin | None
    period_end: date
    value: Decimal
    days: int
    rate: Decimal | None
    amount: Decimal


@dataclass(frozen=True)
class WealthYear:
    """A year's totals.

    ``stamp_duty`` and ``ivafe`` are those of the securities, the ``_cash`` ones those of the
    current accounts. ``credit`` is the part used of the wealth taxes paid abroad, and
    ``ivafe_payable`` is :attr:`ivafe_net`, or 0 at or below the €12 threshold.
    """

    year: int
    stamp_duty: Decimal
    ivafe: Decimal
    ivafe_payable: Decimal
    stamp_duty_cash: Decimal = Decimal(0)
    ivafe_cash: Decimal = Decimal(0)
    credit: Decimal = Decimal(0)

    @property
    def ivafe_net(self) -> Decimal:
        """The IVAFE on securities and cash after the credit."""
        return self.ivafe + self.ivafe_cash - self.credit


@dataclass(frozen=True)
class WealthTaxes:
    """The stamp duty and IVAFE of every computed year, and the years left out.

    ``cash_accounts`` are the accounts declared current accounts: only their cash is computed.
    """

    items: tuple[WealthItem, ...]
    years: tuple[WealthYear, ...]
    not_computed: tuple[int, ...] = field(default_factory=tuple)
    cash_accounts: tuple[str, ...] = ()


def parse_custody(value: object) -> dict[str, Custody]:
    """Read ``[parameters.tax.custody]``: account = ``{ where, statements | share }``.

    Optional in each table: ``cash``, and abroad ``foreign_wealth_tax`` (year = euro).
    """
    if not isinstance(value, dict) or not value:
        raise ValidationError(
            "[parameters.tax] custody must hold one table per account, with where"
        )
    out = {}
    for account, spec in value.items():
        where_ = f"[parameters.tax.custody.{account!r}]"
        if not isinstance(spec, dict):
            raise ValidationError(f"{where_} must be a table")
        options = {w.value for w in Where}
        if spec.get("where") not in options:
            raise ValidationError(f"{where_} where must be one of {sorted(options)}")
        where = Where(spec["where"])
        allowed = {"where", "statements"} if where is Where.ITALY else {"where", "share"}
        optional = {"cash"} if where is Where.ITALY else {"cash", "foreign_wealth_tax"}
        unknown = sorted(set(spec) - allowed - optional)
        missing = sorted(allowed - set(spec))
        if unknown or missing:
            raise ValidationError(
                f"{where_} with where = {where.value!r} takes {sorted(allowed)} and, if wanted, "
                f"{sorted(optional)}: "
                f"missing {missing}, refused {unknown}"
            )
        statements = share = None
        if where is Where.ITALY:
            statements = _parse_statements(where_, spec["statements"])
        else:
            raw = spec["share"]
            if type(raw) not in (int, float) or not 0 < raw <= 1:
                raise ValidationError(f"{where_} share must be a number in (0, 1]")
            share = Decimal(repr(raw))
        cash = None
        if "cash" in spec:
            cash = _parse_cash(f"{where_} cash", spec["cash"], italy=where is Where.ITALY)
        credit = _parse_credit(f"{where_} foreign_wealth_tax", spec.get("foreign_wealth_tax", {}))
        out[str(account)] = Custody(where, statements, share, cash, credit)
    return out


def _parse_statements(where_: str, value: object) -> Statements:
    choices = {s.value for s in Statements}
    if value not in choices:
        raise ValidationError(f"{where_} statements must be one of {sorted(choices)}")
    return Statements(value)


def _parse_cash(where_: str, spec: object, *, italy: bool) -> CashAccount:
    if not isinstance(spec, dict):
        raise ValidationError(f"{where_} must be a table")
    allowed = {"bank", "statements"} if italy else {"bank"}
    unknown, missing = sorted(set(spec) - allowed), sorted(allowed - set(spec))
    if unknown or missing:
        raise ValidationError(
            f"{where_} takes {sorted(allowed)}: missing {missing}, refused {unknown}"
        )
    bank = spec["bank"]
    if not isinstance(bank, str) or not bank.strip():
        raise ValidationError(f"{where_} bank must be a name")
    return CashAccount(
        bank.strip(), _parse_statements(where_, spec["statements"]) if italy else None
    )


def _parse_credit(where_: str, value: object) -> tuple[tuple[int, Decimal], ...]:
    if not isinstance(value, dict):
        raise ValidationError(f"{where_} must be a table of year = euro paid abroad")
    out = []
    known = {str(y): y for y in range(FIRST_YEAR, LAST_YEAR + 1)}
    for key, amount in value.items():
        if str(key) not in known:
            raise ValidationError(
                f"{where_} needs a year from {FIRST_YEAR} to {LAST_YEAR}, got {key!r}"
            )
        if type(amount) not in (int, float) or not math.isfinite(amount) or amount < 0:
            raise ValidationError(f"{where_} {key} must be an amount of 0 or more")
        out.append((known[str(key)], Decimal(repr(amount))))
    return tuple(sorted(out))


def round_stamp_duty(amount: Decimal) -> Decimal:
    """Round to the cent, then to €0.10: down for a fraction up to €0.05, up above it.

    D.P.R. 642/1972, art. 3; the two steps are those of circolare 48/E of 2012, example 9:
    10.0546 is 10.05, and then 10.00.
    """
    amount = amount.quantize(_CENT, rounding=ROUND_HALF_UP)
    tens = (amount / _TEN_CENTS).to_integral_value(rounding="ROUND_FLOOR") * _TEN_CENTS
    return tens + _TEN_CENTS if amount - tens > _HALF_TEN else tens


def lifo_lots(transactions: Iterable[Transaction]) -> tuple[HeldLot, ...]:
    """Return every lot per account and instrument, sales and transfers out taking the newest."""
    open_lots: dict[tuple[str, Isin], list[dict[str, object]]] = {}
    out: list[HeldLot] = []
    for t in transactions:
        if t.isin is None or t.quantity is None:
            continue
        stack = open_lots.setdefault((t.account, t.isin), [])
        if t.kind in (_K.BUY, _K.TRANSFER_IN):
            stack.append({"acquired": t.trade_date, "units": [(t.trade_date, t.quantity)]})
        elif t.kind is _K.SPLIT:
            for lot in stack:
                units = lot["units"]
                assert isinstance(units, list)
                units.append((t.trade_date, units[-1][1] * t.quantity))
        else:  # a sale or a transfer out
            needed = t.quantity
            while needed > 0:
                if not stack:
                    raise ValidationError(
                        f"{t.account}: {t.isin.code} sold on {t.trade_date} beyond the units held"
                    )
                lot = stack[-1]
                units = lot["units"]
                assert isinstance(units, list)
                held = units[-1][1]
                take = min(held, needed)
                acquired = lot["acquired"]
                assert isinstance(acquired, date)
                # The part taken keeps the lot's history, scaled to the units taken.
                taken = tuple(units) if take == held else _scaled(units, take / held)
                out.append(HeldLot(t.account, t.isin, acquired, t.trade_date, taken))
                needed -= take
                if take == held:
                    stack.pop()
                else:
                    units[:] = _scaled(units, (held - take) / held)
    for (account, isin), stack in open_lots.items():
        for lot in stack:
            units, acquired = lot["units"], lot["acquired"]
            assert isinstance(units, list)
            assert isinstance(acquired, date)
            out.append(HeldLot(account, isin, acquired, None, tuple(units)))
    return tuple(out)


def wealth_taxes(
    *,
    history: LedgerHistory,
    transactions: Sequence[Transaction],
    custody: Mapping[str, Custody],
    prices: Mapping[Isin, PriceSeries],
    to_base: ToBase,
    max_price_age_days: int,
    as_of: date,
) -> WealthTaxes:
    """Compute the stamp duty and IVAFE of every complete calendar year up to ``as_of``.

    Cash is computed only for the accounts whose custody has ``cash``. With an
    :class:`~qrlab.portfolio.valuation.EcbConverter` the IVAFE converts foreign values at the
    monthly average rate, as the tax return asks; any other converter is used as it is.
    """
    securities = {t.account for t in transactions if t.isin is not None}
    cash_accounts = tuple(sorted(a for a, spec in custody.items() if spec.cash is not None))
    declared = {a for a, spec in custody.items() if spec.foreign_wealth_tax} | set(cash_accounts)
    opened: dict[str, date] = {}
    for t in transactions:
        opened[t.account] = min(t.trade_date, opened.get(t.account, t.trade_date))
    absent = sorted(declared - set(opened))
    if absent:
        raise ValidationError(
            f"[parameters.tax] custody declares cash or a foreign tax for accounts with no "
            f"transactions: {absent}"
        )
    if declared and history.base != _EUR:
        raise ValidationError(
            "[parameters.tax] custody with cash or foreign_wealth_tax holds euro amounts, so the "
            f"report needs base currency EUR, not {history.base.code}"
        )
    accounts = sorted(securities | set(cash_accounts))
    if not accounts:
        return WealthTaxes((), ())
    missing = [a for a in accounts if a not in custody]
    if missing:
        raise ValidationError(
            f"[parameters.tax] custody does not say where these accounts are held: {missing}"
        )
    first = min(t.trade_date for t in transactions).year
    last = as_of.year if as_of >= date(as_of.year, 12, 31) else as_of.year - 1
    years = [y for y in range(first, last + 1) if FIRST_YEAR <= y <= LAST_YEAR]
    not_computed = tuple(y for y in range(first, last + 1) if y not in years)
    value = _Valuer(prices, to_base, max_price_age_days)
    average = to_base.at_monthly_average if isinstance(to_base, EcbConverter) else to_base
    average_value = _Valuer(prices, average, max_price_age_days)
    cash = _Cash(history, custody, to_base, opened)
    lots = lifo_lots(transactions)
    items: list[WealthItem] = []
    for year in years:
        for account in accounts:
            spec = custody[account]
            if spec.where is Where.ITALY:
                assert spec.statements is not None
                items += _stamp_duty(
                    history, account, spec.statements, opened[account], year, value
                )
            else:
                assert spec.share is not None
                rate = (
                    IVAFE_PRIVILEGED_RATE
                    if spec.where is Where.ABROAD_PRIVILEGED and year >= _PRIVILEGED_FROM
                    else IVAFE_RATE
                )
                own = [lot for lot in lots if lot.account == account]
                items += _ivafe(own, account, rate, spec.share, year, average_value)
            if spec.cash is not None:
                items += cash.items(account, year)
    totals = tuple(_year_totals(year, items, custody) for year in years)
    return WealthTaxes(tuple(items), totals, not_computed, cash_accounts)


def _year_totals(
    year: int, items: Sequence[WealthItem], custody: Mapping[str, Custody]
) -> WealthYear:
    def total(*taxes: str, account: str | None = None) -> Decimal:
        return sum(
            (
                i.amount
                for i in items
                if i.year == year and i.tax in taxes and account in (None, i.account)
            ),
            Decimal(0),
        )

    credit = sum(
        (
            min(paid, total("ivafe", "ivafe_cash", account=account))
            for account, spec in custody.items()
            for paid_in, paid in spec.foreign_wealth_tax
            if paid_in == year
        ),
        Decimal(0),
    )
    ivafe, ivafe_cash = total("ivafe"), total("ivafe_cash")
    net = ivafe + ivafe_cash - credit
    return WealthYear(
        year=year,
        stamp_duty=total("stamp_duty"),
        ivafe=ivafe,
        ivafe_payable=net if net > IVAFE_PAYMENT_THRESHOLD else Decimal(0),
        stamp_duty_cash=total("stamp_duty_cash"),
        ivafe_cash=ivafe_cash,
        credit=credit,
    )


# --------------------------------------------------------------------------- helpers
def _scaled(units: list[tuple[date, Decimal]], ratio: Decimal) -> tuple[tuple[date, Decimal], ...]:
    return tuple((d, u * ratio) for d, u in units)


class _Valuer:
    """Market values in the base currency from the report's prices."""

    def __init__(self, prices: Mapping[Isin, PriceSeries], to_base: ToBase, max_age: int) -> None:
        self.prices, self.to_base, self.max_age = prices, to_base, max_age

    def __call__(self, isin: Isin, units: Decimal, day: date) -> Decimal:
        if isin not in self.prices:
            raise ValidationError(f"no price series for {isin.code}, needed on {day}")
        series = self.prices[isin]
        try:
            price, _ = series.price_on(day, self.max_age)
        except DataNotFoundError as error:
            raise ValidationError(
                f"{isin.code} on {day}: {error}. On 31 December many exchanges are closed, so "
                "max_price_age_days must reach the last trading day"
            ) from error
        return self.to_base(Money(units * price, series.currency), day).amount


def _year_days(year: int) -> Decimal:
    return Decimal(366 if calendar.isleap(year) else 365)


class _Cash:
    """The fixed tax on current accounts, from the ledger's balance at the end of each day."""

    def __init__(
        self,
        history: LedgerHistory,
        custody: Mapping[str, Custody],
        to_base: ToBase,
        opened: Mapping[str, date],
    ) -> None:
        self.history, self.custody, self.opened = history, custody, opened
        # Weekends always carry Friday's rate: they would fill the report's list of old rates.
        self.to_base = to_base.unrecorded() if isinstance(to_base, EcbConverter) else to_base
        self.balances: dict[tuple[str, date], Decimal] = {}

    def items(self, account: str, year: int) -> list[WealthItem]:
        """Return the account's stamp duty by statement, or its IVAFE for the year."""
        spec = self.custody[account]
        assert spec.cash is not None
        italy = spec.where is Where.ITALY
        periods = _period_ends(year, spec.cash.statements or Statements.YEAR)
        out = []
        for start, end in periods:
            first = max(start, self.opened[account])
            if first > end:
                continue
            days = (end - first).days + 1
            average = self._average(account, first, end)
            if average < 0 or self._bank_average(account, start, end) <= CASH_EXEMPTION:
                amount = Decimal(0)
            else:
                part = (
                    Decimal(1) / len(periods)
                    if first == start
                    else Decimal(days) / _year_days(year)
                )
                share = Decimal(1) if spec.share is None else spec.share
                amount = (CASH_DUTY * part * share).quantize(_CENT, rounding=ROUND_HALF_UP)
                if italy:  # the minimum of the stamp duty (D.P.R. 642/1972, art. 3)
                    amount = max(Decimal(1), amount)
            tax = "stamp_duty_cash" if italy else "ivafe_cash"
            out.append(WealthItem(year, account, tax, None, end, average, days, None, amount))
        return out

    def _bank_average(self, account: str, start: date, end: date) -> Decimal:
        """Sum the owner's part of the average balances with the account's bank."""
        spec = self.custody[account]
        assert spec.cash is not None
        total = Decimal(0)
        for other, its in self.custody.items():
            same_tax = (its.where is Where.ITALY) == (spec.where is Where.ITALY)
            if its.cash is None or its.cash.bank != spec.cash.bank or not same_tax:
                continue
            first = max(start, self.opened[other])
            if first <= end:
                average = self._average(other, first, end)
                total += max(Decimal(0), average) * (its.share or Decimal(1))
        return total

    def _average(self, account: str, first: date, last: date) -> Decimal:
        days = (last - first).days + 1
        held = (self._balance(account, first + timedelta(days=n)) for n in range(days))
        return sum(held, Decimal(0)) / days

    def _balance(self, account: str, day: date) -> Decimal:
        if (account, day) not in self.balances:
            cash = self.history.state_on(day).cash
            try:
                self.balances[account, day] = sum(
                    (
                        self.to_base(Money(amount, currency), day).amount
                        for (owner, currency), amount in cash.items()
                        if owner == account and amount != 0
                    ),
                    Decimal(0),
                )
            except DataNotFoundError as error:
                raise ValidationError(
                    f"cash of {account!r} on {day}: {error}. The average balance needs a rate "
                    "every day, so fx_max_age_days must reach over the longest holiday (4 days at "
                    "Easter)"
                ) from error
        return self.balances[account, day]


def _period_ends(year: int, statements: Statements) -> list[tuple[date, date]]:
    if statements is Statements.YEAR:
        return [(date(year, 1, 1), date(year, 12, 31))]
    step = 3 if statements is Statements.QUARTER else 1
    out = []
    for month in range(1, 13, step):
        end_month = month + step - 1
        out.append(
            (date(year, month, 1), date(year, end_month, calendar.monthrange(year, end_month)[1]))
        )
    return out


def _stamp_duty(
    history: LedgerHistory,
    account: str,
    statements: Statements,
    opened: date,
    year: int,
    value: _Valuer,
) -> list[WealthItem]:
    items = []
    for start, end in _period_ends(year, statements):
        if opened > end:
            continue
        state = history.state_on(end)
        worth = sum(
            (
                value(isin, position.quantity, end)
                for (acct, isin), position in sorted(
                    state.positions.items(), key=lambda kv: kv[0][1].code
                )
                if acct == account and position.quantity > 0
            ),
            Decimal(0),
        )
        if worth == 0:
            continue
        days = (end - max(start, opened)).days + 1
        whole = statements is Statements.YEAR and opened <= start
        fraction = Decimal(1) if whole else Decimal(days) / _year_days(year)
        amount = max(Decimal(1), round_stamp_duty(STAMP_RATE * worth * fraction))
        items.append(
            WealthItem(year, account, "stamp_duty", None, end, worth, days, STAMP_RATE, amount)
        )
    return items


def _ivafe(
    lots: Sequence[HeldLot],
    account: str,
    rate: Decimal,
    share: Decimal,
    year: int,
    value: _Valuer,
) -> list[WealthItem]:
    start, end = date(year, 1, 1), date(year, 12, 31)
    year_days = _year_days(year)
    per_holding: dict[Isin, list[tuple[Decimal, int]]] = {}
    for lot in lots:
        first = max(lot.acquired, start)
        leaves = lot.disposed if lot.disposed is not None and lot.disposed <= end else None
        stop = leaves if leaves is not None else end + timedelta(days=1)
        days = (stop - first).days
        if days <= 0:
            continue
        on = leaves if leaves is not None else end
        worth = value(lot.isin, lot.units_on(on), on)
        per_holding.setdefault(lot.isin, []).append((worth, days))
    items = []
    for isin in sorted(per_holding, key=lambda i: i.code):
        parts = per_holding[isin]
        raw = sum((rate * w * Decimal(d) / year_days * share for w, d in parts), Decimal(0))
        worth = sum((w for w, _ in parts), Decimal(0))
        weighted = sum((w * d for w, d in parts), Decimal(0))
        days = int((weighted / worth).to_integral_value(ROUND_HALF_UP)) if worth else 0
        amount = raw.quantize(_CENT, rounding=ROUND_HALF_UP)
        items.append(WealthItem(year, account, "ivafe", isin, end, worth, days, rate, amount))
    return items
