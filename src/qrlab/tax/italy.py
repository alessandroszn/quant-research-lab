"""The Italian tax position of an individual's securities account: analytics, not tax advice.

The rules, as checked on 14 November 2026 (design note 8.6):

- **Capital income versus other income.** A gain on selling units of an investment fund or
  ETF (OICR) is *reddito di capitale* (TUIR, D.P.R. 917/1986, art. 44; from 1 January 2027 the
  testo unico D.Lgs. 117/2026, art. 46): it is taxed in full and absorbs no losses. A loss on
  those units, and gains and losses on shares, bonds and ETCs, are *redditi diversi* (TUIR
  art. 67; D.Lgs. 117/2026 art. 76).
- **Losses** offset only *redditi diversi* gains and are carried forward to the fourth tax
  year after the one in which they were realised (TUIR art. 68, comma 5; D.Lgs. 117/2026
  art. 77). They are used oldest first here, and the remainder expires on 31 December of
  year + 4.
- **Rates.** 26 % (D.L. 66/2014, art. 3). The part of a gain or loss due to Italian and
  white-list government bonds counts for 48.08 % of its amount, i.e. it is reduced by 51.92 %
  (D.L. 138/2011, art. 2; D.M. 13 December 2011; Circolare Agenzia delle Entrate 19/E of 27
  June 2014, which works the fund example 300 x 26.5 % -> base 258.72, tax 67.27). For a fund
  the share is the average share of public bonds it publishes; for a bond it is 1 or 0.
- **Which cost** (design note 20.5, checked on 23 December 2026).

  - *Amministrato*: the weighted average cost of each security (D.Lgs. 461/1997, art. 6, comma
    4; from 2027 D.Lgs. 117/2026, art. 306, comma 5).
  - *Dichiarativo*: for *redditi diversi* the units bought last are sold first (TUIR art. 67,
    comma 1-bis; from 2027 D.Lgs. 117/2026, art. 76, comma 2), here account by account.
  - Capital income on funds, in both regimes: the value sold minus the weighted average cost,
    **without charges** (D.P.R. 600/1973, art. 26-quinquies, and L. 77/1983, art. 10-ter;
    Circolare 21/E of 10 July 2014, pp. 17-19). The rest of the sale's result, charges included,
    is *redditi diversi*: a fund bought at 200 with 5 of charges and sold at 250 has 50 of
    capital income and a loss of 5. So a fund's sale can give two events.

- **Regimes.** *Amministrato* (D.Lgs. 461/1997, art. 6): the intermediary taxes each sale when
  it happens and keeps the account's losses balance; a later loss does not give back tax
  already withheld. *Dichiarativo*: gains and losses of a year are netted in the tax return,
  then earlier losses are used.
- **Not in force.** L. 111/2023, art. 5, plans one category of financial income; no
  implementing decree has done so (D.Lgs. 148/2026 does not). The rules below are applied to
  sales from 1 July 2014 (the 26 % rate) to 31 December 2027 only; anything else raises.
- **Non-harmonised funds** (a fund domiciled outside the EU and EEA, e.g. a US ETF) are taxed
  at progressive IRPEF rates: they are flagged and nothing is computed for them.

Taxes are rounded to the cent per sale (half up); bases keep exact decimals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency
from qrlab.instruments.identifiers import Isin
from qrlab.instruments.master import Instrument, InstrumentType
from qrlab.portfolio.ledger import LedgerHistory, RealisedGain, ToBase
from qrlab.portfolio.transactions import Transaction, TransactionKind
from qrlab.tax.italy_wealth import (
    WEALTH_RULES_CHECKED_ON,
    WEALTH_SOURCES,
    WEALTH_SOURCES_IT,
    Custody,
    WealthTaxes,
    parse_custody,
    wealth_taxes,
)
from qrlab.tax.lots import CostMethod, SaleCost, lots_table, sale_costs
from qrlab.tax.regime import (
    ColumnKind,
    Holdings,
    LabelRef,
    Paragraph,
    SourcesRef,
    TaxColumn,
    TaxInputs,
    TaxReport,
    TaxTable,
)

__all__ = [
    "COST_RULES_CHECKED_ON",
    "ITALY",
    "PUBLIC_BOND_REDUCTION",
    "RATE",
    "RULES_CHECKED_ON",
    "SOURCES",
    "SOURCES_IT",
    "Category",
    "ItalianRegime",
    "ItalianSettings",
    "LossLot",
    "Regime",
    "TaxEvent",
    "TaxPosition",
    "italian_tax_position",
    "italian_tax_report",
]

RATE = Decimal("0.26")
PUBLIC_BOND_REDUCTION = Decimal("0.5192")  # the public-bond share counts for 48.08 %
RULES_CHECKED_ON = date(2026, 11, 14)
COST_RULES_CHECKED_ON = date(2026, 12, 23)
_ROUNDING = Decimal("1e-9")  # below it a part of a result is rounding of 28-digit decimals
_FIRST_SALE, _LAST_SALE = date(2014, 7, 1), date(2027, 12, 31)
_CENT = Decimal("0.01")
_FUNDS = {InstrumentType.ETF, InstrumentType.FUND}
_EU_EEA = frozenset(
    {
        "AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GR", "HR", "HU", "IE",
        "IT", "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK", "IS", "LI", "NO",
    }
)  # fmt: skip
SOURCES = (
    "TUIR, D.P.R. 917/1986, artt. 44, 67, 68 (to 31/12/2026)",
    "Testo unico imposte sui redditi, D.Lgs. 117/2026, artt. 46, 76, 77 (from 1/1/2027)",
    "D.L. 66/2014, art. 3 (26 %)",
    "D.L. 138/2011, art. 2; D.M. 13/12/2011; Circolare AdE 19/E del 27/06/2014 (48.08 %)",
    "D.Lgs. 461/1997, art. 6 (regime amministrato)",
    "Average cost, amministrato: D.Lgs. 461/1997, art. 6, comma 4; from 2027 D.Lgs. 117/2026, "
    "art. 306, comma 5",
    "Most recent units first, dichiarativo: TUIR art. 67, comma 1-bis; from 2027 D.Lgs. 117/2026, "
    "art. 76, comma 2",
    "Capital income of funds without charges: D.P.R. 600/1973, art. 26-quinquies; L. 77/1983, "
    "art. 10-ter; Circolare AdE 21/E del 10/07/2014",
    "L. 111/2023, art. 5: unification of financial income not in force (checked 14/11/2026)",
)
SOURCES_IT = (
    "TUIR, D.P.R. 917/1986, artt. 44, 67, 68 (fino al 31/12/2026)",
    "Testo unico imposte sui redditi, D.Lgs. 117/2026, artt. 46, 76, 77 (dal 1/1/2027)",
    "D.L. 66/2014, art. 3 (26 %)",
    "D.L. 138/2011, art. 2; D.M. 13/12/2011; Circolare AdE 19/E del 27/06/2014 (48,08 %)",
    "D.Lgs. 461/1997, art. 6 (regime amministrato)",
    "Costo medio, amministrato: D.Lgs. 461/1997, art. 6, comma 4; dal 2027 D.Lgs. 117/2026, "
    "art. 306, comma 5",
    "Prima le quote più recenti, dichiarativo: TUIR art. 67, comma 1-bis; dal 2027 D.Lgs. "
    "117/2026, art. 76, comma 2",
    "Redditi di capitale dei fondi senza oneri: D.P.R. 600/1973, art. 26-quinquies; L. 77/1983, "
    "art. 10-ter; Circolare AdE 21/E del 10/07/2014",
    "L. 111/2023, art. 5: unificazione dei redditi finanziari non in vigore (verificato il "
    "14/11/2026)",
)
"""The same sources, in Italian, for reports in Italian."""


class Regime(Enum):
    """How the account is taxed."""

    AMMINISTRATO = "amministrato"
    DICHIARATIVO = "dichiarativo"


class Category(Enum):
    """Tax category of a realised result."""

    CAPITAL_INCOME = "redditi_di_capitale"
    OTHER_INCOME = "redditi_diversi"
    NOT_COMPUTED = "not_computed"  # a non-harmonised fund: progressive IRPEF rates


@dataclass(frozen=True)
class TaxEvent:
    """One sale, or one part of a fund's sale, and its tax, in the base currency.

    A fund's sale has up to two events: its capital income, which no charge reduces, and the
    rest, *redditi diversi*. The tax withheld is on the first, if there is one.

    ``gain`` is the result net of fees and before any tax (before fees too, for a fund's capital
    income); ``base`` the amount that counts
    after the public-bond reduction (a positive number for a gain, the deductible amount for
    a loss); ``offset`` the losses used against it; ``tax_due`` is ``None`` when not computed.
    """

    trade_date: date
    account: str
    isin: str
    category: Category
    gain: Decimal
    public_share: Decimal
    base: Decimal
    offset: Decimal
    tax_due: Decimal | None
    tax_withheld: Decimal

    @property
    def difference(self) -> Decimal:
        """Tax withheld minus tax due (0 when nothing is computed)."""
        return Decimal(0) if self.tax_due is None else self.tax_withheld - self.tax_due


@dataclass(frozen=True)
class LossLot:
    """Losses realised in one year: how much was used, expired and is left."""

    year: int
    amount: Decimal
    used: Decimal
    expired: Decimal

    @property
    def remaining(self) -> Decimal:
        """Amount still usable."""
        return self.amount - self.used - self.expired

    @property
    def expires(self) -> date:
        """Last day the losses can be used: 31 December of the fourth following year."""
        return date(self.year + 4, 12, 31)


@dataclass(frozen=True)
class TaxPosition:
    """The account's tax events, losses balance and totals on ``as_of``.

    ``lots`` are the sales with the units they took, in the *dichiarativo* regime;
    ``several_accounts`` the securities sold there that more than one account bought, since the
    most recent units are looked for account by account.
    """

    as_of: date
    regime: Regime
    events: tuple[TaxEvent, ...]
    losses: tuple[LossLot, ...]
    flagged: tuple[str, ...]
    sources: tuple[str, ...] = SOURCES
    lots: tuple[SaleCost, ...] = ()
    several_accounts: tuple[str, ...] = ()

    @property
    def tax_due(self) -> Decimal:
        """Total tax due on the computed events."""
        return sum((e.tax_due for e in self.events if e.tax_due is not None), Decimal(0))

    @property
    def tax_withheld(self) -> Decimal:
        """Total tax the export records on the sales."""
        return sum((e.tax_withheld for e in self.events), Decimal(0))

    @property
    def losses_remaining(self) -> Decimal:
        """Losses still usable on ``as_of``."""
        return sum((lot.remaining for lot in self.losses), Decimal(0))


class _Balance:
    """Loss lots by year, used oldest first, expiring after year + 4."""

    def __init__(self) -> None:
        self.lots: dict[int, list[Decimal]] = {}  # year -> [amount, used, expired]

    def add(self, year: int, amount: Decimal) -> None:
        self.lots.setdefault(year, [Decimal(0), Decimal(0), Decimal(0)])[0] += amount

    def expire(self, before_year: int) -> None:
        """Expire lots that cannot be used in ``before_year`` (realised before year - 4)."""
        for year, lot in self.lots.items():
            if year + 4 < before_year:
                lot[2] = lot[0] - lot[1]

    def use(self, amount: Decimal, year: int) -> Decimal:
        """Use up to ``amount`` of usable losses in ``year``; return the amount used."""
        self.expire(year)
        used = Decimal(0)
        for lot_year in sorted(self.lots):
            lot = self.lots[lot_year]
            free = lot[0] - lot[1] - lot[2]
            if lot_year > year or free <= 0 or used >= amount:
                continue
            take = min(free, amount - used)
            lot[1] += take
            used += take
        return used

    def result(self, as_of: date) -> tuple[LossLot, ...]:
        self.expire(as_of.year)
        return tuple(LossLot(y, *self.lots[y]) for y in sorted(self.lots))


def italian_tax_position(
    history: LedgerHistory,
    transactions: Sequence[Transaction],
    instruments: Mapping[Isin, Instrument],
    *,
    regime: Regime,
    public_share: Mapping[Isin, Decimal],
    as_of: date,
    to_base: ToBase,
) -> TaxPosition:
    """Return the tax events of every sale, the losses balance and the totals.

    Parameters
    ----------
    history, transactions
        The replayed ledger and the transactions it was replayed from (the sales' fees and
        withheld taxes are read from them).
    instruments
        Master data of every instrument sold: its type and domicile decide the category.
    regime
        How the account is taxed.
    public_share
        Share of Italian and white-list government bonds, in [0, 1], for every fund and bond
        sold (an equity fund declares 0). Nothing is assumed.
    as_of
        Date of the losses balance.
    to_base
        The converter the ledger used, for the costs and the withheld taxes.
    """
    if not isinstance(regime, Regime):
        raise ValidationError(f"regime must be a Regime, got {regime!r}")
    method = CostMethod.LIFO if regime is Regime.DICHIARATIVO else CostMethod.AVERAGE
    sales = sale_costs(transactions, method, to_base=to_base)
    events: list[TaxEvent] = []
    flagged: list[str] = []
    balance = _Balance()
    pending: dict[int, list[TaxEvent]] = {}  # dichiarativo: the year's events, netted later
    for gain, sale in zip(history.realised, sales, strict=True):  # both in the ledger's order
        for event in _classify(gain, sale, instruments, public_share):
            if event.category is Category.NOT_COMPUTED:
                flagged.append(event.isin)
                events.append(event)
            elif regime is Regime.DICHIARATIVO:
                pending.setdefault(sale.sold.year, []).append(event)
            else:
                events.append(_settle(event, balance))
    for year in sorted(pending):
        events += _settle_year(pending[year], balance, year)
    events.sort(key=lambda e: e.trade_date)
    return TaxPosition(
        as_of=as_of,
        regime=regime,
        events=tuple(events),
        losses=balance.result(as_of),
        flagged=tuple(sorted(set(flagged))),
        lots=tuple(s for s in sales if s.lots),
        several_accounts=_several_accounts(transactions) if method is CostMethod.LIFO else (),
    )


def _several_accounts(transactions: Sequence[Transaction]) -> tuple[str, ...]:
    """Return the securities sold that more than one account bought or received."""
    holders: dict[str, set[str]] = {}
    sold = set()
    for t in transactions:
        if t.isin is None:
            continue
        if t.kind in (TransactionKind.BUY, TransactionKind.TRANSFER_IN):
            holders.setdefault(t.isin.code, set()).add(t.account)
        elif t.kind is TransactionKind.SELL:
            sold.add(t.isin.code)
    return tuple(sorted(code for code in sold if len(holders.get(code, ())) > 1))


# --------------------------------------------------------------------------- the common shape
_LEFT, _RIGHT = "left", "right"
_EVENT_COLUMNS = (
    TaxColumn("date", "date", ColumnKind.DATE, _LEFT),
    TaxColumn("isin", "holding", ColumnKind.HOLDING, _LEFT),
    TaxColumn("category", "tax_category", ColumnKind.LABEL, _LEFT, prefix="tax_cat_"),
    TaxColumn("result", "tax_result", ColumnKind.MONEY, _RIGHT),
    TaxColumn("public_share", "tax_public_share", ColumnKind.SHARE, _RIGHT),
    TaxColumn("base", "tax_base", ColumnKind.MONEY, _RIGHT),
    TaxColumn("losses_used", "tax_offset", ColumnKind.MONEY, _RIGHT),
    TaxColumn("tax_due", "tax_due", ColumnKind.MONEY, _RIGHT),
    TaxColumn("tax_withheld", "tax_withheld", ColumnKind.MONEY, _RIGHT),
    TaxColumn("difference", "tax_difference", ColumnKind.MONEY, _RIGHT),
)
_TOTAL_COLUMNS = (
    TaxColumn("item", "", ColumnKind.LABEL, _LEFT),
    TaxColumn("value", "value", ColumnKind.MONEY, _RIGHT),
)
_LOSS_COLUMNS = (
    TaxColumn("year", "tax_year", ColumnKind.YEAR, _LEFT),
    TaxColumn("losses", "tax_amount", ColumnKind.MONEY, _RIGHT),
    TaxColumn("used", "tax_used", ColumnKind.MONEY, _RIGHT),
    TaxColumn("expired", "tax_expired", ColumnKind.MONEY, _RIGHT),
    TaxColumn("remaining", "tax_remaining", ColumnKind.MONEY, _RIGHT),
    TaxColumn("usable_until", "tax_usable_until", ColumnKind.DATE, _RIGHT),
)


def italian_tax_report(position: TaxPosition, wealth: WealthTaxes | None = None) -> TaxReport:
    """Describe an Italian tax position in the common shape (:mod:`qrlab.tax.regime`).

    The sentences, tables and scalars are those of the Italian section since phase 8.6a:
    the events (``tax_events``), the totals, and the losses balance (``losses_balance``, shown
    in the report only when there are lots). With ``wealth`` (design note 11.3) it adds the
    stamp duty and IVAFE: ``wealth_tax_items`` and ``wealth_tax_years``, their sentences and
    sources, and the scalars ``stamp_duty_last_year`` and ``ivafe_last_year`` (the securities'
    part; the cash of design note 20.1 has its own columns).
    """
    paragraphs = [
        Paragraph(
            "tax_intro",
            (
                ("regime", LabelRef(f"tax_regime_{position.regime.value}")),
                ("checked", RULES_CHECKED_ON),
            ),
        ),
        Paragraph("tax_rules"),
        Paragraph(
            f"tax_cost_{position.regime.value}",
            (("checked", COST_RULES_CHECKED_ON),),
        ),
    ]
    if position.regime is Regime.DICHIARATIVO:
        if position.several_accounts:
            paragraphs.append(
                Paragraph("tax_lifo_accounts", (("names", Holdings(position.several_accounts)),))
            )
        paragraphs.append(Paragraph("tax_estimate"))
    if position.flagged:
        paragraphs.append(Paragraph("tax_flagged", (("names", Holdings(position.flagged)),)))
    paragraphs.append(Paragraph("tax_sources", (("sources", SourcesRef()),)))
    events = TaxTable(
        "tax_events",
        _EVENT_COLUMNS,
        tuple(
            (
                e.trade_date,
                e.isin,
                e.category.value,
                e.gain,
                e.public_share,
                e.base,
                e.offset,
                e.tax_due,
                e.tax_withheld,
                e.difference,
            )
            for e in position.events
        ),
        file="tax_events",
        index="date",
        note="tax_events_note",
    )
    totals = TaxTable(
        "tax_totals",
        _TOTAL_COLUMNS,
        (
            ("tax_due", position.tax_due),
            ("tax_withheld", position.tax_withheld),
            ("tax_losses_remaining", position.losses_remaining),
        ),
    )
    losses = TaxTable(
        "tax_losses",
        _LOSS_COLUMNS,
        tuple(
            (lot.year, lot.amount, lot.used, lot.expired, lot.remaining, lot.expires)
            for lot in position.losses
        ),
        file="losses_balance",
        index="year",
        shown_when_empty=False,
    )
    italian = SOURCES_IT if position.sources == SOURCES else position.sources
    english = position.sources
    tables = [events, totals, losses]
    if position.regime is Regime.DICHIARATIVO:
        tables.insert(1, lots_table(position.lots, taxes_deducted=False))
    scalars = {
        "tax_due": position.tax_due,
        "tax_withheld": position.tax_withheld,
        "losses_remaining": position.losses_remaining,
    }
    if wealth is not None:
        paragraphs[-1:-1] = _wealth_paragraphs(wealth)
        tables += _wealth_tables(wealth)
        english, italian = (*english, *WEALTH_SOURCES), (*italian, *WEALTH_SOURCES_IT)
        if wealth.years:
            last = wealth.years[-1]
            scalars |= {"stamp_duty_last_year": last.stamp_duty, "ivafe_last_year": last.ivafe}
    return TaxReport(
        country="it",
        as_of=position.as_of,
        checked_on=RULES_CHECKED_ON,
        sources={"en": english, "it": italian},
        paragraphs=tuple(paragraphs),
        tables=tuple(tables),
        scalars=scalars,
    )


_WEALTH_ITEM_COLUMNS = (
    TaxColumn("year", "tax_year", ColumnKind.YEAR, _LEFT),
    TaxColumn("account", "tax_account", ColumnKind.TEXT, _LEFT),
    TaxColumn("tax", "tax_kind", ColumnKind.LABEL, _LEFT, prefix="tax_wealth_"),
    TaxColumn("holding", "holding", ColumnKind.HOLDING, _LEFT, none_label=""),
    TaxColumn("period_end", "tax_period_end", ColumnKind.DATE, _LEFT),
    TaxColumn("value", "value", ColumnKind.MONEY, _RIGHT),
    TaxColumn("days", "tax_days", ColumnKind.YEAR, _RIGHT),
    TaxColumn("rate", "tax_rate", ColumnKind.SHARE, _RIGHT, none_label="tax_wealth_fixed"),
    TaxColumn("amount", "tax_wealth_amount", ColumnKind.MONEY, _RIGHT),
)
_WEALTH_YEAR_COLUMNS = (
    TaxColumn("year", "tax_year", ColumnKind.YEAR, _LEFT),
    TaxColumn("stamp_duty", "tax_wealth_stamp_duty", ColumnKind.MONEY, _RIGHT),
    TaxColumn("ivafe", "tax_wealth_ivafe", ColumnKind.MONEY, _RIGHT),
    TaxColumn("ivafe_payable", "tax_ivafe_payable", ColumnKind.MONEY, _RIGHT),
    TaxColumn("stamp_duty_cash", "tax_wealth_stamp_duty_cash", ColumnKind.MONEY, _RIGHT),
    TaxColumn("ivafe_cash", "tax_wealth_ivafe_cash", ColumnKind.MONEY, _RIGHT),
    TaxColumn("credit", "tax_wealth_credit", ColumnKind.MONEY, _RIGHT),
    TaxColumn("ivafe_net", "tax_wealth_ivafe_net", ColumnKind.MONEY, _RIGHT),
)


def _wealth_paragraphs(wealth: WealthTaxes) -> list[Paragraph]:
    paragraphs = [
        Paragraph("tax_wealth_intro", (("checked", WEALTH_RULES_CHECKED_ON),)),
        Paragraph("tax_wealth_cash", (("accounts", ", ".join(wealth.cash_accounts)),))
        if wealth.cash_accounts
        else Paragraph("tax_wealth_no_cash"),
    ]
    if any(year.credit for year in wealth.years):
        paragraphs.append(Paragraph("tax_wealth_credit_note"))
    paragraphs.append(Paragraph("tax_wealth_notes"))
    if wealth.not_computed:
        years = ", ".join(str(year) for year in wealth.not_computed)
        paragraphs.append(Paragraph("tax_wealth_not_computed", (("years", years),)))
    return paragraphs


def _wealth_tables(wealth: WealthTaxes) -> list[TaxTable]:
    items = TaxTable(
        "tax_wealth_items",
        _WEALTH_ITEM_COLUMNS,
        tuple(
            (
                i.year,
                i.account,
                i.tax,
                None if i.holding is None else i.holding.code,
                i.period_end,
                i.value,
                i.days,
                i.rate,
                i.amount,
            )
            for i in wealth.items
        ),
        file="wealth_tax_items",
        index="year",
    )
    years = TaxTable(
        "tax_wealth_years",
        _WEALTH_YEAR_COLUMNS,
        tuple(
            (
                y.year,
                y.stamp_duty,
                y.ivafe,
                y.ivafe_payable,
                y.stamp_duty_cash,
                y.ivafe_cash,
                y.credit,
                y.ivafe_net,
            )
            for y in wealth.years
        ),
        file="wealth_tax_years",
        index="year",
        note="tax_wealth_years_note",
    )
    return [years, items]


@dataclass(frozen=True)
class ItalianSettings:
    """The Italian ``[parameters.tax]`` keys.

    The regime, the government-bond shares and, optionally, where each account is held
    (``custody``, design note 11.3).
    """

    regime: Regime
    public_share: Mapping[Isin, Decimal]
    custody: Mapping[str, Custody] | None = None


class ItalianRegime:
    """Italy, for an individual's securities account (:func:`italian_tax_position`)."""

    country = "it"
    keys = frozenset({"regime", "public_share"})
    optional_keys: frozenset[str] = frozenset({"custody"})
    base_currency: Currency | None = None

    def parse(self, table: Mapping[str, object]) -> ItalianSettings:
        """Read ``regime``, ``public_share`` (ISIN = share) and the optional ``custody``."""
        options = {r.value for r in Regime}
        value = table["regime"]
        if not isinstance(value, str) or value not in options:
            raise ValidationError(f"regime must be one of {sorted(options)}, got {value!r}")
        shares = table["public_share"]
        if not isinstance(shares, dict):
            raise ValidationError("[parameters.tax] public_share must be a table of ISIN = share")
        out = {}
        for code, share in shares.items():
            if type(share) not in (int, float) or not 0 <= share <= 1:
                raise ValidationError(f"public_share of {code} must be a number in [0, 1]")
            out[Isin(code)] = Decimal(repr(share))
        custody = parse_custody(table["custody"]) if "custody" in table else None
        return ItalianSettings(Regime(value), out, custody)

    def report(self, inputs: TaxInputs, settings: object) -> TaxReport:
        """Return the Italian tax position in the common shape."""
        if not isinstance(settings, ItalianSettings):
            raise ValidationError(f"Italian settings expected, got {settings!r}")
        position = italian_tax_position(
            inputs.history,
            inputs.transactions,
            inputs.instruments,
            regime=settings.regime,
            public_share=settings.public_share,
            as_of=inputs.as_of,
            to_base=inputs.to_base,
        )
        wealth = None
        if settings.custody is not None:
            if inputs.prices is None or inputs.max_price_age_days is None:
                raise ValidationError("custody needs the report's prices and price age limit")
            wealth = wealth_taxes(
                history=inputs.history,
                transactions=inputs.transactions,
                custody=settings.custody,
                prices=inputs.prices,
                to_base=inputs.to_base,
                max_price_age_days=inputs.max_price_age_days,
                as_of=inputs.as_of,
            )
        return italian_tax_report(position, wealth)


ITALY = ItalianRegime()
"""Italy's :class:`~qrlab.tax.regime.TaxRegime`."""


def _classify(
    gain: RealisedGain,
    sale: SaleCost,
    instruments: Mapping[Isin, Instrument],
    public_share: Mapping[Isin, Decimal],
) -> tuple[TaxEvent, ...]:
    """Return the events of one sale with their category and base, before any offset."""
    if not _FIRST_SALE <= gain.trade_date <= _LAST_SALE:
        raise ValidationError(
            f"sale of {gain.isin.code} on {gain.trade_date}: the rules here cover sales from "
            f"{_FIRST_SALE} to {_LAST_SALE} (checked on {RULES_CHECKED_ON})"
        )
    instrument = instruments.get(gain.isin)
    if instrument is None:
        raise ValidationError(f"{gain.isin.code} is sold but missing from the instruments file")
    withheld = sale.taxes
    # Net of fees, before tax; at the average cost, the ledger's own figure.
    by_lots = sale.value - sale.fees - sale.cost
    result = by_lots if sale.lots else gain.gain_base + withheld
    fund = instrument.instrument_type in _FUNDS
    if fund and instrument.domicile not in _EU_EEA:
        event = TaxEvent(
            gain.trade_date, gain.account, gain.isin.code, Category.NOT_COMPUTED, result,
            Decimal(0), Decimal(0), Decimal(0), None, withheld,
        )  # fmt: skip
        return (event,)
    share = Decimal(0)
    if fund or instrument.instrument_type is InstrumentType.BOND:
        if gain.isin not in public_share:
            raise ValidationError(
                f"{gain.isin.code}: give its public-bond share in [parameters.tax.public_share] "
                "(0 for an equity fund, 1 for a government bond)"
            )
        share = Decimal(public_share[gain.isin])
        if not Decimal(0) <= share <= Decimal(1):
            raise ValidationError(f"{gain.isin.code}: public-bond share must be in [0, 1]")
    parts = [(Category.OTHER_INCOME, result)]
    if fund and (income := sale.value - sale.average_price_cost) > 0:
        parts = [(Category.CAPITAL_INCOME, income)]
        if abs(result - income) > _ROUNDING:
            parts.append((Category.OTHER_INCOME, result - income))
    return tuple(
        TaxEvent(
            gain.trade_date, gain.account, gain.isin.code, category, amount, share,
            abs(amount) * (Decimal(1) - share * PUBLIC_BOND_REDUCTION), Decimal(0), None,
            withheld if k == 0 else Decimal(0),
        )
        for k, (category, amount) in enumerate(parts)
    )  # fmt: skip


def _tax(amount: Decimal) -> Decimal:
    return (amount * RATE).quantize(_CENT, rounding=ROUND_HALF_UP)


def _settle(event: TaxEvent, balance: _Balance) -> TaxEvent:
    """Amministrato: tax one sale when it happens, using or adding losses."""
    year = event.trade_date.year
    if event.gain <= 0:
        balance.add(year, event.base)
        return _with(event, Decimal(0), Decimal(0))
    if event.category is Category.CAPITAL_INCOME:
        return _with(event, Decimal(0), _tax(event.base))
    offset = balance.use(event.base, year)
    return _with(event, offset, _tax(event.base - offset))


def _settle_year(events: list[TaxEvent], balance: _Balance, year: int) -> list[TaxEvent]:
    """Dichiarativo: net the year's other-income results, then use earlier losses.

    Capital income is taxed in full. The year's other-income gains and losses are netted; a
    net loss joins the losses balance, a net gain is reduced by earlier losses, oldest first.
    The year's tax is spread over its gains in proportion to their bases, to the cent, with
    the rounding remainder on the last gain, so that the events add up to the year's tax.
    """
    out = [
        _with(e, Decimal(0), _tax(e.base)) for e in events if e.category is Category.CAPITAL_INCOME
    ]
    others = [e for e in events if e.category is Category.OTHER_INCOME]
    gains = [e for e in others if e.gain > 0]
    gross = sum((e.base for e in gains), Decimal(0))
    net = gross - sum((e.base for e in others if e.gain <= 0), Decimal(0))
    out += [_with(e, Decimal(0), Decimal(0)) for e in others if e.gain <= 0]
    if net <= 0:
        if net < 0:
            balance.add(year, -net)
        out += [_with(e, e.base, Decimal(0)) for e in gains]
        return out
    taxable = net - balance.use(net, year)
    total = _tax(taxable)
    spent = Decimal(0)
    for k, e in enumerate(gains):
        weight = e.base / gross
        tax = total - spent if k == len(gains) - 1 else (total * weight).quantize(_CENT)
        spent += tax
        out.append(_with(e, e.base - taxable * weight, tax))
    return out


def _with(event: TaxEvent, offset: Decimal, tax: Decimal) -> TaxEvent:
    return TaxEvent(
        event.trade_date, event.account, event.isin, event.category, event.gain,
        event.public_share, event.base, offset, tax, event.tax_withheld,
    )  # fmt: skip
