"""Which units a sale takes, and what they cost (phases 9.2, 9.3 and 20.5).

The ledger keeps an average cost (:mod:`qrlab.portfolio.ledger`). Some tax rules ask how long
the units sold were held, and some take the cost of particular units. Here every purchase or
transfer in is a **lot**, per account and instrument, and a sale or a transfer out takes units
from the open lots by a :class:`CostMethod`; a split scales the units of every open lot.

- :func:`fifo_sales` matches first in, first out, for the holding periods.
- :func:`sale_costs` gives each sale its cost, in the base currency at the rate of each
  purchase date, purchase charges included, as in the ledger. A sale's proceeds are spread over
  its lots by units.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.instruments.identifiers import Isin
from qrlab.portfolio.ledger import ToBase
from qrlab.portfolio.transactions import Transaction, TransactionKind
from qrlab.tax.regime import ColumnKind, TaxColumn, TaxTable

__all__ = [
    "CostMethod",
    "FifoSale",
    "LotUsed",
    "SaleCost",
    "add_months",
    "fifo_sales",
    "lots_table",
    "sale_costs",
]

_K = TransactionKind
_ZERO = Decimal(0)
Picks = Mapping[str, Mapping[str, Decimal]]
"""Sale (or transfer out) id to the units it takes of each lot, by the purchase's id."""


class CostMethod(Enum):
    """Which units count as sold first."""

    AVERAGE = "average"  # no particular ones: the average cost of all the units held
    FIFO = "fifo"  # the oldest
    LIFO = "lifo"  # the most recent
    SPECIFIC = "specific"  # the ones named; the oldest for a sale that names none


@dataclass(frozen=True)
class FifoSale:
    """A sale and the lots it took: ``(acquisition date, units)``, oldest first."""

    sold: date
    account: str
    isin: str
    quantity: Decimal
    lots: tuple[tuple[date, Decimal], ...]

    @property
    def latest_acquisition(self) -> date:
        """The acquisition date of the youngest units sold."""
        return max(day for day, _ in self.lots) if self.lots else date.min

    def units_held(self, months: int) -> Decimal:
        """Units sold that were held at least ``months`` calendar months."""
        return sum(
            (units for day, units in self.lots if add_months(day, months) <= self.sold),
            Decimal(0),
        )


@dataclass(frozen=True)
class LotUsed:
    """Units of one lot taken by a sale, and their cost in the base currency.

    ``units`` are units of the sale date, after any split. ``charges`` are the purchase's fees
    and taxes; a transfer in has none, since its cost already includes them.
    """

    lot: str
    acquired: date
    units: Decimal
    price_cost: Decimal
    charges: Decimal

    @property
    def cost(self) -> Decimal:
        """The cost, purchase charges included."""
        return self.price_cost + self.charges


@dataclass(frozen=True)
class SaleCost:
    """A sale, its value and its cost, in the base currency.

    ``value`` is before the sale's ``fees`` and ``taxes``. ``lots`` are the units it took (none
    with the average cost). ``average_price_cost`` and ``average_charges`` are the average cost
    of the units sold, without and for the purchase charges, whatever the method: the capital
    income of Italian funds needs them.
    """

    sale: str
    sold: date
    account: str
    isin: Isin
    quantity: Decimal
    value: Decimal
    fees: Decimal
    taxes: Decimal
    lots: tuple[LotUsed, ...]
    average_price_cost: Decimal
    average_charges: Decimal

    @property
    def cost(self) -> Decimal:
        """The cost of the units sold by the method used, purchase charges included."""
        if not self.lots:
            return self.average_price_cost + self.average_charges
        return sum((lot.cost for lot in self.lots), _ZERO)

    def part(self, lot: LotUsed, amount: Decimal) -> Decimal:
        """Return the share of ``amount`` that belongs to ``lot``, by units."""
        return amount * lot.units / self.quantity


def add_months(day: date, months: int) -> date:
    """Return ``day`` plus calendar ``months`` (the 31st becomes the month's last day)."""
    index = day.month - 1 + months
    year, month = day.year + index // 12, index % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def fifo_sales(transactions: Iterable[Transaction]) -> tuple[FifoSale, ...]:
    """Return every sale (not transfer out) with the lots it took, first in, first out."""
    return tuple(
        FifoSale(
            t.trade_date,
            t.account,
            isin.code,
            quantity,
            tuple((piece.lot.day, piece.units) for piece in pieces),
        )
        for t, isin, quantity, pieces in _matched(transactions, CostMethod.FIFO, {})
        if t.kind is _K.SELL
    )


def sale_costs(
    transactions: Sequence[Transaction],
    method: CostMethod,
    *,
    to_base: ToBase,
    picks: Picks | None = None,
) -> tuple[SaleCost, ...]:
    """Return the value and the cost of every sale, in the order of the transactions.

    Parameters
    ----------
    transactions
        The account's transactions, in date order with unique ids, as the ledger replays them.
    method
        Which units count as sold. With :attr:`CostMethod.AVERAGE` the costs are the ledger's.
    to_base
        The converter the ledger used.
    picks
        With :attr:`CostMethod.SPECIFIC` only: for a sale or a transfer out, by its id, the
        units it takes of each lot, by the id of the purchase or transfer in. They are units of
        the sale date and must add up to it. The others go first in, first out.

    Raises
    ------
    ValidationError
        More units sold than held, or ``picks`` that do not fit the transactions.
    """
    named = {} if picks is None else picks
    if named and method is not CostMethod.SPECIFIC:
        raise ValidationError("lots can be named only with the method specific")
    leaving = {t.id for t in transactions if t.kind in (_K.SELL, _K.TRANSFER_OUT)}
    unknown = sorted(set(named) - leaving)
    if unknown:
        raise ValidationError(f"no sale or transfer out has the id {unknown}")

    paid: dict[str, tuple[Decimal, Decimal]] = {}  # lot id -> its price part and its charges
    pools: dict[tuple[str, Isin], _Pool] = {}
    averages: dict[str, tuple[Decimal, Decimal]] = {}  # sale id -> the same two, at the average
    for t in transactions:
        if t.isin is None or t.quantity is None:
            continue
        pool = pools.setdefault((t.account, t.isin), _Pool())
        if t.kind in (_K.BUY, _K.TRANSFER_IN):
            paid[t.id] = _paid(t, t.quantity, to_base)
            pool.add(t.quantity, *paid[t.id])
        elif t.kind is _K.SPLIT:
            pool.units *= t.quantity
        else:
            if t.quantity > pool.units:
                raise ValidationError(
                    f"{t.id}: {t.quantity} units sold, more than held ({pool.units})"
                )
            averages[t.id] = pool.take(t.quantity)

    out = []
    for t, isin, quantity, pieces in _matched(transactions, method, named):
        if t.kind is not _K.SELL or t.price is None:
            continue
        value = Money(quantity * t.price.amount, t.price.currency)
        lots = tuple(
            LotUsed(
                piece.lot.id,
                piece.lot.day,
                piece.units,
                *(part * piece.units / piece.lot.bought for part in paid[piece.lot.id]),
            )
            for piece in pieces
        )
        out.append(
            SaleCost(
                t.id,
                t.trade_date,
                t.account,
                isin,
                quantity,
                to_base(value, t.trade_date).amount,
                _charge(t.fees, t.trade_date, to_base),
                _charge(t.taxes, t.trade_date, to_base),
                () if method is CostMethod.AVERAGE else lots,
                *averages[t.id],
            )
        )
    return tuple(out)


_COLUMNS = (
    TaxColumn("date", "date", ColumnKind.DATE, "left"),
    TaxColumn("isin", "holding", ColumnKind.HOLDING, "left"),
    TaxColumn("acquired", "lots_acquired", ColumnKind.DATE, "left"),
    TaxColumn("units", "lots_units", ColumnKind.NUMBER, "right"),
    TaxColumn("cost", "lots_cost", ColumnKind.MONEY, "right"),
    TaxColumn("proceeds", "lots_proceeds", ColumnKind.MONEY, "right"),
    TaxColumn("gain", "lots_gain", ColumnKind.MONEY, "right"),
)


def lots_table(sales: Iterable[SaleCost], *, taxes_deducted: bool) -> TaxTable:
    """Return the table ``tax_lots``: every sale's lots with their cost, proceeds and gain.

    The proceeds are net of the sale's fees and, when ``taxes_deducted``, of its taxes.
    """
    rows = []
    for sale in sales:
        net = sale.value - sale.fees - (sale.taxes if taxes_deducted else _ZERO)
        for lot in sale.lots:
            proceeds = sale.part(lot, net)
            rows.append(
                (sale.sold, sale.isin.code, lot.acquired, lot.units, lot.cost, proceeds,
                 proceeds - lot.cost)
            )  # fmt: skip
    return TaxTable(
        "tax_lots",
        _COLUMNS,
        tuple(rows),
        file="tax_lots",
        index="date",
        note="tax_lots_note",
        shown_when_empty=False,
    )


# --------------------------------------------------------------------------- the matching
@dataclass
class _Lot:
    id: str
    day: date
    bought: Decimal  # the units acquired, scaled by later splits
    left: Decimal


@dataclass(frozen=True)
class _Piece:
    lot: _Lot
    units: Decimal


@dataclass
class _Pool:
    """The units held and their cost, for the average."""

    units: Decimal = _ZERO
    price: Decimal = _ZERO
    charges: Decimal = _ZERO

    def add(self, units: Decimal, price: Decimal, charges: Decimal) -> None:
        self.units += units
        self.price += price
        self.charges += charges

    def take(self, units: Decimal) -> tuple[Decimal, Decimal]:
        price, charges = self.price * units / self.units, self.charges * units / self.units
        self.units -= units
        self.price -= price
        self.charges -= charges
        if self.units == 0:  # as the ledger drops a closed position, with any rounding left
            self.price = self.charges = _ZERO
        return price, charges


def _matched(
    transactions: Iterable[Transaction], method: CostMethod, picks: Picks
) -> Iterator[tuple[Transaction, Isin, Decimal, tuple[_Piece, ...]]]:
    """Yield every sale and transfer out with the units it takes from the open lots."""
    held: dict[tuple[str, Isin], list[_Lot]] = {}
    for t in transactions:
        if t.isin is None or t.quantity is None:
            continue
        lots = held.setdefault((t.account, t.isin), [])
        if t.kind in (_K.BUY, _K.TRANSFER_IN):
            lots.append(_Lot(t.id, t.trade_date, t.quantity, t.quantity))
        elif t.kind is _K.SPLIT:
            for lot in lots:
                lot.bought *= t.quantity
                lot.left *= t.quantity
        else:  # with a quantity and an instrument, only sales and transfers out are left
            if t.id in picks:
                pieces = _named(t.id, t.isin, t.quantity, lots, picks[t.id])
            else:
                pieces = _in_order(t.quantity, lots[::-1] if method is CostMethod.LIFO else lots)
            for piece in pieces:
                piece.lot.left -= piece.units
            lots[:] = [lot for lot in lots if lot.left > 0]
            yield t, t.isin, t.quantity, pieces


def _in_order(needed: Decimal, lots: Iterable[_Lot]) -> tuple[_Piece, ...]:
    pieces = []
    for lot in lots:
        if needed <= 0:
            break
        take = min(lot.left, needed)
        pieces.append(_Piece(lot, take))
        needed -= take
    return tuple(pieces)


def _named(
    sale: str, isin: Isin, quantity: Decimal, lots: Iterable[_Lot], units: Mapping[str, Decimal]
) -> tuple[_Piece, ...]:
    """Return the lots a sale names, checked against the open ones."""
    open_lots = {lot.id: lot for lot in lots}
    pieces = []
    for name, wanted in units.items():
        lot = open_lots.get(name)
        if lot is None:
            raise ValidationError(f"{sale}: {name} is not an open lot of {isin.code}")
        if wanted <= 0:
            raise ValidationError(f"{sale}: the units of lot {name} must be above 0")
        if wanted > lot.left:
            raise ValidationError(f"{sale}: lot {name} has {lot.left} units left, not {wanted}")
        pieces.append(_Piece(lot, wanted))
    total = sum(units.values(), _ZERO)
    if total != quantity:
        raise ValidationError(f"{sale}: the lots named hold {total} units, not the {quantity} sold")
    return tuple(pieces)


# --------------------------------------------------------------------------- amounts
def _charge(amount: Money, day: date, to_base: ToBase) -> Decimal:
    return to_base(amount, day).amount if amount.amount else _ZERO


def _paid(t: Transaction, quantity: Decimal, to_base: ToBase) -> tuple[Decimal, Decimal]:
    """Return what a lot cost in the base currency: the price part and the charges.

    As in the ledger: a transfer in costs its original cost if given, else its market value, and
    its own charges are not part of it.
    """
    price = t.cost if t.cost is not None else t.price
    if price is None:  # pragma: no cover - guaranteed by Transaction validation
        raise ValidationError(f"{t.id}: missing price")
    cost = to_base(Money(quantity * price.amount, price.currency), t.trade_date).amount
    if t.kind is _K.TRANSFER_IN:
        return cost, _ZERO
    return cost, _charge(t.fees, t.trade_date, to_base) + _charge(t.taxes, t.trade_date, to_base)
