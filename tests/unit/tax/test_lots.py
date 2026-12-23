"""Which units count as sold (design 20.5), by hand. All data synthetic, EUR.

**The note's example.** Buy 100 at 10 (B1, charges 5), then 100 at 14 (B2, charges 5): 2,410 in
all. Sell 120 at 15 (S1, charges 6), so 1,794 net; then the other 80 at 15 (S2, no charges).

| Method | Cost of S1 | Gain of S1 | Cost left | Gain of S2 |
|---|---:|---:|---:|---:|
| average | 120 x 2,410 / 200 = 1,446 | 348 | 964 | 236 |
| fifo | 1,005 + 20 x 14.05 = 1,286 | 508 | 1,124 | 76 |
| lifo | 1,405 + 20 x 10.05 = 1,606 | 188 | 804 | 396 |
| specific, 40 of B1 and 80 of B2 | 402 + 1,124 = 1,526 | 268 | 884 | 316 |

Every method gives 584 in total.

**A split between two purchases.** 100 at 10, two for one, 50 at 6, sell 100: 520 at average
(100 x 1,300 / 250), 500 first in first out (100 x 5), 550 last in first out (50 x 6 + 50 x 5).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency, Money
from qrlab.instruments.identifiers import Isin
from qrlab.portfolio.ledger import replay
from qrlab.portfolio.transactions import Transaction, TransactionKind
from qrlab.tax.lots import CostMethod, SaleCost, fifo_sales, sale_costs
from support.portfolio import tx

K = TransactionKind
EUR = Currency("EUR")
X, Y = Isin("IE0000000012"), Isin("US0000000044")
D = Decimal
LOTS = (CostMethod.FIFO, CostMethod.LIFO, CostMethod.SPECIFIC)


def eur(amount: str | int | Decimal) -> Money:
    return Money(D(amount), EUR)


def same(amount: Money, on: date) -> Money:
    return amount


def buy(
    name: str, day: date, units: str, price: str, fees: str = "0", *, isin: Isin = X
) -> Transaction:
    return tx(name, day, K.BUY, isin=isin, quantity=units, price=eur(price), fees=eur(fees))


def sell(
    name: str, day: date, units: str, price: str, fees: str = "0", *, isin: Isin = X
) -> Transaction:
    return tx(name, day, K.SELL, isin=isin, quantity=units, price=eur(price), fees=eur(fees))


EXAMPLE = [
    tx("d", date(2022, 1, 3), K.DEPOSIT, amount=eur(9000)),
    buy("B1", date(2022, 1, 10), "100", "10", "5"),
    buy("B2", date(2024, 3, 1), "100", "14", "5"),
    sell("S1", date(2024, 9, 2), "120", "15", "6"),
    sell("S2", date(2024, 10, 1), "80", "15"),
]
PICKS = {"S1": {"B1": D(40), "B2": D(80)}, "S2": {"B1": D(60), "B2": D(20)}}


def _costs(
    rows: list[Transaction],
    method: CostMethod,
    picks: Mapping[str, Mapping[str, Decimal]] | None = None,
) -> tuple[SaleCost, ...]:
    return sale_costs(rows, method, to_base=same, picks=picks)


# --------------------------------------------------------------------------- by hand
@pytest.mark.parametrize(
    ("method", "cost", "gain", "left", "second"),
    [
        (CostMethod.AVERAGE, 1446, 348, 964, 236),
        (CostMethod.FIFO, 1286, 508, 1124, 76),
        (CostMethod.LIFO, 1606, 188, 804, 396),
        (CostMethod.SPECIFIC, 1526, 268, 884, 316),
    ],
)
def test_the_notes_example(
    method: CostMethod, cost: int, gain: int, left: int, second: int
) -> None:
    picks = PICKS if method is CostMethod.SPECIFIC else None
    first, last = _costs(EXAMPLE, method, picks)
    assert (first.sale, first.sold, first.quantity) == ("S1", date(2024, 9, 2), D(120))
    assert (first.value, first.fees, first.cost) == (D(1800), D(6), D(cost))
    assert first.value - first.fees - first.cost == gain
    assert last.cost == left  # the second sale takes everything left
    assert last.value - last.cost == second
    assert gain + second == 584


def test_the_lots_of_a_sale() -> None:
    fifo, lifo = (_costs(EXAMPLE, m)[0] for m in (CostMethod.FIFO, CostMethod.LIFO))
    assert [(p.lot, p.acquired, p.units, p.cost) for p in fifo.lots] == [
        ("B1", date(2022, 1, 10), D(100), D(1005)),
        ("B2", date(2024, 3, 1), D(20), D(281)),
    ]
    assert [(p.lot, p.units, p.price_cost, p.charges) for p in lifo.lots] == [
        ("B2", D(100), D(1400), D(5)),
        ("B1", D(20), D(200), D(1)),
    ]
    assert [fifo.part(p, D(1794)) for p in fifo.lots] == [1495, 299]  # by units


def test_the_average_without_charges() -> None:
    """Italian funds need it whatever the method: 120 x 2,400 / 200 = 1,440, charges 6."""
    for method in CostMethod:
        picks = PICKS if method is CostMethod.SPECIFIC else None
        first = _costs(EXAMPLE, method, picks)[0]
        assert [first.average_price_cost, first.average_charges] == [D(1440), D(6)]
    assert _costs(EXAMPLE, CostMethod.AVERAGE)[0].lots == ()


@pytest.mark.parametrize(
    ("method", "cost"),
    [(CostMethod.AVERAGE, 520), (CostMethod.FIFO, 500), (CostMethod.LIFO, 550)],
)
def test_a_split_between_two_purchases(method: CostMethod, cost: int) -> None:
    rows = [
        EXAMPLE[0],
        buy("B1", date(2022, 1, 10), "100", "10"),
        tx("P", date(2023, 1, 2), K.SPLIT, isin=X, quantity="2"),
        buy("B2", date(2024, 3, 1), "50", "6"),
        sell("S1", date(2024, 9, 2), "100", "7"),
    ]
    assert _costs(rows, method)[0].cost == cost


def test_transfers() -> None:
    """In at an original cost of 8 (value 12); 50 out last in first out; then 100 sold.

    B1 100 at 10, T 100 at 8. The 50 out take T. The sale takes the other 50 of T (400) and 50
    of B1 (500).
    """
    rows = [
        EXAMPLE[0],
        buy("B1", date(2022, 1, 10), "100", "10"),
        tx("T", date(2023, 1, 2), K.TRANSFER_IN, isin=X, quantity="100", price=eur(12),
           cost=eur(8)),
        tx("O", date(2023, 2, 1), K.TRANSFER_OUT, isin=X, quantity="50", price=eur(12)),
        sell("S1", date(2024, 9, 2), "100", "15"),
    ]  # fmt: skip
    (sale,) = _costs(rows, CostMethod.LIFO)
    assert [(p.lot, p.units, p.cost) for p in sale.lots] == [
        ("T", D(50), D(400)),
        ("B1", D(50), D(500)),
    ]
    picked = {"O": {"B1": D(50)}, "S1": {"T": D(100)}}
    (sale,) = _costs(rows, CostMethod.SPECIFIC, picked)
    assert sale.cost == 800


def test_sales_not_named_use_first_in_first_out() -> None:
    first, last = _costs(EXAMPLE, CostMethod.SPECIFIC, {"S2": {"B2": D(80)}})
    assert first.cost == 1286
    assert last.cost == 1124


def test_amounts_are_converted_on_their_own_dates() -> None:
    """100 at 10 USD at 0.90, sold at 12 USD at 0.80: cost 900, value 960, fees 5 USD = 4."""
    rates = {date(2024, 1, 2): D("0.9"), date(2024, 6, 3): D("0.8")}

    def convert(amount: Money, on: date) -> Money:
        return amount if amount.currency == EUR else Money(amount.amount * rates[on], EUR)

    def usd(amount: str) -> Money:
        return Money.of(amount, "USD")

    rows = [
        tx("B", date(2024, 1, 2), K.BUY, isin=Y, quantity="100", price=usd("10")),
        tx("S", date(2024, 6, 3), K.SELL, isin=Y, quantity="100", price=usd("12"), fees=usd("5")),
    ]
    (sale,) = sale_costs(rows, CostMethod.FIFO, to_base=convert)
    assert [sale.cost, sale.value, sale.fees] == [D(900), D(960), D(4)]


# --------------------------------------------------------------------------- properties
def _random_trades(rng: np.random.Generator) -> list[Transaction]:
    """Return 40 trades of two instruments with charges and splits, ending with nothing held."""
    day = date(2020, 1, 1)
    held: dict[Isin, Decimal] = {X: D(0), Y: D(0)}
    rows = [tx("d", day, K.DEPOSIT, amount=eur(10**9))]
    for i in range(40):
        day += timedelta(days=int(rng.integers(0, 40)))
        isin = X if rng.random() < 0.5 else Y
        price, fees = str(int(rng.integers(5, 50))), str(int(rng.integers(0, 9)))
        draw = rng.random()
        if held[isin] and draw < 0.1:
            rows.append(tx(f"p{i}", day, K.SPLIT, isin=isin, quantity="2"))
            held[isin] *= 2
        elif held[isin] and draw < 0.5:
            units = D(int(rng.integers(1, int(held[isin]) + 1)))
            rows.append(sell(f"s{i}", day, str(units), price, fees, isin=isin))
            held[isin] -= units
        else:
            units = D(int(rng.integers(1, 200)))
            rows.append(buy(f"b{i}", day, str(units), price, fees, isin=isin))
            held[isin] += units
    for isin, left in held.items():
        if left > 0:
            rows.append(sell(f"end{isin.code}", day, str(left), "20", isin=isin))
    return rows


def test_every_method_spends_the_same_cost(rng: np.random.Generator) -> None:
    """Once everything is sold the costs add up to what was paid, with every method."""
    near = D("1e-15")
    for _ in range(20):
        rows = _random_trades(rng)
        paid = D(0)
        for t in rows:
            if t.kind is K.BUY and t.quantity is not None and t.price is not None:
                paid += t.quantity * t.price.amount + t.fees.amount
        ledger = replay(rows, base=EUR, to_base=same).realised
        for method in CostMethod:
            sales = _costs(rows, method, {} if method is CostMethod.SPECIFIC else None)
            assert abs(sum(s.cost for s in sales) - paid) < near
            for sale in sales:
                if method is not CostMethod.AVERAGE:
                    assert sum(p.units for p in sale.lots) == sale.quantity
        for sale, gain in zip(_costs(rows, CostMethod.AVERAGE), ledger, strict=True):
            assert abs(sale.cost - gain.cost_base) < near
            assert abs(sale.value - sale.fees - gain.proceeds_base) < near


def test_the_holding_periods_match_the_fifo_lots(rng: np.random.Generator) -> None:
    rows = _random_trades(rng)
    for ages, costs in zip(fifo_sales(rows), _costs(rows, CostMethod.FIFO), strict=True):
        assert ages.lots == tuple((p.acquired, p.units) for p in costs.lots)


# --------------------------------------------------------------------------- errors
@pytest.mark.parametrize(
    ("picks", "match"),
    [
        ({"S1": {"B1": D(40), "B2": D(70)}}, "S1: the lots named hold 110 units, not the 120"),
        ({"S1": {"B1": D(110), "B2": D(10)}}, "S1: lot B1 has 100 units left, not 110"),
        ({"S1": {"B1": D(100), "B9": D(20)}}, "S1: B9 is not an open lot of IE0000000012"),
        (
            {"S1": {"B1": D(100), "B2": D(20)}, "S2": {"B1": D(80)}},
            "S2: B1 is not an open lot",
        ),
        ({"S9": {"B1": D(1)}}, r"no sale or transfer out has the id \['S9'\]"),
        ({"B1": {"B1": D(1)}}, r"no sale or transfer out has the id \['B1'\]"),
        ({"S1": {"B1": D(-1), "B2": D(121)}}, "S1: the units of lot B1 must be above 0"),
    ],
)
def test_wrong_lots_raise(picks: dict[str, dict[str, Decimal]], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        _costs(EXAMPLE, CostMethod.SPECIFIC, picks)


def test_a_lot_bought_after_the_sale_raises() -> None:
    rows = [*EXAMPLE[:2], sell("S1", date(2022, 6, 1), "50", "12"), EXAMPLE[2]]
    with pytest.raises(ValidationError, match="S1: B2 is not an open lot"):
        _costs(rows, CostMethod.SPECIFIC, {"S1": {"B2": D(50)}})


def test_lots_need_the_specific_method() -> None:
    for method in (CostMethod.AVERAGE, CostMethod.FIFO, CostMethod.LIFO):
        with pytest.raises(ValidationError, match="only with the method specific"):
            _costs(EXAMPLE, method, PICKS)


def test_selling_more_than_is_held_raises() -> None:
    rows = [*EXAMPLE[:2], sell("S1", date(2022, 6, 1), "101", "12")]
    for method in LOTS:
        with pytest.raises(ValidationError, match="S1: 101 units sold, more than held"):
            _costs(rows, method)
