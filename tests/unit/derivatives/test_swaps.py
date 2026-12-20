"""A plain interest-rate swap on one curve (note 22.8): hand examples, identities, QuantLib."""

from __future__ import annotations

import math

import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import Swap, ZeroCurve, annuity, dv01, par_rate, swap_value

ql = pytest.importorskip("QuantLib")

FLAT = ZeroCurve((1.0, 30.0), (0.03, 0.03), below_first="flat")
SLOPED = ZeroCurve((1.0, 2.0, 5.0, 10.0, 30.0), (0.02, 0.023, 0.028, 0.031, 0.033),
                   below_first="flat")  # fmt: skip
NEGATIVE = ZeroCurve((1.0, 2.0, 5.0, 10.0, 30.0), (-0.006, -0.005, -0.003, 0.001, 0.004),
                     below_first="flat")  # fmt: skip


def _payer(maturity: float, rate: float, per_year: int = 1, notional: float = 100.0) -> Swap:
    return Swap(maturity, rate, per_year, "payer", notional)


# --- Example A of the note: flat 3 %, 5 years, annual, notional 100 -------------------------


def test_example_a_annuity_and_par_rate() -> None:
    assert annuity(FLAT, 5, 1) == pytest.approx(4.573770, abs=5e-7)
    assert par_rate(FLAT, 5, 1) == pytest.approx(0.03045453, abs=5e-9)
    # On a flat continuously compounded curve the annual par rate is e^z - 1.
    assert par_rate(FLAT, 5, 1) == pytest.approx(math.exp(0.03) - 1, abs=1e-13)


def test_example_a_payer_after_parallel_moves() -> None:
    swap = _payer(5, par_rate(FLAT, 5, 1))
    assert swap_value(swap, FLAT) == pytest.approx(0.0, abs=1e-12)
    assert swap_value(swap, FLAT.shifted(0.01)) == pytest.approx(4.5999, abs=5e-5)
    assert swap_value(swap, FLAT.shifted(-0.01)) == pytest.approx(-4.8300, abs=5e-5)
    assert dv01(swap, FLAT) == pytest.approx(0.04712, abs=5e-6)


def test_example_a_paid_twice_a_year() -> None:
    assert par_rate(FLAT, 5, 2) == pytest.approx(0.03022613, abs=5e-9)


# --- Example B: the 10-year swap behind the shock-lab overlay ------------------------------


def test_example_b_ten_year_payer() -> None:
    assert annuity(FLAT, 10, 1) == pytest.approx(8.510450, abs=5e-7)
    swap = _payer(10, par_rate(FLAT, 10, 1), notional=1.0)
    assert swap_value(swap, FLAT.shifted(0.01)) == pytest.approx(0.08366038, abs=5e-9)
    assert swap_value(swap, FLAT.shifted(-0.01)) == pytest.approx(-0.09200324, abs=5e-9)
    off_market = _payer(10, 0.02, notional=1.0)
    assert swap_value(off_market, FLAT) == pytest.approx(0.08897279, abs=5e-9)


# --- Identities ----------------------------------------------------------------------------


@pytest.mark.parametrize("curve", [FLAT, SLOPED, NEGATIVE])
@pytest.mark.parametrize(("maturity", "per_year"), [(1, 1), (2, 2), (7, 4), (10, 1), (30, 2)])
def test_identities(curve: ZeroCurve, maturity: int, per_year: int) -> None:
    k = par_rate(curve, maturity, per_year)
    payer = Swap(maturity, k + 0.004, per_year, "payer", 3.0)
    receiver = Swap(maturity, k + 0.004, per_year, "receiver", 3.0)
    assert swap_value(payer, curve) + swap_value(receiver, curve) == pytest.approx(0.0, abs=1e-14)
    assert swap_value(Swap(maturity, k, per_year, "payer"), curve) == pytest.approx(0, abs=1e-14)
    # dV/dK = -N A for a payer, exactly: the value is linear in the fixed rate.
    a = annuity(curve, maturity, per_year)
    assert swap_value(payer, curve) == pytest.approx(-3.0 * 0.004 * a, abs=1e-13)
    assert dv01(payer, curve) > 0 > dv01(receiver, curve)


def test_a_negative_par_rate_is_given() -> None:
    assert par_rate(NEGATIVE, 2, 1) < 0


# --- Refusals ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((5.25, 0.03, 2, "payer"), "not a whole number of payments"),
        ((0, 0.03, 1, "payer"), "not a whole number of payments"),
        ((5, 0.03, 3, "payer"), "payments a year must be one of"),
        ((5, 0.03, 1, "buyer"), 'side must be "payer" or "receiver"'),
        ((5, math.nan, 1, "payer"), "fixed rate"),
    ],
)
def test_bad_swaps_are_refused(args: tuple[float, float, int, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Swap(*args)  # type: ignore[arg-type]


def test_a_zero_notional_is_refused() -> None:
    with pytest.raises(ValidationError, match="notional must be above zero"):
        Swap(5, 0.03, 1, "payer", 0.0)


def test_a_maturity_past_the_curve_is_refused() -> None:
    short = ZeroCurve((1.0, 10.0), (0.03, 0.03), below_first="flat")
    with pytest.raises(ValidationError, match="beyond the curve's last maturity"):
        par_rate(short, 20, 1)


def test_a_curve_that_refuses_short_times_refuses_a_half_year_payment() -> None:
    strict = ZeroCurve((1.0, 10.0), (0.03, 0.03), below_first="refuse")
    with pytest.raises(ValidationError, match="below the curve's first maturity"):
        annuity(strict, 5, 2)


# --- QuantLib, an independent implementation -----------------------------------------------


def _ql_curve(curve: ZeroCurve, today: object) -> object:
    """Return the same curve in QuantLib: linear zero rates, continuous, on a 30/360 year."""
    day_count = ql.Thirty360(ql.Thirty360.BondBasis)
    knots = [0.0, *curve.maturities]  # flat below the first maturity, as `below_first`
    rates = [curve.zero_rate(curve.maturities[0]), *curve.rates]
    dates = [today + ql.Period(round(12 * m), ql.Months) for m in knots]
    return ql.ZeroCurve(dates, rates, day_count, ql.NullCalendar(), ql.Linear(),
                        ql.Continuous, ql.Annual)  # fmt: skip


def _ql_swap(curve: ZeroCurve, maturity: int, per_year: int, fixed: float) -> tuple[float, ...]:
    today = ql.Date(31, ql.January, 2025)
    ql.Settings.instance().evaluationDate = today
    handle = ql.YieldTermStructureHandle(_ql_curve(curve, today))
    day_count = ql.Thirty360(ql.Thirty360.BondBasis)
    months = 12 // per_year
    index = ql.IborIndex("flat", ql.Period(months, ql.Months), 0, ql.EURCurrency(),
                         ql.NullCalendar(), ql.Unadjusted, False, day_count, handle)  # fmt: skip
    end = today + ql.Period(maturity, ql.Years)
    schedule = ql.Schedule(today, end, ql.Period(months, ql.Months), ql.NullCalendar(),
                           ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Forward,
                           False)  # fmt: skip
    swap = ql.VanillaSwap(ql.Swap.Payer, 100.0, schedule, fixed, day_count, schedule, index,
                          0.0, day_count)  # fmt: skip
    swap.setPricingEngine(ql.DiscountingSwapEngine(handle))
    return swap.NPV(), swap.fairRate(), swap.floatingLegNPV()


@pytest.mark.parametrize("curve", [FLAT, SLOPED, NEGATIVE], ids=["flat", "sloped", "negative"])
@pytest.mark.parametrize("maturity", [2, 5, 10, 30])
@pytest.mark.parametrize("per_year", [1, 2])
def test_against_quantlib(curve: ZeroCurve, maturity: int, per_year: int) -> None:
    fixed = 0.025
    npv, fair, floating = _ql_swap(curve, maturity, per_year, fixed)
    ours = _payer(maturity, fixed, per_year)
    assert swap_value(ours, curve) == pytest.approx(npv, abs=1e-8)
    assert par_rate(curve, maturity, per_year) == pytest.approx(fair, abs=1e-10)
    assert 100.0 * (1.0 - curve.discount(maturity)) == pytest.approx(floating, abs=1e-8)
