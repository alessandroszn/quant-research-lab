"""Day counts, rate curves and dividends for option pricing (design note 17.1, step 17.1a)."""

from __future__ import annotations

import math
from datetime import date

import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    CashDividends,
    DayCount,
    DividendYield,
    FlatRate,
    ZeroCurve,
    year_fraction,
)


def test_year_fractions_by_hand() -> None:
    start, end = date(2026, 1, 1), date(2026, 7, 2)  # 182 days
    assert year_fraction(start, end, DayCount.ACT_365F) == pytest.approx(182 / 365)
    assert year_fraction(start, end, DayCount.ACT_360) == pytest.approx(182 / 360)
    assert year_fraction(start, start, DayCount.ACT_365F) == 0.0
    assert year_fraction(end, start, DayCount.ACT_365F) == pytest.approx(-182 / 365)
    assert DayCount.ACT_365F.day == pytest.approx(1 / 365)
    assert DayCount.ACT_360.day == pytest.approx(1 / 360)


def test_a_flat_rate() -> None:
    rate = FlatRate(0.03)
    assert rate.zero_rate(2.0) == 0.03
    assert rate.discount(2.0) == pytest.approx(math.exp(-0.06))
    assert rate.shifted(0.01).zero_rate(5.0) == pytest.approx(0.04)
    assert FlatRate(-0.005).zero_rate(1.0) == -0.005  # negative rates are allowed
    with pytest.raises(ValidationError, match="rate"):
        FlatRate(math.nan)


def test_a_zero_curve_by_hand() -> None:
    curve = ZeroCurve((1.0, 2.0, 5.0), (0.02, 0.03, 0.025), below_first="flat")
    assert curve.zero_rate(1.5) == pytest.approx(0.025)  # linear in the rate
    assert curve.zero_rate(3.5) == pytest.approx(0.0275)
    assert curve.zero_rate(2.0) == pytest.approx(0.03)
    assert curve.zero_rate(0.25) == pytest.approx(0.02)  # the first rate held flat
    assert curve.discount(1.5) == pytest.approx(math.exp(-0.025 * 1.5))
    shifted = curve.shifted(0.01)
    assert shifted.zero_rate(0.25) == pytest.approx(0.03)
    assert shifted.zero_rate(3.5) == pytest.approx(0.0375)
    assert shifted.below_first == "flat"


def test_a_zero_curve_refuses_what_it_does_not_cover() -> None:
    curve = ZeroCurve((1.0, 2.0), (0.02, 0.03), below_first="refuse")
    with pytest.raises(ValidationError, match="below the curve's first maturity 1"):
        curve.zero_rate(0.5)
    with pytest.raises(ValidationError, match="beyond the curve's last maturity 2"):
        curve.zero_rate(2.5)
    with pytest.raises(ValidationError, match="beyond"):
        ZeroCurve((1.0, 2.0), (0.02, 0.03), below_first="flat").zero_rate(2.0001)


@pytest.mark.parametrize(
    ("maturities", "rates", "below", "message"),
    [
        ((), (), "flat", "at least one maturity"),
        ((1.0, 2.0), (0.02,), "flat", "as many rates"),
        ((2.0, 1.0), (0.02, 0.03), "flat", "increasing"),
        ((1.0, 1.0), (0.02, 0.03), "flat", "increasing"),
        ((0.0, 1.0), (0.02, 0.03), "flat", "above zero"),
        ((1.0,), (math.nan,), "flat", "finite"),
        ((1.0,), (0.02,), "extrapolate", "below_first"),
    ],
)
def test_a_zero_curve_is_checked(
    maturities: tuple[float, ...], rates: tuple[float, ...], below: str, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ZeroCurve(maturities, rates, below_first=below)  # type: ignore[arg-type]


def test_dividends_are_checked() -> None:
    assert DividendYield(0.03).rate == 0.03
    with pytest.raises(ValidationError, match="dividend yield"):
        DividendYield(math.inf)
    with pytest.raises(ValidationError, match="at least one"):
        CashDividends(())
    with pytest.raises(ValidationError, match="twice"):
        CashDividends(((date(2026, 3, 1), 0.5), (date(2026, 3, 1), 0.2)))
    with pytest.raises(ValidationError, match="finite"):
        CashDividends(((date(2026, 3, 1), math.nan),))
    with pytest.raises(ValidationError, match="negative"):
        CashDividends(((date(2026, 3, 1), -0.5),))
    paid = CashDividends(((date(2026, 6, 1), 0.5), (date(2026, 3, 1), 0.4)))
    assert [d for d, _ in paid.payments] == [date(2026, 3, 1), date(2026, 6, 1)]  # sorted
