"""Heston's model priced by its characteristic function (design note 17.6, step 17.6a).

The expected values are the note's hand examples:

- 1, the Fang-Oosterlee benchmark, whose printed values (MPRA paper 7700, 2008, §5.2) are
  5.785155435 at one year and 22.318945791474590 at ten;
- 2, the Black-Scholes limit as the volatility of variance falls to zero;
- 3, Andersen's three cases, by Lewis's integral;
- 4, a smile with a negative correlation.

The identities: the characteristic function is 1 at u = 0 and at u = -i (the forward is a
martingale), its first cumulant is exact, and at sigma = 0 it is the Gaussian of the average
variance. QuantLib's Heston engines are in ``test_against_quantlib.py``.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    Asian,
    Average,
    Barrier,
    BarrierKind,
    CashDividends,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    HestonParameters,
    Market,
    OptionContract,
    OptionType,
    ZeroCurve,
    black76_value,
    heston,
    heston_characteristic_function,
    heston_cos,
    heston_cumulants,
    heston_lewis,
    heston_sensitivities,
    heston_smile,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
heston_module = importlib.import_module("qrlab.derivatives.heston")  # the function shadows it
FO = HestonParameters(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
"""Fang and Oosterlee's (2008) test, eq. (52)."""
ANDERSEN = {
    "I": (10.0, HestonParameters(v0=0.04, kappa=0.5, theta=0.04, sigma=1.0, rho=-0.9)),
    "II": (15.0, HestonParameters(v0=0.04, kappa=0.3, theta=0.04, sigma=0.9, rho=-0.5)),
    "III": (5.0, HestonParameters(v0=0.09, kappa=1.0, theta=0.09, sigma=1.0, rho=-0.3)),
}
SMILE = HestonParameters(v0=0.04, kappa=1.5, theta=0.04, sigma=0.5, rho=-0.7)


def lewis(kind: OptionType, strike: float, time: float, p: HestonParameters,
          forward: float = 100.0, discount: float = 1.0) -> float:  # fmt: skip
    return heston_lewis(kind, forward=forward, strike=strike, time=time, discount=discount,
                        parameters=p).price  # fmt: skip


def cos(kind: OptionType, strike: float, time: float, p: HestonParameters,
        forward: float = 100.0, discount: float = 1.0) -> float:  # fmt: skip
    return float(heston_cos(kind, forward=forward, strikes=[strike], time=time,
                            discount=discount, parameters=p).price[0])  # fmt: skip


def market(rate: float = 0.03, dividend: float = 0.01, spot: float = 100.0) -> Market:
    return Market(valuation_date=date(2026, 1, 2), spot=spot, volatility=0.2,
                  rates=FlatRate(rate), dividends=DividendYield(dividend),
                  day_count=DayCount.ACT_365F)  # fmt: skip


def contract(kind: OptionType = CALL, strike: float = 100.0, **extra: object) -> OptionContract:
    fields: dict[str, object] = {"style": ExerciseStyle.EUROPEAN, **extra}
    return OptionContract(option_type=kind, strike=strike, expiry=date(2027, 1, 2),
                          underlying="Test stock", currency="EUR",
                          **fields)  # type: ignore[arg-type]  # fmt: skip


# --- The parameters ---------------------------------------------------------------------------


def test_the_feller_gap_and_the_average_variance() -> None:
    assert FO.feller_gap == pytest.approx(2 * 1.5768 * 0.0398 - 0.5751**2, abs=1e-15)
    assert FO.feller_gap == pytest.approx(-0.20522673, abs=1e-8)
    p = HestonParameters(v0=0.09, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.5)
    assert p.average_variance(1.0) == pytest.approx(0.0616166179, abs=1e-10)  # note, ex. 2


@pytest.mark.parametrize(
    ("field", "value", "words"),
    [
        ("v0", -0.01, "v0"),
        ("kappa", 0.0, "kappa"),
        ("theta", 0.0, "theta"),
        ("sigma", -0.1, "sigma"),
        ("rho", 1.0, "rho"),
        ("rho", -1.0, "rho"),
        ("kappa", math.nan, "kappa"),
        ("theta", math.inf, "theta"),
    ],
)
def test_parameters_outside_the_model_are_refused(field: str, value: float, words: str) -> None:
    with pytest.raises(ValidationError, match=words):
        replace(FO, **{field: value})


def test_the_average_variance_needs_a_positive_time() -> None:
    with pytest.raises(ValidationError, match="time"):
        FO.average_variance(0.0)


# --- The characteristic function ------------------------------------------------------------


def test_the_characteristic_function_is_one_at_zero_and_at_minus_i() -> None:
    """E[1] = 1 and E[F_T / F] = 1: the forward is a martingale."""
    for p in (FO, *(q for _, q in ANDERSEN.values())):
        values = heston_characteristic_function([0.0, -1j], 2.0, p)
        assert np.allclose(values, [1.0, 1.0], atol=1e-14, rtol=0)


def test_at_sigma_zero_it_is_the_gaussian_of_the_average_variance() -> None:
    u = np.linspace(-30.0, 30.0, 61) - 0.5j
    p = HestonParameters(v0=0.09, kappa=2.0, theta=0.04, sigma=0.0, rho=-0.5)
    w = p.average_variance(1.0) * 1.0
    gaussian = np.exp(-0.5 * w * (1j * u + u * u))
    assert np.allclose(heston_characteristic_function(u, 1.0, p), gaussian, atol=1e-15, rtol=0)


@pytest.mark.parametrize("sigma", [1e-4, 1e-6, 1e-8, 1e-12])
def test_it_converges_to_the_gaussian_linearly_in_sigma(sigma: float) -> None:
    """No cancellation as sigma falls: the gap is about 0.27 sigma, down to 1e-12."""
    u = np.linspace(-30.0, 30.0, 13) - 0.5j
    p = HestonParameters(v0=0.09, kappa=2.0, theta=0.04, sigma=sigma, rho=-0.5)
    gaussian = np.exp(-0.5 * p.average_variance(1.0) * (1j * u + u * u))
    gap = float(np.max(np.abs(heston_characteristic_function(u, 1.0, p) - gaussian)))
    assert 0.2 * sigma < gap < 0.35 * sigma


def test_the_first_cumulant_is_exact_and_the_others_positive() -> None:
    c = heston_cumulants(1.0, FO)
    assert c.c1 == pytest.approx(-0.5 * FO.average_variance(1.0), abs=1e-15)
    assert c.c1 == pytest.approx(-0.014289893016, abs=1e-12)
    assert c.c2 == pytest.approx(0.0315711, abs=1e-6)  # by differences of ln phi
    assert c.c4 == pytest.approx(0.00749, abs=1e-4)
    flat = heston_cumulants(1.0, replace(FO, sigma=0.0))
    w = FO.average_variance(1.0)
    assert flat.c2 == pytest.approx(w, abs=1e-15)
    assert flat.c4 == 0.0


# --- Hand example 1: the Fang-Oosterlee benchmark ----------------------------------------------


@pytest.mark.parametrize(("time", "printed"), [(1.0, 5.785155435), (10.0, 22.318945791474590)])
def test_lewis_gives_the_printed_benchmark(time: float, printed: float) -> None:
    value = heston_lewis(CALL, forward=100.0, strike=100.0, time=time, discount=1.0,
                         parameters=FO)  # fmt: skip
    assert value.price == pytest.approx(printed, abs=1e-9)
    assert 0 <= value.error < 1e-9


@pytest.mark.parametrize("time", [1.0, 10.0])
def test_cos_gives_the_benchmark(time: float) -> None:
    value = heston_cos(CALL, forward=100.0, strikes=[100.0], time=time, discount=1.0,
                       parameters=FO)  # fmt: skip
    assert float(value.price[0]) == pytest.approx(lewis(CALL, 100.0, time, FO), abs=1e-9)
    assert float(value.series_error[0]) < 1e-8  # 1e-10 times the forward
    assert float(value.range_error[0]) < 1e-9
    assert value.terms >= 256


def test_a_range_too_narrow_is_caught_by_the_range_error() -> None:
    """The series converges, but to the wrong value: only widening the range shows it."""
    narrow = heston_cos(CALL, forward=100.0, strikes=[100.0], time=1.0, discount=1.0,
                        parameters=FO, width=4.0)  # fmt: skip
    wrong = float(narrow.price[0]) - lewis(CALL, 100.0, 1.0, FO)
    assert abs(wrong) > 1e-6
    assert float(narrow.series_error[0]) < 1e-8
    assert float(narrow.range_error[0]) > 0.5 * abs(wrong)


def test_delta_and_gamma_of_the_benchmark() -> None:
    """Central differences on Lewis's value, h = 1e-3: delta 0.624916, gamma 0.030553."""
    value = heston_cos(CALL, forward=100.0, strikes=[100.0], time=1.0, discount=1.0,
                       parameters=FO)  # fmt: skip
    assert float(value.delta[0]) == pytest.approx(0.6249165, abs=1e-6)
    assert float(value.gamma[0]) == pytest.approx(0.0305534, abs=1e-6)


@pytest.mark.parametrize("kind", [CALL, PUT])
@pytest.mark.parametrize("strike", [70.0, 100.0, 135.0])
def test_delta_and_gamma_are_the_series_differences(kind: OptionType, strike: float) -> None:
    h, forward, discount = 1e-3, 104.0, 0.97
    value = heston_cos(kind, forward=forward, strikes=[strike], time=2.0, discount=discount,
                       parameters=FO)  # fmt: skip
    up, mid, down = (lewis(kind, strike, 2.0, FO, forward + s, discount) for s in (h, 0.0, -h))
    assert float(value.delta[0]) == pytest.approx((up - down) / (2 * h), abs=1e-6)
    assert float(value.gamma[0]) == pytest.approx((up - 2 * mid + down) / h**2, abs=1e-5)


# --- Hand example 2: the Black-Scholes limit ---------------------------------------------------

_FORWARD = 100.0 * math.exp(0.02)
_DISCOUNT = math.exp(-0.03)


@pytest.mark.parametrize(
    ("v0", "volatility", "expected"),
    [(0.04, 0.2, 8.8273212254), (0.09, 0.2482269484, 10.6938178668)],
)
def test_at_sigma_zero_cos_is_black_at_the_average_variance(
    v0: float, volatility: float, expected: float
) -> None:
    p = HestonParameters(v0=v0, kappa=2.0, theta=0.04, sigma=0.0, rho=-0.5)
    value = heston_cos(CALL, forward=_FORWARD, strikes=[100.0], time=1.0, discount=_DISCOUNT,
                       parameters=p)  # fmt: skip
    black = black76_value(CALL, forward=_FORWARD, strike=100.0, time=1.0, rate=0.03,
                          volatility=math.sqrt(p.average_variance(1.0)))  # fmt: skip
    assert float(value.price[0]) == pytest.approx(black.price, abs=1e-12)
    assert float(value.price[0]) == pytest.approx(expected, abs=1e-9)
    assert math.sqrt(p.average_variance(1.0)) == pytest.approx(volatility, abs=1e-10)
    assert float(value.delta[0]) == pytest.approx(black.delta, abs=1e-12)
    assert float(value.gamma[0]) == pytest.approx(black.gamma, abs=1e-12)
    assert value.terms == 0


@pytest.mark.parametrize(("v0", "expected", "scale"), [(0.04, 8.8273212254, 0.3),
                                                       (0.09, 10.6938178668, 1.6)])  # fmt: skip
def test_as_sigma_falls_heston_tends_to_black(v0: float, expected: float, scale: float) -> None:
    """The gap is 1.5e-3, 1.3e-4, 1.3e-5 at sigma 1e-2, 1e-3, 1e-4 when v0 differs from theta."""
    for sigma in (1e-2, 1e-3, 1e-4):
        p = HestonParameters(v0=v0, kappa=2.0, theta=0.04, sigma=sigma, rho=-0.5)
        gap = abs(cos(CALL, 100.0, 1.0, p, _FORWARD, _DISCOUNT) - expected)
        assert gap < scale * sigma
        assert gap == pytest.approx(abs(lewis(CALL, 100.0, 1.0, p, _FORWARD, _DISCOUNT)
                                        - expected), abs=1e-9)  # fmt: skip


# --- Hand example 3: Andersen's cases ---------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "strike", "expected"),
    [
        ("I", 70.0, 35.849770), ("I", 100.0, 13.084670), ("I", 140.0, 0.295774),
        ("II", 70.0, 37.169665), ("II", 100.0, 16.649223), ("II", 140.0, 5.138190),
        ("III", 70.0, 38.772044), ("III", 100.0, 21.795288), ("III", 140.0, 9.983068),
    ],
)  # fmt: skip
def test_andersens_cases(case: str, strike: float, expected: float) -> None:
    time, p = ANDERSEN[case]
    assert p.feller_gap < 0  # the Feller condition fails in all three
    assert lewis(CALL, strike, time, p) == pytest.approx(expected, abs=5e-7)
    value = heston_cos(CALL, forward=100.0, strikes=[strike], time=time, discount=1.0,
                       parameters=p)  # fmt: skip
    assert float(value.price[0]) == pytest.approx(lewis(CALL, strike, time, p), abs=1e-8)


@pytest.mark.parametrize("case", ["I", "II"])
def test_the_errors_cos_reports_cover_its_gap_from_lewis(case: str) -> None:
    """Andersen's long cases: COS is 2.9e-9 and 7.5e-9 off, and its range error says so."""
    time, p = ANDERSEN[case]
    value = heston_cos(CALL, forward=100.0, strikes=[100.0], time=time, discount=1.0,
                       parameters=p)  # fmt: skip
    gap = abs(float(value.price[0]) - lewis(CALL, 100.0, time, p))
    assert 1e-9 < gap <= float(value.series_error[0] + value.range_error[0]) * 1.01
    assert value.terms == 8192


# --- Hand example 4: the model's smile --------------------------------------------------------


def test_the_smile_falls_with_a_negative_correlation() -> None:
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    calls = [21.857319, 13.713197, 7.024291, 2.604653, 0.691409]
    vols = [0.232309, 0.203776, 0.176301, 0.153050, 0.139880]
    for strike, call in zip(strikes, calls, strict=True):
        assert lewis(CALL, strike, 1.0, SMILE) == pytest.approx(call, abs=5e-7)
    smile = heston_smile(forward=100.0, strikes=strikes, time=1.0, discount=1.0,
                         parameters=SMILE)  # fmt: skip
    assert np.allclose(smile, vols, atol=5e-7, rtol=0)
    assert smile[2] < 0.2  # below sqrt(v0) at the money: the variance's own randomness


def test_the_smile_is_nan_where_no_volatility_gives_the_value() -> None:
    smile = heston_smile(forward=100.0, strikes=[1e-6, 100.0], time=1.0, discount=1.0,
                         parameters=SMILE)  # fmt: skip
    assert math.isnan(float(smile[0]))
    assert float(smile[1]) == pytest.approx(0.176301, abs=5e-7)


# --- COS across strikes -----------------------------------------------------------------------


@pytest.mark.parametrize("kind", [CALL, PUT])
def test_many_strikes_at_once_agree_with_lewis(kind: OptionType) -> None:
    strikes = np.array([1.0, 20.0, 60.0, 95.0, 100.0, 108.0, 150.0, 400.0, 5000.0])
    value = heston_cos(kind, forward=103.0, strikes=strikes, time=1.5, discount=0.95,
                       parameters=FO)  # fmt: skip
    expected = [lewis(kind, k, 1.5, FO, 103.0, 0.95) for k in strikes]
    assert np.allclose(value.price, expected, atol=1e-8, rtol=0)
    alone = [cos(kind, k, 1.5, FO, 103.0, 0.95) for k in strikes]
    assert np.allclose(value.price, alone, atol=1e-8, rtol=0)


def test_far_strikes_are_the_intrinsic_value() -> None:
    value = heston_cos(PUT, forward=100.0, strikes=[1e-3, 1e5], time=0.5, discount=0.98,
                       parameters=FO)  # fmt: skip
    assert float(value.price[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(value.price[1]) == pytest.approx(0.98 * (1e5 - 100.0), rel=1e-12)


def test_cos_refuses_when_the_series_has_not_converged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lowered here to 512 terms: at the real limit the series' tail underflows to zero."""
    monkeypatch.setattr(heston_module, "MAX_COS_TERMS", 512)
    with pytest.raises(ValidationError, match="512 terms: at the strike 100"):
        heston_cos(CALL, forward=100.0, strikes=[100.0], time=1.0, discount=1.0,
                   parameters=FO, tolerance=1e-30)  # fmt: skip


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"forward": 0.0}, "forward"),
        ({"strikes": [100.0, -1.0]}, "strikes"),
        ({"strikes": []}, "strike"),
        ({"time": 0.0}, "time"),
        ({"discount": 0.0}, "discount"),
        ({"tolerance": 0.0}, "tolerance"),
        ({"width": -1.0}, "width"),
    ],
)
def test_cos_refuses_bad_inputs(change: dict[str, object], words: str) -> None:
    inputs: dict[str, object] = {"forward": 100.0, "strikes": [100.0], "time": 1.0,
                                 "discount": 1.0, "parameters": FO}  # fmt: skip
    with pytest.raises(ValidationError, match=words):
        heston_cos(CALL, **{**inputs, **change})  # type: ignore[arg-type]


def test_lewis_refuses_a_quadrature_that_reports_trouble(monkeypatch: pytest.MonkeyPatch) -> None:
    def troubled(*args: object, **kwargs: object) -> tuple[float, float, dict[str, int], str]:
        return 0.5, 1e-3, {"neval": 21}, "The maximum number of subdivisions has been achieved."

    monkeypatch.setattr(heston_module.integrate, "quad", troubled)
    with pytest.raises(ValidationError, match="did not settle: The maximum number"):
        heston_lewis(CALL, forward=100.0, strike=100.0, time=1.0, discount=1.0, parameters=FO)


def test_a_smile_on_one_side_of_the_forward() -> None:
    above = heston_smile(forward=100.0, strikes=[100.0, 110.0], time=1.0, discount=1.0,
                         parameters=SMILE)  # fmt: skip
    assert np.allclose(above, [0.176301, 0.153050], atol=5e-7, rtol=0)


def test_lewis_refuses_bad_inputs() -> None:
    with pytest.raises(ValidationError, match="strike"):
        heston_lewis(CALL, forward=100.0, strike=0.0, time=1.0, discount=1.0, parameters=FO)


# --- On a contract ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [CALL, PUT])
def test_a_contract_is_valued_on_its_forward(kind: OptionType) -> None:
    value = heston(contract(kind, 95.0), market(), FO)
    t = 365 / 365
    forward, discount = 100.0 * math.exp((0.03 - 0.01) * t), math.exp(-0.03 * t)
    assert value.forward == pytest.approx(forward, rel=1e-14)
    assert value.discount == pytest.approx(discount, rel=1e-14)
    assert value.time == 1.0
    assert value.price == pytest.approx(lewis(kind, 95.0, t, FO, forward, discount), abs=1e-9)
    assert value.lewis == pytest.approx(value.price, abs=1e-9)
    assert abs(value.difference) < 1e-9
    assert value.lewis_error < 1e-9


@pytest.mark.parametrize("kind", [CALL, PUT])
def test_the_contracts_delta_and_gamma_are_in_the_spot(kind: OptionType) -> None:
    h = 1e-3
    up, mid, down = (heston(contract(kind), market(spot=100.0 + s), FO).price
                     for s in (h, 0.0, -h))  # fmt: skip
    value = heston(contract(kind), market(), FO)
    assert value.delta == pytest.approx((up - down) / (2 * h), abs=1e-6)
    assert value.gamma == pytest.approx((up - 2 * mid + down) / h**2, abs=1e-5)
    assert value.price == pytest.approx(mid, abs=1e-12)


def test_a_curve_gives_its_zero_rate_at_expiry() -> None:
    curve = ZeroCurve(maturities=(0.5, 2.0), rates=(0.01, 0.05), below_first="flat")
    on_curve = replace(market(), rates=curve)
    z = curve.zero_rate(1.0)
    assert heston(contract(), on_curve, FO).price == pytest.approx(
        heston(contract(), market(rate=z), FO).price, abs=1e-12
    )


def test_sensitivities_are_central_differences_of_lewis() -> None:
    """Against Lewis's central differences at steps 1e-3 and 1e-4, extrapolated (Richardson).

    Lewis's difference at 1e-4 alone is off by 2.4e-5 in theta, its own step's error.
    """
    sensitivities = heston_sensitivities(contract(PUT, 105.0), market(), FO)
    assert set(sensitivities) == {"v0", "kappa", "theta", "sigma", "rho", "rate"}
    forward, discount = 100.0 * math.exp(0.02), math.exp(-0.03)

    def extrapolated(value: Callable[[float], float]) -> float:
        coarse, fine = ((value(h) - value(-h)) / (2 * h) for h in (1e-3, 1e-4))
        return fine + (fine - coarse) / 99.0

    for name in ("v0", "kappa", "theta", "sigma", "rho"):

        def moved(h: float, name: str = name) -> float:
            p = replace(FO, **{name: getattr(FO, name) + h})
            return lewis(PUT, 105.0, 1.0, p, forward, discount)

        assert sensitivities[name] == pytest.approx(extrapolated(moved), abs=1e-6), name

    def shifted(h: float) -> float:
        return heston(contract(PUT, 105.0), market(rate=0.03 + h), FO).lewis

    assert sensitivities["rate"] == pytest.approx(extrapolated(shifted), abs=1e-6)
    assert sensitivities["theta"] == pytest.approx(63.4128247, abs=1e-6)


def test_sensitivities_at_a_bound_are_one_sided() -> None:
    p = HestonParameters(v0=0.0, kappa=1.5, theta=0.04, sigma=0.0, rho=0.99999)
    sensitivities = heston_sensitivities(contract(), market(), p)
    h = 1e-4
    forward, discount = 100.0 * math.exp(0.02), math.exp(-0.03)
    base = lewis(CALL, 100.0, 1.0, p, forward, discount)
    for name in ("v0", "sigma"):
        up = lewis(CALL, 100.0, 1.0, replace(p, **{name: h}), forward, discount)
        assert sensitivities[name] == pytest.approx((up - base) / h, rel=0.05), name
    assert math.isfinite(sensitivities["rho"])


@pytest.mark.parametrize(
    ("built", "words"),
    [
        (lambda: contract(style=ExerciseStyle.AMERICAN), "American"),
        (lambda: contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 80.0)), "barrier"),
        (lambda: contract(payoff=Asian(Average.ARITHMETIC, 12)), "asian"),
    ],
)
def test_contracts_heston_does_not_value_are_refused(built: object, words: str) -> None:
    with pytest.raises(ValidationError, match=words):
        heston(built(), market(), FO)  # type: ignore[operator]


def test_cash_dividends_and_a_past_expiry_are_refused() -> None:
    cash = replace(market(), dividends=CashDividends(((date(2026, 6, 1), 1.0),)))
    with pytest.raises(ValidationError, match="cash dividends"):
        heston(contract(), cash, FO)
    with pytest.raises(ValidationError, match="after the valuation date"):
        heston(replace(contract(), expiry=date(2026, 1, 2)), market(), FO)
