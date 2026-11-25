"""Barrier options in closed form (Reiner-Rubinstein, as in Haug), design note 17.2, step 17.2b.

Haug's table (*The Complete Guide to Option Pricing Formulas*, standard barrier options):
S = 100, rebate 3, T = 0.5, r = 8 %, cost of carry b = 4 % (so q = 4 %), sigma = 25 %. The
printed values are the expected ones, to four decimals.
"""

from __future__ import annotations

import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import BarrierKind, OptionType, barrier_value, bsm_value

CALL, PUT = OptionType.CALL, OptionType.PUT
DO, UO, DI, UI = (BarrierKind.DOWN_AND_OUT, BarrierKind.UP_AND_OUT, BarrierKind.DOWN_AND_IN,
                  BarrierKind.UP_AND_IN)  # fmt: skip
HAUG = {"spot": 100.0, "time": 0.5, "rate": 0.08, "dividend_yield": 0.04, "volatility": 0.25,
        "rebate": 3.0}  # fmt: skip

TABLE = [
    (DO, CALL, 95, (9.0246, 6.7924, 4.8759)),
    (UO, CALL, 105, (2.6789, 2.3580, 2.3453)),
    (DI, CALL, 95, (7.7627, 4.0109, 2.0576)),
    (UI, CALL, 105, (14.1112, 8.4482, 4.5910)),
    (DO, PUT, 95, (2.2798, 2.2947, 2.6252)),
    (UO, PUT, 105, (3.7760, 5.4932, 7.5187)),
    (DI, PUT, 95, (2.9586, 6.5677, 11.9752)),
    (UI, PUT, 105, (1.4653, 3.3721, 7.0846)),
]


@pytest.mark.parametrize(("kind", "option", "level", "printed"), TABLE)
def test_haugs_table(kind: BarrierKind, option: OptionType, level: float,
                     printed: tuple[float, ...]) -> None:  # fmt: skip
    for strike, expected in zip((90.0, 100.0, 110.0), printed, strict=True):
        value = barrier_value(option, kind, strike=strike, barrier=level, **HAUG)
        assert value == pytest.approx(expected, abs=5e-5), (kind, option, strike)


@pytest.mark.parametrize("option", [CALL, PUT])
@pytest.mark.parametrize(("out", "into", "level"), [(DO, DI, 95.0), (UO, UI, 105.0)])
@pytest.mark.parametrize("strike", [90.0, 100.0, 110.0])
def test_in_plus_out_is_the_vanilla(option: OptionType, out: BarrierKind, into: BarrierKind,
                                    level: float, strike: float) -> None:  # fmt: skip
    args = {**HAUG, "rebate": 0.0}
    both = (barrier_value(option, out, strike=strike, barrier=level, **args)
            + barrier_value(option, into, strike=strike, barrier=level, **args))  # fmt: skip
    vanilla = bsm_value(option, spot=100.0, strike=strike, time=0.5, rate=0.08,
                        dividend_yield=0.04, volatility=0.25).price  # fmt: skip
    assert both == pytest.approx(vanilla, rel=1e-12)


def test_a_far_barrier_is_no_barrier() -> None:
    args = {**HAUG, "rebate": 0.0}
    far = barrier_value(CALL, DO, strike=100.0, barrier=1.0, **args)
    vanilla = bsm_value(CALL, spot=100.0, strike=100.0, time=0.5, rate=0.08,
                        dividend_yield=0.04, volatility=0.25).price  # fmt: skip
    assert far == pytest.approx(vanilla, rel=1e-12)
    assert barrier_value(CALL, DI, strike=100.0, barrier=1.0, **args) == pytest.approx(
        0.0, abs=1e-12
    )


@pytest.mark.parametrize(
    ("kind", "level", "message"),
    [
        (DO, 100.0, "at or beyond its barrier"),
        (DO, 105.0, "at or beyond its barrier"),
        (UO, 95.0, "at or beyond its barrier"),
        (DO, -1.0, "barrier"),
    ],
)
def test_a_spot_beyond_its_barrier_is_refused(kind: BarrierKind, level: float,
                                              message: str) -> None:  # fmt: skip
    with pytest.raises(ValidationError, match=message):
        barrier_value(CALL, kind, strike=100.0, barrier=level, **HAUG)


def test_the_inputs_are_checked() -> None:
    with pytest.raises(ValidationError, match="rebate"):
        barrier_value(CALL, DO, strike=100.0, barrier=95.0, **{**HAUG, "rebate": -1.0})
    with pytest.raises(ValidationError, match="volatility"):
        barrier_value(CALL, DO, strike=100.0, barrier=95.0, **{**HAUG, "volatility": 0.0})
