"""Ready shapes, conversions and the live figures of the options page (22.10c)."""

from __future__ import annotations

import copy
import math
from datetime import date
from typing import Any

import pytest

from frame_helpers import number
from qrlab.core.errors import ValidationError
from qrlab.experiments.kinds import _options_lab
from qrlab.experiments.option_builder import (
    SHAPES,
    converted,
    is_instant,
    preview,
    reason,
    reversed_legs,
    shape_legs,
    shapes_for,
)

BASE: dict[str, Any] = {
    "underlying": "share_x", "currency": "EUR", "valuation_date": date(2026, 1, 1),
    "spot": 80.0, "contract_size": 10, "units_held": 0, "day_count": "ACT/365F",
    "model": {"name": "black_scholes", "volatility": 0.20}, "method": {"name": "closed_form"},
    "rates": {"type": "flat", "rate": 0.05}, "legs": [],
    "what_if": {"spot_moves": [0.0], "volatility_moves": [0.0], "dates": 3, "chart_range": 0.5},
}  # fmt: skip


def _shape(key: str, **changes: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {"width": 0.1, "days": 365, "far_days": 730, "options": 1,
                                "contract_size": 10} | changes  # fmt: skip
    legs, held = shape_legs(key, **settings)
    return copy.deepcopy(BASE) | {"legs": legs, "units_held": held}


# cost above zero, gain bounded, loss bounded, break-evens
EXPECTED = {
    "call": (True, False, True, 1),
    "put": (True, True, True, 1),
    "protective_put": (True, False, True, 1),
    "covered_call": (True, True, True, 1),
    "collar": (True, True, True, 1),
    "bull_spread": (True, True, True, 1),
    "bear_spread": (True, True, True, 1),
    "straddle": (True, False, True, 2),
    "strangle": (True, False, True, 2),
    "butterfly": (True, True, True, 2),
    "condor": (True, True, True, 2),
    "iron_condor": (False, True, True, 2),
    "calendar": (True, True, True, 2),
}


@pytest.mark.parametrize("key", [s.key for s in SHAPES])
def test_every_shape_does_what_its_name_says(key: str) -> None:
    found = preview(_shape(key))
    row = {c: number(found.summary, "before_fees", c) for c in ("cost", "max_gain", "max_loss")}
    evens = found.break_evens[found.break_evens["basis"] == "before_fees"]
    assert (
        row["cost"] > 0, math.isfinite(row["max_gain"]), math.isfinite(row["max_loss"]),
        len(evens),
    ) == EXPECTED[key]  # fmt: skip
    assert row["max_gain"] > 0 > row["max_loss"]


def test_a_collar_by_hand() -> None:
    parameters = _shape("collar", options=2)
    assert parameters["units_held"] == 20
    assert parameters["legs"] == [
        {"side": "buy", "quantity": 2, "type": "put", "strike": {"as": "percent", "value": 0.9},
         "expiry": {"as": "days", "days": 365}},
        {"side": "sell", "quantity": 2, "type": "call", "strike": {"as": "percent", "value": 1.1},
         "expiry": {"as": "days", "days": 365}},
    ]  # fmt: skip
    # The note's collar on 100 (cost 96.2700), on 20 units of a share at 80.
    cost = preview(parameters).summary.loc["before_fees", "cost"]
    assert cost == pytest.approx(96.2700 * 0.8 * 20, abs=1e-2)


def test_the_calendar_has_two_dates_and_the_condor_four_strikes() -> None:
    days = [leg["expiry"]["days"] for leg in _shape("calendar")["legs"]]
    assert days == [365, 730]
    strikes = [leg["strike"]["value"] for leg in _shape("condor")["legs"]]
    assert strikes == [0.8, 0.9, 1.1, 1.2]
    by_key = {s.key: s for s in SHAPES}
    assert (by_key["calendar"].uses_far, by_key["calendar"].uses_width) == (True, False)
    assert (by_key["condor"].uses_far, by_key["condor"].uses_width) == (False, True)


@pytest.mark.parametrize(
    ("key", "changes"),
    [
        ("collar", {"width": 0.0}), ("condor", {"width": 0.5}), ("collar", {"options": 0}),
        ("call", {"days": 0}), ("calendar", {"far_days": 365}), ("pyramid", {}),
    ],
)  # fmt: skip
def test_a_shape_that_cannot_be_built_is_refused(key: str, changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _shape(key, **changes)


def test_futures_have_no_shape_with_the_underlying() -> None:
    futures = BASE | {"model": {"name": "black76", "volatility": 0.2}}
    keys = {s.key for s in shapes_for(futures)}
    assert keys == {s.key for s in SHAPES} - {"protective_put", "covered_call", "collar"}
    assert shapes_for(BASE) == SHAPES


def test_reversing_twice_changes_nothing() -> None:
    parameters = _shape("collar")
    legs, held = reversed_legs(parameters["legs"], parameters["units_held"])
    assert [leg["side"] for leg in legs] == ["sell", "buy"]  # type: ignore[index]
    assert held == -10
    assert parameters["legs"][0]["side"] == "buy"  # the input is as it was
    assert reversed_legs(legs, held) == (parameters["legs"], 10)
    there = preview(parameters | {"legs": legs, "units_held": held}).summary
    here = preview(parameters).summary
    assert number(there, "before_fees", "cost") == pytest.approx(
        -number(here, "before_fees", "cost")
    )
    assert number(there, "before_fees", "max_gain") == pytest.approx(
        -number(here, "before_fees", "max_loss")
    )
    assert reversed_legs([3, {"side": "x"}], "") == ([3, {"side": "x"}], "")


# ------------------------------------------------------------------------------ conversions
def _leg(strike: dict[str, Any], **more: Any) -> dict[str, Any]:
    leg = {"side": "buy", "quantity": 1, "type": "put", "strike": strike,
           "expiry": {"as": "days", "days": 200}, **more}  # fmt: skip
    return copy.deepcopy(BASE) | {"legs": [{"side": "half typed"}, leg]}


def _strike(parameters: dict[str, Any]) -> float:
    only = parameters | {"legs": parameters["legs"][1:]}
    return _options_lab.parse(only).legs[0].contract.strike


@pytest.mark.parametrize("first", ["price", "percent", "delta"])
@pytest.mark.parametrize("second", ["price", "percent", "delta"])
def test_a_strike_keeps_its_place_whatever_way_it_is_written(first: str, second: str) -> None:
    start = _leg({"as": "price", "value": 74.5})
    there = converted(start, 1, "strike", first)
    assert there is not None
    again = converted(_leg(there), 1, "strike", second)
    assert again is not None
    assert (there["as"], again["as"]) == (first, second)
    assert _strike(_leg(again)) == pytest.approx(74.5, abs=1e-3)
    assert converted(start, 1, "strike", "price") == {"as": "price", "value": 74.5}


def test_an_expiry_both_ways() -> None:
    start = _leg({"as": "price", "value": 80})
    dated = converted(start, 1, "expiry", "date")
    assert dated == {"as": "date", "date": date(2026, 7, 20)}
    assert converted(_leg({"as": "price", "value": 80}, expiry=dated), 1, "expiry", "days") == {
        "as": "days", "days": 200,
    }  # fmt: skip


def test_a_volatility_both_ways() -> None:
    strike = {"as": "price", "value": 80}
    typed = converted(_leg(strike), 1, "volatility", "typed")
    assert typed == {"as": "typed", "value": 0.2}  # the model's, to start from
    price = converted(_leg(strike, volatility={"as": "typed", "value": 0.3}), 1, "volatility",
                      "price")  # fmt: skip
    assert price is not None
    back = converted(_leg(strike, volatility=price), 1, "volatility", "typed")
    assert back is not None
    assert back["value"] == pytest.approx(0.3, abs=1e-6)


def test_what_cannot_be_converted_is_left_to_the_user() -> None:
    heston = {"name": "heston", "v0": 0.04, "kappa": 1.0, "theta": 0.04, "sigma": 0.3, "rho": 0.0}
    start = _leg({"as": "price", "value": 80}) | {"model": heston}
    assert converted(start, 1, "strike", "delta") is None
    assert converted(start, 1, "strike", "percent") == {"as": "percent", "value": 1}
    assert converted(start, 1, "volatility", "typed") is None
    assert converted(start, 1, "volatility", "price") is None
    for key, how in (("strike", "price"), ("expiry", "date"), ("volatility", "typed")):
        assert converted(start, 0, key, how) is None  # half typed
        assert converted({"legs": "x"}, 4, key, how) is None
    assert converted(_leg({"as": "price", "value": 80}), 1, "strike", "else") is None
    assert converted(_leg({"as": "price", "value": 80}), 1, "expiry", "days") is None


# ------------------------------------------------------------------------------ live figures
def test_the_figures_are_the_runs_own() -> None:
    parameters = _shape("butterfly")
    found, lab = preview(parameters), _options_lab.parse(parameters)
    assert found.profile.equals(_options_lab.profile_table(lab))
    assert found.summary.equals(_options_lab.summary_table(lab))
    assert (found.spot, found.currency) == (80.0, "EUR")
    with pytest.raises(ValidationError, match="spot"):
        preview(parameters | {"spot": ""})


def test_only_formulas_follow_the_typing() -> None:
    assert is_instant(BASE)
    assert not is_instant(BASE | {"method": {"name": "binomial", "steps": 50}})
    assert not is_instant(BASE | {"model": {"name": "heston"}})
    assert not is_instant({})


@pytest.mark.parametrize(
    "changes",
    [
        {"legs": [{"style": "american"}]},
        {"model": {"name": "black76", "volatility": 0.2}, "units_held": 1},
        {"model": {"name": "black76", "volatility": 0.2},
         "dividends": {"type": "yield", "rate": 0.01}},
        {"legs": [{"expiry": {"as": "date", "date": date(2025, 1, 1)}}]},
        {"legs": [{"volatility": {"as": "price", "value": 79.9}}]},
        {"what_if": BASE["what_if"] | {"volatility_moves": [-0.3]}},
        {"simulation": {"paths": 1025, "antithetic": True}},
        {"legs": [{"strike": {"as": "delta", "value": 0.999}}],
         "dividends": {"type": "yield", "rate": 0.05}},
    ],
)  # fmt: skip
def test_every_refusal_has_plain_words_in_both_languages(changes: dict[str, Any]) -> None:
    parameters = _shape("call")
    legs = changes.pop("legs", [{}])
    parameters["legs"] = [parameters["legs"][0] | legs[0]]
    with pytest.raises(ValidationError) as refused:
        preview(parameters | changes)
    message = str(refused.value)
    en, it = reason(message, "en"), reason(message, "it")
    assert message not in (en, it)
    assert en != it


def test_an_unknown_reason_is_not_hidden() -> None:
    assert reason("leg_2: something new", "it") == "Opzione 2: something new"
    assert reason("something new", "en") == "Something new"
