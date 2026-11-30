"""The options explorer's strategies, as ordinary configs (design note 17.7c).

A preset and its inputs become an ``option_pricing`` config with a position; the run of that
config gives the note's hand values (S = 100, sigma = 20 %, r = 2 %, q = 0, 365 days).
"""

from __future__ import annotations

import json
import math
import tomllib
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.explorer import (
    MEASURES,
    PRESETS,
    VALUATION_DATE,
    default_strikes,
    measure_label,
    strategy_config,
    strategy_text,
)
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.labels import Unit

_INPUTS: dict[str, object] = {
    "spot": 100.0, "volatility": 0.2, "rate": 0.02, "dividend_yield": 0.0, "days": 365
}  # fmt: skip


def _cfg(
    preset: str,
    *,
    days: int = 365,
    dividend_yield: float = 0.0,
    sell: bool = False,
    strikes: tuple[float, ...] | None = None,
    output: str = "out",
) -> dict[str, object]:
    return strategy_config(preset, spot=100.0, volatility=0.2, rate=0.02,
                           dividend_yield=dividend_yield, days=days, sell=sell, strikes=strikes,
                           output=output)  # fmt: skip


def _write(tmp: Path, config: dict[str, object]) -> Path:
    path = tmp / "explorer.toml"
    path.write_text(strategy_text(config), encoding="utf-8")
    return path


def _summary(out: Path) -> dict[str, float]:
    frame = pd.read_csv(out / "position_summary.csv", index_col="measure")
    return {str(k): float(v) for k, v in frame["value"].items()}


def test_the_ten_presets_in_order() -> None:
    assert list(PRESETS) == [
        "long_call", "long_put", "covered_call", "protective_put", "collar",
        "bull_call_spread", "bear_put_spread", "long_straddle", "long_strangle",
        "long_butterfly",
    ]  # fmt: skip
    for preset in PRESETS.values():
        assert preset.en
        assert preset.it
        assert preset.legs


def test_the_presets_legs() -> None:
    collar = PRESETS["collar"]
    assert collar.underlying == 1.0
    assert [(leg.option_type, leg.percent, leg.quantity) for leg in collar.legs] == [
        ("put", 90, 1.0),
        ("call", 110, -1.0),
    ]
    butterfly = PRESETS["long_butterfly"]
    assert [leg.quantity for leg in butterfly.legs] == [1.0, -2.0, 1.0]
    assert PRESETS["long_straddle"].underlying == 0.0


def test_the_default_strikes_are_percentages_of_the_spot() -> None:
    assert default_strikes("collar", 4200.0) == pytest.approx((3780.0, 4620.0))
    assert default_strikes("bull_call_spread", 100.0) == pytest.approx((95.0, 105.0))
    assert default_strikes("long_call", 80.0) == (80.0,)


def test_a_collar_becomes_a_config() -> None:
    config = _cfg("collar")
    experiment = config["experiment"]
    assert isinstance(experiment, dict)
    assert experiment == {"name": "explorer-collar", "kind": "option_pricing",
                          "hypothesis": "descriptive"}  # fmt: skip
    parameters = config["parameters"]
    assert isinstance(parameters, dict)
    assert parameters["valuation_date"] == VALUATION_DATE == date(2026, 1, 1)
    assert parameters["day_count"] == "ACT/365F"
    assert parameters["rates"] == {"type": "flat", "rate": 0.02}
    assert "dividends" not in parameters  # no yield given
    assert parameters["contracts"] == [
        {"name": "put_1", "type": "put", "strike": 90.0, "expiry": date(2027, 1, 1)},
        {"name": "call_2", "type": "call", "strike": 110.0, "expiry": date(2027, 1, 1)},
    ]
    assert parameters["position"] == {"underlying": 1.0, "legs": {"put_1": 1.0, "call_2": -1.0}}
    assert config["output"] == {"directory": "out"}


def test_the_text_is_the_config_as_toml() -> None:
    config = _cfg("long_strangle")
    assert tomllib.loads(strategy_text(config)) == config


def test_a_dividend_yield_is_stated_when_there_is_one() -> None:
    parameters = _cfg("long_put", dividend_yield=0.03)["parameters"]
    assert isinstance(parameters, dict)
    assert parameters["dividends"] == {"type": "yield", "rate": 0.03}


def test_selling_turns_every_quantity_around() -> None:
    parameters = _cfg("collar", sell=True)["parameters"]
    assert isinstance(parameters, dict)
    assert parameters["position"] == {"underlying": -1.0, "legs": {"put_1": -1.0, "call_2": 1.0}}


def test_given_strikes_replace_the_defaults() -> None:
    config = _cfg("bull_call_spread", strikes=(90.0, 110.0))
    parameters = config["parameters"]
    assert isinstance(parameters, dict)
    contracts = parameters["contracts"]
    assert isinstance(contracts, list)
    assert [c["strike"] for c in contracts] == [90.0, 110.0]


def test_the_days_are_a_clock_under_act_365f(tmp_path: Path) -> None:
    config = _cfg("long_call", days=73)
    parameters = config["parameters"]
    assert isinstance(parameters, dict)
    contracts = parameters["contracts"]
    assert isinstance(contracts, list)
    assert contracts[0]["expiry"] == date(2026, 3, 15)  # 73 days after 2026-01-01


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ("collar", {"cost": 98.080521, "delta": 0.375264, "max_gain": 11.919479,
                    "max_loss": -8.080521, "break_even_1": 98.080521}),
        ("bull_call_spread", {"cost": 4.908995, "break_even_1": 99.908995}),
        ("long_straddle", {"cost": 15.851942, "break_even_1": 84.148058,
                           "break_even_2": 115.851942}),
    ],
)  # fmt: skip
def test_the_run_gives_the_notes_hand_values(
    tmp_path: Path, preset: str, expected: dict[str, float]
) -> None:
    config = _cfg(preset, output=(tmp_path / "out").as_posix())
    result = run_experiment(_write(tmp_path, config), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    summary = _summary(result.output_dir)
    for measure, value in expected.items():
        assert summary[measure] == pytest.approx(value, abs=5e-7), measure
    record = json.loads((result.output_dir / "record.json").read_text(encoding="utf-8"))
    assert record["scalars"]["checks_failed"]["value"] == 0


@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_preset_validates_bought_and_sold(tmp_path: Path, preset: str) -> None:
    for sell in (False, True):
        config = _cfg(preset, sell=sell)
        validate_experiment(_write(tmp_path, config), kinds=KINDS)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"preset": "iron_condor"}, "unknown strategy"),
        ({"strikes": (95.0,)}, "2 strikes"),
        ({"strikes": (95.0, -1.0)}, "strike"),
        ({"days": 0}, "days"),
        ({"spot": 0.0}, "spot"),
        ({"volatility": math.nan}, "volatility"),
        ({"rate": math.inf}, "rate"),
        ({"dividend_yield": math.nan}, "dividend"),
    ],
)
def test_refusals(change: dict[str, object], message: str) -> None:
    arguments: dict[str, object] = {"preset": "bull_call_spread", **_INPUTS, "output": "out"}
    arguments.update(change)
    with pytest.raises(ValidationError, match=message):
        strategy_config(**arguments)  # type: ignore[arg-type]


def test_the_summary_rows_have_words_and_units() -> None:
    assert measure_label("cost", "en") == ("Cost today", Unit.MONEY)
    assert measure_label("cost", "it") == ("Costo oggi", Unit.MONEY)
    assert measure_label("delta", "en") == ("Delta", Unit.NUMBER)
    assert measure_label("break_even_2", "en") == ("Break-even 2", Unit.MONEY)
    assert measure_label("break_even_1", "it") == ("Pareggio 1", Unit.MONEY)
    assert set(MEASURES) == {"cost", "delta", "gamma", "vega", "theta", "theta_per_day",
                             "max_gain", "max_loss"}  # fmt: skip
