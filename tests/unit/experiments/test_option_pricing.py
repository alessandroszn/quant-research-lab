"""Kind ``option_pricing`` (design note 17.1, step 17.1b).

Hull's Example 15.6 is run through the kind with ACT/360 and 180 days, so the time is exactly
half a year and the note's hand values hold; the rest is checked against the library.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    DayCount,
    ExerciseStyle,
    FlatRate,
    OptionContract,
    OptionType,
    ZeroCurve,
    black76,
    bsm_value,
)
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.answers import answer
from qrlab.experiments.kinds import KINDS, option_pricing

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "configs" / "experiments" / "example_option_pricing.toml"
FUTURES = ROOT / "configs" / "experiments" / "example_option_pricing_futures.toml"

_HULL = """
[experiment]
name = "hull"
kind = "option_pricing"
hypothesis = "descriptive"

[inputs]

[parameters]
model = "black_scholes"
underlying = "Hull's stock"
currency = "USD"
valuation_date = 2026-01-02
spot = 42.0
volatility = 0.20
day_count = "ACT/360"
{extra}

[parameters.rates]
type = "flat"
rate = 0.10

[[parameters.contracts]]
name = "call"
type = "call"
strike = 40
expiry = 2026-07-01
{call}

[[parameters.contracts]]
name = "put"
type = "put"
strike = 40
expiry = 2026-07-01

[output]
directory = "{out}"
"""


def _write(tmp: Path, name: str, text: str) -> Path:
    path = tmp / f"{name}.toml"
    path.write_text(text.replace("{out}", (tmp / "results" / name).as_posix()), encoding="utf-8")
    return path


def _hull(tmp: Path, name: str = "hull", *, extra: str = "", call: str = "") -> Path:
    return _write(tmp, name, _HULL.replace("{extra}", extra).replace("{call}", call))


def _run(config: Path) -> tuple[Path, dict[str, Any]]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = config.parent / "results" / config.stem
    return out, json.loads((out / "record.json").read_text(encoding="utf-8"))


def _example(tmp: Path, source: Path, name: str, **replace: str) -> Path:
    text = source.read_text(encoding="utf-8")
    for old, new in replace.items():
        assert old in text, old
        text = text.replace(old, new)
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + 'directory = "{out}"' + text[end + 1 :]
    return _write(tmp, name, text)


def _csv(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=0)


def test_hulls_example_through_the_kind(tmp_path: Path) -> None:
    out, record = _run(_hull(tmp_path))
    prices = _csv(out, "prices")
    assert prices.loc["call", "years"] == pytest.approx(0.5)
    assert prices.loc["call", "price"] == pytest.approx(4.7594, abs=5e-5)
    assert prices.loc["put", "price"] == pytest.approx(0.8086, abs=5e-5)
    call = prices.to_dict("index")["call"]
    assert float(call["vega_per_point"]) == pytest.approx(float(call["vega"]) / 100)
    assert float(call["theta_per_day"]) == pytest.approx(float(call["theta"]) / 360)
    checks = _csv(out, "checks")
    parity = checks.loc["parity: call - put"]
    assert parity["value"] == pytest.approx(3.9508, abs=5e-5)
    assert parity["second_route"] == pytest.approx(42 - 40 * math.exp(-0.05), rel=1e-12)
    assert checks["passed"].all()
    assert len(checks) == 1 + 2 * 5 + 2  # parity, five Greeks each, two round trips
    for table in ("prices", "checks", "profiles"):
        assert record["outputs"][f"{table}.csv"]["tag"] == "descriptive"
    assert "implied.csv" not in record["outputs"]
    assert record["scalars"]["checks_failed"]["value"] == 0
    assert record["scalars"]["checks_passed"]["value"] == 13
    assert "Black-Scholes-Merton" in record["notice"]
    assert "not investment advice" in record["notice"]


def test_profiles_hold_the_payoff_and_the_value(tmp_path: Path) -> None:
    out, _ = _run(_hull(tmp_path))
    profiles = pd.read_csv(out / "profiles.csv")
    call = profiles[profiles["contract"] == "call"]
    assert len(call) == 41
    assert call["spot"].iloc[0] == pytest.approx(21.0)
    assert call["spot"].iloc[-1] == pytest.approx(63.0)
    assert (call["payoff_at_expiry"] == (call["spot"] - 40).clip(lower=0)).all()
    middle = call.iloc[20]
    assert middle["spot"] == pytest.approx(42.0)
    assert middle["value"] == pytest.approx(4.7594, abs=5e-5)
    low = call.iloc[0]
    expected = bsm_value(OptionType.CALL, spot=21.0, strike=40.0, time=0.5, rate=0.10,
                         dividend_yield=0.0, volatility=0.2)  # fmt: skip
    assert low["value"] == pytest.approx(expected.price, rel=1e-12)
    assert low["gamma"] == pytest.approx(expected.gamma, rel=1e-12)


def test_market_prices_are_inverted(tmp_path: Path) -> None:
    out, record = _run(_hull(tmp_path, call="market_price = 4.5"))
    implied = _csv(out, "implied")
    assert list(implied.index) == ["call"]
    sigma = float(implied.to_dict("index")["call"]["implied_volatility"])
    again = bsm_value(OptionType.CALL, spot=42.0, strike=40.0, time=0.5, rate=0.10,
                      dividend_yield=0.0, volatility=sigma)  # fmt: skip
    assert again.price == pytest.approx(4.5, rel=1e-10)
    assert implied.loc["call", "model_price"] == pytest.approx(4.7594, abs=5e-5)
    assert record["outputs"]["implied.csv"]["tag"] == "descriptive"


def test_an_impossible_market_price_is_explained(tmp_path: Path) -> None:
    out, _ = _run(_hull(tmp_path, call="market_price = 1.0"))  # below 42 - 40 e^{-0.05}
    implied = _csv(out, "implied")
    assert math.isnan(float(implied.to_dict("index")["call"]["implied_volatility"]))
    assert "below the lower bound" in str(implied.loc["call", "note"])


def test_the_examples(tmp_path: Path) -> None:
    out, record = _run(_example(tmp_path, EXAMPLE, "index"))
    checks = _csv(out, "checks")
    assert checks["passed"].all()
    assert record["scalars"]["checks_passed"]["value"] == len(checks) == 3 + 6 * 5 + 6
    assert set(_csv(out, "implied").index) == {"put_4200", "call_4200"}
    out, record = _run(_example(tmp_path, FUTURES, "futures"))
    checks = _csv(out, "checks")
    theta = checks[checks["check"] == "theta"]
    assert theta["passed"].isna().all()
    assert theta["note"].str.contains("on a curve").all()
    assert checks["passed"].dropna().astype(bool).all()
    prices = _csv(out, "prices")
    curve = ZeroCurve((0.25, 0.5, 1.0, 2.0), (0.040, 0.039, 0.037, 0.035), below_first="flat")
    contract = OptionContract(OptionType.CALL, ExerciseStyle.EUROPEAN, 80.0, date(2026, 12, 15),
                              "x", "USD")  # fmt: skip
    expected = black76(contract, futures_price=70.0, volatility=0.32, rates=curve,
                       valuation_date=date(2026, 1, 2), day_count=DayCount.ACT_365F)  # fmt: skip
    assert prices.loc["call_80_dec", "price"] == pytest.approx(expected.price, rel=1e-12)
    assert "Black-76" in record["notice"]


def test_cash_dividends(tmp_path: Path) -> None:
    extra = """
[parameters.dividends]
type = "cash"
payments = [{ date = 2026-03-02, amount = 0.5 }, { date = 2026-06-01, amount = 0.5 }]
"""
    out, record = _run(_hull(tmp_path, extra=extra))
    checks = _csv(out, "checks")
    assert checks["passed"].all()
    assert "escrowed model" in record["notice"]
    yield_ = '\n[parameters.dividends]\ntype = "yield"\nrate = 0.02\n'
    out, _ = _run(_hull(tmp_path, "yield", extra=yield_))
    expected = bsm_value(OptionType.CALL, spot=42.0, strike=40.0, time=0.5, rate=0.10,
                         dividend_yield=0.02, volatility=0.2)  # fmt: skip
    assert _csv(out, "prices").loc["call", "price"] == pytest.approx(expected.price, rel=1e-12)


def test_checks_that_cannot_run_say_why(tmp_path: Path) -> None:
    near = """
[parameters.dividends]
type = "cash"
payments = [{ date = 2026-01-03, amount = 0.5 }]
"""
    out, _ = _run(_hull(tmp_path, "near", extra=near))  # a dividend one day after the date
    theta = _csv(out, "checks").loc["theta: call"]
    assert str(theta["passed"]) == "nan"
    assert "after the valuation date" in str(theta["note"])
    far = (
        _hull(tmp_path, "far")
        .read_text(encoding="utf-8")
        .replace("strike = 40\n", "strike = 1000000\n", 1)
    )
    out, _ = _run(_write(tmp_path, "far", far))  # a call worth about nothing
    round_trip = _csv(out, "checks").loc["implied volatility: call"]
    assert str(round_trip["passed"]) == "nan"
    assert "not checked" in str(round_trip["note"])


def test_a_failed_check_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(option_pricing._TOLERANCE, "delta", 0.0)
    monkeypatch.setattr(option_pricing, "_FLOOR", 0.0)
    _, record = _run(_hull(tmp_path))
    assert record["scalars"]["checks_failed"]["value"] == 2
    assert "2 checks failed: see the checks table" in record["notice"]
    said = answer(tmp_path / "results" / "hull")
    assert said is not None
    assert said.en == "2 contracts valued; 2 checks are outside their tolerance and 11 within it."
    assert said.it == "2 contratti valutati; 2 controlli sono fuori tolleranza e 11 entro."


def test_the_sentence_needs_the_scalars(tmp_path: Path) -> None:
    out, record = _run(_hull(tmp_path))
    said = answer(out)
    assert said is not None
    assert said.en == "2 contracts valued; all 13 checks are within their tolerance."
    assert said.it == "2 contratti valutati; tutti i 13 controlli sono entro la tolleranza."
    del record["scalars"]["checks_failed"]
    (out / "record.json").write_text(json.dumps(record), encoding="utf-8")
    assert answer(out) is None


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('model = "black_scholes"', 'model = "heston"', "model"),
        ('name = "put"', 'name = "call"', "given twice"),
        ('name = "put"', 'name = "Put 1"', "lower-case"),
        ("expiry = 2026-07-01\n", "expiry = 2025-07-01\n", "after the valuation date"),
        ("expiry = 2026-07-01\n", "expiry = 2026-07-01\nmarket_price = -1\n", "market_price"),
        ('type = "flat"\nrate = 0.10', 'type = "curve"\nmaturities = [1.0]\nrates = ["a"]\n'
         'below_first = "flat"', "lists of numbers"),
        ('type = "flat"\nrate = 0.10', 'type = "curve"\nmaturities = [1.0]\nrates = [0.1]\n'
         'below_first = "refuse"', "below the curve's first maturity"),
        ('day_count = "ACT/360"', 'day_count = "30/360"', "day_count"),
    ],
)  # fmt: skip
def test_the_config_is_checked(tmp_path: Path, old: str, new: str, message: str) -> None:
    text = _hull(tmp_path).read_text(encoding="utf-8")
    assert old in text, old
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_write(tmp_path, "bad", text.replace(old, new, 1)), kinds=KINDS)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"rates": 0.1}, "rates must be a table"),
        ({"dividends": 0.1}, "dividends must be a table"),
        ({"dividends": {"type": "cash", "payments": [1]}}, "payments must be a list of tables"),
        ({"contracts": []}, "non-empty list"),
        ({"contracts": [1]}, "each contract must be a table"),
    ],
)
def test_the_parameters_are_checked(parameters: dict[str, object], message: str) -> None:
    base: dict[str, object] = {
        "model": "black_scholes", "underlying": "x", "currency": "EUR",
        "valuation_date": date(2026, 1, 2), "spot": 100.0, "volatility": 0.2,
        "day_count": "ACT/365F", "rates": {"type": "flat", "rate": 0.02},
        "contracts": [{"name": "c", "type": "call", "strike": 100.0,
                       "expiry": date(2026, 7, 1)}],
    }  # fmt: skip
    base.update(parameters)
    with pytest.raises(ValidationError, match=message):
        KINDS["option_pricing"].parse(base)


def test_a_flat_rate_market_is_what_the_library_values() -> None:
    parsed = KINDS["option_pricing"].parse({
        "model": "black_scholes", "underlying": "x", "currency": "EUR",
        "valuation_date": date(2026, 1, 2), "spot": 100.0, "volatility": 0.2,
        "day_count": "ACT/365F", "rates": {"type": "flat", "rate": 0.02},
        "contracts": [{"name": "c", "type": "call", "strike": 100.0,
                       "expiry": date(2026, 7, 1)}],
    })  # fmt: skip
    assert parsed.market.rates == FlatRate(0.02)  # type: ignore[attr-defined]


def test_black76_takes_no_dividends(tmp_path: Path) -> None:
    text = _hull(tmp_path, extra='\n[parameters.dividends]\ntype = "yield"\nrate = 0.02\n')
    body = text.read_text(encoding="utf-8").replace('model = "black_scholes"', 'model = "black76"')
    with pytest.raises(ValidationError, match="no dividends"):
        validate_experiment(_write(tmp_path, "futures", body), kinds=KINDS)
