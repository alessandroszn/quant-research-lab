"""Kind ``vol_surface`` (design note 17.5, step 17.5c).

Hand example 3 of the note is run through the kind: two SSVI expiries, theta 0.02 at half a
year and 0.04 at one (ACT/360, 180 and 360 days), quoted with no noise and no spread, so the
SVI fit recovers the slices and local volatility halfway between them is the note's 0.196713
at the money and 0.286318 at k = -0.2. The two examples are run as they are committed: the
SSVI fit free of arbitrage, and the raw SVI fit whose wings have it.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import OptionType, SsviParameters, bsm_value, synthetic_quotes
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.answers import answer
from qrlab.experiments.kinds import KINDS, vol_surface

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "configs" / "experiments" / "example_vol_surface.toml"
SVI_EXAMPLE = ROOT / "configs" / "experiments" / "example_vol_surface_svi.toml"

_HAND = """
[experiment]
name = "hand"
kind = "vol_surface"
hypothesis = "descriptive"
seed = 3

[inputs]
{inputs}

[parameters]
underlying = "A synthetic index"
currency = "EUR"
valuation_date = 2026-01-02
spot = 100.0
day_count = "ACT/360"
fit = "svi"

[parameters.quotes]
{quotes}

[parameters.local_volatility]
spot_steps = 200
time_steps = 100
paths = 2000
steps = 8
{contracts}
[output]
directory = "{out}"
"""

_SYNTHETIC = """source = "synthetic"
rate = 0.03
dividend_yield = 0.01
expiries = [2026-07-01, 2026-12-28]
atm_volatility = [0.2, 0.2]
rho = -0.6
eta = 1.0
gamma = 0.4
moneyness = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4]
noise = 0.0
spread = 0.0"""

_CONTRACTS = """
[[parameters.contracts]]
name = "call"
type = "call"
strike = 100
expiry = 2026-10-29

[[parameters.contracts]]
name = "late"
type = "put"
strike = 100
expiry = 2027-06-01
"""


def _write(tmp: Path, name: str, text: str) -> Path:
    path = tmp / f"{name}.toml"
    path.write_text(text.replace("{out}", (tmp / "results" / name).as_posix()), encoding="utf-8")
    return path


def _hand(tmp: Path, *, name: str = "hand", quotes: str = _SYNTHETIC, inputs: str = "",
          contracts: str = _CONTRACTS, **replace: str) -> Path:  # fmt: skip
    text = (_HAND.replace("{quotes}", quotes).replace("{inputs}", inputs)
            .replace("{contracts}", contracts))  # fmt: skip
    for old, new in replace.items():
        assert old in text, old
        text = text.replace(old, new)
    return _write(tmp, name, text)


def _run(config: Path) -> tuple[Path, dict[str, Any]]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = config.parent / "results" / config.stem
    return out, json.loads((out / "record.json").read_text(encoding="utf-8"))


def _example(tmp: Path, source: Path) -> Path:
    text = source.read_text(encoding="utf-8")
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    return _write(tmp, source.stem, text[:start] + 'directory = "{out}"' + text[end + 1 :])


def _csv(out: Path, name: str, index_col: int | None = None) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=index_col)


def _by(frame: pd.DataFrame, key: str) -> dict[Any, dict[Any, Any]]:
    """Return the table's rows as plain dictionaries keyed by ``key``."""
    return {row[key]: row for row in frame.to_dict("records")}


# --- hand example 3 through the kind ----------------------------------------------------------


def test_hand_example_3_through_the_kind(tmp_path: Path) -> None:
    out, record = _run(_hand(tmp_path))
    forwards = _csv(out, "forwards")
    assert forwards["time"].tolist() == pytest.approx([0.5, 1.0])
    assert forwards["discount"].tolist() == pytest.approx([math.exp(-0.015), math.exp(-0.03)],
                                                          rel=1e-12)  # fmt: skip
    expected = [100 * math.exp(0.01), 100 * math.exp(0.02)]
    assert forwards["forward"].tolist() == pytest.approx(expected, rel=1e-12)
    assert (forwards["source"] == "parity").all()
    fit = _csv(out, "fit")
    phi = 0.02**-0.4 * 1.02**-0.6  # the first slice as raw SVI (note's example 2 at theta 0.02)
    assert fit.loc[0, "b"] == pytest.approx(0.02 / 2 * phi, rel=1e-6)
    assert fit.loc[0, "rho"] == pytest.approx(-0.6, abs=1e-6)
    assert fit["rmse_points"].max() < 1e-6
    local = _csv(out, "local_volatility", index_col=0)
    halfway = _by(local[np.isclose(local["time"], 0.75, rtol=0, atol=1e-12)].reset_index(),
                  "log_moneyness")  # fmt: skip
    assert halfway[0.0]["local_volatility"] == pytest.approx(0.196713, abs=5e-6)
    assert halfway[-0.2]["local_volatility"] == pytest.approx(0.286318, abs=5e-6)
    assert halfway[0.0]["implied_volatility"] == pytest.approx(0.2, abs=1e-8)
    surface = _csv(out, "surface", index_col=0)
    assert set(surface["expiry"]) == {"2026-07-01", "2026-12-28"}
    money = surface[surface.index == 0.0]
    assert money["implied_volatility"].tolist() == pytest.approx([0.2, 0.2], abs=1e-8)
    checks = _csv(out, "checks")
    assert checks["passed"].all()
    assert checks.iloc[-1]["detail"] == ("The fitted surface is free of static arbitrage on the "
                                         "checked grid.")  # fmt: skip
    assert record["scalars"]["quotes"]["value"] == 24
    assert record["scalars"]["quotes_used"]["value"] == 12
    assert record["scalars"]["local_volatility_refused"]["value"] == 0
    assert "SYNTHETIC QUOTES" in record["notice"]
    assert "not investment advice" in record["notice"]
    for table in ("quotes", "forwards", "fit", "checks", "surface", "local_volatility",
                  "round_trip", "prices"):  # fmt: skip
        assert record["outputs"][f"{table}.csv"]["tag"] == "descriptive"


def test_quotes_enter_the_fit_out_of_the_money(tmp_path: Path) -> None:
    out, _ = _run(_hand(tmp_path))
    quotes = _csv(out, "quotes")
    used = quotes[quotes["used"]]
    assert len(used) == 12
    assert ((used["type"] == "put") == (used["strike"] < used["forward"])).all()
    others = quotes[~quotes["used"]]
    assert (others["reason"] == "in the money: the out-of-the-money option at this strike is "
                                "used").all()  # fmt: skip
    first = used[used["expiry"] == "2026-07-01"]
    np.testing.assert_allclose(first["log_moneyness"], np.array([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4])
                               * math.sqrt(0.5), atol=1e-12)  # fmt: skip
    np.testing.assert_allclose(first["mid_volatility"], first["bid_volatility"], atol=1e-12)


def test_the_round_trip_returns_the_surface(tmp_path: Path) -> None:
    out, _ = _run(_hand(tmp_path))
    trip = _csv(out, "round_trip")
    assert len(trip) == 12
    assert trip["reason"].isna().all()
    assert trip["grid_gap_points"].abs().max() < 0.06  # 200 by 100 steps: 0.054 measured
    spread = 4 * trip["standard_error"] + trip["bias_estimate"].abs()
    assert ((trip["monte_carlo_value"] - trip["grid_value"]).abs() < spread + 1e-3).all()


def test_prices_under_local_volatility(tmp_path: Path) -> None:
    out, _ = _run(_hand(tmp_path))
    prices = _by(_csv(out, "prices"), "contract")
    call = prices["call"]
    assert call["smile_effect"] == pytest.approx(0.0, abs=5e-3)  # a vanilla: the round trip
    assert call["atm_volatility"] == pytest.approx(0.2, abs=1e-8)  # theta grows as 0.04 T
    assert call["local_volatility_value"] > 0
    assert call["currency"] == "EUR"
    late = prices["late"]
    assert math.isnan(late["local_volatility_value"])
    assert late["reason"] == "the expiry is beyond the surface's last, 2026-12-28"


def test_a_barrier_shows_what_the_smile_costs(tmp_path: Path) -> None:
    barrier = """
[[parameters.contracts]]
name = "down_and_out"
type = "call"
strike = 100
expiry = 2026-10-29
barrier = { type = "down_and_out", level = 85 }
"""
    out, _ = _run(_hand(tmp_path, contracts=barrier))
    row = _csv(out, "prices").iloc[0]
    assert row["barrier"] == "down_and_out"
    assert row["level"] == 85
    assert row["black_scholes_strike"] > row["local_volatility_value"]  # the skew's cost
    assert row["smile_effect"] == pytest.approx(row["local_volatility_value"]
                                                - row["black_scholes_strike"])  # fmt: skip


# --- the examples -----------------------------------------------------------------------------


def test_the_ssvi_example_is_free_of_arbitrage(tmp_path: Path) -> None:
    out, record = _run(_example(tmp_path, EXAMPLE))
    checks = _csv(out, "checks")
    assert checks["passed"].all()
    forward = checks[checks["check"] == "forward"]
    assert len(forward) == 5
    assert forward["value"].max() < 1e-12
    assert record["scalars"]["checks_failed"]["value"] == 0
    assert record["scalars"]["local_volatility_refused"]["value"] == 0
    prices = _by(_csv(out, "prices"), "contract")
    assert abs(prices["call_100"]["smile_effect"]) < 0.02
    assert prices["down_and_out"]["smile_effect"] < -0.2
    trip = _csv(out, "round_trip")
    assert trip["reason"].isna().all()
    assert trip["grid_gap_points"].abs().max() < 0.05
    fit = _csv(out, "fit")
    assert fit["rho"].tolist() == pytest.approx([fit.loc[0, "rho"]] * 5)  # one SSVI rho
    assert fit["rmse_points"].max() < 0.3  # noise of 0.2 points
    sentence = answer(out)
    assert sentence is not None
    assert sentence.en == ("40 quotes fitted over 5 expiries; the surface passes every check, "
                           "and local volatility is defined.")  # fmt: skip
    assert sentence.it.startswith("40 quotazioni adattate su 5 scadenze")


def test_the_svi_example_finds_arbitrage_in_the_wings(tmp_path: Path) -> None:
    out, record = _run(_example(tmp_path, SVI_EXAMPLE))
    checks = _csv(out, "checks")
    failed = checks[~checks["passed"] & (checks["check"] != "result")]
    assert set(failed["check"]) == {"butterfly", "calendar"}
    assert not failed["inside_quotes"].astype(bool).any()  # all beyond the quoted strikes
    verdict = checks.iloc[-1]
    assert not verdict["passed"]
    assert verdict["detail"].startswith(f"The fitted surface has static arbitrage: {len(failed)} "
                                        "checks fail")  # fmt: skip
    assert record["scalars"]["checks_failed"]["value"] == len(failed)
    prices = _csv(out, "prices")
    assert prices["local_volatility_value"].isna().all()
    assert prices["reason"].str.contains("butterfly arbitrage").all()
    trip = _csv(out, "round_trip")
    refused = trip[trip["reason"].notna()]
    assert 0 < len(refused) < len(trip)
    local = _csv(out, "local_volatility", index_col=0)
    assert local["reason"].notna().sum() == record["scalars"]["local_volatility_refused"]["value"]
    assert local.loc[local["reason"].notna(), "local_volatility"].isna().all()
    sentence = answer(out)
    assert sentence is not None
    assert "checks fail, so the surface has static arbitrage" in sentence.en


# --- quotes from a file -----------------------------------------------------------------------


def _quotes_file(folder: Path, *, extra: list[str] | None = None) -> Path:
    made = synthetic_quotes(spot=100.0, rate=0.03, dividend_yield=0.01, times=[0.5, 1.0],
                            atm_volatility=[0.2, 0.2],
                            parameters=SsviParameters(rho=-0.6, eta=1.0, gamma=0.4),
                            moneyness=[-0.6, -0.4, -0.2, 0.0, 0.2, 0.4], noise=0.0, spread=0.0,
                            rng=np.random.default_rng(1))  # fmt: skip
    expiry = {0.5: "2026-07-01", 1.0: "2026-12-28"}
    lines = ["expiry,strike,type,bid,ask"]
    lines += [f"{expiry[q.time]},{q.strike!r},{q.option_type.value},{q.bid!r},{q.ask!r}"
              for q in made]  # fmt: skip
    lines += extra or []
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "quotes.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_quotes_from_a_file_in_data(tmp_path: Path) -> None:
    extra = ["2026-07-01,150.0,call,,0.01", "2026-07-01,60.0,put,0.02,0.01",
             "2026-07-01,95.0,call,150.0,151.0", "2025-12-01,100.0,call,1.0,1.1",
             "2026-09-01,100.0,call,3.0,3.1", "2026-10-01,90.0,call,1.0,1.0",
             "2026-10-01,90.0,put,1.0,1.0", "2026-10-01,110.0,call,3.0,3.0",
             "2026-10-01,110.0,put,1.0,1.0"]  # fmt: skip
    path = _quotes_file(tmp_path / "data" / "quotes", extra=extra)
    config = _hand(tmp_path, quotes='source = "file"',
                   inputs=f'quotes = "{path.as_posix()}"')  # fmt: skip
    out, record = _run(config)
    quotes = _csv(out, "quotes")
    reason = dict(
        zip(zip(quotes["expiry"], quotes["strike"], strict=True), quotes["reason"], strict=True)
    )
    assert reason[("2026-07-01", 150.0)] == "no bid"
    assert reason[("2026-07-01", 60.0)] == "the ask is missing or below the bid"
    assert reason[("2025-12-01", 100.0)] == "expired"
    assert reason[("2026-07-01", 95.0)] == "the mid is outside its no-arbitrage bounds"
    assert reason[("2026-10-01", 90.0)].startswith("no forward: parity failed: the discount factor")
    no_forward = (
        "no forward: fewer than two strikes with a call and a put, and no rate and "
        "dividend_yield given"
    )
    assert reason[("2026-09-01", 100.0)] == no_forward
    assert record["scalars"]["expiries"]["value"] == 2
    assert record["inputs"]["quotes"]["sha256"]
    assert "Imported quotes" in record["notice"]
    forwards = _csv(out, "forwards")
    expected = [100 * math.exp(0.01), 100 * math.exp(0.02)]
    assert forwards["forward"].tolist() == pytest.approx(expected, rel=1e-12)


def test_a_stated_carry_serves_an_expiry_parity_cannot(tmp_path: Path) -> None:
    t = 242 / 360  # 2026-09-01
    calls = []
    for k in (105.0, 112.0, 120.0, 130.0, 145.0):  # above the forward: out of the money
        price = bsm_value(
            OptionType.CALL,
            spot=100.0,
            strike=k,
            time=t,
            rate=0.03,
            dividend_yield=0.01,
            volatility=0.2,
        ).price
        calls.append(f"2026-09-01,{k!r},call,{price!r},{price!r}")
    path = _quotes_file(tmp_path / "data", extra=calls)
    quotes = 'source = "file"\nrate = 0.03\ndividend_yield = 0.01'
    out, record = _run(_hand(tmp_path, quotes=quotes, inputs=f'quotes = "{path.as_posix()}"'))
    forwards = _by(_csv(out, "forwards"), "expiry")
    stated = forwards["2026-09-01"]
    assert stated["source"] == "stated rate and yield"
    assert stated["time"] == pytest.approx(t)
    assert stated["forward"] == pytest.approx(100 * math.exp(0.02 * t), rel=1e-15)
    assert math.isnan(stated["largest_residual"])
    assert "The expiries 2026-09-01 use the stated rate and yield, not parity." in record["notice"]


def test_a_quotes_file_outside_data_is_refused(tmp_path: Path) -> None:
    path = _quotes_file(tmp_path / "elsewhere")
    config = _hand(tmp_path, quotes='source = "file"', inputs=f'quotes = "{path.as_posix()}"')
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "must be in the data/ folder" in str(result.record["error"])


@pytest.mark.parametrize(("lines", "message"), [
    (["expiry,strike,type,bid"], "must have the columns expiry, strike, type, bid, ask"),
    (["expiry,strike,type,bid,ask", "2026-07-01,100,swap,1,2"], "a row it cannot read"),
    (["expiry,strike,type,bid,ask", "2026-07-01,-1,call,1,2"], "strike that is not above zero"),
    (["expiry,strike,type,bid,ask"], "no quotes"),
    (["expiry,strike,type,bid,ask", "2026-07-01,100,call,,1"], "no expiry has enough"),
])  # fmt: skip
def test_a_bad_quotes_file_is_refused(tmp_path: Path, lines: list[str], message: str) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    path = folder / "quotes.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = _hand(tmp_path, quotes='source = "file"', inputs=f'quotes = "{path.as_posix()}"')
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert message in str(result.record["error"])


def test_too_few_quotes_leave_an_expiry_out(tmp_path: Path) -> None:
    few = [f"2026-09-01,{k},call,{p},{p}" for k, p in ((110, 1.9), (120, 0.6))]
    few += [f"2026-09-01,{k},put,{p},{p}" for k, p in ((110, 11.4), (120, 20.0))]
    path = _quotes_file(tmp_path / "data", extra=few)
    out, record = _run(_hand(tmp_path, quotes='source = "file"',
                             inputs=f'quotes = "{path.as_posix()}"'))  # fmt: skip
    quotes = _csv(out, "quotes")
    september = quotes[quotes["expiry"] == "2026-09-01"]
    assert not september["used"].any()
    assert september["reason"].str.contains("fewer than 5|outside its no-arbitrage|in the money",
                                            regex=True).all()  # fmt: skip
    assert record["scalars"]["expiries"]["value"] == 2


# --- refusals ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("old", "new", "message"), [
    ("expiries = [2026-07-01, 2026-12-28]", "expiries = [2026-12-28, 2026-07-01]", "increasing"),
    ("expiries = [2026-07-01, 2026-12-28]", "expiries = [2025-07-01, 2026-12-28]",
     "after the valuation date"),
    ("atm_volatility = [0.2, 0.2]", "atm_volatility = [0.2]", "one atm_volatility per expiry"),
    ("moneyness = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4]", "moneyness = [-0.2, 0.0, 0.2, 0.4]",
     "at least 5 distinct points"),
    ("eta = 1.0", "eta = 2.0", "quotes:"),
    ("noise = 0.0", "noise = -0.1", "must not be negative"),
    ("expiries = [2026-07-01, 2026-12-28]", 'expiries = ["soon"]', "list of dates"),
    ("moneyness = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4]", "moneyness = []", "list of numbers"),
    ("atm_volatility = [0.2, 0.2]", 'atm_volatility = ["a", 0.2]', "list of numbers"),
    ("spot = 100.0", "spot = 0.0", "spot must be above zero"),
    ("paths = 2000", "paths = 2001", "must be even"),
    ("expiry = 2026-10-29", "expiry = 2025-10-29", "after the valuation date"),
    ('name = "late"', 'name = "call"', "given twice"),
    ('name = "late"', 'name = "Late"', "lower-case letters"),
    ("strike = 100\nexpiry = 2026-10-29", "strike = -1\nexpiry = 2026-10-29",
     "strike must be above zero"),
])  # fmt: skip
def test_bad_parameters_are_refused(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_hand(tmp_path, **{old: new}), kinds=KINDS)


def test_a_barrier_must_be_above_zero(tmp_path: Path) -> None:
    bad = _CONTRACTS.replace('expiry = 2026-10-29\n', 'expiry = 2026-10-29\nbarrier = { type = '
                             '"down_and_out", level = 0 }\n', 1)  # fmt: skip
    with pytest.raises(ValidationError, match="barrier level must be above zero"):
        validate_experiment(_hand(tmp_path, contracts=bad), kinds=KINDS)


def test_the_source_and_the_file_must_agree(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match='source = "file" needs the input quotes'):
        validate_experiment(_hand(tmp_path, name="a", quotes='source = "file"'), kinds=KINDS)
    path = _quotes_file(tmp_path / "data")
    with pytest.raises(ValidationError, match='source = "synthetic" takes no quotes file'):
        validate_experiment(_hand(tmp_path, name="b", inputs=f'quotes = "{path.as_posix()}"'),
                            kinds=KINDS)  # fmt: skip
    with pytest.raises(ValidationError, match="rate and dividend_yield together"):
        validate_experiment(_hand(tmp_path, name="c", quotes='source = "file"\nrate = 0.03',
                                  inputs=f'quotes = "{path.as_posix()}"'), kinds=KINDS)  # fmt: skip


def test_parse_refuses_malformed_tables() -> None:
    base: dict[str, object] = {
        "valuation_date": date(2026, 1, 2), "spot": 1.0, "quotes": {"source": "file"},
        "local_volatility": {"spot_steps": 4, "time_steps": 2, "paths": 100, "steps": 2},
    }  # fmt: skip
    with pytest.raises(ValidationError, match="quotes must be a table"):
        vol_surface.KIND.parse({**base, "quotes": 1})
    with pytest.raises(ValidationError, match="contracts must be a list of tables"):
        vol_surface.KIND.parse({**base, "contracts": [1]})


def test_a_run_without_contracts_writes_no_prices(tmp_path: Path) -> None:
    out, _ = _run(_hand(tmp_path, contracts=""))
    assert not (out / "prices.csv").exists()


def test_the_verdict_names_a_wrong_forward() -> None:
    checks = pd.DataFrame({"check": ["butterfly", "forward"], "passed": [True, False],
                           "inside_quotes": [math.nan, math.nan]})  # fmt: skip
    assert vol_surface._verdict(checks) == ("The surface is free of static arbitrage, but a "
                                            "forward differs from the true one.")  # fmt: skip


def test_an_implied_volatility_outside_the_bounds_is_nan() -> None:
    assert math.isnan(vol_surface._implied(0.0, OptionType.CALL, forward=100.0, strike=150.0,
                                           time=0.5, discount=0.99))  # fmt: skip


def test_the_answer_needs_its_scalars(tmp_path: Path) -> None:
    out, record = _run(_hand(tmp_path, contracts=""))
    del record["scalars"]["expiries"]
    (out / "record.json").write_text(json.dumps(record), encoding="utf-8")
    assert answer(out) is None
