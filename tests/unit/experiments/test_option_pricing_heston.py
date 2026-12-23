"""Kind ``option_pricing`` under Heston (design note 17.6, step 17.6c).

Every value is checked against the library it calls, bit for bit (the same parameters, and
on paths the same seed and contract name); the examples against the published values
(Fang and Oosterlee's benchmark, printed 5.785155435 at one year and 22.318945791474590 at
ten) and Andersen's finding that full-truncation Euler's bias exceeds QE's at every step;
and every refusal of the note's rules.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from labelled import assert_labelled
from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    Barrier,
    BarrierKind,
    DayCount,
    ExerciseStyle,
    FlatRate,
    HestonParameters,
    Market,
    OptionContract,
    OptionType,
    contract_seed,
    heston,
    heston_monte_carlo,
    heston_pde_value,
    heston_sensitivities,
    heston_smile,
)
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.answers import answer
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _heston_options as heston_options

ROOT = Path(__file__).parents[3]
COS = ROOT / "configs" / "experiments" / "example_option_pricing_heston.toml"
PATHS = ROOT / "configs" / "experiments" / "example_option_pricing_heston_mc.toml"
FO = HestonParameters(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
CASE_I = HestonParameters(v0=0.04, kappa=0.5, theta=0.04, sigma=1.0, rho=-0.9)
MARKET = Market(date(2026, 1, 2), 100.0, 0.2, FlatRate(0.0), None, DayCount.ACT_365F)
CONTRACTS = {
    "call_100": (OptionType.CALL, 100.0, date(2027, 1, 2)),
    "put_100": (OptionType.PUT, 100.0, date(2027, 1, 2)),
    "put_90": (OptionType.PUT, 90.0, date(2027, 1, 2)),
    "call_110": (OptionType.CALL, 110.0, date(2027, 1, 2)),
    "call_100_ten_years": (OptionType.CALL, 100.0, date(2035, 12, 31)),
}


def _config(tmp: Path, source: Path, name: str, **replace_: str) -> Path:
    text = source.read_text(encoding="utf-8")
    for old, new in replace_.items():
        assert old in text, old
        text = text.replace(old, new, 1)
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + f'directory = "{(tmp / name).as_posix()}"' + text[end + 1 :]
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _run(config: Path) -> tuple[Path, dict[str, Any]]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    record = json.loads((result.output_dir / "record.json").read_text(encoding="utf-8"))
    return result.output_dir, record


def _csv(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=0)


def _contract(name: str, barrier: Barrier | None = None) -> OptionContract:
    kind, strike, expiry = CONTRACTS[name]
    return OptionContract(kind, ExerciseStyle.EUROPEAN, strike, expiry, "x", "EUR", barrier)


@pytest.fixture(scope="module")
def closed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    return _run(_config(tmp_path_factory.mktemp("heston"), COS, "cos"))


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """Run the paths example, on fewer paths so that the test is quick."""
    fewer = {"paths = 65536": "paths = 8192", "steps = 80": "steps = 40"}
    return _run(_config(tmp_path_factory.mktemp("heston"), PATHS, "paths", **fewer))


# --- by the characteristic function -----------------------------------------------------------


def test_the_benchmark_gives_its_printed_values(closed: tuple[Path, dict[str, Any]]) -> None:
    prices = _csv(closed[0], "prices")
    assert prices.loc["call_100", "price"] == pytest.approx(5.785155435, abs=2e-9)
    assert prices.loc["call_100_ten_years", "years"] == 10.0
    assert prices.loc["call_100_ten_years", "price"] == pytest.approx(22.318945791474590, abs=2e-9)


def test_every_value_is_the_librarys(closed: tuple[Path, dict[str, Any]]) -> None:
    prices = _csv(closed[0], "prices")
    assert list(prices.index) == list(CONTRACTS)
    for name in CONTRACTS:
        value = heston(_contract(name), MARKET, FO)
        row = prices.loc[name]
        for column, expected in (("price", value.price), ("delta", value.delta),
                                 ("gamma", value.gamma), ("lewis", value.lewis),
                                 ("forward", value.forward), ("cos_terms", value.terms),
                                 ("series_error", value.series_error),
                                 ("range_error", value.range_error)):  # fmt: skip
            assert row[column] == pytest.approx(expected, rel=1e-12, abs=1e-15), (name, column)
        sensitivities = heston_sensitivities(_contract(name), MARKET, FO)
        for key, expected in sensitivities.items():
            assert row[f"d_{key}"] == pytest.approx(expected, rel=1e-12), (name, key)


def test_the_implied_volatility_is_on_the_smile(closed: tuple[Path, dict[str, Any]]) -> None:
    prices, smile = _csv(closed[0], "prices"), _csv(closed[0], "smile")
    assert sorted(set(smile["expiry"])) == ["2027-01-02", "2035-12-31"]
    at_money = smile[(smile["expiry"] == "2027-01-02") & (smile.index == 0.0)]
    assert at_money["implied_volatility"].iloc[0] == pytest.approx(
        prices.loc["call_100", "implied_volatility"], abs=1e-9
    )
    one_year = smile[smile["expiry"] == "2027-01-02"]
    expected = heston_smile(forward=100.0, strikes=one_year["strike"].to_numpy(), time=1.0,
                            discount=1.0, parameters=FO)  # fmt: skip
    np.testing.assert_allclose(one_year["implied_volatility"], expected, rtol=1e-12)
    assert len(one_year) == len(heston_options.SMILE_MONEYNESS)


def test_every_check_passes(closed: tuple[Path, dict[str, Any]]) -> None:
    checks = _csv(closed[0], "checks")
    assert checks["passed"].astype(bool).all()
    assert (checks["check"] == "cos against lewis").sum() == 5
    assert (checks["check"] == "parity").sum() == 1
    assert (checks["check"] == "delta").sum() == (checks["check"] == "gamma").sum() == 5
    lewis = checks[checks["check"] == "cos against lewis"]
    assert lewis["difference"].abs().max() < 1e-9  # COS is 4.2e-10 from Lewis
    assert closed[1]["scalars"]["checks_failed"]["value"] == 0


def test_the_profiles_meet_the_prices_at_the_spot(closed: tuple[Path, dict[str, Any]]) -> None:
    prices, profiles = _csv(closed[0], "prices"), _csv(closed[0], "profiles")
    for name in CONTRACTS:
        row = profiles[profiles["contract"] == name].loc[100.0]
        assert row["value"] == pytest.approx(prices.loc[name, "price"], abs=1e-9)
        assert row["delta"] == pytest.approx(prices.loc[name, "delta"], abs=1e-9)
        assert "vega" not in profiles.columns  # Heston has no single vega


def test_the_run_says_what_it_did(closed: tuple[Path, dict[str, Any]]) -> None:
    out, record = closed
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "Feller gap 2 kappa theta - sigma^2 is -0.2052" in notice
    assert "checked by Lewis's integral" in notice
    assert "not investment advice" in notice
    assert_labelled(record, out)
    found = answer(out)
    assert found is not None
    assert "all 16 checks are within their tolerance" in found.en


# --- on paths ---------------------------------------------------------------------------------


def test_every_path_value_is_the_librarys(paths: tuple[Path, dict[str, Any]]) -> None:
    prices = _csv(paths[0], "prices")
    barrier = Barrier(BarrierKind.DOWN_AND_OUT, 70.0)
    ten = date(2035, 12, 31)
    contracts = {
        "call_100": OptionContract(OptionType.CALL, ExerciseStyle.EUROPEAN, 100.0, ten, "x", "EUR"),
        "put_100": OptionContract(OptionType.PUT, ExerciseStyle.EUROPEAN, 100.0, ten, "x", "EUR"),
        "down_and_out": OptionContract(OptionType.CALL, ExerciseStyle.EUROPEAN, 100.0, ten, "x",
                                       "EUR", barrier),
    }  # fmt: skip
    for name, contract in contracts.items():
        value = heston_monte_carlo(contract, MARKET, CASE_I, scheme="qe_m", steps=40, paths=8192,
                                   antithetic=True, control_variate=True,
                                   seed=contract_seed(176, name))  # fmt: skip
        row = prices.loc[name]
        assert row["price"] == value.price.value
        assert row["standard_error"] == value.price.standard_error
        assert row["plain"] == value.plain.value
        assert row["bias"] == value.bias.value
        assert row["cos_vanilla"] == pytest.approx(value.vanilla, rel=1e-12)
        assert row["scheme"] == "qe_m"
        assert row["steps"] == 40
    assert prices.loc["call_100", "control"] == "terminal"
    assert prices.loc["down_and_out", "control"] == "vanilla"


def test_the_vanillas_are_checked_against_cos_and_the_barrier_against_the_grid(
    paths: tuple[Path, dict[str, Any]],
) -> None:
    """Before 21.1 the barrier had no second route."""
    checks = _csv(paths[0], "checks")
    vanilla = checks[checks["contract"] != "down_and_out"]
    assert vanilla["passed"].astype(bool).all()
    barrier = checks[checks["contract"] == "down_and_out"].iloc[0]
    assert barrier["check"] == "paths against the grid"
    assert bool(barrier["passed"])
    grid = heston_pde_value(
        OptionContract(OptionType.CALL, ExerciseStyle.EUROPEAN, 100.0, date(2035, 12, 31), "x",
                       "EUR", Barrier(BarrierKind.DOWN_AND_OUT, 70.0)),
        MARKET, CASE_I, spot_steps=200, variance_steps=100, time_steps=100,
        scheme="hundsdorfer_verwer")  # fmt: skip
    assert barrier["second_route"] == pytest.approx(grid.grid.price, rel=1e-12)
    row = _csv(paths[0], "prices").loc["down_and_out"]
    assert barrier["tolerance"] > 3.8 * row["standard_error"] + abs(row["bias"])
    assert paths[1]["scalars"]["checks_passed"]["value"] == 3


def test_eulers_bias_exceeds_qes_at_every_step(paths: tuple[Path, dict[str, Any]]) -> None:
    """Andersen's finding, on case I: the step table shows it, not quotes it."""
    table = _csv(paths[0], "step_bias")
    assert sorted(set(table.index)) == [10, 20, 40]  # 40 / 8 = 5 is odd and left out
    call = table[table["contract"] == "call_100"]
    qe, euler = call[call["scheme"] == "qe_m"], call[call["scheme"] == "euler"]
    for steps in (10, 20, 40):
        assert abs(float(euler["difference"].loc[steps])) > 3 * abs(
            float(qe["difference"].loc[steps]))  # fmt: skip
    assert float(euler["difference"].loc[10]) > 5.0  # about +6.6 at a step of a year
    cos = heston(_contract("call_100_ten_years"), MARKET, CASE_I).price
    np.testing.assert_allclose(call["reference"], cos, rtol=1e-12)
    assert table[table["contract"] == "down_and_out"]["reference"].isna().all()
    assert set(table["series"]) >= {"call_100 (qe_m)", "call_100 (euler)"}


def test_the_paths_run_says_what_it_did(paths: tuple[Path, dict[str, Any]]) -> None:
    out, record = paths
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "8,192 pseudo-random paths of 40 steps" in notice
    assert "martingale correction" in notice
    assert "each barrier watched continuously against a grid" in notice
    assert "3 checks here" in notice
    assert_labelled(record, out)


def test_a_barrier_on_dates_keeps_the_steps_whose_grid_has_its_dates(tmp_path: Path) -> None:
    out, _ = _run(_config(tmp_path, PATHS, "dates", **{
        "paths = 65536": "paths = 2048", "steps = 80": "steps = 16", 'scheme = "qe_m"':
        'scheme = "euler"', 'level = 70 }': 'level = 70, monitoring = 4 }'}))  # fmt: skip
    table = _csv(out, "step_bias")
    barrier = table[table["contract"] == "down_and_out"]
    assert sorted(barrier.index) == [8, 16]  # 2 and 4 steps do not hold four dates twice over
    assert set(table["scheme"]) == {"euler"}  # no comparison with itself
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "full-truncation Euler" in notice
    assert "against a grid" not in notice
    checks = _csv(out, "checks")  # the grid watches a barrier continuously, not on dates
    assert pd.isna(checks[checks["contract"] == "down_and_out"].iloc[0]["passed"])


def test_the_checks_are_counted_in_the_notice(tmp_path: Path) -> None:
    text = PATHS.read_text(encoding="utf-8")
    start = text.index('[[parameters.contracts]]\nname = "put_100"')
    end = text.index("[[parameters.contracts]]", start + 10)
    source = tmp_path / "one.toml"
    source.write_text(text[:start] + text[end:], encoding="utf-8")
    out, _ = _run(_config(tmp_path, source, "one", **{"paths = 65536": "paths = 2048",
                                                        "steps = 80": "steps = 4"}))  # fmt: skip
    assert "2 checks here" in (out / "NOTICE.txt").read_text(encoding="utf-8")


def test_a_failed_check_is_said(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(heston_options.TOLERANCE, "cos against lewis", 0.0)
    out, record = _run(_config(tmp_path, COS, "failed"))
    assert record["scalars"]["checks_failed"]["value"] >= 1
    assert "checks failed" in (out / "NOTICE.txt").read_text(encoding="utf-8")


# --- refusals ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new", "words"),
    [
        ('model = "heston"', 'model = "heston"\nvolatility = 0.2', "leave volatility out"),
        ("[parameters.heston]", "[parameters.heston_]", "unknown keys"),
        ('method = "closed_form"', 'method = "binomial"\nsteps = 100', "the trees and"),
        ('method = "closed_form"', 'method = "monte_carlo"', "needs \\[parameters.monte_carlo\\]"),
        ("rho = -0.5711", "rho = -1.0", "heston: rho must be strictly between"),
        ("kappa = 1.5768", "kappa = 0.0", "heston: kappa must be above zero"),
        ("rho = -0.5711", "", "missing"),
        ('expiry = 2027-01-02\n', 'expiry = 2027-01-02\nmarket_price = 5.0\n', "market_price"),
        ('expiry = 2027-01-02\n', 'expiry = 2027-01-02\nstyle = "american"\n', "American"),
        ('expiry = 2027-01-02\n',
         'expiry = 2027-01-02\nbarrier = { type = "down_and_out", level = 80 }\n',
         "contract call_100: a barrier under Heston is valued on paths"),
        ('expiry = 2027-01-02\n',
         'expiry = 2027-01-02\npayoff = { kind = "digital", pays = "asset" }\n', "digital"),
        ("[parameters.rates]",
         '[parameters.dividends]\ntype = "cash"\npayments = [{ date = 2026-06-01, amount = 1.0 '
         "}]\n\n[parameters.rates]", "cash dividends"),
    ],
)  # fmt: skip
def test_what_the_closed_form_does_not_take_is_refused(tmp_path: Path, old: str, new: str,
                                                       words: str) -> None:  # fmt: skip
    config = _config(tmp_path, COS, "bad", **{old: new})
    with pytest.raises(ValidationError, match=words):
        validate_experiment(config, kinds=KINDS)


@pytest.mark.parametrize(
    ("old", "new", "words"),
    [
        ('generator = "pseudo"', 'generator = "sobol"', "pseudo-random"),
        ('scheme = "qe_m"', 'scheme = "exact"', "scheme"),
        ("steps = 80", "steps = 81", "steps must be even"),
        ("steps = 80", "steps = 80\nreplications = 8", "replications"),
        ("paths = 65536", "paths = 100", "1024"),
        ('method = "monte_carlo"', 'method = "closed_form"', "needs \\[parameters.monte_carlo\\]"),
        ("level = 70 }", "level = 100 }", "knocked"),
        ("level = 70 }", "level = 70, rebate = 1.0 }", "rebate"),
        ("level = 70 }", "level = 70, monitoring = 3 }", "multiple"),
    ],
)
def test_what_the_paths_do_not_take_is_refused(tmp_path: Path, old: str, new: str,
                                               words: str) -> None:  # fmt: skip
    config = _config(tmp_path, PATHS, "bad", **{old: new})
    with pytest.raises(ValidationError, match=words):
        validate_experiment(config, kinds=KINDS)


def test_heston_without_its_parameters_is_refused(tmp_path: Path) -> None:
    text = COS.read_text(encoding="utf-8")
    start = text.index("[parameters.heston]")
    end = text.index("[parameters.rates]")
    source = tmp_path / "bare.toml"
    source.write_text(text[:start] + text[end:], encoding="utf-8")
    with pytest.raises(ValidationError, match=r"needs \[parameters.heston\]"):
        validate_experiment(_config(tmp_path, source, "bare"), kinds=KINDS)


def test_the_paths_need_a_seed(tmp_path: Path) -> None:
    config = _config(tmp_path, PATHS, "seedless", **{"seed = 176\n": ""})
    with pytest.raises(ValidationError, match="seed"):
        validate_experiment(config, kinds=KINDS)


def test_the_other_models_still_need_a_volatility_and_take_no_heston(tmp_path: Path) -> None:
    source = ROOT / "configs" / "experiments" / "example_option_pricing.toml"
    missing = _config(tmp_path, source, "missing", **{"volatility = 0.18\n": ""})
    with pytest.raises(
        ValidationError, match='volatility is required with model = "black_scholes"'
    ):
        validate_experiment(missing, kinds=KINDS)
    extra = _config(tmp_path, source, "extra", **{
        "[parameters.rates]": "[parameters.heston]\nv0 = 0.04\nkappa = 1.0\ntheta = 0.04\n"
                              "sigma = 0.5\nrho = -0.5\n\n[parameters.rates]"})  # fmt: skip
    with pytest.raises(ValidationError, match=r'\[parameters.heston\] belongs to model = "heston"'):
        validate_experiment(extra, kinds=KINDS)


def test_the_settings_are_what_the_table_states() -> None:
    settings = heston_options.parse_monte_carlo({"monte_carlo": {
        "paths": 2048, "generator": "pseudo", "antithetic": False, "control_variate": True,
        "scheme": "qe", "steps": 4}})  # fmt: skip
    assert settings == heston_options.Settings(2048, False, True, "qe", 4)
    assert replace(settings, scheme="euler").scheme == "euler"


def test_a_value_no_volatility_gives_has_no_implied_volatility() -> None:
    value = replace(heston(_contract("call_110"), MARKET, FO), price=0.0)
    assert np.isnan(heston_options._implied(value, _contract("call_110")))
