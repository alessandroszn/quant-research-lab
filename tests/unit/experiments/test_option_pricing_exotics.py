"""Kind ``option_pricing`` with exotic payoffs (design note 17.4, step 17.4c).

The expected values are hand-calculated where a parity gives them (10 e^{-0.05} for the cash
digitals, the spot for the asset digitals, Black-Scholes for in + out, E[G] = 102.405798 for
the geometric Asian pair), the library's own values bit for bit elsewhere (the same seed and
contract name give the same numbers), and every refusal of the note's method matrix.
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
    Asian,
    Average,
    Barrier,
    BarrierKind,
    Compound,
    DayCount,
    Digital,
    DigitalKind,
    ExerciseStyle,
    FlatRate,
    Lookback,
    LookbackStrike,
    Market,
    OptionContract,
    OptionType,
    bsm_value,
    contract_seed,
    exotic_monte_carlo_value,
    exotic_value,
    path_dimensions,
)
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _exotic_options as exotic

ROOT = Path(__file__).parents[3]
CLOSED = ROOT / "configs" / "experiments" / "example_option_pricing_exotics.toml"
SIMULATED = ROOT / "configs" / "experiments" / "example_option_pricing_exotics_mc.toml"
MARKET = Market(date(2026, 1, 2), 100.0, 0.20, FlatRate(0.05), None, DayCount.ACT_365F)
EXPIRY = date(2027, 1, 2)
CALL, PUT = OptionType.CALL, OptionType.PUT
_HEAD = """[experiment]
name = "exotic-test"
kind = "option_pricing"
hypothesis = "descriptive"
{seed}
[inputs]

[parameters]
model = "black_scholes"
underlying = "x"
currency = "USD"
valuation_date = 2026-01-02
spot = 100.0
volatility = 0.20
day_count = "ACT/365F"
{extra}
[parameters.rates]
type = "flat"
rate = 0.05
{dividends}
{contracts}
[output]
directory = "{out}"
"""
_MC = """method = "monte_carlo"

[parameters.monte_carlo]
paths = {paths}
generator = "{generator}"
antithetic = true
control_variate = true
{replications}
"""


def _contract_text(name: str, kind: str, body: str) -> str:
    return f'[[parameters.contracts]]\nname = "{name}"\ntype = "{kind}"\n{body}\n'


def _write(tmp: Path, name: str, contracts: str, *, extra: str = "", dividends: str = "") -> Path:
    path = tmp / f"{name}.toml"
    seed = "seed = 17" if "monte_carlo" in extra else ""
    path.write_text(_HEAD.format(extra=extra, dividends=dividends, contracts=contracts,
                                 out=(tmp / name).as_posix(), seed=seed),
                    encoding="utf-8")  # fmt: skip
    return path


def _from(tmp: Path, source: Path, name: str, **replace: str) -> Path:
    text = source.read_text(encoding="utf-8")
    for old, new in replace.items():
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


@pytest.fixture(scope="module")
def closed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    return _run(_from(tmp_path_factory.mktemp("cf"), CLOSED, "closed"))


@pytest.fixture(scope="module")
def simulated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    return _run(_from(tmp_path_factory.mktemp("mc"), SIMULATED, "simulated"))


# The closed forms --------------------------------------------------------------------------


def test_the_closed_form_example_and_its_identities(closed: tuple[Path, dict[str, Any]]) -> None:
    out, record = closed
    checks = _csv(out, "checks")
    assert checks["passed"].dropna().astype(bool).all()
    assert record["scalars"]["checks_failed"]["value"] == 0
    second = checks["second_route"]
    assert second["digital parity: cash_call + cash_put"] == pytest.approx(10 * math.exp(-0.05),
                                                                          abs=1e-12)  # fmt: skip
    assert second["digital parity: asset_call + asset_put"] == pytest.approx(100.0, abs=1e-12)
    vanilla = bsm_value(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.05, dividend_yield=0.0,
                        volatility=0.20).price  # fmt: skip
    assert second["in + out: down_and_in + down_and_out"] == pytest.approx(vanilla, abs=1e-12)
    assert second["asset - strike x cash: asset_call - cash_call"] == pytest.approx(vanilla)
    assert "E[G] = 102.405798" in str(checks.loc["Asian parity: asian_call - asian_put", "note"])
    prices = _csv(out, "prices")
    for name in prices.index:
        contract = _example_contract(name)
        assert prices.loc[name, "price"] == exotic_value(contract, MARKET).price
    assert prices.loc["asian_call", "price"] == pytest.approx(5.940200, abs=1e-6)  # example 4
    assert prices["theta"].isna()["asian_call"]
    assert prices.loc["lookback_floating", "strike"] == 95.0  # the extreme is the strike
    assert not prices["approximation"].any()


def _example_contract(name: str) -> OptionContract:
    t1, t2 = date(2026, 7, 3), EXPIRY
    cash, asset = Digital(DigitalKind.CASH, 10.0), Digital(DigitalKind.ASSET)
    geometric = Asian(Average.GEOMETRIC, 12)
    specs: dict[str, tuple[OptionType, float, date, dict[str, Any]]] = {
        "cash_call": (CALL, 100.0, t2, {"payoff": cash}),
        "cash_put": (PUT, 100.0, t2, {"payoff": cash}),
        "asset_call": (CALL, 100.0, t2, {"payoff": asset}),
        "asset_put": (PUT, 100.0, t2, {"payoff": asset}),
        "down_and_out": (CALL, 100.0, t2, {"barrier": Barrier(BarrierKind.DOWN_AND_OUT, 90.0)}),
        "down_and_in": (CALL, 100.0, t2, {"barrier": Barrier(BarrierKind.DOWN_AND_IN, 90.0)}),
        "asian_call": (CALL, 100.0, t2, {"payoff": geometric}),
        "asian_put": (PUT, 100.0, t2, {"payoff": geometric}),
        "lookback_fixed": (CALL, 100.0, t2,
                           {"payoff": Lookback(LookbackStrike.FIXED, 100.0)}),
        "lookback_floating": (CALL, 95.0, t2, {"payoff": Lookback(LookbackStrike.FLOATING)}),
        "call_on_call": (CALL, 5.0, t1, {"payoff": Compound(CALL, 100.0, t2)}),
        "put_on_call": (PUT, 5.0, t1, {"payoff": Compound(CALL, 100.0, t2)}),
    }  # fmt: skip
    kind, strike, expiry, extra = specs[name]
    return OptionContract(kind, ExerciseStyle.EUROPEAN, strike, expiry, "x", "USD", **extra)


def test_the_closed_form_profiles(closed: tuple[Path, dict[str, Any]]) -> None:
    out, _ = closed
    profiles = _csv(out, "profiles")
    knocked = profiles[(profiles["contract"] == "down_and_out") & (profiles.index <= 90)]
    assert (knocked["value"] == 0.0).all()
    assert knocked["delta"].isna().all()
    knock_in = profiles[(profiles["contract"] == "down_and_in") & (profiles.index <= 90)]
    first = float(knock_in.index[0])
    assert knock_in["value"].iloc[0] == pytest.approx(
        bsm_value(CALL, spot=first, strike=100.0, time=1.0, rate=0.05, dividend_yield=0.0,
                  volatility=0.20).price)  # fmt: skip
    digital = profiles[profiles["contract"] == "cash_call"]
    assert set(digital["payoff_at_expiry"]) == {0.0, 10.0}
    assert profiles[profiles["contract"] == "asian_call"]["payoff_at_expiry"].isna().all()
    # a lookback seen at a spot above its running maximum takes that spot as the maximum
    top = profiles[profiles["contract"] == "lookback_fixed"].iloc[-1]
    moved = OptionContract(CALL, ExerciseStyle.EUROPEAN, 100.0, EXPIRY, "x", "USD",
                           payoff=Lookback(LookbackStrike.FIXED, 150.0))  # fmt: skip
    assert top["value"] == pytest.approx(exotic_value(moved, Market(
        date(2026, 1, 2), 150.0, 0.20, FlatRate(0.05), None, DayCount.ACT_365F)).price)  # fmt: skip


def test_more_identities_and_a_rebate(tmp_path: Path) -> None:
    compound = ('payoff = { kind = "compound", underlying_type = "put", underlying_strike = 100, '
                "underlying_expiry = 2027-01-02 }")  # fmt: skip
    contracts = "".join([
        _contract_text("asset_first", "call", 'strike = 105\nexpiry = 2027-01-02\n'
                       'payoff = { kind = "digital", pays = "asset" }'),
        _contract_text("cash_second", "call", 'strike = 105\nexpiry = 2027-01-02\n'
                       'payoff = { kind = "digital", pays = "cash", amount = 2 }'),
        _contract_text("a_put", "put", f"strike = 3\nexpiry = 2026-07-03\n{compound}"),
        _contract_text("b_call", "call", f"strike = 3\nexpiry = 2026-07-03\n{compound}"),
        _contract_text("up_out", "put", 'strike = 100\nexpiry = 2027-01-02\n'
                       'barrier = { type = "up_and_out", level = 120, rebate = 1 }'),
        _contract_text("up_in", "put", 'strike = 100\nexpiry = 2027-01-02\n'
                       'barrier = { type = "up_and_in", level = 120, rebate = 1 }'),
        _contract_text("weekly", "call", 'strike = 100\nexpiry = 2027-01-02\n'
                       'barrier = { type = "down_and_out", level = 90, monitoring = 52 }'),
        _contract_text("look_put", "put", 'strike = 105\nexpiry = 2027-01-02\n'
                       'payoff = { kind = "lookback", strike = "fixed", extreme = 100 }'),
        _contract_text("float_put", "put", 'expiry = 2027-01-02\n'
                       'payoff = { kind = "lookback", strike = "floating", extreme = 104 }'),
        # no pair: another strike, or two calls
        _contract_text("far", "put", 'strike = 110\nexpiry = 2027-01-02\n'
                       'payoff = { kind = "digital", pays = "cash", amount = 2 }'),
        *(_contract_text(f"asian_{x}", "call", 'strike = 100\nexpiry = 2027-01-02\n'
                         'payoff = { kind = "asian", average = "geometric", fixings = 4 }')
          for x in "ab"),
    ])  # fmt: skip
    out, _ = _run(_write(tmp_path, "more", contracts))
    checks = _csv(out, "checks")
    assert checks["passed"].dropna().astype(bool).all()
    assert "asset - strike x cash: asset_first - cash_second" in checks.index
    assert "compound parity: b_call - a_put" in checks.index
    rebate = checks.loc["in + out: up_in + up_out"]
    assert checks["passed"].isna()["in + out: up_in + up_out"]
    assert "rebate" in str(rebate["note"])
    assert checks["passed"].isna()["approximation: weekly"]
    prices = _csv(out, "prices")
    assert bool(prices.loc["weekly", "approximation"])
    assert prices.loc["up_out", "payoff"] == "barrier, up_and_out at 120, continuous, rebate 1"
    assert prices.loc["weekly", "payoff"] == "barrier, down_and_out at 90, 52 dates"
    profiles = _csv(out, "profiles")
    knocked = profiles[(profiles["contract"] == "up_out") & (profiles.index >= 120)]
    assert (knocked["value"] == 1.0).all()  # a knock-out's rebate, paid at the hit


def test_a_digital_with_cash_dividends(tmp_path: Path) -> None:
    contracts = "".join(
        _contract_text(name, kind, 'strike = 100\nexpiry = 2027-01-02\n'
                       'payoff = { kind = "digital", pays = "asset" }')
        for name, kind in (("call", "call"), ("put", "put"))
    )  # fmt: skip
    dividends = ("[parameters.dividends]\ntype = \"cash\"\npayments = "
                 "[{ date = 2026-07-02, amount = 2.0 }]\n")  # fmt: skip
    out, record = _run(_write(tmp_path, "cash", contracts, dividends=dividends))
    check = _csv(out, "checks").loc["digital parity: call + put"]
    escrowed = 100.0 - 2.0 * math.exp(-0.05 * 181 / 365)
    assert check["second_route"] == pytest.approx(escrowed, abs=1e-12)
    assert bool(check["passed"])
    assert "escrowed" in (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert record["scalars"]["checks_failed"]["value"] == 0


# Monte Carlo -------------------------------------------------------------------------------


def test_the_monte_carlo_example(simulated: tuple[Path, dict[str, Any]]) -> None:
    out, record = simulated
    checks = _csv(out, "checks")
    assert checks["passed"].dropna().astype(bool).all()
    assert record["scalars"]["checks_failed"]["value"] == 0
    bgk = checks[checks["check"] == "BGK"]
    assert len(bgk) == 3
    assert bgk["passed"].isna().all()
    prices = _csv(out, "prices")
    assert prices.loc["down_and_out_weekly", "dates"] == 52
    assert prices.loc["down_and_out_weekly", "closed_form_kind"] == "BGK approximation"
    assert prices.loc["asian_arithmetic", "closed_form_kind"] == "none"
    assert prices.loc["asian_arithmetic", "control"] == "geometric"
    assert prices.loc["cash_digital", "greeks"] == "likelihood_ratio"
    # the library's value, bit for bit
    weekly = Barrier(BarrierKind.DOWN_AND_OUT, 90.0, monitoring=52)
    contract = OptionContract(CALL, ExerciseStyle.EUROPEAN, 100.0, EXPIRY, "x", "USD",
                              barrier=weekly)  # fmt: skip
    value = exotic_monte_carlo_value(contract, MARKET, paths=16384, generator="pseudo",
                                     antithetic=True, control_variate=True, replications=None,
                                     seed=contract_seed(17, "down_and_out_weekly"))  # fmt: skip
    assert prices.loc["down_and_out_weekly", "price"] == value.price.value
    # watched on dates, the knock-out is worth more than the continuous one
    continuous = prices["closed_form"]["down_and_out_continuous"]
    for name in ("down_and_out_monthly", "down_and_out_weekly", "down_and_out_daily"):
        assert prices["price"][name] > continuous
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "Brownian bridge" in notice
    assert "Broadie, Glasserman and Kou" in notice


def test_the_geometric_control_and_the_other_tables(
    simulated: tuple[Path, dict[str, Any]],
) -> None:
    out, _ = simulated
    variance = _csv(out, "variance_reduction")
    asian = variance[variance["contract"] == "asian_arithmetic"]
    ratios = asian["variance_ratio"]
    assert float(ratios["pseudo-random, control"]) > 1000
    assert float(ratios["pseudo-random, control (terminal price)"]) < 5
    assert asian.loc["pseudo-random, control (terminal price)", "control"] == "terminal"
    convergence = _csv(out, "convergence")
    assert sorted(set(convergence.index)) == [1024, 2048, 4096, 8192, 16384]
    assert convergence[convergence["contract"] == "asian_arithmetic"]["reference"].isna().all()
    profiles = _csv(out, "profiles")
    assert len(profiles) == 8 * exotic.MONTE_CARLO_SPOTS
    knocked = profiles[(profiles["contract"] == "down_and_out_daily") & (profiles.index <= 90)]
    assert (knocked["value"] == 0.0).all()
    assert (knocked["standard_error"] == 0.0).all()
    digital = profiles[profiles["contract"] == "cash_digital"]
    assert digital["closed_form"].notna().all()


def test_monte_carlo_on_sobol_points_and_its_other_checks(tmp_path: Path) -> None:
    mc = _MC.format(paths=1024, generator="sobol", replications="replications = 8")
    contracts = "".join([
        _contract_text("asian_put", "put", 'strike = 100\nexpiry = 2027-01-02\n'
                       'payoff = { kind = "asian", average = "arithmetic", fixings = 4 }'),
        _contract_text("knock_in", "call", 'strike = 100\nexpiry = 2027-01-02\n'
                       'barrier = { type = "down_and_in", level = 90, monitoring = 4 }'),
        _contract_text("rebate_out", "call", 'strike = 100\nexpiry = 2027-01-02\n'
                       'barrier = { type = "down_and_out", level = 90, monitoring = 4, '
                       "rebate = 1 }"),
        _contract_text("look", "call", 'strike = 100\nexpiry = 2027-01-02\n'
                       'payoff = { kind = "lookback", strike = "fixed", extreme = 100, '
                       "monitoring = 4 }"),
    ])  # fmt: skip
    out, _ = _run(_write(tmp_path, "sobol", contracts, extra=mc))
    checks = _csv(out, "checks")
    assert checks["passed"].dropna().astype(bool).all()
    notes = checks["note"].astype(str)
    assert "Student-t, 7 degrees of freedom" in notes["average: asian_put"]
    assert "at most the continuous knock-in" in notes["watched on dates: knock_in"]
    assert "watched on dates: rebate_out" not in checks.index  # a rebate: no bound
    assert "at most the continuous lookback" in notes["watched on dates: look"]
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "8 scramblings of 1,024 Sobol points" in notice


def test_too_few_sobol_points_are_not_run(tmp_path: Path) -> None:
    mc = _MC.format(paths=8192, generator="pseudo", replications="")  # 512 points a scrambling
    contracts = _contract_text("daily", "call", 'strike = 100\nexpiry = 2027-01-02\n'
                               'barrier = { type = "down_and_out", level = 90, '
                               "monitoring = 252 }")  # fmt: skip
    out, _ = _run(_write(tmp_path, "limit", contracts, extra=mc))
    variance = _csv(out, "variance_reduction")
    assert variance.loc["Sobol", "note"] == "not run: fewer than 1024 points a scrambling"
    assert variance["value"].isna()["Sobol, control"]


# The grid ----------------------------------------------------------------------------------


def test_digitals_on_the_grid(tmp_path: Path) -> None:
    grid = 'method = "crank_nicolson"\n\n[parameters.grid]\nspot_steps = 200\ntime_steps = 200\n'
    contracts = "".join([
        _contract_text("cash", "call", 'strike = 105\nexpiry = 2027-01-02\n'
                       'payoff = { kind = "digital", pays = "cash", amount = 10 }'),
        _contract_text("asset", "put", 'strike = 95\nexpiry = 2027-01-02\n'
                       'payoff = { kind = "digital", pays = "asset" }'),
        _contract_text("vanilla", "call", "strike = 100\nexpiry = 2027-01-02"),
    ])  # fmt: skip
    out, record = _run(_write(tmp_path, "grid", contracts, extra=grid))
    checks = _csv(out, "checks")
    assert checks["passed"].astype(bool).all()
    assert checks.loc["closed form: cash", "note"] == "the digital formula (Reiner-Rubinstein)"
    profiles = _csv(out, "profiles")
    assert set(profiles[profiles["contract"] == "cash"]["payoff_at_expiry"]) == {0.0, 10.0}
    asset = profiles[profiles["contract"] == "asset"]
    assert (asset["payoff_at_expiry"][asset.index < 95] == asset.index[asset.index < 95]).all()
    assert "averaged over the cell" in (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert record["scalars"]["checks_failed"]["value"] == 0


# The library's additions -------------------------------------------------------------------


def test_path_dimensions_and_the_terminal_control() -> None:
    def contract(**extra: Any) -> OptionContract:
        return OptionContract(CALL, ExerciseStyle.EUROPEAN, 100.0, EXPIRY, "x", "USD", **extra)

    assert path_dimensions(contract(payoff=Asian(Average.ARITHMETIC, 12)), MARKET) == 12
    assert path_dimensions(contract(payoff=Lookback(LookbackStrike.FIXED, 100.0)), MARKET) == 2
    assert path_dimensions(contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 90.0)), MARKET) == 1
    asian = contract(payoff=Asian(Average.ARITHMETIC, 12))
    args: dict[str, Any] = {"paths": 65_536, "generator": "pseudo", "antithetic": False,
                            "control_variate": True, "replications": None, "seed": 3}  # fmt: skip
    own = exotic_monte_carlo_value(asian, MARKET, **args)
    terminal = exotic_monte_carlo_value(asian, MARKET, terminal_control=True, **args)
    assert (own.control, terminal.control) == ("geometric", "terminal")
    assert terminal.control_mean == pytest.approx(100.0)
    assert terminal.diagnostics["control"].covers(100.0, 0.9999)
    assert own.price.variance_ratio > 300 * terminal.price.variance_ratio
    assert terminal.price.covers(own.price.value, 0.9999)
    digital = contract(payoff=Digital(DigitalKind.CASH, 1.0))
    same = exotic_monte_carlo_value(digital, MARKET, terminal_control=True, **args)
    assert same == exotic_monte_carlo_value(digital, MARKET, **args)  # its own is terminal


# Refusals ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "replace", "message"),
    [
        (CLOSED, {'average = "geometric", fixings = 12': 'average = "arithmetic", fixings = 12'},
         "Monte Carlo"),
        (CLOSED, {'strike = "fixed", extreme = 100 }': 'strike = "fixed", extreme = 100, '
                  "monitoring = 12 }"}, "Monte Carlo"),
        (CLOSED, {'type = "call"\nexpiry = 2027-01-02\npayoff = { kind = "lookback"':
                  'type = "call"\nstrike = 90\nexpiry = 2027-01-02\npayoff = { kind = '
                  '"lookback"'}, "has no strike"),
        (CLOSED, {'name = "cash_call"\ntype = "call"\nstrike = 100\n':
                  'name = "cash_call"\ntype = "call"\n'}, "strike is required"),
        (CLOSED, {'strike = "fixed", extreme = 100 }': 'strike = "fixed" }'},
         "running extreme"),
        (CLOSED, {'kind = "digital", pays = "cash"': 'kind = "rainbow", pays = "cash"'}, "kind"),
        (CLOSED, {'payoff = { kind = "digital", pays = "cash", amount = 10 }': "payoff = 3"},
         "table"),
        (CLOSED, {"[output]": '[[parameters.contracts]]\nname = "plain"\ntype = "call"\n'
                  "strike = 100\nexpiry = 2027-01-02\n\n[output]"}, "vanilla ones, not both"),
        (CLOSED, {'name = "cash_call"\ntype = "call"\nstrike = 100\n':
                  'name = "cash_call"\ntype = "call"\nstrike = 100\nmarket_price = 5.0\n'},
         "vanilla options only"),
        (CLOSED, {'name = "cash_call"\ntype = "call"\nstrike = 100\n':
                  'name = "cash_call"\ntype = "call"\nstrike = 100\nstyle = "american"\n'},
         "American exotics are out"),
        (CLOSED, {'name = "down_and_out"\ntype = "call"\nstrike = 100\n':
                  'name = "down_and_out"\ntype = "call"\nstrike = 100\nstyle = "american"\n'},
         "tree or a grid"),
        (CLOSED, {"underlying_expiry = 2027-01-02": "underlying_expiry = 2026-03-01"},
         "expire after"),
        (CLOSED, {'level = 90 }': 'level = 90, monitoring = 0 }'}, "monitoring"),
        (CLOSED, {'model = "black_scholes"': 'model = "black76"'}, "black_scholes"),
        (CLOSED, {'day_count = "ACT/365F"': 'day_count = "ACT/365F"\nmethod = "binomial"\n'
                  "steps = 50"}, "not valued by a tree"),
        (CLOSED, {'day_count = "ACT/365F"': 'day_count = "ACT/365F"\nmethod = "binomial"\n'
                  "steps = 50",
                  'name = "cash_call"': 'name = "z_cash_call"'}, "z_cash_call"),
        (CLOSED, {'day_count = "ACT/365F"': 'day_count = "ACT/365F"\nmethod = "crank_nicolson"'
                  "\n\n[parameters.grid]\nspot_steps = 50\ntime_steps = 50\n"},
         "not valued on the grid"),
        (SIMULATED, {'level = 90, monitoring = "continuous" }':
                     'level = 90, monitoring = "continuous", rebate = 2 }'},
         "rebate paid at the hit"),
        (SIMULATED, {"paths = 16384": "paths = 65536"}, "above the limit"),
    ],
)  # fmt: skip
def test_refusals(tmp_path: Path, source: Path, replace: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_from(tmp_path, source, "refused", **replace), kinds=KINDS)


def test_a_barrier_on_a_tree_names_the_methods(tmp_path: Path) -> None:
    contracts = _contract_text("barrier", "call", 'strike = 100\nexpiry = 2027-01-02\n'
                               'barrier = { type = "down_and_out", level = 90 }')  # fmt: skip
    path = _write(tmp_path, "tree", contracts, extra='method = "binomial"\nsteps = 50\n')
    with pytest.raises(ValidationError, match="the closed form or Monte Carlo"):
        validate_experiment(path, kinds=KINDS)


def test_the_payoff_words() -> None:
    def contract(**extra: Any) -> OptionContract:
        return OptionContract(CALL, ExerciseStyle.EUROPEAN, 100.0, EXPIRY, "x", "USD", **extra)

    weekly = Lookback(LookbackStrike.FIXED, 100.0, monitoring=52)
    assert exotic.describe(contract(payoff=weekly)) == "lookback, fixed strike, 52 dates"
    assert exotic.describe(contract(payoff=Digital(DigitalKind.ASSET))) == "digital, asset"
    assert not exotic.is_exotic(contract())


def test_a_failed_check_is_said_in_the_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = exotic.closed_form_checks

    def failing(*args: Any) -> pd.DataFrame:
        frame = real(*args)
        frame.loc[frame.index[0], "passed"] = False
        return frame

    monkeypatch.setattr(exotic, "closed_form_checks", failing)
    out, record = _run(_from(tmp_path, CLOSED, "failing"))
    assert record["scalars"]["checks_failed"]["value"] == 1
    assert "1 checks failed" in (out / "NOTICE.txt").read_text(encoding="utf-8")
