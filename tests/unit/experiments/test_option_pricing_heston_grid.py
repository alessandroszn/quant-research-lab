"""Kind ``option_pricing`` under Heston on a grid (design note 21.1).

Every value is the library's, bit for bit; the vanillas agree with COS within the grid's
measured error; and what the method does not take is refused, naming the reason.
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
    ZeroCurve,
    heston,
    heston_pde_value,
)
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.answers import answer
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _heston_grid as grid_options

GRID = (Path(__file__).parents[3] / "configs" / "experiments"
        / "example_option_pricing_heston_grid.toml")  # fmt: skip
FO = HestonParameters(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
MARKET = Market(date(2026, 1, 2), 100.0, 0.2, FlatRate(0.0), None, DayCount.ACT_365F)
SMALL = {"spot_steps = 200": "spot_steps = 40", "variance_steps = 100": "variance_steps = 20",
         "time_steps = 100": "time_steps = 20"}  # fmt: skip


def _contract(kind: OptionType, strike: float, barrier: Barrier | None = None) -> OptionContract:
    return OptionContract(kind, ExerciseStyle.EUROPEAN, strike, date(2027, 1, 2), "x", "EUR",
                          barrier)  # fmt: skip


CONTRACTS = {
    "call_100": _contract(OptionType.CALL, 100.0),
    "put_90": _contract(OptionType.PUT, 90.0),
    "down_and_out_90": _contract(OptionType.CALL, 100.0, Barrier(BarrierKind.DOWN_AND_OUT, 90.0)),
    "up_and_out_120": _contract(OptionType.CALL, 100.0, Barrier(BarrierKind.UP_AND_OUT, 120.0)),
}


def _config(tmp: Path, name: str, **replace_: str) -> Path:
    text = GRID.read_text(encoding="utf-8")
    for old, new in replace_.items():
        assert old in text, old
        text = text.replace(old, new, 1)
    text = text.replace("../../results/example-option-pricing-heston-grid",
                        (tmp / name).as_posix())  # fmt: skip
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """Run the example on a fifth of its steps, so that the test is quick."""
    config = _config(tmp_path_factory.mktemp("grid"), "grid", **SMALL)
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    record = json.loads((result.output_dir / "record.json").read_text(encoding="utf-8"))
    return result.output_dir, record


def _csv(run: tuple[Path, dict[str, Any]], name: str) -> pd.DataFrame:
    return pd.read_csv(run[0] / f"{name}.csv", index_col=0)


def test_every_value_is_the_librarys(run: tuple[Path, dict[str, Any]]) -> None:
    prices = _csv(run, "prices")
    assert list(prices.index) == list(CONTRACTS)
    for name, contract in CONTRACTS.items():
        value = heston_pde_value(contract, MARKET, FO, spot_steps=40, variance_steps=20,
                                 time_steps=20, scheme="hundsdorfer_verwer")  # fmt: skip
        row = prices.loc[name]
        for column in ("price", "delta", "gamma", "theta", "d_v0", "highest_variance"):
            expected = getattr(value.grid, column)
            assert row[column] == pytest.approx(expected, rel=1e-12), (name, column)
        assert row["wider_grid"] == pytest.approx(value.range_error, rel=1e-9)
        assert row["adi_scheme"] == "hundsdorfer_verwer"
    assert prices.loc["down_and_out_90", "low_spot"] == pytest.approx(90.0)
    assert prices.loc["up_and_out_120", "high_spot"] == pytest.approx(120.0)


def test_the_vanillas_are_checked_against_cos_and_the_barriers_say_they_are_not(
    run: tuple[Path, dict[str, Any]],
) -> None:
    checks, prices = _csv(run, "checks"), _csv(run, "prices")
    rows = checks.set_index("contract")
    for name in ("call_100", "put_90"):
        assert rows.loc[name, "second_route"] == pytest.approx(
            heston(CONTRACTS[name], MARKET, FO).price, rel=1e-12)  # fmt: skip
        assert str(rows.loc[name, "passed"]) == "True"
    for name in ("down_and_out_90", "up_and_out_120"):
        assert rows["passed"].isna()[name]
        assert "not checked by a second method" in str(rows.loc[name, "note"])
        assert rows.loc[name, "tolerance"] == pytest.approx(prices.loc[name, "grid_error"],
                                                            abs=1e-5)  # fmt: skip
    assert run[1]["scalars"]["checks_passed"]["value"] == 2


def test_the_measured_error_is_the_rule_on_the_convergence_table(
    run: tuple[Path, dict[str, Any]],
) -> None:
    table, prices = _csv(run, "convergence"), _csv(run, "prices")
    for name in CONTRACTS:
        rungs = table[table["contract"] == name]
        assert list(rungs.index) == [10, 20, 40, 80]
        assert list(rungs["variance_steps"]) == [10, 10, 20, 40]  # never fewer than ten
        assert list(rungs["time_steps"]) == [5, 10, 20, 40]
        assert rungs["value"].loc[40] == prices.loc[name, "price"]
        change = np.abs(np.diff(rungs["value"])).max()
        assert prices.loc[name, "grid_error"] == pytest.approx(
            3 * change + prices.loc[name, "wider_grid"], rel=1e-9)  # fmt: skip
    vanilla = table[table["contract"] == "call_100"]
    assert vanilla["reference"].iloc[0] == pytest.approx(5.7851554, abs=1e-6)
    assert table[table["contract"] == "up_and_out_120"]["reference"].isna().all()


def test_the_profiles_come_from_the_same_grid(run: tuple[Path, dict[str, Any]]) -> None:
    profiles, prices = _csv(run, "profiles"), _csv(run, "prices")
    for name in CONTRACTS:
        line = profiles[profiles["contract"] == name]
        assert len(line) == 41
        assert line["value"].loc[100.0] == pytest.approx(prices.loc[name, "price"], abs=1e-9)
    down = profiles[profiles["contract"] == "down_and_out_90"]
    assert (down["value"][down.index <= 90.0] == 0).all()
    up = profiles[profiles["contract"] == "up_and_out_120"]
    assert (up["value"][up.index >= 120.0] == 0).all()
    assert up["payoff_at_expiry"].loc[150.0] == 50.0  # the payoff without its barrier


def test_the_run_says_what_it_did(run: tuple[Path, dict[str, Any]]) -> None:
    notice = (run[0] / "NOTICE.txt").read_text(encoding="utf-8")
    for words in ("Feller gap", "40 spot, 20 variance and 20 time steps by the "
                  "Hundsdorfer-Verwer scheme", "2 checks here", "no second method checks them",
                  "not investment advice"):  # fmt: skip
        assert words in notice
    assert_labelled(run[1], run[0])
    found = answer(run[0])
    assert found is not None
    assert "4 contracts valued; all 2 checks" in found.en


def test_a_run_without_barriers_does_not_speak_of_them() -> None:
    settings = grid_options.Settings(40, 20, 20, "douglas")
    text = grid_options.notice(settings, [("call", CONTRACTS["call_100"])], 1)
    assert "1 check here" in text
    assert "Douglas" in text
    assert "Barriers" not in text


@pytest.mark.parametrize(("old", "new", "words"), [
    ('method = "adi"', 'method = "closed_form"', r"needs \[parameters.grid\]"),
    ('method = "adi"', 'method = "crank_nicolson"', "the trees and"),
    ('method = "adi"', 'method = "adi"\nsteps = 100', "the trees and"),
    ("[parameters.grid]", "[parameters.grid_]", "unknown keys"),
    ("variance_steps = 100\n", "", "missing"),
    ("variance_steps = 100", "variance_steps = 9", "variance_steps"),
    ("spot_steps = 200", "spot_steps = 9", "spot_steps"),
    ("time_steps = 100", "time_steps = 3", "time_steps"),
    ('scheme = "hundsdorfer_verwer"', 'scheme = "qe_m"', "scheme"),
    ("level = 90 }", "level = 100 }", "contract down_and_out_90: the spot"),
    ("level = 90 }", "level = 90, rebate = 1.0 }", "rebate"),
    ("level = 90 }", "level = 90, monitoring = 12 }", "continuously"),
    ("expiry = 2027-01-02\n", 'expiry = 2027-01-02\nstyle = "american"\n', "seed is required"),
    ("expiry = 2027-01-02\n", "expiry = 2027-01-02\nmarket_price = 5.0\n", "market_price"),
])  # fmt: skip
def test_what_the_grid_does_not_take_is_refused(tmp_path: Path, old: str, new: str,
                                                words: str) -> None:  # fmt: skip
    with pytest.raises(ValidationError, match=words):
        validate_experiment(_config(tmp_path, "bad", **{old: new}), kinds=KINDS)


def test_the_other_models_do_not_take_the_method(tmp_path: Path) -> None:
    text = GRID.read_text(encoding="utf-8")
    start, end = text.index("[parameters.heston]"), text.index("[parameters.grid]")
    source = tmp_path / "plain.toml"
    plain = (text[:start] + text[end:]).replace(
        'model = "heston"', 'model = "black_scholes"\nvolatility = 0.2'
    )
    source.write_text(plain, encoding="utf-8")
    with pytest.raises(ValidationError, match='needs model = "heston"'):
        validate_experiment(source, kinds=KINDS)


def test_a_barrier_on_paths_gets_a_second_route_only_where_the_grid_values_the_same() -> None:
    barrier = CONTRACTS["down_and_out_90"]
    found = grid_options.second_route(barrier, MARKET, FO)
    assert found is not None
    value, error = found
    assert value == pytest.approx(4.797, abs=2e-3)
    assert 0 < error < 0.05
    rates = ZeroCurve((1.0, 2.0), (0.02, 0.03), below_first="refuse")
    curve = Market(MARKET.valuation_date, 100.0, 0.2, rates, None, DayCount.ACT_365F)
    assert grid_options.second_route(barrier, curve, FO) is None
    dated = _contract(OptionType.CALL, 100.0, Barrier(BarrierKind.DOWN_AND_OUT, 90.0, 0.0, 12))
    assert grid_options.second_route(dated, MARKET, FO) is None
    assert math.isfinite(error)
