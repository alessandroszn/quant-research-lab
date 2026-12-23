"""Kind ``option_pricing`` with American options under Heston (design note 21.2, part c).

The run's numbers are the library's; each method checks the other on the same dates; a check
that should fail does; and what neither method takes is refused, naming the reason.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from labelled import assert_labelled
from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    HestonParameters,
    Market,
    OptionContract,
    OptionType,
    contract_seed,
    heston,
    heston_least_squares,
    heston_pde_value,
)
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS, _heston_american

EXAMPLE = (Path(__file__).parents[3] / "configs" / "experiments"
           / "example_option_pricing_heston_american.toml")  # fmt: skip
FO = HestonParameters(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
MARKET = Market(date(2026, 1, 2), 100.0, 0.2, FlatRate(0.05), DividendYield(0.05),
                DayCount.ACT_365F)  # fmt: skip
SMALL = _heston_american.Paths(5, 2, 4096, 100, 60, "qe_m", True, True)
PATHS = """[parameters.monte_carlo]
paths = 4096
generator = "pseudo"
antithetic = true
control_variate = true
scheme = "qe_m"
steps = 10

[parameters.monte_carlo.american]
exercise_dates = 5
outer_paths = 100
inner_paths = 60

"""
EUROPEAN = '[[parameters.contracts]]\nname = "plain"\ntype = "put"\nstrike = 100\n' \
           "expiry = 2027-01-02\n\n[output]"  # fmt: skip


def _contract(kind: OptionType, style: ExerciseStyle = ExerciseStyle.AMERICAN) -> OptionContract:
    return OptionContract(kind, style, 100.0, date(2027, 1, 2), "x", "EUR", None)


PUT, CALL = _contract(OptionType.PUT), _contract(OptionType.CALL)


def _text(paths: bool) -> str:
    text = EXAMPLE.read_text(encoding="utf-8")
    for name, steps in (("spot", 40), ("variance", 20), ("time", 20)):
        old = {"spot": 200, "variance": 100, "time": 100}[name]
        assert f"{name}_steps = {old}" in text
        text = text.replace(f"{name}_steps = {old}", f"{name}_steps = {steps}")
    if paths:
        start, end = text.index("[parameters.grid]"), text.index("[parameters.rates]")
        text = (text[:start] + PATHS + text[end:]).replace('"adi"', '"monte_carlo"')
    return text


def _write(tmp: Path, name: str, text: str) -> Path:
    text = text.replace("../../results/example-option-pricing-heston-american",
                        (tmp / name).as_posix())  # fmt: skip
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _run(tmp: Path, name: str, text: str) -> tuple[Path, dict[str, Any]]:
    result = run_experiment(_write(tmp, name, text), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    record = json.loads((result.output_dir / "record.json").read_text(encoding="utf-8"))
    return result.output_dir, record


Run = tuple[Path, dict[str, Any]]


@pytest.fixture(scope="module")
def on_grid(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """Run the example and a European put on small grids, checked by few paths."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_heston_american, "CHECK_PATHS", SMALL)
        return _run(tmp_path_factory.mktemp("grid"), "grid",
                    _text(False).replace("[output]", EUROPEAN))  # fmt: skip


@pytest.fixture(scope="module")
def on_paths(tmp_path_factory: pytest.TempPathFactory) -> Run:
    return _run(tmp_path_factory.mktemp("paths"), "paths",
                _text(True).replace("[output]", EUROPEAN))  # fmt: skip


def _csv(run: Run, name: str) -> pd.DataFrame:
    return pd.read_csv(run[0] / f"{name}.csv", index_col=0)


def _least_squares(name: str, contract: OptionContract) -> Any:
    return heston_least_squares(contract, MARKET, FO, exercise_dates=5, steps_per_date=2,
                                paths=4096, outer_paths=100, inner_paths=60, scheme="qe_m",
                                antithetic=True, control_variate=True,
                                seed=contract_seed(212, name))  # fmt: skip


# --- on the grid ------------------------------------------------------------------------------


def test_the_grids_values_are_the_librarys(on_grid: Run) -> None:
    prices = _csv(on_grid, "prices")
    assert list(prices["style"]) == ["american", "american", "european"]
    for name, contract in (("put_100", PUT), ("call_100", CALL)):

        def grid(steps: int, dates: int | None, contract: OptionContract = contract) -> float:
            return heston_pde_value(contract, MARKET, FO, spot_steps=40, variance_steps=20,
                                    time_steps=steps, scheme="hundsdorfer_verwer",
                                    exercise_dates=dates).grid.price  # fmt: skip

        row = prices.loc[name]
        assert row["price"] == pytest.approx(grid(20, None), rel=1e-12)
        assert row["on_dates"] == pytest.approx(grid(40, 5), rel=1e-12)  # eight steps a date
        exact = heston(replace(contract, style=ExerciseStyle.EUROPEAN), MARKET, FO).price
        assert row["european"] == pytest.approx(exact, rel=1e-12)
        assert row["european"] < row["price"] + row["grid_error"]
        paths = _least_squares(name, contract)
        assert row["low_estimate"] == pytest.approx(paths.low.value, rel=1e-12)
        assert row["high_standard_error"] == pytest.approx(paths.high.standard_error, rel=1e-12)
    assert prices.loc["plain", ["european", "on_dates", "low_estimate"]].isna().all()


def test_each_american_value_on_the_grid_has_two_checks(on_grid: Run) -> None:
    checks, prices = _csv(on_grid, "checks"), _csv(on_grid, "prices")
    assert list(checks["check"]) == ["not below the european", "grid on dates against paths"] * 2 \
        + ["grid against cos"]  # fmt: skip
    assert checks["passed"].astype(bool).all()
    row = checks.loc["grid on dates against paths: put_100"]
    low, high = _least_squares("put_100", PUT).range_at(0.9999)
    assert row["value"] == pytest.approx(prices.loc["put_100", "on_dates"])
    assert row["second_route"] == pytest.approx((low + high) / 2)
    assert row["tolerance"] > (high - low) / 2
    assert on_grid[1]["scalars"]["checks_passed"]["value"] == 5


def test_the_boundary_has_a_line_for_each_variance(on_grid: Run) -> None:
    boundary = _csv(on_grid, "exercise_boundary")
    assert boundary["contract"].nunique() == 6
    assert sorted(boundary["variance"].unique()) == pytest.approx([0.00875, 0.0175, 0.035])
    puts = boundary[boundary["contract"].str.startswith("put_100")]["critical_spot"].dropna()
    calls = boundary[boundary["contract"].str.startswith("call_100")]["critical_spot"].dropna()
    assert puts.max() <= 100.0 <= calls.min()


def test_convergence_and_profiles_take_the_exercise(on_grid: Run) -> None:
    table, profiles = _csv(on_grid, "convergence"), _csv(on_grid, "profiles")
    assert table[table["contract"] == "put_100"]["reference"].isna().all()
    assert table[table["contract"] == "plain"]["reference"].notna().all()
    line = profiles[profiles["contract"] == "put_100"]
    assert (line["value"] >= line["payoff_at_expiry"] - 1e-9).all()
    plain = profiles[profiles["contract"] == "plain"]
    assert plain["value"].loc[50.0] < 50.0  # a European put deep in the money is worth less


# --- on paths ---------------------------------------------------------------------------------


def test_the_paths_give_the_low_estimate_as_the_price(on_paths: Run) -> None:
    prices = _csv(on_paths, "prices")
    for name, contract in (("put_100", PUT), ("call_100", CALL)):
        paths, row = _least_squares(name, contract), prices.loc[name]
        assert row["price"] == pytest.approx(paths.low.value, rel=1e-12)
        assert row["high_estimate"] == pytest.approx(paths.high.value, rel=1e-12)
        assert row["exercised_early"] == pytest.approx(paths.early)
        assert (row["steps"], row["exercise_dates"]) == (10, 5)
    assert list(prices["bias"].isna()) == [True, True, False]
    assert prices.loc["plain", "style"] == "european"
    assert prices["high_estimate"].isna()["plain"]


def test_the_paths_are_checked_by_the_grid_and_by_cos(on_paths: Run) -> None:
    checks = _csv(on_paths, "checks")
    assert list(checks["check"]) == ["range against the grid", "paths against cos"] * 2 \
        + ["paths against cos"]  # fmt: skip
    assert checks["passed"].astype(bool).all()
    assert set(_csv(on_paths, "step_bias")["contract"]) == {"plain"}
    profiles = _csv(on_paths, "profiles")
    line = profiles[profiles["contract"] == "put_100"]
    assert line["value"].loc[100.0] == pytest.approx(
        checks.loc["range against the grid: put_100", "second_route"], abs=1e-9)  # fmt: skip
    assert line["standard_error"].isna().all()


def test_a_run_of_american_options_only_has_no_step_bias(tmp_path: Path) -> None:
    run = _run(tmp_path, "only", _text(True))
    assert not (run[0] / "step_bias.csv").exists()
    assert_labelled(run[1], run[0])


def test_the_runs_say_what_they_did(on_grid: Run, on_paths: Run) -> None:
    grid = (on_grid[0] / "NOTICE.txt").read_text(encoding="utf-8")
    paths = (on_paths[0] / "NOTICE.txt").read_text(encoding="utf-8")
    for words in ("exercised at any time", "Each vanilla is checked against COS",
                  "exercised on 5 equal dates", "4,096 paths of 10 steps",
                  "5 checks here"):  # fmt: skip
        assert words in grid
    for words in ("exercised on 5 equal dates", "none today", "low estimate", "100 outer and 60",
                  "not investment advice"):  # fmt: skip
        assert words in paths
    assert_labelled(on_grid[1], on_grid[0])
    assert_labelled(on_paths[1], on_paths[0])


def test_a_grid_outside_the_range_fails_the_check() -> None:
    paths = _least_squares("put_100", PUT)
    grid = _heston_american.on_dates(PUT, MARKET, FO, dates=5, spot_steps=40, variance_steps=20,
                                     time_steps=20, scheme="hundsdorfer_verwer")  # fmt: skip
    for shift, passed in ((0.0, True), (1.0, False), (-1.0, False)):
        moved = replace(grid, value=replace(grid.value, grid=replace(
            grid.value.grid, price=grid.value.grid.price + shift)))  # fmt: skip
        for first in (True, False):
            row = _heston_american.check_row("c", "put", paths, moved, grid_first=first)
            assert row["passed"] is passed


def test_the_grids_error_on_dates_covers_a_finer_grids_value() -> None:
    found = _heston_american.on_dates(PUT, MARKET, FO, dates=5, spot_steps=60, variance_steps=30,
                                      time_steps=20, scheme="hundsdorfer_verwer")  # fmt: skip
    fine = heston_pde_value(PUT, MARKET, FO, spot_steps=240, variance_steps=120, time_steps=160,
                            scheme="hundsdorfer_verwer", exercise_dates=5)  # fmt: skip
    assert abs(found.value.grid.price - fine.grid.price) < found.error < 0.2


# --- refusals ---------------------------------------------------------------------------------


def _drop_table(text: str) -> str:
    start, end = text.index("[parameters.monte_carlo.american]"), text.index("[parameters.rates]")
    return text[:start] + text[end:]


@pytest.mark.parametrize(("paths", "old", "new", "words"), [
    (False, "seed = 212\n", "", "seed is required"),
    (True, "seed = 212\n", "", "seed is required"),
    (False, "strike = 100\n", 'strike = 100\nbarrier = { type = "down_and_out", level = 90 }\n',
     "contract put_100: an American option with a barrier"),
    (True, "strike = 100\n", 'strike = 100\nbarrier = { type = "down_and_out", level = 90 }\n',
     "contract put_100: an American option with a barrier"),
    (True, "steps = 10\n", "steps = 12\n", "multiple of american.exercise_dates"),
    (True, "exercise_dates = 5", "exercise_dates = 1", "exercise_dates"),
    (True, "outer_paths = 100", "outer_paths = 49", "outer_paths"),
    (True, "outer_paths = 100", "outer_paths = 101", "even number"),
    (True, "inner_paths = 60", "inner_paths = 1000000", "above the limit"),
    (True, "inner_paths = 60\n", "", "missing"),
])  # fmt: skip
def test_what_is_refused(tmp_path: Path, paths: bool, old: str, new: str, words: str) -> None:
    text = _text(paths)
    assert old in text
    with pytest.raises(ValidationError, match=words):
        validate_experiment(_write(tmp_path, "bad", text.replace(old, new, 1)), kinds=KINDS)


def test_the_table_and_the_american_contracts_go_together(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match=r"needs \[parameters.monte_carlo.american\]"):
        validate_experiment(_write(tmp_path, "without", _drop_table(_text(True))), kinds=KINDS)
    european = _text(True).replace('style = "american"\n', "")
    with pytest.raises(ValidationError, match="there are none"):
        validate_experiment(_write(tmp_path, "alone", european), kinds=KINDS)


def test_a_european_grid_takes_no_seed(tmp_path: Path) -> None:
    european = _text(False).replace('style = "american"\n', "")
    with pytest.raises(ValidationError, match="an American option: remove"):
        validate_experiment(_write(tmp_path, "seeded", european), kinds=KINDS)


def test_the_closed_form_names_the_two_methods(tmp_path: Path) -> None:
    text = _text(False)
    start, end = text.index("[parameters.grid]"), text.index("[parameters.rates]")
    text = (text[:start] + text[end:]).replace('method = "adi"\n', "").replace("seed = 212\n", "")
    with pytest.raises(ValidationError, match=r'put_100: .*"adi" \(a grid\) or "monte_carlo"'):
        validate_experiment(_write(tmp_path, "closed", text), kinds=KINDS)
