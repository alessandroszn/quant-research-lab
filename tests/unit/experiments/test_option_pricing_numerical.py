"""Kind ``option_pricing`` with trees and Crank-Nicolson (design note 17.2, step 17.2c).

Every value is checked against the library it calls, and every refusal of the note's rules;
the examples are Hull's American put on a grid and on a tree.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    Barrier,
    BarrierKind,
    DayCount,
    ExerciseStyle,
    FlatRate,
    Market,
    OptionContract,
    OptionType,
    bsm_value,
    pde_value,
    tree_value,
)
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _numerical_options as numerical

ROOT = Path(__file__).parents[3]
GRID = ROOT / "configs" / "experiments" / "example_option_pricing_american.toml"
TREES = ROOT / "configs" / "experiments" / "example_option_pricing_trees.toml"
MARKET = Market(date(2026, 1, 2), 50.0, 0.40, FlatRate(0.10), None, DayCount.ACT_365F)


def _config(tmp: Path, source: Path, name: str, **replace: str) -> Path:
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


def _contract(name: str) -> OptionContract:
    kinds = {"put_american": (OptionType.PUT, ExerciseStyle.AMERICAN, None),
             "put_european": (OptionType.PUT, ExerciseStyle.EUROPEAN, None),
             "call_american": (OptionType.CALL, ExerciseStyle.AMERICAN, None),
             "call_down_and_out_45": (OptionType.CALL, ExerciseStyle.EUROPEAN,
                                      Barrier(BarrierKind.DOWN_AND_OUT, 45.0))}  # fmt: skip
    kind, style, barrier = kinds[name]
    return OptionContract(kind, style, 50.0, date(2026, 6, 1), "x", "USD", barrier)


def test_the_grid_example(tmp_path: Path) -> None:
    out, record = _run(_config(tmp_path, GRID, "grid"))
    prices = _csv(out, "prices")
    for name in prices.index:
        expected = pde_value(_contract(name), MARKET, spot_steps=100, time_steps=100)
        assert prices.loc[name, "price"] == pytest.approx(expected.price, rel=1e-13)
        assert prices.loc[name, "vega"] == pytest.approx(expected.vega, rel=1e-10)
    assert set(prices["method"]) == {"crank_nicolson"}
    assert set(prices["time_steps"]) == {100}
    assert prices.loc["call_down_and_out_45", "barrier"] == "down_and_out"
    by_name = prices.to_dict("index")
    assert by_name["put_american"]["price"] > by_name["put_european"]["price"]
    checks = _csv(out, "checks")
    assert checks["passed"].all()
    assert list(checks["check"]) == ["early exercise", "other method", "closed form",
                                     "early exercise", "other method", "closed form"]  # fmt: skip
    assert record["scalars"]["checks_passed"]["value"] == 6
    for table in ("prices", "checks", "profiles", "convergence", "exercise_boundary"):
        assert record["outputs"][f"{table}.csv"]["tag"] == "descriptive"
    assert (
        "Crank-Nicolson finite differences (100 spot steps and 100 time steps)"
        in (record["notice"])
    )
    assert "Barriers are monitored continuously" in record["notice"]


def test_the_convergence_table(tmp_path: Path) -> None:
    out, _ = _run(_config(tmp_path, GRID, "grid"))
    convergence = pd.read_csv(out / "convergence.csv")
    european = convergence[convergence["contract"] == "put_european"]
    assert list(european["steps"]) == [25, 50, 100, 200]
    assert list(european["time_steps"]) == [25, 50, 100, 200]
    exact = bsm_value(OptionType.PUT, spot=50, strike=50, time=150 / 365, rate=0.10,
                      dividend_yield=0.0, volatility=0.40).price  # fmt: skip
    assert european["reference"].tolist() == pytest.approx([exact] * 4, rel=1e-12)
    errors = european["difference"].abs().to_numpy()
    assert errors[2] / errors[3] == pytest.approx(4.0, rel=0.1)  # second order, measured
    american = convergence[convergence["contract"] == "put_american"]
    assert american["reference"].isna().all()


def test_the_exercise_boundary(tmp_path: Path) -> None:
    out, _ = _run(_config(tmp_path, GRID, "grid"))
    boundary = pd.read_csv(out / "exercise_boundary.csv")
    assert set(boundary["contract"]) == {"put_american"}  # the call is never exercised
    assert boundary["years"].iloc[0] == 0.0
    spots = boundary["critical_spot"].dropna()
    assert (spots < 50.0).all()
    assert spots.iloc[-1] > spots.iloc[0]


def test_the_profiles_know_the_barrier(tmp_path: Path) -> None:
    out, _ = _run(_config(tmp_path, GRID, "grid"))
    profiles = pd.read_csv(out / "profiles.csv")
    assert "vega" not in profiles.columns  # no bumps across the spot
    knocked = profiles[(profiles["contract"] == "call_down_and_out_45")
                       & (profiles["spot"] <= 45.0)]  # fmt: skip
    assert len(knocked) > 0
    assert (knocked["value"] == 0.0).all()


def test_the_tree_example(tmp_path: Path) -> None:
    out, record = _run(_config(tmp_path, TREES, "trees"))
    prices = _csv(out, "prices")
    for name in prices.index:
        expected = tree_value(_contract(name), MARKET, method="binomial", steps=200)
        assert prices.loc[name, "price"] == pytest.approx(expected.price, rel=1e-13)
    assert "time_steps" not in prices.columns
    assert _csv(out, "checks")["passed"].all()
    other = _csv(out, "checks").loc["other method: put_american", "note"]
    assert other == "Crank-Nicolson finite differences"
    convergence = pd.read_csv(out / "convergence.csv")
    assert sorted(set(convergence["steps"])) == list(numerical.TREE_STEPS)
    assert "Cox-Ross-Rubinstein binomial tree (200 steps)" in record["notice"]


def test_a_knock_in_and_an_american_barrier(tmp_path: Path) -> None:
    extra = """
[[parameters.contracts]]
name = "put_up_and_in_55"
type = "put"
strike = 50
expiry = 2026-06-01
barrier = { type = "up_and_in", level = 55 }

[[parameters.contracts]]
name = "put_american_up_and_out_60"
type = "put"
style = "american"
strike = 50
expiry = 2026-06-01
barrier = { type = "up_and_out", level = 60 }

[output]"""
    out, _ = _run(_config(tmp_path, GRID, "barriers", **{"[output]": extra}))
    checks = _csv(out, "checks")
    assert checks.loc["closed form: put_up_and_in_55", "passed"]
    unchecked = checks.loc["other method: put_american_up_and_out_60"]
    assert str(unchecked["passed"]) == "nan"
    assert "no second method values an American barrier" in str(unchecked["note"])
    profiles = pd.read_csv(out / "profiles.csv")
    beyond = profiles[(profiles["contract"] == "put_up_and_in_55") & (profiles["spot"] >= 55.0)]
    vanilla = bsm_value(OptionType.PUT, spot=float(beyond["spot"].iloc[-1]), strike=50.0,
                        time=150 / 365, rate=0.10, dividend_yield=0.0,
                        volatility=0.40).price  # fmt: skip
    assert beyond["value"].iloc[-1] == pytest.approx(vanilla, rel=1e-12)  # knocked in already


def test_a_failed_check_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(numerical, "_MARGIN", 0.0)
    monkeypatch.setattr(numerical, "_FLOOR", 0.0)
    _, record = _run(_config(tmp_path, GRID, "strict"))
    assert record["scalars"]["checks_failed"]["value"] > 0
    assert "checks failed: see the checks table" in record["notice"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('method = "crank_nicolson"\n', "", "steps and grid belong to a numerical method"),
        ('method = "crank_nicolson"', 'method = "binomial"', "needs steps, and no grid"),
        ('method = "crank_nicolson"\n\n[parameters.grid]\nspot_steps = 100\ntime_steps = 100\n',
         'method = "crank_nicolson"\n', "needs \\[parameters.grid\\]"),
        ('method = "crank_nicolson"', 'method = "crank_nicolson"\nsteps = 10', "and no steps"),
        ('model = "black_scholes"', 'model = "black76"', "options on a spot"),
        ("strike = 50\nexpiry = 2026-06-01\n\n", "strike = 50\nexpiry = 2026-06-01\n"
         "market_price = 4.0\n\n", "closed forms only"),
    ],
)  # fmt: skip
def test_the_grid_config_is_checked(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, GRID, "bad", **{old: new}), kinds=KINDS)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('method = "binomial"\nsteps = 200\n', "",
         "American exercise needs a tree or a grid: set method"),
        ('name = "put_european"', 'name = "put_european"\nbarrier = { type = "up_and_out", '
         "level = 60 }", 'a barrier needs method = "crank_nicolson"'),
    ],
)  # fmt: skip
def test_the_tree_config_is_checked(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, TREES, "bad", **{old: new}), kinds=KINDS)


def test_a_closed_form_barrier_among_vanilla_options_is_refused(tmp_path: Path) -> None:
    # 17.4c values a barrier in closed form, but a run is exotic or vanilla, not both.
    text = (ROOT / "configs/experiments/example_option_pricing.toml").read_text(encoding="utf-8")
    text = text.replace('name = "put_3800"', 'name = "put_3800"\nbarrier = { type = '
                        '"down_and_out", level = 3000 }', 1)  # fmt: skip
    path = tmp_path / "barrier.toml"
    path.write_text(text.replace('"../../', f'"{ROOT.as_posix()}/'), encoding="utf-8")
    with pytest.raises(ValidationError, match="call_3800 is a vanilla option"):
        validate_experiment(path, kinds=KINDS)


def test_a_method_scales_with_its_minimums() -> None:
    assert numerical.Method("crank_nicolson", 6, 4).scaled(0.25) == numerical.Method(
        "crank_nicolson", 4, 2
    )
    assert numerical.Method("binomial", 3).scaled(0.25) == numerical.Method("binomial", 2)


def test_european_contracts_only_and_cash_dividends(tmp_path: Path) -> None:
    text = TREES.read_text(encoding="utf-8")
    start = text.index('[[parameters.contracts]]\nname = "put_american"')
    end = text.index('[[parameters.contracts]]\nname = "put_european"')
    text = text[:start] + text[end:]
    start = text.index('[[parameters.contracts]]\nname = "call_american"')
    text = text[:start] + text[text.index("[output]") :]
    text = text.replace("[[parameters.contracts]]", '[parameters.dividends]\ntype = "cash"\n'
                        "payments = [{ date = 2026-03-02, amount = 0.5 }]\n\n"
                        "[[parameters.contracts]]", 1)  # fmt: skip
    path = tmp_path / "european.toml"
    path.write_text(text, encoding="utf-8")
    out, record = _run(_config(tmp_path, path, "european"))
    assert "exercise_boundary.csv" not in record["outputs"]
    assert "escrowed model" in record["notice"]
    assert _csv(out, "checks")["passed"].all()
