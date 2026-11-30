"""The options explorer's state, without Qt (design note 17.7c, step 17.7c).

The explorer turns its inputs into the library's strategy config, runs it with the runner into
its own folder and copies the two position tables. The numbers checked here are the note's hand
values (S = 100, sigma = 20 %, r = 2 %, q = 0, 365 days), and a kept analysis gives the same
tables, byte for byte, as the explorer drew.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qrlab.experiments import RunResult, run_experiment
from qrlab.experiments.kinds import KINDS
from qrlab_app import explorer as explorer_module
from qrlab_app.explorer import (
    ExplorerInputs,
    ExplorerResult,
    ExplorerSession,
    greek_chart,
    keep,
    readout,
    run_inputs,
    value_chart,
)
from qrlab_app.viewmodels import AppError, ExperimentViewModel, WorkspaceViewModel


def test_the_inputs_start_on_a_collar() -> None:
    inputs = ExplorerInputs()
    assert inputs.preset == "collar"
    assert inputs.strikes == (90.0, 110.0)
    assert (inputs.spot, inputs.volatility, inputs.rate, inputs.dividend_yield) == (
        100.0,
        0.20,
        0.02,
        0.0,
    )
    assert inputs.days == 365
    assert not inputs.sell


def test_a_new_preset_takes_its_own_strikes_at_the_spot() -> None:
    inputs = ExplorerInputs(spot=80.0).with_preset("long_straddle")
    assert inputs.preset == "long_straddle"
    assert inputs.strikes == (80.0, 80.0)
    butterfly = inputs.with_preset("long_butterfly")
    assert butterfly.strikes == (72.0, 80.0, 88.0)


def test_a_run_gives_the_notes_collar(tmp_path: Path) -> None:
    result = run_inputs(ExplorerInputs(), tmp_path)
    assert result.error is None
    assert result.summary is not None
    assert result.position is not None
    values = result.summary["value"]
    assert float(values["cost"]) == pytest.approx(98.080521, abs=5e-7)
    assert float(values["max_loss"]) == pytest.approx(-8.080521, abs=5e-7)
    assert float(values["break_even_1"]) == pytest.approx(98.080521, abs=5e-7)
    assert result.position.index.name == "spot"


def test_a_second_run_replaces_the_first(tmp_path: Path) -> None:
    run_inputs(ExplorerInputs(), tmp_path)
    again = run_inputs(ExplorerInputs(volatility=0.30), tmp_path)
    assert again.error is None
    assert again.summary is not None
    assert float(again.summary["value"]["cost"]) != pytest.approx(98.080521, abs=1e-3)


def test_inputs_the_library_refuses_give_its_message(tmp_path: Path) -> None:
    result = run_inputs(ExplorerInputs(days=0), tmp_path)
    assert result.position is None
    assert result.summary is None
    assert result.error is not None
    assert "days to expiry" in result.error


def test_a_kept_analysis_gives_the_explorers_tables(tmp_path: Path) -> None:
    inputs = ExplorerInputs(preset="bull_call_spread", strikes=(95.0, 105.0), days=200)
    explored = run_inputs(inputs, tmp_path / "explorer")
    ws = WorkspaceViewModel()
    ws.create(tmp_path / "ws")
    screen = ExperimentViewModel(ws, kinds=KINDS, kind_names=["option_pricing"])
    path = keep(inputs, screen, "my-spread")
    assert path == tmp_path / "ws" / "configs" / "my-spread.toml"
    assert screen.selected == path
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded
    assert result.output_dir == tmp_path / "ws" / "results" / "my-spread"
    for name in ("position.csv", "position_summary.csv"):
        drawn = (tmp_path / "explorer" / "out" / name).read_bytes()
        assert (result.output_dir / name).read_bytes() == drawn
    assert explored.error is None
    with pytest.raises(AppError, match="already exists"):
        keep(inputs, screen, "my-spread")  # the name is taken
    with pytest.raises(AppError, match="days to expiry"):
        keep(ExplorerInputs(days=0), screen, "never")  # the library's refusal
    assert not (tmp_path / "ws" / "configs" / "never.toml").exists()


def test_the_value_chart_draws_the_value_and_the_payoff(tmp_path: Path) -> None:
    result = run_inputs(ExplorerInputs(), tmp_path)
    chart = value_chart(result, "en")
    assert chart is not None
    assert chart.numeric
    assert chart.x_name == "Spot"
    assert chart.columns == ("Value today", "Payoff at expiry")
    assert result.position is not None
    assert chart.numbers == tuple(float(x) for x in result.position.index)
    assert chart.series["Payoff at expiry"] == tuple(result.position["payoff_at_expiry"])
    italian = value_chart(result, "it")
    assert italian is not None
    assert italian.columns == ("Valore oggi", "Valore a scadenza")


def test_the_greek_chart_draws_one_greek(tmp_path: Path) -> None:
    result = run_inputs(ExplorerInputs(), tmp_path)
    chart = greek_chart(result, "gamma", "en")
    assert chart is not None
    assert chart.columns == ("Gamma",)
    assert result.position is not None
    assert chart.series["Gamma"] == tuple(result.position["gamma"])
    with pytest.raises(KeyError):
        greek_chart(result, "rho", "en")


def test_no_chart_without_a_result() -> None:
    empty = ExplorerResult(ExplorerInputs(), None, None, "refused")
    assert value_chart(empty, "en") is None
    assert greek_chart(empty, "delta", "en") is None
    assert readout(empty, "en") == []


def test_the_readout_copies_the_summary(tmp_path: Path) -> None:
    result = run_inputs(ExplorerInputs(preset="long_straddle", strikes=(100.0, 100.0)), tmp_path)
    rows = readout(result, "en")
    assert [r[0] for r in rows] == [
        "Cost today", "Delta", "Gamma", "Vega (per 1.00 of volatility)", "Theta, a year",
        "Theta, a day", "Largest gain at expiry", "Largest loss at expiry", "Break-even 1",
        "Break-even 2",
    ]  # fmt: skip
    as_dict = {r[0]: r for r in rows}
    assert as_dict["Cost today"][1] == "15.85"
    assert as_dict["Largest gain at expiry"][1] == "unbounded"
    assert "unbounded" in as_dict["Largest gain at expiry"][2]
    assert as_dict["Break-even 1"][1] == "84.15"
    italian = {r[0]: r for r in readout(result, "it")}
    assert italian["Costo oggi"][1] == "15,85"
    assert italian["Guadagno massimo a scadenza"][1] == "illimitato"


def test_the_session_runs_in_its_own_folder_and_removes_it(tmp_path: Path) -> None:
    session = ExplorerSession(parent=tmp_path)
    before = session.folder
    assert before is None
    result = session.run(ExplorerInputs())
    assert result.error is None
    folder = session.folder
    assert folder is not None
    assert folder.parent == tmp_path
    assert (folder / "out" / "position.csv").is_file()
    session.close()
    assert not folder.exists()
    session.close()  # twice is harmless


def test_a_failed_run_gives_its_recorded_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed(path: Path, *, kinds: object, overwrite: bool) -> RunResult:
        return RunResult(tmp_path / "out", {"status": "failed", "error": "it broke"})

    monkeypatch.setattr(explorer_module, "run_experiment", failed)
    result = run_inputs(ExplorerInputs(), tmp_path)
    assert result.error == "it broke"
    assert result.position is None
