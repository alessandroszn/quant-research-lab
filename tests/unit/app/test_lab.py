"""The Lab screen's view-model, without Qt (design notes 14.6 and 14.6b, step R7)."""

from __future__ import annotations

import math
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest
import tomli_w

from qrlab.experiments import run_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.lab_projects import read_project
from qrlab_app.guided import question_fields
from qrlab_app.lab import EXAMPLE_PROJECT, MAX_CANDIDATES, LabViewModel, new_project_text
from qrlab_app.viewmodels import AppError, HomeViewModel, WorkspaceViewModel

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 11, 19, 12, tzinfo=UTC)


def _model(folder: Path, source: Path | None = ROOT) -> LabViewModel:
    workspace = WorkspaceViewModel()
    workspace.open(folder)
    return LabViewModel(workspace, examples_source=lambda: source)


def _dirty(model: LabViewModel) -> bool:
    """Read ``dirty`` afresh (mypy would keep what an earlier assert said about it)."""
    return model.dirty


def _empty(tmp_path: Path) -> Path:
    folder = tmp_path / "ws"
    WorkspaceViewModel().create(folder)
    return folder


def test_projects_new_duplicate_and_the_example(tmp_path: Path) -> None:
    model = _model(_empty(tmp_path))
    assert model.refresh() == []
    with pytest.raises(AppError):
        model.duplicate("copy")  # nothing selected
    assert model.create("mine") == "mine"
    assert model.text == new_project_text("mine")
    with pytest.raises(AppError) as error:
        model.create("mine")
    assert "already exists" in error.value.text("en")
    model.set_text(model.text + "\n# changed\n")
    assert _dirty(model)
    model.revert()
    assert not _dirty(model)
    assert model.duplicate("other") == "other"
    assert model.copy_example() == "example-portfolio-lab"
    assert model.copy_example() == "example-portfolio-lab"  # already there: selected again
    assert model.refresh() == ["example-portfolio-lab", "mine", "other"]
    assert model.text == (ROOT / EXAMPLE_PROJECT).read_text(encoding="utf-8")
    with pytest.raises(AppError):
        _model(_empty(tmp_path / "b"), None).copy_example()  # no examples shipped
    model.clear()
    assert (model.selected, model.text) == (None, "")


def test_the_portfolio_and_the_candidates(tmp_path: Path) -> None:
    model = _model(_empty(tmp_path))
    model.create("mine")
    model.set_blocks(["developed_equity", "euro_gov_10y", "euro_cash"])
    model.set_currency(" EUR ")
    model.set_real(False)
    model.add_candidate("cautious")
    model.set_weight("cautious", "developed_equity", "30")
    model.set_weight("cautious", "euro_gov_10y", "50")
    model.set_weight("cautious", "euro_cash", "12,5")  # an Italian decimal mark
    content = tomllib.loads(model.text)
    assert content["portfolio"] == {
        "blocks": ["developed_equity", "euro_gov_10y", "euro_cash"],
        "currency": "EUR",
        "real": False,
    }
    assert content["candidates"]["cautious"] == {
        "developed_equity": 0.3, "euro_gov_10y": 0.5, "euro_cash": 0.125,
    }  # fmt: skip
    totals = model.totals()
    assert totals["balanced"] == (1.0, "")
    total, problem = totals["cautious"]
    assert total is not None
    assert math.isclose(total, 0.925)  # 30 + 50 + 12.5 %
    assert problem.startswith("weights must add up to 1")
    model.set_weight("cautious", "euro_cash", "")  # blank removes the weight
    assert "euro_cash" not in tomllib.loads(model.text)["candidates"]["cautious"]
    model.set_weight("cautious", "euro_cash", "20")
    model.set_blocks(["developed_equity", "euro_gov_10y"])  # a block dropped from every candidate
    assert "euro_cash" not in tomllib.loads(model.text)["candidates"]["cautious"]
    with pytest.raises(AppError):
        model.add_candidate("cautious")  # names are unique
    for number in range(MAX_CANDIDATES - 2):
        model.add_candidate(f"c{number}")
    with pytest.raises(AppError) as error:
        model.add_candidate("seventh")
    assert "6" in error.value.text("en")
    model.remove_candidate("c0")
    assert "c0" not in tomllib.loads(model.text)["candidates"]


def test_text_the_screen_cannot_edit(tmp_path: Path) -> None:
    model = _model(_empty(tmp_path))
    model.create("mine")
    for text in ("not toml [", "[project]\nname = 'x'\n"):
        model.set_text(text)
        assert model.content() is None
        with pytest.raises(AppError) as error:
            model.set_real(True)
        assert "TOML" in error.value.text("en")


def test_analyses_and_their_short_forms(tmp_path: Path) -> None:
    model = _model(_empty(tmp_path))
    model.create("mine")
    with pytest.raises(AppError):
        model.analysis_form("future")  # not chosen yet
    model.set_analysis("future", True)
    example = tomllib.loads((ROOT / EXAMPLE_PROJECT).read_text(encoding="utf-8"))
    expected = example["analyses"]["future"]
    expected["assumptions"]["estimation_uncertainty"] = True  # new projects count it (22.14)
    assert tomllib.loads(model.text)["analyses"]["future"] == expected
    form = model.analysis_form("future")
    assert form.kind.name == "future_lab"
    assert form.value(("parameters", "candidates")) == {
        "balanced": {"developed_equity": 0.6, "euro_gov_10y": 0.4}
    }  # supplied by the project
    spec = next(s for _, s, path in question_fields(form) if path == ("parameters", "paths"))
    form.set_text(("parameters", "paths"), spec, "500")
    model.apply_form("future", form)
    future = tomllib.loads(model.text)["analyses"]["future"]
    assert future["paths"] == 500
    assert not {"blocks", "currency", "candidates", "real"} & set(future)  # never repeated
    model.set_analysis("future", True)  # ticked again: its edits stay
    assert tomllib.loads(model.text)["analyses"]["future"]["paths"] == 500
    model.set_analysis("check", True)  # it starts from the projection's own method
    check = tomllib.loads(model.text)["analyses"]["check"]
    assert check["methods"] == {
        "projection": {"method": "estimated", "engine": "student_t", "dof": 5,
                       "estimation_uncertainty": True}
    }  # fmt: skip
    assert check["window_years"] == 4  # seven years hold no ten separate dates: two instead
    assert model.analysis_form("check").kind.name == "model_check"
    model.set_analysis("history", True)
    history = model.analysis_form("history")
    assert history.value(("parameters", "weights")) == {
        "developed_equity": 0.6, "euro_gov_10y": 0.4,
    }  # the first candidate stands in for the per-candidate runs  # fmt: skip
    model.set_analysis("history", False)
    assert "history" not in tomllib.loads(model.text)["analyses"]
    plain = _model(_empty(tmp_path / "b"), None)
    plain.create("p")
    plain.set_analysis("shocks", True)  # no example: an empty table, to fill in
    assert tomllib.loads(plain.text)["analyses"]["shocks"] == {}


def test_check_run_all_and_the_comparison(tmp_path: Path) -> None:
    folder = HomeViewModel(
        WorkspaceViewModel(), now=lambda: NOW, examples_source=lambda: ROOT, screens={}
    ).make_examples(tmp_path, "ws")
    model = _model(folder)
    model.copy_example()
    assert model.comparison() is not None  # before any run: every card says "not run"
    names = model.check()
    assert names == sorted(names)
    assert len(names) == 9  # history and check per candidate (3 + 3), future, shocks, construction
    configs = model.run_all()
    assert sorted(p.name for p in configs) == names
    for config in configs:
        run_experiment(config, kinds=KINDS, overwrite=True)
    found = model.comparison()
    assert found is not None
    questions, table, paths = found
    assert [q.analysis for q in questions] == [
        "history",
        "future",
        "check",
        "shocks",
        "construction",
    ]
    assert all(card.status == "current" for q in questions for card in q.cards)
    future = questions[1]
    goal = table[(table["analysis"] == "future") & (table["measure"] == "p_goal")]
    for card in future.cards:
        expected = goal[goal["candidate"] == card.candidate]["value"].iloc[0]
        assert card.numbers[0].value == expected  # copied from comparison.csv, cell for cell
    assert list(paths.columns)[:2] == ["balanced_net", "balanced_net_real"]
    model.set_text(model.text.replace("format = 1", "format = 99"))
    with pytest.raises(AppError) as error:
        model.check()
    assert "update the program" in error.value.text("en")
    with pytest.raises(AppError):
        model.run_all()
    assert model.comparison() is None  # the saved project cannot be read


# ------------------------------------------------------------------ your portfolio (15.2b)
def _report_run(workspace: Path, name: str = "my-report", *, blocks: bool = True) -> Path:
    """Run the example report (with or without its blocks file) into the workspace's results."""
    example = ROOT / "configs" / "experiments" / "example_portfolio_report_blocks.toml"
    raw = tomllib.loads(example.read_text(encoding="utf-8"))

    def absolute(value: object) -> object:
        if isinstance(value, dict):
            return {k: absolute(v) for k, v in value.items()}
        return (example.parent / str(value)).resolve().as_posix()

    raw["inputs"] = {k: absolute(v) for k, v in raw["inputs"].items()}
    if not blocks:
        del raw["inputs"]["blocks"]
    raw["experiment"]["name"] = name
    raw["output"] = {"directory": (workspace / "results" / name).as_posix()}
    config = workspace / "configs" / f"{name}.toml"
    config.write_text(tomli_w.dumps(raw), encoding="utf-8")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    return result.output_dir


def test_adding_your_portfolio_as_a_candidate(tmp_path: Path) -> None:
    folder = _empty(tmp_path)
    model = _model(folder)
    model.copy_example()
    assert model.portfolio_runs() == []
    _report_run(folder, "plain", blocks=False)  # a report with no blocks is not offered
    _report_run(folder)
    (folder / "results" / "broken").mkdir()
    (folder / "results" / "broken" / "record.json").write_text("{", encoding="utf-8")
    assert model.portfolio_runs() == ["my-report"]
    model.add_portfolio("my-report", " mine ")
    assert model.sources() == {"mine": "2026-03-31"}
    content = model.content()
    assert content is not None
    assert "us_equity" in content["portfolio"]["blocks"]
    assert model.totals()["mine"][1] == ""  # adds up to 1
    with pytest.raises(AppError) as error:
        model.set_weight("mine", "euro_cash", "50")
    assert "come from a portfolio report" in error.value.text("en")
    with pytest.raises(AppError) as error:
        model.set_blocks(["developed_equity", "euro_gov_10y", "euro_cash"])  # drops us_equity
    assert "mine holds us_equity" in error.value.text("en")
    with pytest.raises(AppError) as error:
        model.add_portfolio("my-report", "balanced")
    assert "already a candidate" in error.value.text("en")
    model.set_blocks([*content["portfolio"]["blocks"], "euro_gov_5y"])  # keeps mine's blocks
    model.save()
    assert read_project(model.path()).sources["mine"].report_run == "my-report"
    model.remove_candidate("growth")  # another candidate: mine keeps its source
    assert model.sources() == {"mine": "2026-03-31"}
    model.remove_candidate("mine")
    content = model.content()
    assert content is not None
    assert "sources" not in content
    assert model.sources() == {}
    model.set_blocks(["developed_equity", "euro_gov_10y", "euro_cash"])  # now allowed


def test_sources_the_screen_cannot_read(tmp_path: Path) -> None:
    model = _model(_empty(tmp_path))
    model.create("mine")
    model.set_text("sources = 1\n" + model.text)  # top level, before the first table
    assert model.sources() == {}
    model.set_text("not toml [")
    assert model.sources() == {}
