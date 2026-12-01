"""The owner's portfolio as a Portfolio Lab candidate (design note 15.2, step 15.2b).

The report run is the example of 15.2a on 2026-03-31: us_equity 808 / 15,482, developed_equity
2,700 / 15,482 and euro_cash 11,974 / 15,482 (``test_portfolio_report_blocks.py``).
"""

from __future__ import annotations

import json
import tomllib
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import tomli_w

from qrlab.cli import CONFIG_ERROR, OK, main
from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment
from qrlab.experiments.config import config_hash
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.lab_projects import (
    FORMAT,
    SOURCES_FORMAT,
    CandidateSource,
    add_portfolio_candidate,
    portfolio_candidate,
    read_project,
)

ROOT = Path(__file__).parents[3]
REPORT = ROOT / "configs" / "experiments" / "example_portfolio_report_blocks.toml"
EXAMPLE = ROOT / "examples" / "lab" / "example-portfolio-lab.qrlab"
TOTAL = 15482.0


@pytest.fixture(scope="module")
def report_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run the example report with its blocks file once, into a temporary folder."""
    tmp = tmp_path_factory.mktemp("report")
    raw = tomllib.loads(REPORT.read_text(encoding="utf-8"))

    def absolute(value: object) -> object:
        if isinstance(value, dict):
            return {k: absolute(v) for k, v in value.items()}
        return (REPORT.parent / str(value)).resolve().as_posix()

    raw["inputs"] = {k: absolute(v) for k, v in raw["inputs"].items()}
    raw["output"] = {"directory": (tmp / "out").as_posix()}
    config = tmp / "report.toml"
    config.write_text(tomli_w.dumps(raw), encoding="utf-8")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    return result.output_dir


def _fake_run(
    folder: Path,
    weights: dict[str, float],
    *,
    unmapped: list[tuple[str, str, str]] = (),  # type: ignore[assignment]
    kind: str = "portfolio_report",
    status: str = "success",
) -> Path:
    """Write the files a report run leaves, with chosen block weights."""
    folder.mkdir(parents=True)
    record = {
        "status": status,
        "experiment": {"name": "my-report", "kind": kind, "hypothesis": "descriptive"},
        "config": {"sha256": "a" * 64},
    }
    (folder / "record.json").write_text(json.dumps(record), encoding="utf-8")
    pd.DataFrame(
        {"value": [w * 1000 for w in weights.values()], "weight": list(weights.values())},
        index=pd.Index(list(weights), name="block"),
    ).to_csv(folder / "block_weights.csv", lineterminator="\n")
    pd.DataFrame(
        [(h, k, s, 1.0, 0.1) for h, k, s in unmapped],
        columns=["holding", "kind", "status", "value", "weight"],
    ).rename_axis("row").to_csv(folder / "block_unmapped.csv", lineterminator="\n")
    pd.DataFrame({"value_EUR": [1000.0]}, index=pd.Index(["2026-03-31"], name="date")).to_csv(
        folder / "value.csv", lineterminator="\n"
    )
    return folder


# ------------------------------------------------------------------ from a report run
def test_the_candidate_is_the_runs_block_weights(report_run: Path) -> None:
    weights, source = portfolio_candidate(report_run)
    assert weights == pytest.approx(
        {"us_equity": 808 / TOTAL, "developed_equity": 2700 / TOTAL, "euro_cash": 11974 / TOTAL},
        abs=1e-15,
    )
    assert list(weights) == ["us_equity", "developed_equity", "euro_cash"]  # catalogue order
    record = json.loads((report_run / "record.json").read_text(encoding="utf-8"))
    assert source == CandidateSource(
        report_run="example-portfolio-report-blocks",
        on=date(2026, 3, 31),
        config_hash=record["config"]["sha256"],
    )
    assert source.label() == "your portfolio on 2026-03-31"
    # Exactly as written: the CSV's text, read back, gives the same floats.
    table = pd.read_csv(report_run / "block_weights.csv", index_col="block", dtype=str)
    assert weights == {b: float(t) for b, t in table["weight"].items() if b != "(unmapped)"}


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"kind": "risk_report"}, "not a portfolio report"),
        ({"status": "failure"}, "did not succeed"),
    ],
)
def test_the_candidate_refuses_a_run_that_is_not_a_finished_report(
    tmp_path: Path, files: dict[str, str], message: str
) -> None:
    run = _fake_run(tmp_path / "run", {"developed_equity": 1.0, "(unmapped)": 0.0}, **files)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match=message):
        portfolio_candidate(run)


def test_the_candidate_refuses_a_folder_with_no_run(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="no finished run"):
        portfolio_candidate(tmp_path)


def test_the_candidate_refuses_a_report_with_no_blocks(tmp_path: Path) -> None:
    run = _fake_run(tmp_path / "run", {"developed_equity": 1.0, "(unmapped)": 0.0})
    (run / "block_weights.csv").unlink()
    with pytest.raises(ValidationError, match="blocks input"):
        portfolio_candidate(run)


def test_the_candidate_refuses_what_is_not_mapped(tmp_path: Path) -> None:
    """Note 15.2, example 2: 0.10 unmapped, so no candidate, and the fund is named."""
    run = _fake_run(
        tmp_path / "run",
        {"developed_equity": 0.6, "euro_cash": 0.3, "(unmapped)": 0.1},
        unmapped=[("US0000001000", "fund", "not_mapped"), ("LU0000000000", "fund", "not_held")],
    )
    with pytest.raises(ValidationError, match="US0000001000") as info:
        portfolio_candidate(run)
    assert "LU0000000000" not in str(info.value)  # a fund mapped but not held is no problem


def test_the_candidate_refuses_a_negative_weight(tmp_path: Path) -> None:
    """Note 15.2, example 6: an overdraft gives a negative euro_cash weight."""
    run = _fake_run(
        tmp_path / "run", {"developed_equity": 1.1, "euro_cash": -0.1, "(unmapped)": 0.0}
    )
    with pytest.raises(ValidationError, match="long only"):
        portfolio_candidate(run)


# ------------------------------------------------------------------ into a project
def test_adding_the_candidate_to_the_example_project(report_run: Path, tmp_path: Path) -> None:
    """Note 15.2, example 6: the weights as written, the missing blocks and the source."""
    text = add_portfolio_candidate(EXAMPLE.read_text(encoding="utf-8"), report_run, "mine")
    raw = tomllib.loads(text)
    assert raw["project"]["format"] == SOURCES_FORMAT == FORMAT - 1 == 2
    assert raw["portfolio"]["blocks"] == [
        "developed_equity", "euro_gov_10y", "euro_cash", "us_equity",
    ]  # fmt: skip
    weights, source = portfolio_candidate(report_run)
    assert raw["candidates"]["mine"] == weights
    assert raw["sources"]["mine"] == {
        "report_run": source.report_run, "on": source.on, "config_hash": source.config_hash,
    }  # fmt: skip
    assert list(raw["candidates"])[:3] == ["balanced", "growth", "cautious"]  # unchanged
    path = tmp_path / "lab" / "with-mine.qrlab"
    path.parent.mkdir()
    path.write_text(text, encoding="utf-8")
    project = read_project(path)
    assert project.sources == {"mine": source}
    assert project.candidates["mine"] == weights


def test_adding_refuses_a_seventh_candidate_and_a_taken_name(
    report_run: Path, tmp_path: Path
) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    with pytest.raises(ValidationError, match="already a candidate"):
        add_portfolio_candidate(text, report_run, "balanced")
    with pytest.raises(ValidationError, match="letters, digits"):
        add_portfolio_candidate(text, report_run, "my portfolio")
    for name in ("a", "b", "c"):
        text = add_portfolio_candidate(text, report_run, name)
    with pytest.raises(ValidationError, match="at most 6 candidates"):
        add_portfolio_candidate(text, report_run, "d")


def test_adding_refuses_text_that_is_not_a_project(report_run: Path) -> None:
    with pytest.raises(ValidationError, match="cannot be read as TOML"):
        add_portfolio_candidate("not = [toml", report_run, "mine")
    with pytest.raises(ValidationError, match="must be a table"):
        add_portfolio_candidate('project = 1\nportfolio = 1\ncandidates = 1\nanalyses = 1\n',
                                report_run, "mine")  # fmt: skip


# ------------------------------------------------------------------ the project file
def _project(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "lab" / "p.qrlab"
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


SOURCED = EXAMPLE.read_text(encoding="utf-8").replace("format = 1", "format = 2") + (
    f'\n[sources.balanced]\nreport_run = "my-report"\non = 2026-03-31\nconfig_hash = "{"b" * 64}"\n'
)


def test_a_format_1_project_is_still_read(tmp_path: Path) -> None:
    project = read_project(_project(tmp_path, EXAMPLE.read_text(encoding="utf-8")))
    assert project.sources == {}


def test_sources_are_read(tmp_path: Path) -> None:
    project = read_project(_project(tmp_path, SOURCED))
    assert project.sources == {
        "balanced": CandidateSource("my-report", date(2026, 3, 31), "b" * 64)
    }


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("format = 2", "format = 1", "needs format 2"),
        ("[sources.balanced]", "[sources.nobody]", "not a candidate"),
        ('report_run = "my-report"', 'report_run = ""', "report_run must be non-empty text"),
        ("on = 2026-03-31", 'on = "2026-03-31"', "on must be a date"),
        ('config_hash = "' + "b" * 64, 'config_hash = "' + "b" * 63, "config_hash"),
        ('report_run = "my-report"\n', 'report_run = "my-report"\nextra = 1\n', "extra"),
    ],
)
def test_sources_are_checked(tmp_path: Path, old: str, new: str, message: str) -> None:
    assert SOURCED.count(old) == 1
    with pytest.raises(ValidationError, match=message):
        read_project(_project(tmp_path, SOURCED.replace(old, new)))


def test_sources_must_be_tables(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8").replace("format = 1", "format = 2")
    with pytest.raises(ValidationError, match=r"\[sources\] must be a table"):
        read_project(_project(tmp_path, "sources = 1\n" + text))
    with pytest.raises(ValidationError, match=r"\[sources.balanced\] must be a table"):
        read_project(_project(tmp_path, text + "\n[sources]\nbalanced = 1\n"))


def test_a_newer_format_is_refused(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8").replace("format = 1", "format = 4")
    with pytest.raises(ValidationError, match="written in format 4; this program reads format 3"):
        read_project(_project(tmp_path, text))


# ------------------------------------------------------------------ the command line
def test_the_command_line_adds_the_candidate(
    report_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = _project(tmp_path, EXAMPLE.read_text(encoding="utf-8"))
    code = main(["lab", str(project), "--add-portfolio", str(report_run), "--name", "mine"])
    assert code == OK
    out = capsys.readouterr().out
    assert out.startswith("added candidate mine: your portfolio on 2026-03-31 (report run ")
    assert read_project(project).candidates["mine"] == portfolio_candidate(report_run)[0]
    assert not (tmp_path / "lab" / "p").exists()  # nothing written or run besides the file


def test_the_command_line_refuses(
    report_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    project = _project(tmp_path, text)
    assert main(["lab", str(project), "--name", "mine"]) == CONFIG_ERROR
    assert "go together" in capsys.readouterr().err
    code = main(["lab", str(project), "--add-portfolio", str(report_run), "--name", "balanced"])
    assert code == CONFIG_ERROR
    assert "already a candidate" in capsys.readouterr().err
    assert project.read_text(encoding="utf-8") == text  # unchanged


def test_the_example_project_holds_the_example_reports_portfolio(report_run: Path) -> None:
    """``example-my-portfolio-lab.qrlab`` was made by --add-portfolio from the example report."""
    project = read_project(ROOT / "examples" / "lab" / "example-my-portfolio-lab.qrlab")
    weights, source = portfolio_candidate(report_run)
    assert project.candidates["my_portfolio"] == weights
    # The fixture's config has absolute paths; the example's source is the committed config.
    committed = config_hash(tomllib.loads(REPORT.read_text(encoding="utf-8")))
    assert project.sources == {
        "my_portfolio": CandidateSource(source.report_run, source.on, committed)
    }
