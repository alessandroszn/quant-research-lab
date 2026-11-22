"""The app's ``--self-test`` mode (design note 6.2), off-screen.

The self-test runs every config through the queue, each in its own child process (design note
12.2b): the tests that run configs are integration tests. Its Lab part (design note 14.6c) is
tested with runs done in this process; the other tests leave it out (``lab=False``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from qrlab_app import selftest, widgets
from qrlab_app.app import USAGE, main
from qrlab_app.runs import Outcome, RunHandle
from qrlab_app.selftest import MemorySettingsStore, self_test

ROOT = Path(__file__).parents[3]
PROJECTION = ROOT / "configs" / "experiments" / "example_projection.toml"


def _workspace(tmp: Path, *, broken: bool = False) -> Path:
    root = tmp / "ws"
    (root / "configs").mkdir(parents=True)
    text = PROJECTION.read_text(encoding="utf-8").replace("paths = 5000", "paths = 50")
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + 'directory = "../results/projection"' + text[end + 1 :]
    (root / "configs" / "projection.toml").write_text(text, encoding="utf-8")
    if broken:
        bad = text.replace("paths = 50", "paths = 5").replace("results/projection", "results/b")
        (root / "configs" / "bad.toml").write_text(bad, encoding="utf-8")
    return root


@pytest.fixture
def no_user_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if the self-test opens the user's settings file."""

    def refuse() -> None:
        raise AssertionError("the self-test touched the user's settings")

    monkeypatch.setattr(widgets.QtSettingsStore, "for_user", refuse)


@pytest.mark.integration
def test_self_test_runs_every_config(
    qapp: QApplication, tmp_path: Path, no_user_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _workspace(tmp_path)
    lines: list[str] = []
    assert self_test(root, log=lines.append, lab=False) == 0
    assert (root / "results" / "projection" / "record.json").is_file()
    assert lines[-1] == "self-test: 1 of 1 runs succeeded"
    lab: list[bool] = []

    def lab_part(*args: object) -> bool:
        lab.append(True)
        return True

    monkeypatch.setattr(selftest, "_run_lab", lab_part)
    assert main(["--self-test", str(root)]) == 0  # the same through the entry point
    assert lab == [True]  # the entry point includes the Lab part


@pytest.mark.integration
def test_self_test_fails_on_an_invalid_config(
    qapp: QApplication, tmp_path: Path, no_user_settings: None
) -> None:
    lines: list[str] = []
    assert self_test(_workspace(tmp_path, broken=True), log=lines.append, lab=False) == 1
    assert any(line.startswith("self-test: bad.toml: FAILED Not valid:") for line in lines)
    assert lines[-1] == "self-test: 1 of 2 runs succeeded"


def test_self_test_fails_when_nothing_is_tested(
    qapp: QApplication, tmp_path: Path, no_user_settings: None
) -> None:
    lines: list[str] = []
    empty = tmp_path / "empty"
    empty.mkdir()
    assert self_test(empty, log=lines.append) == 1
    assert lines == ["self-test: portfolios: []", "self-test: the workspace has no configs"]
    assert self_test(tmp_path / "missing", log=lines.append) == 1
    assert lines[-1].startswith("self-test: cannot open")


class BrokenRun:
    """A run whose process reports an error."""

    def poll(self) -> Outcome:
        return Outcome(error="RuntimeError: the run broke")

    def cancel(self) -> None:
        raise AssertionError("nothing is cancelled")  # pragma: no cover


def test_self_test_fails_when_a_run_fails(
    qapp: QApplication, tmp_path: Path, no_user_settings: None
) -> None:
    lines: list[str] = []
    broken = self_test(
        _workspace(tmp_path), log=lines.append, starter=lambda c: BrokenRun(), lab=False
    )
    assert broken == 1
    assert lines[1] == (
        "self-test: projection.toml: FAILED Failed: Refused before running: "
        "RuntimeError: the run broke"
    )  # lines[0] lists the portfolios


def test_command_line_usage(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from qrlab_app import app

    opened: list[Path | None] = []

    def window(project: Path | None) -> int:
        opened.append(project)
        return 7

    monkeypatch.setattr(app, "_open_window", window)
    assert main([]) == 7  # no arguments: the window opens
    assert main(["plan.qrlab"]) == 7  # a project, as a double click gives it
    assert opened == [None, Path("plan.qrlab").absolute()]
    assert main(["--self-test"]) == 2
    assert main(["--other"]) == 2
    assert main(["a.qrlab", "b.qrlab"]) == 2  # one project at a time
    assert capsys.readouterr().err.count(USAGE) == 3
    assert USAGE == "usage: qrlab-app [PROJECT.qrlab | --self-test WORKSPACE]"


def test_memory_settings_store() -> None:
    store = MemorySettingsStore()
    assert store.get("language") is None
    store.set("language", "it")
    assert store.get("language") == "it"


def _report_workspace(tmp: Path) -> Path:
    """Return a workspace with the example portfolio report, its inputs as absolute paths."""
    root = tmp / "ws"
    (root / "configs").mkdir(parents=True)
    text = (ROOT / "configs/experiments/example_portfolio_report.toml").read_text(encoding="utf-8")
    text = text.replace('"../../', f'"{ROOT.as_posix()}/').replace(
        '"../', f'"{(ROOT / "configs").as_posix()}/'
    )
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + 'directory = "../results/report"' + text[end + 1 :]
    (root / "configs" / "report.toml").write_text(text, encoding="utf-8")
    return root


def test_self_test_exports_each_report_as_pdf(
    qapp: QApplication, tmp_path: Path, no_user_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qrlab_app import widgets
    from run_helpers import InlineStarter

    root = _report_workspace(tmp_path)
    lines: list[str] = []
    assert self_test(root, log=lines.append, starter=InlineStarter(), lab=False) == 0
    assert lines[-1] == "self-test: 1 of 1 runs succeeded"
    assert not list((root / "results" / "report").glob("*.pdf"))  # never into the outputs

    def broken(*args: object, **kwargs: object) -> object:
        raise OSError("disk full")

    monkeypatch.setattr(widgets, "export_pdf", broken)
    assert self_test(root, log=lines.append, starter=InlineStarter(), lab=False) == 1
    assert lines[-1] == "self-test: 0 of 1 runs succeeded"


# ---------------------------------------------------------------------- the Lab (14.6c)
LAB_LINE = "self-test: lab: example-portfolio-lab.qrlab: "


def test_self_test_runs_the_example_lab_project(
    qapp: QApplication, tmp_path: Path, no_user_settings: None
) -> None:
    from run_helpers import InlineStarter

    starter = InlineStarter()
    lines: list[str] = []
    assert self_test(_workspace(tmp_path), log=lines.append, starter=starter) == 0
    assert LAB_LINE + "ok, 9 runs compared" in lines  # history and check x3, future, shocks...
    assert lines[-1] == "self-test: 1 of 1 runs succeeded"
    lab_runs = [h.config for h in starter.handles if "lab" in h.config.parts]
    assert len(lab_runs) == 9
    assert not any(c.exists() for c in lab_runs)  # the example workspace was temporary


class OneBroken:
    """Runs every config in this process, except the shocks, whose run breaks."""

    def __init__(self) -> None:
        from run_helpers import InlineStarter

        self.inline = InlineStarter()

    def __call__(self, config: Path) -> RunHandle:
        return BrokenRun() if "shocks" in config.name else self.inline(config)


def test_self_test_fails_when_a_lab_run_fails(
    qapp: QApplication, tmp_path: Path, no_user_settings: None
) -> None:
    lines: list[str] = []
    assert self_test(_workspace(tmp_path), log=lines.append, starter=OneBroken()) == 1
    assert LAB_LINE + "FAILED comparison statuses: not run" in lines
    assert lines[-1] == "self-test: 1 of 1 runs succeeded"  # the configs themselves ran


def test_self_test_fails_without_the_examples(
    qapp: QApplication, tmp_path: Path, no_user_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from run_helpers import InlineStarter

    lines: list[str] = []
    monkeypatch.setattr(selftest, "examples_source", lambda: None)
    assert self_test(_workspace(tmp_path), log=lines.append, starter=InlineStarter()) == 1
    assert LAB_LINE + "FAILED the examples are not bundled with the program" in lines


def test_self_test_fails_when_the_lab_project_does_not_open_or_run(
    qapp: QApplication, tmp_path: Path, no_user_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qrlab_app.lab import LabViewModel
    from qrlab_app.viewmodels import AppError
    from run_helpers import InlineStarter

    lines: list[str] = []
    with monkeypatch.context() as patch:
        patch.setattr(selftest, "LAB_EXAMPLE", "missing")
        assert self_test(_workspace(tmp_path / "a"), log=lines.append, starter=InlineStarter()) == 1
    assert any(
        line.startswith("self-test: lab: missing.qrlab: FAILED not opened: Cannot open")
        for line in lines
    )

    def refused(self: LabViewModel) -> list[Path]:
        raise AppError("screen.no_workspace")

    monkeypatch.setattr(LabViewModel, "run_all", refused)
    assert self_test(_workspace(tmp_path / "b"), log=lines.append, starter=InlineStarter()) == 1
    assert LAB_LINE + "FAILED not run: " + AppError("screen.no_workspace").text("en") in lines
