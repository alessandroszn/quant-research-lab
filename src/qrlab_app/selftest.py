"""``--self-test``: run every config of a workspace through the real window, without a user.

Used by the Windows build in CI to prove that the frozen program works end to end, including
the run queue's child processes (design note 12.2b), the interactive charts (12.3b) and the PDF
export of every report (12.4), into a temporary folder deleted at the end. The window is never
shown; dialogs answer automatically and settings stay in memory, so the user's own settings file
is never touched.
There is no financial logic here: the self-test clicks the same buttons a user would.

After the workspace's configs it goes through the Portfolio Lab (design note 14.6c): it makes
the example workspace in the temporary folder, opens its example project the way a double
click does, runs it all and passes only if every row of the comparison is current.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from qrlab.experiments.examples import create_example_workspace
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.lab_projects import LAB_FOLDER, lab_comparison, read_project
from qrlab_app.examples import examples_source
from qrlab_app.main_window import MainWindow
from qrlab_app.runs import ACTIVE, ProcessStarter, RunStarter
from qrlab_app.screens import ExperimentScreen
from qrlab_app.viewmodels import SettingsViewModel
from qrlab_app.widgets import Dialogs

__all__ = ["LAB_EXAMPLE", "RUN_TIMEOUT_SECONDS", "MemorySettingsStore", "self_test"]

RUN_TIMEOUT_SECONDS = 1800
"""Longest wait for one run (or the Lab project's runs) before the self-test fails."""

LAB_EXAMPLE = "example-portfolio-lab"
"""The example project the self-test runs through the Lab (its file name without .qrlab)."""


class MemorySettingsStore:
    """Settings kept in memory for the duration of the self-test."""

    def __init__(self) -> None:
        """Start without any setting, as a new user does."""
        self.entries: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        """Return the stored value or ``None``."""
        return self.entries.get(key)

    def set(self, key: str, value: str) -> None:
        """Store a value."""
        self.entries[key] = value


def _automatic_dialogs(log: Callable[[str], None], exports: Path) -> Dialogs:
    return Dialogs(
        pick_folder=lambda title: None,
        ask_text=lambda prompt: None,
        ask_choice=lambda prompt, options: None,
        confirm=lambda question: True,  # replace earlier outputs
        ask_save=lambda question: "discard",  # the self-test never edits a config
        inform=log,
        open_path=lambda path: None,
        pick_file=lambda title: None,
        pick_save_file=lambda title, name: exports / name,  # PDFs go to a temporary folder
    )


def _run_one(screen: ExperimentScreen, path: Path, exports: Path) -> bool:
    for row in range(screen.configs.count()):
        item = screen.configs.item(row)
        if Path(str(item.data(256))) == path:
            screen.configs.itemClicked.emit(item)
    if screen.model.selected != path:  # pragma: no cover - every listed config is clickable
        return False
    screen.run_button.click()
    if screen.model.status not in ACTIVE:  # refused before queuing, e.g. an invalid config
        return False
    deadline = time.monotonic() + RUN_TIMEOUT_SECONDS
    while screen.model.status in ACTIVE and time.monotonic() < deadline:
        QCoreApplication.processEvents()  # the window's timer runs the queue
        time.sleep(0.02)
    for chart in screen.results.charts:  # the frozen build must bundle the Qt backend (12.3b)
        chart.draw()
    if screen.results.pdf_button.isEnabled():  # the export must work in the frozen build (12.4)
        screen.results.pdf_button.click()
        if not (exports / f"{screen.results.output_name()}.pdf").is_file():
            return False
    return screen.model.status == "done"


def self_test(
    root: Path,
    *,
    log: Callable[[str], None] = print,
    starter: RunStarter | None = None,
    lab: bool = True,
) -> int:
    """Run every config of the workspace at ``root``, then the Lab; 0 only if all succeeded.

    Runs go through the queue, each in its own process unless another ``starter`` is given
    (tests). A workspace without configs fails: a self-test that tested nothing must not pass.
    ``lab=False`` leaves out the Lab part (tests of the configs alone).
    """
    app = QApplication.instance()
    if app is None:  # pragma: no cover - the tests share one application
        app = QApplication([])
    exports = Path(tempfile.mkdtemp(prefix="qrlab-self-test-"))
    window = MainWindow(
        kinds=KINDS,
        dialogs=_automatic_dialogs(log, exports),
        settings=SettingsViewModel(MemorySettingsStore(), system_language="en"),
        now=lambda: datetime.now(UTC),
        starter=ProcessStarter() if starter is None else starter,
    )
    try:
        return _run_all(window, Path(root), exports, log, lab=lab)
    finally:
        window.close()
        shutil.rmtree(exports, ignore_errors=True)


def _run_all(
    window: MainWindow, root: Path, exports: Path, log: Callable[[str], None], *, lab: bool
) -> int:
    window.home.open_folder(root)
    if window.workspace.root is None:
        log(f"self-test: cannot open {root}: {window.home.message.text()}")
        return 1
    log(f"self-test: portfolios: {window.portfolios.model.names}")
    ran = failed = 0
    for screen in window.analysis:
        for entry in list(screen.model.entries):
            ok = _run_one(screen, entry.path, exports)
            ran += 1
            failed += not ok
            log(f"self-test: {entry.path.name}: {'ok' if ok else 'FAILED'} {screen.message.text()}")
    if ran == 0:
        log("self-test: the workspace has no configs")
        return 1
    lab_ok = _run_lab(window, exports, log) if lab else True
    log(f"self-test: {ran - failed} of {ran} runs succeeded")
    return 0 if failed == 0 and lab_ok else 1


def _run_lab(window: MainWindow, exports: Path, log: Callable[[str], None]) -> bool:
    """Open the example project as a double click does, run it all and check the comparison."""
    project = Path(LAB_FOLDER) / f"{LAB_EXAMPLE}.qrlab"
    line = f"self-test: lab: {project.name}: "
    source = examples_source()
    if source is None:
        log(f"{line}FAILED the examples are not bundled with the program")
        return False
    try:
        root = create_example_workspace(source, exports / "lab-examples", now=datetime.now(UTC))
    except Exception as exc:  # pragma: no cover - QrlabError or OSError; the examples validate
        log(f"{line}FAILED {exc}")
        return False
    window.open_project(root / project)
    lab = window.lab
    if lab.model.selected != LAB_EXAMPLE or window.stack.currentWidget() is not lab:
        log(f"{line}FAILED not opened: {window.home.message.text()} {lab.message.text()}")
        return False
    lab.run_button.click()
    if not lab.configs:  # refused before queuing
        log(f"{line}FAILED not run: {lab.message.text()}")
        return False
    deadline = time.monotonic() + RUN_TIMEOUT_SECONDS
    while _waiting(window, lab.configs) and time.monotonic() < deadline:
        QCoreApplication.processEvents()  # the window's timer runs the queue
        time.sleep(0.02)
    table, _ = lab_comparison(read_project(root / project), root)
    wrong = sorted(set(table["status"]) - {"current"})
    if wrong or table.empty:
        log(f"{line}FAILED comparison statuses: {', '.join(wrong) or 'none'}")
        return False
    log(f"{line}ok, {len(lab.configs)} runs compared")
    return True


def _waiting(window: MainWindow, configs: set[Path]) -> bool:
    return any(Path(entry.config) in configs for entry in window.queue.active())
