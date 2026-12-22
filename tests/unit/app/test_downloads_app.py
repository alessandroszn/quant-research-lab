"""Downloads from the Data and Lab screens, in the background (design note 14.6b, R7b).

A fake fetcher stands in for the web: no test touches the network.
"""

from __future__ import annotations

import stat
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app_helpers import nerd
from qrlab.data.errors import FetchError
from qrlab.experiments.kinds import KINDS
from qrlab_app.download_widgets import DownloadRunner
from qrlab_app.downloads import DownloadJob, DownloadResult
from qrlab_app.main_window import MainWindow
from qrlab_app.runs import Outcome
from qrlab_app.viewmodels import HomeViewModel, SettingsViewModel, WorkspaceViewModel
from qrlab_app.widgets import Dialogs

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 11, 19, 12, tzinfo=UTC)


class FakeFetcher:
    """Returns fixed bytes per URL; fails for URLs containing ``fail``."""

    def __init__(self, fail: str | None = None) -> None:
        self.urls: list[str] = []
        self.fail = fail

    def fetch(self, url: str) -> bytes:
        self.urls.append(url)
        if self.fail is not None and self.fail in url:
            raise FetchError(f"download of {url} failed: offline")
        return f"bytes of {url}".encode()


class Memory:
    """Settings kept in a dict."""

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.entries.get(key)

    def set(self, key: str, value: str) -> None:
        self.entries[key] = value


class Held:
    """Runs that never end."""

    def __call__(self, config: Path) -> Held:
        return self

    def poll(self) -> Outcome | None:
        return None

    def cancel(self) -> None:
        return None


def _remove(folder: Path) -> None:
    for stored in folder.iterdir():  # the store keeps its files read-only
        stored.chmod(stat.S_IWRITE | stat.S_IREAD)
        stored.unlink()
    folder.rmdir()


def _examples(tmp_path: Path) -> Path:
    return HomeViewModel(
        WorkspaceViewModel(),
        now=lambda: NOW,
        examples_source=lambda: ROOT,
    ).make_examples(tmp_path, "ws")


def _window(folder: Path, fetcher: FakeFetcher) -> MainWindow:
    def choice(prompt: str, options: Sequence[str]) -> str | None:
        return None

    dialogs = Dialogs(
        pick_folder=lambda t: folder, ask_text=lambda p: None, ask_choice=choice,
        confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
        open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
    )  # fmt: skip
    window = MainWindow(kinds=KINDS, dialogs=dialogs, settings=nerd(SettingsViewModel(
        Memory(), system_language="en_GB")), now=lambda: NOW, starter=Held(),
        fetcher=lambda: fetcher)  # fmt: skip
    window.home.open_button.click()
    return window


def _finish(runner: DownloadRunner) -> None:
    """Let the job end, then deliver its news as the screen's timer would."""
    assert runner.job is not None
    runner.job.wait(10)
    runner.tick()


# ------------------------------------------------------------------------------ the job
def test_a_job_downloads_in_order_and_survives_a_failure(tmp_path: Path) -> None:
    job = DownloadJob(tmp_path, ["eonia", "eonia", "Developed_3_Factors", "estr"],
                      fetcher=FakeFetcher(fail="Developed"), now=lambda: NOW)  # fmt: skip
    assert job.datasets == ("eonia", "Developed_3_Factors", "estr")  # once each
    job.start().wait(10)
    results = job.poll()
    assert [(r.dataset, r.ok) for r in results] == [
        ("eonia", True), ("Developed_3_Factors", False), ("estr", True),
    ]  # fmt: skip
    assert "offline" in (results[1].error or "")
    assert results[0].path is not None
    assert job.poll() == []  # nothing new
    assert job.finished
    assert job.results == results


def test_the_runner_reports_each_dataset_then_the_job(qapp: QApplication, tmp_path: Path) -> None:
    seen: list[str] = []
    done: list[list[DownloadResult]] = []
    runner = DownloadRunner(lambda r: seen.append(r.dataset), done.append)
    runner.tick()  # no job: nothing happens
    runner.start(DownloadJob(tmp_path, ["eonia"], fetcher=FakeFetcher(), now=lambda: NOW))
    assert runner.job is not None  # running
    _finish(runner)
    assert seen == ["eonia"]
    assert len(done) == 1
    assert not runner.running
    assert not runner.timer.isActive()


# ------------------------------------------------------------------------------ the Data screen
def test_the_data_screen_downloads_what_is_missing(qapp: QApplication, tmp_path: Path) -> None:
    folder = _examples(tmp_path)
    _remove(folder / "data" / "raw" / "ecb" / "hicp_euro_area")
    _remove(folder / "data" / "raw" / "jst" / "JSTdatasetR6")
    fetcher = FakeFetcher()
    window = _window(folder, fetcher)
    data = window.data
    window.go_to(data)
    assert data.missing_button.text() == "Download what the analyses miss (1)"
    assert data.missing_button.isEnabled()
    assert data.by_hand.text() == (
        "Downloaded by hand and imported on the Data screen: "
        "Jordà-Schularick-Taylor macro-history database."
    )
    stored = len(data._stored)
    assert data.refresh_data_button.text() == f"Update the downloaded data ({stored})"
    data.missing_button.click()
    assert data.progress.text() == "Downloading 1 datasets\N{HORIZONTAL ELLIPSIS}"
    assert not data.missing_button.isEnabled()  # one job at a time
    _finish(data.runner)
    assert data.progress.text().splitlines()[1:] == [
        "Euro-area inflation, HICP (ECB): downloaded.",
        "Downloaded 1 of 1 datasets.",
    ]
    assert data.missing_button.text() == "Download what the analyses miss (0)"
    assert not data.missing_button.isEnabled()
    assert fetcher.urls[0].startswith("https://")
    # Updating every downloaded dataset: the Bundesbank is down, the rest arrive.
    stored = len(data._stored)
    fetcher.fail = "bundesbank"
    data.refresh_data_button.click()
    _finish(data.runner)
    lines = data.progress.text().splitlines()
    failed = [line for line in lines if ": not downloaded: " in line]
    assert [line.split(":", 1)[0] for line in failed] == [
        "German government yield, 10 years (Bundesbank)",
        "German government yield, 9 years (Bundesbank)",
    ]  # the example store's two Bund curves, each with the reason
    assert all(line.endswith("failed: offline") for line in failed)
    assert lines[-1] == f"Downloaded {stored - 2} of {stored} datasets."
    window.close()


# ------------------------------------------------------------------------------ the Lab screen
def test_the_lab_downloads_what_its_project_misses(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _examples(tmp_path)
    _remove(folder / "data" / "raw" / "ecb" / "hicp_euro_area")
    fetcher = FakeFetcher(fail="ecb")
    window = _window(folder, fetcher)
    lab = window.lab
    window.go_to(lab)
    lab.example_button.click()
    lab.check_button.click()
    assert "hicp_euro_area" in lab.message.text()
    assert not lab.download_button.isHidden()
    assert lab.download_button.text() == "Download the missing data (1)"
    lab.download_button.click()  # the web is down
    _finish(lab.runner)
    assert lab.message.text().splitlines()[-1] == "Downloaded 0 of 1 datasets."
    assert lab.download_button.isEnabled()
    fetcher.fail = None
    lab.download_button.click()  # now it arrives, and the project is checked again at once
    _finish(lab.runner)
    assert lab.message.text() == "The project is valid: 9 analyses to run."
    assert lab.download_button.isHidden()
    # Data downloaded by hand are named, with no button for them.
    monkeypatch.setattr(lab.model, "missing", lambda: ((), ("JSTdatasetR6",)))
    monkeypatch.setattr(lab.model, "check", _refuse)
    lab.check_button.click()
    assert lab.message.text().endswith(
        "Downloaded by hand and imported on the Data screen: "
        "Jordà-Schularick-Taylor macro-history database."
    )
    assert lab.download_button.isHidden()
    window.close()


def _refuse() -> list[str]:
    from qrlab_app.viewmodels import AppError

    raise AppError("lab.problem", message="the workspace has no stored JSTdatasetR6")


def test_the_lab_names_nothing_for_a_project_it_cannot_read(tmp_path: Path) -> None:
    from qrlab_app.lab import LabViewModel

    workspace = WorkspaceViewModel()
    workspace.create(tmp_path / "ws")
    model = LabViewModel(workspace, examples_source=lambda: None)
    model.create("mine")  # no analysis yet: not a valid project
    assert model.missing() == ((), ())


class Gate:
    """A fetcher that waits until released: the job is still running when the screen asks."""

    def __init__(self) -> None:
        import threading

        self.open = threading.Event()

    def fetch(self, url: str) -> bytes:
        self.open.wait(10)
        return b"late bytes"


def test_a_tick_while_the_job_runs_says_nothing_yet(qapp: QApplication, tmp_path: Path) -> None:
    done: list[list[DownloadResult]] = []
    runner = DownloadRunner(lambda r: None, done.append)
    gate = Gate()
    runner.start(DownloadJob(tmp_path, ["eonia"], fetcher=gate, now=lambda: NOW))
    runner.tick()  # the download waits: nothing ended
    assert done == []
    assert runner.job is not None
    gate.open.set()
    _finish(runner)
    assert len(done) == 1
