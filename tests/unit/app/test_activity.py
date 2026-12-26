"""Activity: what runs now and what ran, day by day (design note 22.18, D)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QFocusEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from app_helpers import FakeUser, make_window, make_workspace
from qrlab.experiments import run_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.workspace import RunEntry
from qrlab_app.activity import (
    RunFilter,
    by_day,
    day_heading,
    duration_text,
    outcome_line,
    run_seconds,
    usual_seconds,
)
from qrlab_app.main_window import MainWindow

SCREENS = {"shock_lab": "nav.shocks", "projection": "nav.projections"}
START = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


def _run(
    name: str = "a",
    kind: str = "projection",
    *,
    seconds: float = 10,
    end: datetime | None = None,
    status: str = "success",
    error: str | None = None,
    folder: Path = Path("results/a"),
) -> RunEntry:
    finished = end or START + timedelta(seconds=seconds)
    started = finished - timedelta(seconds=seconds)
    return RunEntry(folder, name, kind, status, started.isoformat(), finished.isoformat(), "", 0,
                    error)  # fmt: skip


# ------------------------------------------------------------------------------ words
@pytest.mark.parametrize(
    ("seconds", "text"),
    [(None, "—"), (0, "< 1 s"), (0.99, "< 1 s"), (1, "1 s"), (59.9, "59 s"), (60, "1 min 0 s"),
     (72, "1 min 12 s"), (3599, "59 min 59 s"), (3780, "1 h 3 min")],
)  # fmt: skip
def test_durations_in_words(seconds: float | None, text: str) -> None:
    assert duration_text(seconds) == text


def test_the_usual_time_is_the_median_of_three_runs_at_least() -> None:
    # By hand: 4, 100 and 10 seconds. The median is 10; the mean would be 38.
    runs = [_run(seconds=s) for s in (4, 100, 10)]
    assert usual_seconds(runs, "projection") == 10
    assert usual_seconds(runs[:2], "projection") is None
    others = [_run(seconds=900, status="failure"), _run(seconds=900, kind="shock_lab")]
    assert usual_seconds([*runs, *others], "projection") == 10  # neither counts
    assert usual_seconds([*runs, _run(seconds=20)], "projection") == 15  # (10 + 20) / 2


def test_a_record_that_does_not_say_how_long() -> None:
    entry = _run()
    broken = RunEntry(entry.output_dir, "a", "projection", "success", "", entry.finished, "", 0,
                      None)  # fmt: skip
    assert run_seconds(broken) is None
    assert run_seconds(_run(seconds=-5)) is None  # the clock was put back


def test_the_days() -> None:
    today = date(2026, 12, 20)
    assert day_heading(today, today, "en") == "Today"
    assert day_heading(date(2026, 12, 19), today, "it") == "Ieri"
    assert day_heading(date(2026, 12, 18), today, "it") == "18/12/2026"
    assert day_heading(None, today, "en") == "Without a date"
    first, second = _run("a", end=START), _run("b", end=START - timedelta(hours=1))
    old = _run("c", end=START - timedelta(days=3))
    groups = by_day([first, second, old])
    assert [[run.name for run in runs] for _, runs in groups] == [["a", "b"], ["c"]]
    day, before = groups[0][0], groups[1][0]
    assert day is not None
    assert before is not None
    assert (day - before).days == 3


def test_the_search_and_the_filters() -> None:
    run = _run("study5_future", "shock_lab")
    assert RunFilter().fits(run, SCREENS, "en")
    assert RunFilter(words="FUTURE study5").fits(run, SCREENS, "en")  # every word, any order
    assert RunFilter(words="what if").fits(run, SCREENS, "en")  # the page's name too
    assert not RunFilter(words="future options").fits(run, SCREENS, "en")
    assert RunFilter(page="nav.shocks", status="success").fits(run, SCREENS, "en")
    assert not RunFilter(page="nav.projections").fits(run, SCREENS, "en")
    assert not RunFilter(status="failure").fits(run, SCREENS, "en")


def test_a_failure_says_why_in_a_line(tmp_path: Path) -> None:
    failed = _run(status="failure", error="DataError: no file\nTraceback…")
    assert outcome_line(failed, "en") == "DataError: no file"
    assert outcome_line(_run(status="failure"), "en") == ""
    assert outcome_line(_run(folder=tmp_path / "gone"), "en") == ""  # its folder was deleted


# ------------------------------------------------------------------------------ the page
@pytest.fixture
def opened(qapp: QApplication, tmp_path: Path) -> tuple[MainWindow, FakeUser]:
    root = make_workspace(tmp_path)
    run_experiment(root / "configs" / "projection.toml", kinds=KINDS, overwrite=False)
    user = FakeUser(root)
    window = make_window(user)
    assert window.home.open_folder(root)
    window.go_to_key("nav.activity")
    return window, user


def test_the_list_its_filters_and_its_menu(opened: tuple[MainWindow, FakeUser]) -> None:
    window, user = opened
    page = window.activity
    assert page.count.text() == "1 of 1"
    assert page.idle.isVisibleTo(page)
    assert page.runs.rowCount() == 2  # the day and the run
    sentence = str(page.runs.index(1).data(Qt.ItemDataRole.AccessibleTextRole))
    assert "Projections. success. " in sentence
    assert sentence.endswith(page.runs.sentence(page.model.runs[0]))
    page.words.setText("nothing like it")
    assert page.no_match.isVisibleTo(page)
    assert not page.list.isVisibleTo(page)
    assert page.count.text() == "0 of 1"
    page.words.clear()
    assert [page.page.itemData(n) for n in range(page.page.count())] == ["", "nav.projections"]

    (run,) = page.model.runs
    show, again, folder, copy = page.menu_for(run).actions()
    assert again.isEnabled()
    folder.trigger()
    assert user.opened == [run.output_dir]
    copy.trigger()
    assert QApplication.clipboard().text() == str(run.output_dir)
    user.confirm_answer = False
    again.trigger()
    assert window.queue.entries == []  # asked first
    user.confirm_answer = True
    again.trigger()
    assert [e.config.name for e in window.queue.entries] == ["projection.toml"]
    window.tick()
    assert len(page.cards) == 0  # recorded: it is in the list
    show.trigger()
    assert window.page_title.text() == "Projections"
    window.close()


def test_a_run_whose_settings_file_is_gone(opened: tuple[MainWindow, FakeUser]) -> None:
    window, _ = opened
    root = window.workspace.root
    assert root is not None
    (root / "configs" / "projection.toml").unlink()
    actions = window.activity.menu_for(window.activity.model.runs[0]).actions()
    assert [a.isEnabled() for a in actions] == [True, False, True, True]
    window.close()


def test_the_dots_open_the_menu(opened: tuple[MainWindow, FakeUser]) -> None:
    window, _ = opened
    window.resize(1200, 800)
    window.show()
    QApplication.processEvents()
    runs = window.activity.list
    asked: list[RunEntry] = []
    runs.asked.disconnect()
    runs.asked.connect(lambda run, _point: asked.append(run))
    box = runs.visualRect(window.activity.runs.index(1))

    def click(x: int) -> None:
        point = QPointF(QPoint(x, box.center().y()))
        for kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
            event = QMouseEvent(kind, point, runs.viewport().mapToGlobal(point),
                                Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                                Qt.KeyboardModifier.NoModifier)  # fmt: skip
            QApplication.sendEvent(runs.viewport(), event)

    click(box.left() + 200)
    assert asked == []  # the line itself is only chosen
    assert runs.current() is window.activity.model.runs[0]
    click(box.right() - 10)
    assert asked == [window.activity.model.runs[0]]
    window.close()


def test_runs_of_one_study_say_their_folder_and_find_their_file(
    qapp: QApplication, tmp_path: Path
) -> None:
    root = make_workspace(tmp_path)
    first = root / "configs" / "projection.toml"
    second = root / "configs" / "other.toml"
    second.write_text(
        first.read_text("utf-8").replace("../results/projection", "../results/other"), "utf-8"
    )  # the same name inside, as the settings of one study
    for path in (first, second):
        run_experiment(path, kinds=KINDS, overwrite=False)
    window = make_window(FakeUser(root))
    assert window.home.open_folder(root)
    window.go_to_key("nav.activity")
    runs = {run.output_dir.name: run for run in window.activity.model.runs}
    titles = {name: window.activity.runs.title(run)[0] for name, run in runs.items()}
    assert titles["other"].endswith("(Other)")
    assert titles["projection"].endswith("(Projection)")
    assert window.config_of(runs["projection"]) == first
    assert window.config_of(runs["other"]) == second
    window.close()


def test_coming_back_to_the_window_stays_on_the_page(opened: tuple[MainWindow, FakeUser]) -> None:
    # Regression (22.18): with no line chosen in the side bar, Qt chose the first one when the
    # window took the focus again, and Activity and Settings jumped to Home.
    window, _ = opened
    window.show()
    for key in ("nav.activity", "nav.settings"):
        window.go_to_key(key)
        for reason in (Qt.FocusReason.ActiveWindowFocusReason, Qt.FocusReason.TabFocusReason):
            QApplication.sendEvent(window.navigation, QFocusEvent(QEvent.Type.FocusIn, reason))
            assert window.page_keys[window.stack.currentIndex()] == key
            assert window.navigation.currentRow() == -1
    window.close()
