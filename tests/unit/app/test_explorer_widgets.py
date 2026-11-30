"""The *Explore* tab of the *Options* screen (design note 17.7c).

Runs start through an injected ``submit``: at once (a finished future) in most tests, or held
back to show that a change during a run waits for it and that a stale result is not drawn. One
test uses the real worker thread.
"""

from __future__ import annotations

import time
import tomllib
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication, QSlider

from qrlab.experiments.kinds import KINDS
from qrlab_app.explorer import ExplorerInputs, ExplorerResult, ExplorerSession
from qrlab_app.explorer_widgets import DEBOUNCE_MS, ExplorerView
from qrlab_app.runs import RunHandle, RunQueue
from qrlab_app.screens import ExperimentScreen
from qrlab_app.viewmodels import ExperimentViewModel, WorkspaceViewModel
from qrlab_app.widgets import Dialogs


def _now(job: Callable[[], ExplorerResult]) -> Future[ExplorerResult]:
    future: Future[ExplorerResult] = Future()
    future.set_result(job())
    return future


class _Held:
    """A submit that keeps each job until :meth:`finish` runs it."""

    def __init__(self) -> None:
        self.jobs: list[tuple[Callable[[], ExplorerResult], Future[ExplorerResult]]] = []

    def __call__(self, job: Callable[[], ExplorerResult]) -> Future[ExplorerResult]:
        future: Future[ExplorerResult] = Future()
        self.jobs.append((job, future))
        return future

    def finish(self) -> None:
        job, future = self.jobs.pop(0)
        future.set_result(job())


def _view(tmp_path: Path, submit: Callable[..., Future[ExplorerResult]] = _now) -> ExplorerView:
    kept: list[ExplorerInputs] = []
    view = ExplorerView("en", kept.append, session=ExplorerSession(tmp_path), submit=submit)
    view.kept = kept  # type: ignore[attr-defined]
    return view


def _run(view: ExplorerView) -> None:
    view.start()
    view.poll()


def test_the_view_starts_on_the_collar_and_draws_it(qapp: QApplication, tmp_path: Path) -> None:
    view = _view(tmp_path)
    assert view.inputs() == ExplorerInputs()
    assert not view.debounce.isActive()  # hidden: nothing runs yet
    hidden = view.waiting
    assert hidden
    view.show()
    assert view.debounce.isActive()  # shown: the first draw waits like any change
    assert view.debounce.interval() == DEBOUNCE_MS
    shown = view.waiting
    assert not shown
    view.volatility.setValue(21.0)
    assert view.debounce.isActive()
    _run(view)
    assert view.result is not None
    assert view.result.error is None
    assert view.value_view is not None
    assert view.greek_view is not None
    assert view.value_view.chart.columns == ("Value today", "Payoff at expiry")
    assert view.greek_view.chart.columns == ("Delta",)
    assert view.table.rowCount() == 9  # cost, five Greeks, gain, loss, one break-even
    item = view.table.item(0, 1)
    assert item is not None
    assert item.text() == "98.00"  # at 21 %: 98.004489 by the note's independent script
    assert view.status.text() == ""


def test_a_new_preset_shows_its_strikes(qapp: QApplication, tmp_path: Path) -> None:
    view = _view(tmp_path)
    view.preset.setCurrentIndex(view.preset.findData("long_butterfly"))
    assert view.inputs().strikes == (90.0, 100.0, 110.0)
    assert all(not row.isHidden() for row in view.strike_rows)
    view.preset.setCurrentIndex(view.preset.findData("long_call"))
    assert view.inputs().strikes == (100.0,)
    assert view.strike_rows[1].isHidden()
    assert view.strike_labels[2].isHidden()


def test_the_controls_are_percentages_and_days(qapp: QApplication, tmp_path: Path) -> None:
    view = _view(tmp_path)
    view.volatility.setValue(25.0)
    view.rate.setValue(3.0)
    view.dividend.setValue(1.5)
    view.days.setValue(90)
    view.sell.setChecked(True)
    inputs = view.inputs()
    assert inputs.volatility == pytest.approx(0.25)
    assert inputs.rate == pytest.approx(0.03)
    assert inputs.dividend_yield == pytest.approx(0.015)
    assert inputs.days == 90
    assert inputs.sell


def test_a_slider_moves_its_number(qapp: QApplication, tmp_path: Path) -> None:
    view = _view(tmp_path)
    view.strike_rows[0].slider.setValue(85)
    assert view.strikes[0].value() == 85.0
    view.strikes[0].setValue(87.0)
    assert view.strike_rows[0].slider.value() == 87


def test_choosing_a_greek_redraws_without_a_run(qapp: QApplication, tmp_path: Path) -> None:
    held = _Held()
    view = _view(tmp_path, held)
    view.start()
    held.finish()
    view.poll()
    view.greek.setCurrentIndex(view.greek.findData("vega"))
    assert view.greek_view is not None
    assert view.greek_view.chart.columns == ("Vega (per 1.00 of volatility)",)
    assert held.jobs == []


def test_a_change_during_a_run_waits_and_a_stale_result_is_not_drawn(
    qapp: QApplication, tmp_path: Path
) -> None:
    held = _Held()
    view = _view(tmp_path, held)
    view.start()
    assert len(held.jobs) == 1
    view.volatility.setValue(30.0)  # the controls change while the first run is out
    view.start()
    assert view.pending
    assert len(held.jobs) == 1  # one run in flight
    held.finish()
    view.poll()
    stale = view.result
    assert stale is None  # the first result was for 20 %: not drawn
    assert len(held.jobs) == 1  # the newest inputs are running now
    held.finish()
    view.poll()
    drawn = view.result
    assert drawn is not None
    assert drawn.inputs.volatility == pytest.approx(0.30)


def test_a_refused_input_shows_the_librarys_message(qapp: QApplication, tmp_path: Path) -> None:
    view = _view(tmp_path)
    view.set_inputs(ExplorerInputs(preset="long_call", strikes=(100.0,), days=1))
    _run(view)
    first = view.result
    assert first is not None
    assert first.error is None  # a day is enough
    bad = ExplorerSession(tmp_path).run(ExplorerInputs(days=0))  # the controls allow 1 and up
    view.show_result(bad)
    assert "days to expiry" in view.status.text()
    assert view.value_view is None
    assert view.table.rowCount() == 0


def test_keep_hands_the_inputs_to_the_screen(qapp: QApplication, tmp_path: Path) -> None:
    view = _view(tmp_path)
    view.keep_button.click()
    assert view.kept == [ExplorerInputs()]  # type: ignore[attr-defined]


def test_the_real_worker_thread(qapp: QApplication, tmp_path: Path) -> None:
    view = ExplorerView("it", lambda inputs: None, session=ExplorerSession(tmp_path))
    view.start()
    deadline = time.monotonic() + 30
    while view.result is None and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        view.poll()
        time.sleep(0.02)
    assert view.result is not None
    assert view.result.error is None
    item = view.table.item(0, 0)
    assert item is not None
    assert item.text() == "Costo oggi"
    view.close_session()


def _dialogs(texts: list[str]) -> Dialogs:
    return Dialogs(
        pick_folder=lambda t: None, ask_text=lambda p: texts.pop(0) if texts else None,
        ask_choice=lambda p, o: None, confirm=lambda q: True, ask_save=lambda q: "discard",
        inform=lambda m: None, open_path=lambda p: None, pick_file=lambda t: None,
        pick_save_file=lambda t, n: None,
    )  # fmt: skip


def _no_runs(config: Path) -> RunHandle:
    raise AssertionError("no run is started here")


def _screen(tmp_path: Path, texts: list[str], *, explore: bool) -> ExperimentScreen:
    workspace = WorkspaceViewModel()
    workspace.create(tmp_path / "ws")
    model = ExperimentViewModel(workspace, kinds=KINDS, kind_names=["option_pricing"])
    screen = ExperimentScreen(model, _dialogs(texts), "en", RunQueue(_no_runs),
                              lambda e: None, explore=explore, submit=_now)  # fmt: skip
    screen.refresh()
    return screen


def test_only_the_options_screen_explores(qapp: QApplication, tmp_path: Path) -> None:
    plain = _screen(tmp_path / "a", [], explore=False)
    assert plain.views.count() == 2
    assert plain.explorer is None
    options = _screen(tmp_path / "b", [], explore=True)
    assert options.views.count() == 3
    assert options.views.tabText(ExperimentScreen.EXPLORE_VIEW) == "Explore"
    assert options.explorer is not None


def test_keeping_writes_the_config_and_opens_its_settings(
    qapp: QApplication, tmp_path: Path
) -> None:
    screen = _screen(tmp_path, ["my-collar"], explore=True)
    assert screen.explorer is not None
    screen.explorer.days.setValue(120)
    screen.explorer.keep_button.click()
    path = tmp_path / "ws" / "configs" / "my-collar.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    assert config["experiment"]["name"] == "my-collar"
    assert config["output"] == {"directory": "../results/my-collar"}
    assert config["parameters"]["position"] == {
        "underlying": 1.0,
        "legs": {"put_1": 1.0, "call_2": -1.0},
    }
    assert screen.model.selected == path
    assert screen.views.currentIndex() == ExperimentScreen.SETTINGS_VIEW
    assert "my-collar" in screen.message.text()


def test_keeping_under_a_taken_name_says_so(qapp: QApplication, tmp_path: Path) -> None:
    screen = _screen(tmp_path, ["twice", "twice"], explore=True)
    assert screen.explorer is not None
    screen.explorer.keep_button.click()
    screen.explorer.keep_button.click()
    assert "already exists" in screen.message.text()
    cancelled = _screen(tmp_path / "c", [], explore=True)  # no name given
    assert cancelled.explorer is not None
    cancelled.explorer.keep_button.click()
    assert list((tmp_path / "c" / "ws" / "configs").glob("*.toml")) == []


def test_the_days_slider_and_a_still_slider(qapp: QApplication, tmp_path: Path) -> None:
    view = _view(tmp_path)
    days = view.days
    row = next(w for w in view.findChildren(QSlider) if w.maximum() == 1095)
    row.setValue(200)
    assert days.value() == 200
    view.spot.setValue(100.4)
    spot = next(w for w in view.findChildren(QSlider) if w.value() == 100 and w.maximum() == 1000
                and w is not view.strike_rows[0].slider and w is not view.strike_rows[1].slider
                and w is not view.strike_rows[2].slider)  # fmt: skip
    spot.setValue(101)
    assert view.spot.value() == 101.0


def test_showing_again_without_a_change_runs_nothing(qapp: QApplication, tmp_path: Path) -> None:
    held = _Held()
    view = _view(tmp_path, held)
    view.show()
    view.debounce.stop()
    view.hide()
    view.show()
    assert not view.debounce.isActive()
    view.greek.setCurrentIndex(view.greek.findData("theta"))  # no result yet: nothing drawn
    assert view.greek_view is None
    assert held.jobs == []


def test_keeping_waits_for_unsaved_edits(qapp: QApplication, tmp_path: Path) -> None:
    screen = _screen(tmp_path, ["never"], explore=True)
    assert screen.explorer is not None
    screen.confirm_discard = lambda: False  # type: ignore[method-assign]
    screen.explorer.keep_button.click()
    assert list((tmp_path / "ws" / "configs").glob("*.toml")) == []
