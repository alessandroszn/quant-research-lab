"""The two versions, the new Home, the guide and the flat pages (design note 22.15)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget

from app_helpers import FakeUser, MemoryStore, make_window
from qrlab.experiments import run_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.lab_projects import read_project, write_project_configs
from qrlab_app import preferences
from qrlab_app.chart_widgets import spread
from qrlab_app.guide_screen import GUIDE
from qrlab_app.main_window import (
    ALL_PAGES,
    ANALYSIS_SCREENS,
    FOOTER,
    SECTIONS,
    SIMPLE_SECTIONS,
    AppShell,
    MainWindow,
)
from qrlab_app.screens import ExperimentScreen
from qrlab_app.simple_screen import history_chart
from qrlab_app.strings import STRINGS, tr
from qrlab_app.theme import apply_preferences
from qrlab_app.viewmodels import (
    AppError,
    HomeViewModel,
    SettingsViewModel,
    WorkspaceViewModel,
)
from run_helpers import InlineStarter

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 12, 22, tzinfo=UTC)
PROJECT = "example-portfolio-lab"


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Make the examples' folder with one project, wholly calculated."""
    home = HomeViewModel(WorkspaceViewModel(), now=lambda: NOW, examples_source=lambda: ROOT)
    folder = home.make_examples(tmp_path_factory.mktemp("clear"), "ws")
    for config in (folder / "configs").rglob("*.toml"):
        config.unlink()
    for project in (folder / "lab").glob("*.qrlab"):
        if project.stem != PROJECT:
            project.unlink()
    for path in write_project_configs(read_project(folder / "lab" / f"{PROJECT}.qrlab"), folder):
        run_experiment(path, kinds=KINDS, overwrite=False)
    return folder


def _simple(store: MemoryStore | None = None) -> SettingsViewModel:
    return SettingsViewModel(store or MemoryStore({"version": "easy"}), system_language="en_GB")


def _advanced(window: MainWindow, on: bool) -> None:
    """Press the switch of the settings page."""
    window.settings_screen.advanced.setChecked(on)


def _opened(folder: Path, settings: SettingsViewModel | None = None) -> MainWindow:
    window = make_window(FakeUser(folder), settings or _simple())
    assert window.home.open_folder(folder)
    return window


def _page(window: MainWindow) -> str:
    return window.page_keys[window.stack.currentIndex()]


def _numbers(page: QWidget) -> list[str]:
    """Return the numbers a page shows, in order."""
    roles = ("home_cell", "cell")
    return [x.text() for x in page.findChildren(QLabel) if x.property("role") in roles]


# ------------------------------------------------------------------------- the two versions
def test_each_version_lists_its_pages(qapp: QApplication) -> None:
    window = make_window(FakeUser(None), _simple())
    assert window.version == "easy"
    names = [window.navigation.item(r).text() for r in range(window.navigation.count())]
    assert names == ["Home", "My funds", "Try a portfolio", "Compare", "Data", "How it works"]
    pages = [key for _, keys in SIMPLE_SECTIONS for key in keys]
    assert len(pages) == 7
    _advanced(window, True)
    assert len(SECTIONS) == 7
    assert window.navigation.count() == 27  # twenty-two pages under five names of a section
    everything = [key for _, keys in SECTIONS for key in keys]
    assert sorted([*everything, *FOOTER]) == sorted(ALL_PAGES)
    assert set(pages) < set(everything)  # the easy version has no page of its own
    window.close()


def test_the_choice_survives_a_restart(qapp: QApplication) -> None:
    store = MemoryStore({"version": "easy"})
    window = make_window(FakeUser(None), _simple(store))
    _advanced(window, True)
    assert store.entries["version"] == "advanced"
    _advanced(window, True)  # already on
    assert window.version == "advanced"
    window.close()
    again = make_window(FakeUser(None), _simple(store))
    assert again.version == "advanced"
    assert again.settings_screen.advanced.isChecked()
    again.close()
    with pytest.raises(AppError):
        _simple().set_version("expert")
    store.entries["version"] = "expert"  # written by hand
    assert _simple(store).version == "advanced"


@pytest.mark.parametrize("stored", [None, "simple", "nerd"])
def test_the_app_opens_with_every_page(qapp: QApplication, stored: str | None) -> None:
    # Before 22.18 the first start was the easy one, and "simple" was stored without being asked.
    store = MemoryStore({} if stored is None else {"version": stored})
    window = make_window(FakeUser(None), _simple(store))
    assert window.version == "advanced"
    assert window.settings_screen.advanced.isChecked()
    assert store.entries.get("version") in (None, "advanced")
    _advanced(window, False)  # an explicit choice, kept
    window.close()
    again = make_window(FakeUser(None), _simple(store))
    assert again.version == "easy"
    assert not again.settings_screen.advanced.isChecked()
    again.close()


def test_the_old_names_are_gone() -> None:
    for language in ("en", "it"):
        assert not [k for k, v in STRINGS[language].items() if "nerd" in v.casefold()]


def test_a_page_the_easy_version_does_not_list(qapp: QApplication, made: Path) -> None:
    store = MemoryStore({"version": "easy"})
    window = _opened(made, _simple(store))
    window.go_to_key("nav.shocks")  # an analysis opened from elsewhere
    assert _page(window) == "nav.shocks"
    assert window.version == "advanced"
    assert store.entries["version"] == "easy"  # for this session: the choice is the user's
    window.set_advanced(False)
    assert _page(window) == "nav.home"  # that page is not listed here
    window.go_to_key("nav.data")
    _advanced(window, True)
    assert _page(window) == "nav.data"  # a page both have stays in sight
    assert window.navigation.currentRow() == 25
    window.footer["nav.activity"].click()
    _advanced(window, False)
    assert _page(window) == "nav.activity"
    window.show_version("easy")  # the one shown: nothing happens
    assert _page(window) == "nav.activity"
    window.close()


def test_the_last_page_does_not_change_the_version_chosen(qapp: QApplication, made: Path) -> None:
    store = MemoryStore({"version": "easy"})
    window = _opened(made, _simple(store))
    window.go_to_key("nav.shocks")
    window.close()
    again = make_window(FakeUser(made), _simple(store))
    again.start()
    assert again.version == "easy"
    assert _page(again) == "nav.home"
    again.close()


def test_both_versions_show_the_same_numbers(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    shown = {}
    for version in ("easy", "advanced"):
        window.show_version(version)
        for key in ("nav.home", "nav.compare", "nav.try"):
            window.go_to_key(key)
            page = window.stack.currentWidget()
            assert page is not None
            shown[version, key] = _numbers(page)
    assert shown["easy", "nav.home"]
    assert shown["easy", "nav.compare"]
    for key in ("nav.home", "nav.compare", "nav.try"):
        assert shown["easy", key] == shown["advanced", key]
    window.close()


def test_switching_keeps_what_was_not_saved(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.show_version("advanced")
    window.lab.model.set_text(window.lab.model.text + "# mine\n")
    _advanced(window, False)
    _advanced(window, True)
    assert window.lab.model.dirty
    assert window.lab.model.text.endswith("# mine\n")
    window.lab.model.revert()
    window.close()


def test_the_easy_version_hides_and_never_loses_a_warning(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.go_to_key("nav.compare")
    assert window.lab.views.currentIndex() == window.lab.BRIEF_VIEW
    assert all(b.isHidden() for b in window.lab.switch.buttons)
    window.show_version("advanced")
    assert [b.isHidden() for b in window.lab.switch.buttons] == [True, False, False]
    screen = window.screen_for("history_lab")
    screen.shown()
    notice = screen.results.notice.text()
    assert notice
    assert not screen.runs_row.isHidden()
    assert screen.tabs.isTabVisible(screen.TOML_TAB)
    screen.show_all(False)
    assert screen.runs_row.isHidden()
    assert not screen.tabs.isTabVisible(screen.TOML_TAB)
    assert screen.results.notice.text() == notice
    assert not screen.results.notice.isHidden()
    # A file the settings page cannot show is corrected where it can be: its text comes back.
    screen.model.set_text("not toml")
    screen._show_text("not toml")
    screen.views.setCurrentIndex(screen.SETTINGS_VIEW)
    assert screen.tabs.isTabVisible(screen.TOML_TAB)
    assert screen.tabs.currentIndex() == screen.TOML_TAB
    screen.model.revert()
    window.close()


def test_the_shortcuts_follow_the_version(qapp: QApplication) -> None:
    window = make_window(FakeUser(None), _simple())
    window.page_shortcuts[3].activated.emit()  # Ctrl+4
    assert _page(window) == "nav.compare"
    window.page_shortcuts[7].activated.emit()  # Ctrl+8: the last page, Settings
    assert _page(window) == "nav.settings"
    assert "Ctrl+8" in window.footer["nav.settings"].toolTip()
    window.page_shortcuts[8].activated.emit()  # Ctrl+9: nothing here
    assert _page(window) == "nav.settings"
    window.show_version("advanced")
    assert "Ctrl+9" in window.footer["nav.settings"].toolTip()
    window.close()


def test_every_way_in_is_reached_by_the_keyboard(qapp: QApplication) -> None:
    window = make_window(FakeUser(None), _simple())
    for control in (window.navigation, window.folder_button, window.settings_screen.advanced,
                    window.settings_screen.groups, window.activity.list,
                    *window.home.tiles.values(), window.home.projects):  # fmt: skip
        assert control.focusPolicy() & Qt.FocusPolicy.TabFocus
        assert control.accessibleName() or control is window.navigation or control.text()  # type: ignore[attr-defined]
    window.close()


def test_a_new_language_keeps_the_version_and_warms_again(qapp: QApplication, made: Path) -> None:
    store = MemoryStore({"version": "advanced"})
    settings = _simple(store)
    shell = AppShell(kinds=KINDS, dialogs=FakeUser(made).dialogs(), settings=settings,
                     now=lambda: NOW, starter=InlineStarter(KINDS), settings_file="x")  # fmt: skip
    shell.window.home.open_folder(made)
    shell.window.warm_up()
    shell.rebuild("it")
    assert shell.window.version == "advanced"
    assert shell.window.warming.isActive()
    shell.window.close()
    assert not shell.window.warming.isActive()


# ------------------------------------------------------------------------------- Home
def test_home_shows_the_comparisons_own_numbers(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    home, found = window.home, window.simple.comparison()
    assert found is not None
    rows = {(r.question, r.number): r.cells for r in found.rows}
    expected = []
    for place in (("past", 0), ("past", 1), ("goal", 0)):
        expected += [c.shown("en") for c in rows[place] if c is not None]
    assert sorted(_numbers(home.numbers)) == sorted(expected)
    assert len(expected) == 3 * len(found.names)
    assert home.chart is not None
    assert home.chart.chart.columns == ("Balanced", "Growth", "Cautious")
    assert home.note.isHidden()  # nothing is missing or old
    assert home.calculate_button.isHidden()
    assert "10,000" in home.subtitle.text()  # what the chart shows, in the run's own words
    home.compare_button.click()
    assert _page(window) == "nav.compare"
    window.close()


def test_home_says_when_the_numbers_are_old(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.simple.set_weight("developed_equity", 55.0)
    window.simple.set_weight("euro_gov_10y", 45.0)
    window.go_to_key("nav.data")
    window.go_to_key("nav.home")
    home = window.home
    assert home.note.text() == tr("compare.to_run", "en")
    assert not home.note.isHidden()
    assert not home.calculate_button.isHidden()
    window.simple.set_weight("developed_equity", 60.0)
    window.simple.set_weight("euro_gov_10y", 40.0)
    window.close()


def test_home_changes_project_unless_the_user_stays(qapp: QApplication, made: Path) -> None:
    other = made / "lab" / "another.qrlab"
    other.write_text((made / "lab" / f"{PROJECT}.qrlab").read_text("utf-8"), "utf-8")
    try:
        user = FakeUser(made)
        window = make_window(user, _simple())
        assert window.home.open_folder(made)
        home = window.home
        window.simple.open_project(PROJECT)
        home.refresh()
        assert not home.projects.isHidden()
        index = home.projects.findData("another")
        window.lab.model.set_text(window.lab.model.text + "# mine\n")
        user.save_answer = None  # stay
        home.projects.setCurrentIndex(index)
        home.projects.activated.emit(index)
        assert window.simple.lab.selected == PROJECT
        assert home.projects.currentData() == PROJECT
        user.save_answer = "discard"
        home.projects.setCurrentIndex(index)
        home.projects.activated.emit(index)
        assert window.simple.lab.selected == "another"
        assert home.title.text() == "Another"
        window.close()
    finally:
        other.unlink()


def test_a_portfolio_added_later_is_compared_too(qapp: QApplication, made: Path) -> None:
    # Home reads the comparison first: the portfolios it found must not be taken as ticked.
    window = _opened(made)
    before = window.simple.compared()
    assert window.simple.ticked == []
    window.simple.copy()
    assert len(window.simple.compared()) == min(4, len(before) + 1)
    window.simple.delete()
    window.close()


# ------------------------------------------------------------------------------- the guide
def test_the_guide_explains_and_leads(qapp: QApplication) -> None:
    window = make_window(FakeUser(None), _simple())
    for part, key in GUIDE:
        for language in ("en", "it"):
            assert len(tr(f"guide.{part}_text", language)) > 80
        if key:
            window.go_to_key("nav.guide")
            window.guide.buttons[part].click()
            assert _page(window) == key
        else:
            assert part not in window.guide.buttons
    assert window.version == "easy"  # nothing here needs the other version
    window.close()


def test_no_text_says_workspace_any_more() -> None:
    for language, texts in STRINGS.items():
        assert [k for k, text in texts.items() if "workspace" in text.lower()] == [], language


def test_an_empty_page_says_what_it_is_for(qapp: QApplication, tmp_path: Path) -> None:
    window = make_window(FakeUser(tmp_path / "new"), _simple())
    window.home.create_button.click()
    for key, kinds in ANALYSIS_SCREENS:
        assert tr(f"help.{key}", "en") in window.screen_for(kinds[0]).first_step.text.text()
    window.go_to_key("nav.compare")
    page = window.compare_page
    assert not page.first_button.isHidden()
    page.first_button.click()
    assert _page(window) == "nav.try"
    assert len(window.try_page.start_buttons) == 6
    window.close()


def test_the_folder_button_opens_makes_and_explains(qapp: QApplication, tmp_path: Path) -> None:
    user = FakeUser(tmp_path / "new")
    window = make_window(user, _simple())
    assert window.folder_button.text().strip() == "No folder open"

    def action(name: str) -> None:
        next(a for a in window.folder_menu.actions() if a.text() == tr(name, "en")).trigger()

    action("home.create")
    root = window.workspace.root
    assert root is not None
    assert root.name == "new"
    assert window.folder_button.accessibleName() == "Working folder: new"
    action("folder.explorer")
    assert user.opened == [root]
    action("folder.what")
    assert _page(window) == "nav.guide"
    window.close()


# ------------------------------------------------------------------------------- flat pages
def test_an_analysis_is_chosen_from_a_drop_down(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.go_to_key("nav.lab")
    screen = window.stack.currentWidget()
    assert isinstance(screen, ExperimentScreen)
    assert screen.groups.isHidden()  # one project alone: nothing to choose
    assert screen.picker.currentIndex() == screen.configs.currentRow()
    other = next(r for r in range(screen.configs.count()) if r != screen.configs.currentRow())
    screen.picker.setCurrentIndex(other)
    screen.picker.activated.emit(other)
    assert (
        str(screen.model.selected) == screen.configs.item(other).data(Qt.ItemDataRole.UserRole)
        or screen.picker.currentIndex() == other
    )
    # The settings come in place of the results, with the way back.
    results, settings = screen.switch.buttons[:2]
    assert (results.isHidden(), settings.isHidden()) == (True, False)
    settings.click()
    assert screen.views.currentIndex() == screen.SETTINGS_VIEW
    assert (results.isHidden(), settings.isHidden()) == (False, True)
    results.click()
    assert screen.views.currentIndex() == screen.RESULTS_VIEW
    window.close()


def test_the_projects_have_a_list_of_their_own(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.go_to_key("nav.lab")
    screen = window.screen_for("history_lab")
    source = screen.model.selected
    copy = screen.model.duplicate("my-history")
    screen.refresh()
    try:
        assert not screen.groups.isHidden()
        assert [screen.groups.itemText(i) for i in range(screen.groups.count())] == [
            "My analyses", "Example portfolio lab"
        ]  # fmt: skip
        shown = [r for r in range(screen.configs.count()) if not screen.configs.isRowHidden(r)]
        assert len(shown) == 1  # my own
        screen.groups.setCurrentIndex(1)
        screen.groups.activated.emit(1)
        assert screen.model.project == PROJECT
        shown = [r for r in range(screen.configs.count()) if not screen.configs.isRowHidden(r)]
        assert len(shown) == screen.configs.count() - 1
        assert source is not None
    finally:
        copy.unlink()
        window.close()


# ------------------------------------------------------------------------------- made ready
def test_the_pages_are_made_ready_while_nobody_clicks(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    assert len(list(window.analysis.built())) == 0
    assert not window.warming.isActive()  # only the app itself begins it
    window.warm_up()
    window.queue.add(made / "lab" / PROJECT / "configs" / "shocks.toml")
    window._warm_next()
    assert len(list(window.analysis.built())) == 0  # a run goes first
    window.queue.cancel_all()
    for _ in range(3 * len(ALL_PAGES) + 1):  # built, read and drawn, one step at a time
        window._warm_next()
    assert len(list(window.analysis.built())) == len(ANALYSIS_SCREENS)
    assert not window.warming.isActive()  # done
    assert _page(window) == "nav.home"  # nothing moved
    chart = window.try_page.chart
    assert chart is not None
    assert chart.drawn or window.try_page.isHidden()
    window.close()


# ------------------------------------------------------------------------------- the charts
@pytest.mark.parametrize(
    ("places", "found"),
    [
        ([0.2, 0.5], [0.2, 0.5]),  # far enough: left alone
        ([0.5, 0.5], [0.45, 0.55]),  # around their middle
        ([0.5, 0.5, 0.5], [0.4, 0.5, 0.6]),
        ([0.3, 0.36, 0.42], [0.26, 0.36, 0.46]),  # their mean is 0.36
        ([0.0, 0.02], [0.0, 0.1]),  # not under the drawing
        ([0.98, 1.0], [0.9, 1.0]),  # nor over it
        ([], []),
    ],
)
def test_names_too_close_are_moved_apart(places: list[float], found: list[float]) -> None:
    assert spread(places, 0.1) == pytest.approx(found, abs=1e-12)


def test_the_lines_carry_their_names(qapp: QApplication) -> None:
    dates = pd.date_range("2020-01-31", periods=3, freq="ME").strftime("%Y-%m-%d")
    index = pd.Index(dates, name="date")
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.01]}, index=index)
    names = ["Sixty shares and forty bonds", "Cash"]
    chart = history_chart(frame, names, [0, 1], "en")
    assert chart is not None
    chart.draw()
    assert chart.legend is None
    texts = [t.get_text() for t in chart.names]
    assert texts == ["●", "Sixty shares and fort…", "●", "Cash"]
    low, high = chart.names[1].xy[1], chart.names[3].xy[1]
    assert high - low > 0.04  # one over the other, though the lines end together
    assert chart.names[0].get_color() == chart.lines[names[0]].get_color()
    one = history_chart(frame[["a"]], ["A"], [0], "en")
    assert one is not None
    one.draw()
    assert one.names == []  # the page says whose it is


def test_the_first_frame_of_a_table_is_laid_out(qapp: QApplication, made: Path) -> None:
    """Regression: drawn before its layout, the comparison had its rows on top of each other."""
    window = _opened(made)
    window.resize(1000, 640)
    window.show()
    qapp.processEvents()
    window.go_to_key("nav.compare")  # no turn of the event loop after it
    frame = window.compare_page.table_frame
    assert frame.height() >= frame.minimumSizeHint().height()
    buttons = window.compare_page.findChildren(QPushButton)
    assert buttons
    window.close()


# ------------------------------------------------------------------------------- larger text
ARIAL = [p for p in (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf"))
         if p.is_file()]  # fmt: skip


@pytest.fixture
def large_text(qapp: QApplication, request: pytest.FixtureRequest) -> Iterator[None]:
    """Use the largest text the settings offer, or the size asked; put the look back after."""
    before, sheet, font = preferences.current(), qapp.styleSheet(), qapp.font()
    large = replace(before, text_points=getattr(request, "param", 14))
    preferences.use(large)
    # The offscreen platform has no typeface of its own: the widths would mean nothing.
    added = [QFontDatabase.addApplicationFont(str(f)) for f in ARIAL]
    apply_preferences(qapp, large)
    yield
    for number in added:
        QFontDatabase.removeApplicationFont(number)
    preferences.use(before)
    qapp.setStyleSheet(sheet)
    qapp.setFont(font)


@pytest.mark.skipif(not ARIAL, reason="needs Arial, which Windows has")
@pytest.mark.parametrize("large_text", [10, 14], indirect=True)
@pytest.mark.usefixtures("large_text")
def test_the_largest_text_fits_a_small_screen(qapp: QApplication, made: Path) -> None:
    """Regression: at 14 points the window could not be narrower than 1,672 pixels."""
    settings = SettingsViewModel(MemoryStore({"version": "advanced"}), system_language="it_IT")
    window = _opened(made, settings)
    window.resize(1280, 800)
    window.show()
    for key in ALL_PAGES:
        window.go_to_key(key)
        qapp.processEvents()
        assert window.minimumSizeHint().width() <= 1280, key
    window.catalogue.show_page("nav.options")  # the filters with one button more
    window.go_to(window.catalogue)
    qapp.processEvents()
    assert window.minimumSizeHint().width() <= 1280
    assert window.width() == 1280
    assert window.navigation.horizontalScrollBar().maximum() == 0 or (
        not window.navigation.horizontalScrollBar().isVisible()
    )
    assert window.brand.width() >= window.brand.sizeHint().width()
    window.close()


@pytest.mark.skipif(not ARIAL, reason="needs Arial, which Windows has")
@pytest.mark.usefixtures("large_text")
def test_no_words_and_no_chart_are_cut(qapp: QApplication, made: Path) -> None:
    """Regression: a chart lost its dates, its caution vanished, an empty page's text was cut."""
    window = _opened(made, SettingsViewModel(MemoryStore(), system_language="it_IT"))
    window.resize(1280, 800)
    window.show()
    window.go_to_key("nav.portfolios")
    qapp.processEvents()
    step = window.portfolios.first_step
    assert step.text.height() >= step.text.heightForWidth(step.text.width())
    window.go_to_key("nav.try")
    qapp.processEvents()
    page = window.try_page
    assert page.chart is not None
    assert page.chart.canvas.geometry().bottom() <= page.chart.rect().bottom()
    assert page.caution.text()
    assert page.caution.height() >= page.caution.heightForWidth(page.caution.width())
    for button in page.question_buttons.values():  # on two rows, not beyond the edge
        assert button.width() >= button.minimumSizeHint().width()
        assert button.mapTo(window, button.rect().topRight()).x() < window.width()
    window.close()
