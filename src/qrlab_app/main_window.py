"""The main window (a navigation list and one page per screen) and the shell that owns it."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import NamedTuple

from PySide6.QtCore import QByteArray, QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QSizePolicy,
    QStackedWidget,
    QStatusBar,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments import load_config
from qrlab.experiments.catalogue import CatalogueItem
from qrlab.experiments.downloads import Fetcher, web_fetcher
from qrlab.experiments.lab_projects import lab_workspace
from qrlab.experiments.registry import ExperimentKind
from qrlab.experiments.workspace import ConfigEntry, RunEntry, list_configs
from qrlab_app import preferences
from qrlab_app.catalogue import CatalogueViewModel, Entry
from qrlab_app.catalogue_screen import CatalogueScreen
from qrlab_app.catalogue_texts import card
from qrlab_app.controls import SideList, settle_layout
from qrlab_app.display import date_text
from qrlab_app.examples import examples_source
from qrlab_app.help import help_markdown, methodology_folder
from qrlab_app.help_widgets import HelpView
from qrlab_app.lab import LabViewModel
from qrlab_app.lab_screen import LabScreen
from qrlab_app.notify import Notifier
from qrlab_app.pages import LazyPages, workspace_stamp
from qrlab_app.portfolio import PortfolioViewModel
from qrlab_app.portfolio_screen import PortfolioScreen
from qrlab_app.runs import DONE, FAILED, ProcessStarter, QueueEntry, RunQueue, RunStarter
from qrlab_app.screens import (
    ActivityScreen,
    DataScreen,
    ExperimentScreen,
    GuideScreen,
    HomeScreen,
    SettingsScreen,
)
from qrlab_app.simple import SimpleViewModel
from qrlab_app.simple_screen import CompareScreen, TryScreen
from qrlab_app.simple_widgets import Calculator
from qrlab_app.starting_words import starting_line
from qrlab_app.strings import tr
from qrlab_app.theme import ICON, apply_preferences, current_palette, icon
from qrlab_app.viewmodels import (
    AppError,
    DataViewModel,
    ExperimentViewModel,
    HistoryViewModel,
    HomeViewModel,
    SettingsViewModel,
    WorkspaceViewModel,
)
from qrlab_app.widgets import Dialogs

__all__ = [
    "ANALYSIS_SCREENS",
    "ICON",
    "NAVIGATION",
    "NAV_ICONS",
    "PAGE_SHORTCUTS",
    "QUEUE_TICK_MS",
    "SIMPLE_SECTIONS",
    "AppShell",
    "MainWindow",
    "NavigationRow",
    "navigation_rows",
]

QUEUE_TICK_MS = 200
"""How often the window checks the running run and starts the next one."""

PAGE_SHORTCUTS = 9
"""Ctrl+1 onwards open the sections of the version shown, then Activity and Settings (22.15)."""

WARM_MS = 120
"""The pause between two pages made ready while nobody uses the app (design note 22.15, F)."""

ANALYSIS_SCREENS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nav.portfolio", ("portfolio_report",)),
    ("nav.risk", ("risk_report", "scenario_analysis")),  # one screen since 14.6b (R1)
    ("nav.projections", ("projection",)),
    ("nav.assets", ("asset_history",)),  # the Portfolio Lab's first piece (14.1)
    ("nav.economy", ("economy",)),  # houses, debts, stress, commodities (22.22)
    ("nav.lab", ("history_lab",)),  # the history lab (14.2)
    ("nav.future", ("future_lab",)),  # the future lab (14.3)
    ("nav.check", ("model_check", "model_check_panel")),  # how far to trust the models (14.4)
    ("nav.shocks", ("shock_lab",)),  # what-if shocks (14.5a)
    ("nav.construction", ("construction_lab",)),  # risk and construction (14.5b)
    ("nav.explain", ("explain_lab", "explain_portfolio")),  # factors, attribution, luck (22.19)
    ("nav.optimiser", ("optimisation",)),
    # option pricing (17.1), surfaces (17.5), hedging (17.7a)
    ("nav.options", ("options_lab", "option_pricing", "vol_surface", "hedging_lab")),
    # premia by country (22.22), across portfolios (13.2b), of characteristics (19.3b)
    ("nav.premia", ("factor_premia", "fama_macbeth", "fama_macbeth_characteristics")),
    (
        "nav.backtests",
        (
            "backtest_lab",  # several strategies, validated (22.10b)
            "backtest",
            "study_volatility_managed",
            "study_one_over_n",
            "study_factor_zoo",
            "study_rebalancing",
            "study_protection",
        ),
    ),
)
"""Navigation key -> experiment kinds shown on that screen."""

SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nav.home", ("nav.home",)),
    ("nav.catalogue", ("nav.catalogue",)),  # every analysis, to try (22.18, C)
    ("nav.section.mine", ("nav.portfolios", "nav.portfolio", "nav.risk", "nav.projections")),
    ("nav.section.try", ("nav.try", "nav.compare")),
    (
        "nav.section.time",
        ("nav.assets", "nav.economy", "nav.lab", "nav.future", "nav.check", "nav.shocks"),
    ),
    (
        "nav.section.build",
        (
            "nav.construction",
            "nav.optimiser",
            "nav.options",
            "nav.premia",
            "nav.explain",
            "nav.backtests",
        ),
    ),
    ("nav.section.program", ("nav.data", "nav.guide")),
)
"""The side bar's sections -> their pages, all in sight (design note 22.18, B)."""

SIMPLE_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nav.home", ("nav.home",)),
    ("nav.section.mine", ("nav.portfolios", "nav.portfolio")),
    ("nav.try", ("nav.try",)),
    ("nav.compare", ("nav.compare",)),
    ("nav.data", ("nav.data",)),
    ("nav.guide", ("nav.guide",)),
)
"""The sections of the easy version, a line each: some of the same pages (note 22.15, B)."""

FOOTER: tuple[str, ...] = ("nav.activity", "nav.settings")
"""The pages under the sections, at the bottom of the side bar."""

NAVIGATION: tuple[tuple[str, tuple[str, ...]], ...] = (*SECTIONS, ("nav.footer", FOOTER))
"""Every page, in the side bar's order: the sections, then the footer."""


class NavigationRow(NamedTuple):
    """A line of the side bar: a section's name (no pages), a page, or a section to open."""

    key: str
    section: int
    pages: tuple[str, ...]


def navigation_rows(
    sections: Sequence[tuple[str, tuple[str, ...]]], *, every_page: bool
) -> tuple[NavigationRow, ...]:
    """Return the side bar's lines: every page under its section's name, or a line a section."""
    rows: list[NavigationRow] = []
    for number, (section, keys) in enumerate(sections):
        if not every_page or len(keys) == 1:
            rows.append(NavigationRow(section, number, keys))
            continue
        rows.append(NavigationRow(section, number, ()))
        rows.extend(NavigationRow(key, number, (key,)) for key in keys)
    return tuple(rows)


SECTION_ICONS: dict[str, str] = {
    "nav.home": "home",
    "nav.catalogue": "search",
    "nav.section.mine": "briefcase",
    "nav.section.try": "adjustments",
    "nav.section.time": "history",
    "nav.section.build": "microscope",
    "nav.try": "adjustments",
    "nav.compare": "chart-line",
    "nav.data": "database",
    "nav.guide": "info-circle",
}
"""Section -> its Tabler icon (``resources/icons``)."""

NAV_ICONS: dict[str, str] = {
    "nav.try": "adjustments",
    "nav.compare": "flask",
    "nav.home": "home",
    "nav.catalogue": "search",
    "nav.portfolios": "briefcase",
    "nav.portfolio": "file-analytics",
    "nav.risk": "alert-triangle",
    "nav.projections": "trending-up",
    "nav.assets": "stack-2",
    "nav.economy": "building-bank",
    "nav.lab": "history",
    "nav.future": "chart-line",
    "nav.check": "shield-check",
    "nav.shocks": "bolt",
    "nav.construction": "adjustments",
    "nav.optimiser": "chart-dots",
    "nav.options": "payoff",
    "nav.premia": "chart-dots",
    "nav.explain": "zoom-in",
    "nav.backtests": "microscope",
    "nav.data": "database",
    "nav.guide": "info-circle",
    "nav.activity": "activity",
    "nav.settings": "settings",
}
"""Page -> its Tabler icon (``resources/icons``)."""


ALL_PAGES: tuple[str, ...] = tuple(key for _, keys in NAVIGATION for key in keys)
_RENAMED = {"nav.lab_project": "nav.compare"}  # a page saved by an earlier version
MESSAGE_MS = 12_000  # how long a message stays in the status bar


def _in_report_folder(dialogs: Dialogs, settings: SettingsViewModel) -> Dialogs:
    """Return dialogs whose report export starts in the folder chosen in the settings."""
    ask = dialogs.pick_save_file

    def pick_save_file(title: str, name: str) -> Path | None:
        folder = settings.preferences().report_folder
        return ask(title, str(Path(folder) / name) if folder else name)

    return replace(dialogs, pick_save_file=pick_save_file)


def _config_behind(run: RunEntry, entries: Sequence[ConfigEntry]) -> Path | None:
    """Return the settings file of a run: the one with its name that writes to its folder.

    The settings of one study share a name (22.18). One moved or edited since is found by name.
    """
    named = [e.path for e in entries if e.name == run.name]
    for path in named:
        try:
            if load_config(path).output_dir == run.output_dir.resolve():
                return path
        except (ValueError, OSError):  # being edited: its name still leads to it
            continue
    return next(iter(named), None)


class MainWindow(QMainWindow):
    """Navigation plus the stacked screens, in one language; every screen shares one workspace.

    Parameters
    ----------
    kinds
        The experiment kinds (``qrlab.experiments.kinds.KINDS``).
    dialogs
        Everything that asks the user something.
    settings
        Language, recent workspaces and window geometry.
    now
        Clock for the age of raw files (timezone-aware).
    starter
        Starts each run (in its own process in the app, design note 12.2b).
    workspace
        The workspace shared with an earlier window (language change); a new one by default.
    settings_file
        Where the settings are saved, shown on the Settings screen.
    on_language
        Called with a new language after the window agreed to leave; it rebuilds the window.
    notify
        Shows a notification when a run ends while the window is in the background (design
        note 14.6b, R11); none without it.
    fetcher
        Downloads the datasets qrlab fetches by itself (design note 14.6b, R7b); a fake in tests.
    """

    def __init__(
        self,
        *,
        kinds: Mapping[str, ExperimentKind],
        dialogs: Dialogs,
        settings: SettingsViewModel,
        now: Callable[[], datetime],
        starter: RunStarter,
        workspace: WorkspaceViewModel | None = None,
        settings_file: str = "",
        on_language: Callable[[str], None] | None = None,
        notify: Notifier | None = None,
        fetcher: Callable[[], Fetcher] = web_fetcher,
        on_look: Callable[[], None] | None = None,
    ) -> None:
        """Build every screen; nothing is loaded until a workspace is opened."""
        super().__init__()
        self.language = language = settings.language
        dialogs = _in_report_folder(dialogs, settings)
        self.dialogs = dialogs
        self.on_look = on_look
        self.settings = settings
        self.notify = notify
        self.last_screen = settings.last_screen  # read before Home is shown and remembered
        self.on_language = on_language
        self.workspace = workspace if workspace is not None else WorkspaceViewModel()
        self.starter = starter
        self.queue = RunQueue(starter, limit=settings.preferences().parallel_runs)
        self._shown_seconds = -1
        screens = {kind: key for key, kinds in ANALYSIS_SCREENS for kind in kinds}
        lab = LabViewModel(
            self.workspace, examples_source=examples_source, now=now, fetcher=fetcher
        )
        # Home and the quick pages work on the Lab's project (design notes 22.9 and 22.15).
        self.simple = SimpleViewModel(lab)
        self.calculator = Calculator(self.simple, self.queue, self.tick, language)
        self.home = HomeScreen(
            self.workspace,
            settings,
            dialogs,
            language,
            can_leave=lambda: self.confirm_leave(None),
            on_change=self.workspace_opened,
            home=HomeViewModel(self.workspace, now=now, examples_source=examples_source),
            simple=self.simple,
            calculator=self.calculator,
            go_to_key=self.go_to_key,
            ask=self.ask,
            show_project=self._switch_project,
            run_examples=self.run_examples,
        )
        self.portfolios = PortfolioScreen(
            PortfolioViewModel(
                self.workspace, kinds=kinds, now=now, examples_source=examples_source
            ),
            dialogs,
            language,
            on_report=self.open_report,
            currency=lambda: str(self.settings.starting_values().get("currency", "EUR")),
        )
        # Built at their first visit: thirteen of them took half a second (design note 22.13).
        self.kinds = kinds
        self.now = now
        self._drawn_pages: dict[int, tuple[object, ...]] = {}  # index -> the stamp drawn
        self.analysis = LazyPages(len(ANALYSIS_SCREENS), self._build_analysis)
        self.try_page = TryScreen(self.simple, self.calculator, dialogs, language)
        # One page to compare: in brief, every analysis, the project (design note 22.13, C2).
        self.compare_page = CompareScreen(self.simple, self.calculator, dialogs, language)
        self.compare_page.go_to_try = lambda: self.go_to(self.try_page)
        self.lab = LabScreen(lab, dialogs, language, self.queue, self.tick, self.compare_page)
        self.calculator.finished.connect(self._calculated)
        self.data = DataScreen(
            DataViewModel(self.workspace, now=now, fetcher=fetcher), dialogs, language
        )
        self.activity = ActivityScreen(
            self.queue, HistoryViewModel(self.workspace), dialogs, language, self.tick, now=now
        )
        self.activity.screens = screens
        self.activity.show_run = self.open_run
        self.activity.config_of = self.config_of
        self.activity.go_to_analyses = self._choose_analysis
        self.catalogue = CatalogueScreen(
            CatalogueViewModel(
                self.workspace, examples_source=examples_source, screens=ANALYSIS_SCREENS, now=now
            ),
            language,
        )
        self.catalogue.on_try = self.try_analysis
        self.catalogue.on_own = partial(self.go_to_key, "nav.portfolios")
        self.catalogue.on_data = self._want_data
        self.catalogue.on_empty = self._new_empty
        self.guide = GuideScreen(language, self.go_to_key)
        self.settings_screen = SettingsScreen(
            settings,
            self.workspace,
            language,
            open_other=self._open_other,
            settings_file=settings_file,
            on_language=self.change_language,
            on_recent_change=self._fill_folder_menu,
            on_look=self.change_look,
            on_runs=self.set_runs,
            on_ready=self.set_ready,
            pick_folder=dialogs.pick_folder,
            on_advanced=self.set_advanced,
            confirm=dialogs.confirm,
        )
        by_key: dict[str, tuple[QWidget, Callable[[], None]]] = {
            "nav.home": (self.home, self.home.refresh),
            "nav.portfolios": (self.portfolios, self.portfolios.refresh),
            **{
                key: (QWidget(), partial(self._refresh_analysis, position))
                for position, (key, _) in enumerate(ANALYSIS_SCREENS)
            },
            "nav.data": (self.data, self.data.refresh),
            "nav.guide": (self.guide, lambda: None),
            "nav.catalogue": (self.catalogue, self.catalogue.refresh),
            "nav.activity": (self.activity, self.activity.refresh),
            "nav.settings": (self.settings_screen, self.settings_screen.refresh),
            "nav.try": (self.try_page, self.try_page.refresh),
            "nav.compare": (self.lab, self.lab.shown),
        }
        self.navigation = SideList()
        self.navigation.setObjectName("navigation")
        self.navigation.setIconSize(QSize(18, 18))
        self.navigation.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.stack = QStackedWidget()
        self.page_keys: list[str] = []  # stack index -> navigation key
        self._refreshers: list[Callable[[], None]] = []  # stack index -> its refresh
        for key in ALL_PAGES:
            page, refresh = by_key.pop(key)
            self.stack.addWidget(page)
            self.page_keys.append(key)
            self._refreshers.append(refresh)
        assert not by_key, f"pages missing from NAVIGATION: {sorted(by_key)}"
        self.navigation.currentRowChanged.connect(self._row_clicked)
        self._closed: set[int] = set()  # the sections the user folded
        self._opened: int | None = None  # the one opened beside the current one in a low window
        self.navigation.resized.connect(self._fold_sections)
        self.navigation.heading_clicked.connect(self._heading_clicked)
        # The easy version's section of two pages shows them as tabs over the page (22.12, A).
        self.tabs = QTabBar()
        self.tabs.setObjectName("section_tabs")
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.currentChanged.connect(self._tab_clicked)
        self.version = settings.version  # what the side bar shows: the easy one, or all
        self._last_page: dict[int, int] = {}  # section -> the stack index shown there last
        self._drawn_section: int | None = None
        # Activity and Settings at the bottom of the side bar.
        self.footer: dict[str, QToolButton] = {}
        footer_group = QButtonGroup(self)
        footer_group.setExclusive(False)
        side = QWidget()
        # As wide as its words need: 230 pixels at 10 points, more for a larger text.
        side.setFixedWidth(230 + 14 * max(0, preferences.current().text_points - 10))
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 10)
        self.brand = QLabel("Quant Research Lab")  # the app's name above the list (22.11)
        self.brand.setProperty("role", "brand")
        side_layout.addWidget(self.brand)
        # The working folder: which one is open, and everything done with it (22.15, D).
        self.folder_button = QToolButton()
        self.folder_button.setObjectName("folder_button")
        self.folder_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.folder_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.folder_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.folder_menu = QMenu(self.folder_button)
        self.folder_button.setMenu(self.folder_menu)
        side_layout.addWidget(self.folder_button)
        side_layout.addSpacing(8)
        side_layout.addWidget(self.navigation, 1)
        colour = current_palette(QApplication.instance()).text_secondary  # type: ignore[arg-type]
        self.folder_button.setIcon(icon("folder", colour))
        for key in FOOTER:
            button = QToolButton()
            button.setObjectName("footer_button")
            button.setText(f"  {tr(key, language)}")  # room between the icon and the name
            button.setAccessibleName(tr(key, language))
            button.setIcon(icon(NAV_ICONS[key], colour))
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setCheckable(True)
            button.setAutoRaise(True)
            button.clicked.connect(partial(self.go_to_key, key))
            footer_group.addButton(button)
            side_layout.addWidget(button)
            self.footer[key] = button
        self.page_title = QLabel()
        self.page_title.setProperty("role", "title")
        # Help on every screen: "?" next to the title, or F1 (design note 14.6b, R11).
        self.help_view: HelpView | None = None
        self.help_button = QToolButton()
        self.help_button.setText("?")
        self.help_button.setAccessibleName(tr("help.button", language))
        self.help_button.setToolTip(tr("help.button", language))
        self.help_button.clicked.connect(self.show_help)
        self.help_shortcut = QShortcut(QKeySequence("F1"), self)
        self.help_shortcut.activated.connect(self.show_help)
        self.page_question = QLabel()
        self.page_question.setProperty("role", "subtitle")
        self.page_question.setWordWrap(True)
        self.refresh_shortcut = QShortcut(QKeySequence.StandardKey.Refresh, self)
        self.refresh_shortcut.activated.connect(self.refresh_current)
        # Ctrl+1 onwards for the sections and the footer, Ctrl+R to run (14.6b, R11; 22.12).
        self.page_shortcuts = []
        for number in range(1, PAGE_SHORTCUTS + 1):
            shortcut = QShortcut(QKeySequence(f"Ctrl+{number}"), self)
            shortcut.activated.connect(partial(self._go_to_number, number))
            self.page_shortcuts.append(shortcut)
        # Ctrl+PgDown and Ctrl+PgUp move between a section's tabs.
        self.next_tab_shortcut = QShortcut(QKeySequence("Ctrl+PgDown"), self)
        self.next_tab_shortcut.activated.connect(partial(self._next_tab, 1))
        self.previous_tab_shortcut = QShortcut(QKeySequence("Ctrl+PgUp"), self)
        self.previous_tab_shortcut.activated.connect(partial(self._next_tab, -1))
        self.run_shortcut = QShortcut(QKeySequence("Ctrl+R"), self)
        self.run_shortcut.activated.connect(self.run_current)
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(12, 12, 12, 0)
        layout.setSpacing(16)
        layout.addWidget(side)
        right = QVBoxLayout()
        right.setSpacing(4)
        # The tabs name the page: its title shows only where there are none (22.13, C5).
        title_row = QHBoxLayout()
        title_row.addWidget(self.tabs, 1)
        title_row.addWidget(self.page_title, 1)
        title_row.addWidget(self.help_button)
        right.addLayout(title_row)
        right.addWidget(self.page_question)
        right.addSpacing(8)
        right.addWidget(self.stack, 1)
        layout.addLayout(right, 1)
        self.setCentralWidget(central)
        self.status = QStatusBar()
        self.status_text = QLabel()
        self.status.addWidget(self.status_text)
        self.setStatusBar(self.status)
        self._status(-1)
        self.setWindowIcon(QIcon(str(ICON)))
        self._fill_navigation()
        self._fill_folder_menu()
        self._apply_version()
        self.go_to(self.home)
        self.navigation.setFocus()  # not the folder's button, the first control of the window
        self.resize(1280, 800)
        if settings.geometry:
            self.restoreGeometry(QByteArray.fromHex(settings.geometry.encode("ascii")))
        self._title()
        self.timer = QTimer(self)
        self.timer.setInterval(QUEUE_TICK_MS)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        # Pages made ready one at a time while nobody uses the app; begun by ``start``.
        self._cold: Iterator[None] = iter(())
        self.warming = QTimer(self)
        self.warming.setInterval(WARM_MS)
        self.warming.timeout.connect(self._warm_next)
        self.warms = False

    # ------------------------------------------------------------------------ the side bar
    @property
    def sections(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """The sections of the version shown."""
        return SECTIONS if self.version == "advanced" else SIMPLE_SECTIONS

    @property
    def rows(self) -> tuple[NavigationRow, ...]:
        """The side bar's lines in the version shown."""
        return navigation_rows(self.sections, every_page=self.version == "advanced")

    def _fill_navigation(self) -> None:
        """Write the side bar: every page under its section, or a line per section (22.18, B)."""
        lang = self.language
        palette = current_palette(QApplication.instance())  # type: ignore[arg-type]
        blocked = self.navigation.blockSignals(True)
        self.navigation.clear()
        self.navigation.setProperty("dense", self.version == "advanced")
        self.navigation.style().unpolish(self.navigation)
        self.navigation.style().polish(self.navigation)
        numbered: set[int] = set()
        for row in self.rows:
            if not row.pages:
                item = QListWidgetItem(tr(row.key, lang))
                item.setFlags(Qt.ItemFlag.NoItemFlags)  # a heading: neither chosen nor focused
                heading = self.navigation.font()
                heading.setBold(True)
                item.setFont(heading)
                item.setToolTip(tr("nav.fold", lang))
                self.navigation.addItem(item)
                continue
            icons = {**NAV_ICONS, **SECTION_ICONS}
            item = QListWidgetItem(icon(icons[row.key], palette.text_secondary), tr(row.key, lang))
            tips = [] if len(row.pages) == 1 else [", ".join(tr(k, lang) for k in row.pages)]
            if row.section not in numbered:  # the shortcut opens the section
                numbered.add(row.section)
                tips.insert(0, tr("nav.shortcut", lang, number=row.section + 1))
            item.setToolTip("\n".join(tips))
            self.navigation.addItem(item)
        self.navigation.blockSignals(blocked)
        self._fold_sections()
        for number, key in enumerate(FOOTER, start=len(self.sections) + 1):
            self.footer[key].setToolTip(tr("nav.shortcut", lang, number=number))

    @property
    def cramped(self) -> bool:
        """Whether the side bar is too low for every page of the version shown."""
        hints = (self.navigation.sizeHintForRow(r) for r in range(self.navigation.count()))
        return sum(hints) > self.navigation.viewport().height()

    def _fold_sections(self) -> None:
        """Hide the pages of the folded sections (design note 22.22).

        With room for every line only the sections the user folded are closed. In a low window
        the section of the page shown is open, and one more at a time.
        """
        rows = self.rows
        current = self.navigation.currentRow()
        here = rows[current].section if 0 <= current < len(rows) else None
        cramped = self.cramped
        shut = {
            row.section
            for row in rows
            if not row.pages
            and (
                row.section not in (here, self._opened) if cramped else row.section in self._closed
            )
        }
        colour = current_palette(QApplication.instance()).text_muted  # type: ignore[arg-type]
        for number, row in enumerate(rows):
            if row.pages:
                self.navigation.setRowHidden(number, row.section in shut)
                continue
            name = "chevron-right" if row.section in shut else "chevron-down"
            item = self.navigation.item(number)
            item.setIcon(icon(name, colour))

    def _heading_clicked(self, number: int) -> None:
        """Fold or open the section whose name was clicked."""
        section = self.rows[number].section
        if self.cramped:
            self._opened = None if self._opened == section else section
        else:
            self._closed ^= {section}
        self._fold_sections()

    # ------------------------------------------------------------------------ the two versions
    def set_advanced(self, on: bool) -> None:
        """Keep the choice made in the settings, and show that version (note 22.18, A)."""
        chosen = "advanced" if on else "easy"
        self.settings.set_version(chosen)
        self.show_version(chosen)

    def show_version(self, version: str) -> None:
        """Show the easy version or everything: only what is in sight changes (22.15, B).

        No page is rebuilt or read again, so nothing typed is lost. A page the easy version does
        not list gives way to Home.
        """
        if version == self.version:
            return
        self._use_version(version)
        index = self.stack.currentIndex()
        there = self._section_of(index) is not None or self.page_keys[index] in FOOTER
        self._show_index(index if there else self.page_keys.index("nav.home"))

    def _use_version(self, version: str) -> None:
        self.version = version
        self._last_page.clear()  # by section: the sections are others now
        self._drawn_section = None
        self._fill_navigation()
        self._apply_version()

    def _apply_version(self) -> None:
        """Tell the pages with more than the easy version shows."""
        advanced = self.version == "advanced"
        self.lab.show_all(advanced)
        self.try_page.everything = advanced
        self.home.show_all(advanced)
        for screen in self.analysis.built():
            screen.show_all(advanced)

    # ------------------------------------------------------------------------ the working folder
    def _fill_folder_menu(self) -> None:
        """Write the working folder's name, and what can be done with it."""
        lang, root = self.language, self.workspace.root
        name = tr("folder.none", lang) if root is None else root.name
        self.folder_button.setText(f"  {name}")
        self.folder_button.setAccessibleName(tr("folder.button", lang, name=name))
        self.folder_button.setToolTip(tr("folder.tip", lang) if root is None else str(root))
        self.folder_button.setAccessibleDescription("" if root is None else str(root))
        menu = self.folder_menu
        menu.clear()
        menu.addAction(tr("home.open", lang), self._open_other)
        menu.addAction(tr("home.create", lang), partial(self._open_other, create=True))
        others = [r for r in self.settings.recent() if root is None or r.path != root.resolve()]
        if others:
            menu.addSection(tr("settings.recent", lang))
        for entry in others:
            text = str(entry.path)
            action = menu.addAction(
                text if entry.exists else tr("home.missing", lang, path=text),
                partial(self._open_recent, entry.path),
            )
            action.setEnabled(entry.exists)
        menu.addSeparator()
        if root is not None:
            menu.addAction(tr("folder.explorer", lang), partial(self.dialogs.open_path, root))
        menu.addAction(tr("folder.what", lang), partial(self.go_to_key, "nav.guide"))

    def _open_recent(self, folder: Path) -> None:
        self.home.open_folder(folder)
        self._tell_home()

    def _switch_project(self, name: str) -> bool:
        """Show another project on Home and the quick pages; ``False`` when the user stayed."""
        if not self.lab.confirm_discard():
            return False
        self.simple.open_project(name)
        return True

    # ------------------------------------------------------------------------ pages made ready
    def warm_up(self) -> None:
        """Make the pages not seen yet ready, one at a time, while nobody uses the app.

        The comparison comes first, because reading it may write its table, and then the pages of
        the version shown before the others.
        """
        self.warms = True
        shown = [key for _, keys in self.sections for key in keys]
        order = ["nav.compare", *shown, *ALL_PAGES]
        self._cold = self._warm_steps([self.page_keys.index(key) for key in dict.fromkeys(order)])
        if self.workspace.root is not None:
            self.warming.start()

    def _warm_next(self) -> None:
        """Do one short step; wait while a run goes, a button is held or a menu is open."""
        held = QApplication.mouseButtons() != Qt.MouseButton.NoButton
        if held or self.queue.active() or QApplication.activePopupWidget() is not None:
            return
        if next(self._cold, self) is self:  # nothing left
            self.warming.stop()

    def _warm_steps(self, indexes: Sequence[int]) -> Iterator[None]:
        """Make the pages ready as their first visit would, a click having its turn in between."""
        names = [k for k, _ in ANALYSIS_SCREENS]
        for index in indexes:
            if index == self.stack.currentIndex() or index in self._drawn_pages:
                continue
            if self.page_keys[index] in names:
                self.analysis[names.index(self.page_keys[index])]  # built, if it was not
                yield
            self._read_page(index)
            yield
            page = self.stack.widget(index)
            if page is not None and index != self.stack.currentIndex():
                page.resize(self.stack.size())
                page.grab()  # lays it out and draws it once, off the screen
                yield

    def _section_of(self, index: int) -> int | None:
        """Return the section of the page at stack ``index``; None for the footer's pages."""
        key = self.page_keys[index]
        return next((n for n, (_, keys) in enumerate(self.sections) if key in keys), None)

    def _row_of(self, index: int) -> int:
        """Return the side bar's line of the page at stack ``index``; -1 when it has none."""
        key = self.page_keys[index]
        return next((n for n, row in enumerate(self.rows) if key in row.pages), -1)

    def _row_clicked(self, number: int) -> None:
        """Show a line's page; a section's line shows the page seen there last, or its first."""
        if number < 0 or not (row := self.rows[number]).pages:
            return
        if len(row.pages) > 1:
            self._show_section(row.section)
        else:
            self._show_index(self.page_keys.index(row.key))

    def _show_section(self, section: int) -> None:
        """Show a section: the page shown there last, or its first."""
        first = self.page_keys.index(self.sections[section][1][0])
        if self._section_of(self.stack.currentIndex()) != section:
            self._show_index(self._last_page.get(section, first))

    def _tab_clicked(self, tab: int) -> None:
        section = self._drawn_section
        if tab < 0 or section is None:
            return
        self._show_index(self.page_keys.index(self.sections[section][1][tab]))

    def _next_tab(self, step: int) -> None:
        """Show the next page of the same section, round to the first after the last."""
        section = self._section_of(self.stack.currentIndex())
        if section is None or len(keys := self.sections[section][1]) < 2:
            return
        here = keys.index(self.page_keys[self.stack.currentIndex()])
        self.go_to_key(keys[(here + step) % len(keys)])

    def _draw_tabs(self, section: int | None) -> None:
        """Put the section's pages in the tab bar, unless the side bar already lists them."""
        if section == self._drawn_section:
            return
        self._drawn_section = section
        blocked = self.tabs.blockSignals(True)
        while self.tabs.count():
            self.tabs.removeTab(0)
        keys = self.sections[section][1] if section is not None else ()
        if self.version == "advanced":
            keys = ()
        for key in keys:
            self.tabs.addTab(tr(key, self.language))
        self.tabs.blockSignals(blocked)
        self.tabs.setVisible(len(keys) > 1)
        self.page_title.setVisible(len(keys) <= 1)

    def _go_to_number(self, number: int) -> None:
        count = len(self.sections)
        if number <= count:
            self._show_section(number - 1)
        elif number <= count + len(FOOTER):  # the easy version has fewer sections
            self.go_to_key(FOOTER[number - count - 1])

    def _open_other(self, *, create: bool = False) -> None:
        """Ask for another working folder; what Home would say is said on the page shown."""
        self.home.choose(create=create)
        self._tell_home()

    def _tell_home(self) -> None:
        """Put Home's message in the status bar when another page is on show."""
        text = self.home.message.text()
        if text and self.stack.currentWidget() is not self.home:
            self.status.showMessage(text, MESSAGE_MS)

    def page_row(self, page: QWidget) -> int:
        """Return the side bar's line of a page; -1 for Activity and Settings."""
        index = self.stack.indexOf(page)
        if index < 0:
            raise KeyError(page)
        return self._row_of(index)

    def go_to(self, page: QWidget) -> None:
        """Show a page, as a click on its section and its tab would."""
        index = self.stack.indexOf(page)
        if index < 0:
            raise KeyError(page)
        self._show_index(index)

    def go_to_key(self, key: str) -> None:
        """Show the page of a navigation key (``nav.future``, ``nav.data``, …)."""
        self._show_index(self.page_keys.index(key))

    def ask(self, question: str) -> None:
        """Lead from Home to one of the four questions, on the portfolio shown."""
        self.go_to(self.try_page)
        self.try_page.ask(question)

    def show_lab_project(self, name: str) -> None:
        """Open a lab project where its settings are changed: a view of the full version."""
        self.show_version("advanced")
        self.go_to(self.lab)
        if self.lab.show_project(name):
            self.lab.views.setCurrentIndex(self.lab.PROJECT_VIEW)

    def open_run(self, run: RunEntry) -> None:
        """Show a run's screen with the config of the same name selected, when there is one."""
        screen = self.screen_for(run.kind)
        self.go_to(screen)
        screen.refresh()  # the configs as they are now
        path = _config_behind(run, screen.model.entries)
        if path is not None:
            screen.open_config(path)

    def _choose_analysis(self) -> None:
        """Lead from Activity to the analyses there are to try."""
        self.go_to_key("nav.catalogue" if self.version == "advanced" else "nav.try")

    def _show_catalogue(self, page: str) -> bool:
        """Show a page's analyses in the catalogue; False when the program has none."""
        if not self.catalogue.model.items:
            return False
        self.catalogue.show_page(page)
        self.go_to(self.catalogue)
        return True

    def _new_empty(self, page: str) -> None:
        """Start an analysis of ``page`` from an empty sheet, on that page."""
        if self.workspace.root is None:
            self._open_other()
        if self.workspace.root is None:
            return
        position = [key for key, _ in ANALYSIS_SCREENS].index(page)
        screen = self.analysis[position]
        self.go_to(screen)
        screen.new_from(choices=False)

    def _want_data(self, entry: Entry) -> None:
        """Lead to the data an analysis of the catalogue lacks."""
        assert entry.state is not None  # the folder is open: its files were looked for
        self.go_to(self.data)
        question = card(entry.item.id, self.language).question
        self.data.want(question, entry.state.missing, download=not entry.state.files)

    def try_analysis(self, item: CatalogueItem) -> None:
        """Copy an analysis of the catalogue into the folder and run it at once (22.18, C).

        Without a folder, one is asked for. An analysis done before with the same settings shows
        its result; nothing is run again.
        """
        if self.workspace.root is None:
            self._open_other()
            if self.workspace.root is None:
                return
        screen = self.screen_for(item.kind)
        if not screen.confirm_discard():
            return
        try:
            tried = self.catalogue.model.prepare(
                item, self.language, starting=self.settings.starting_values()
            )
            if not tried.done:
                self.tick([self.queue.add(tried.path)])
        except AppError as exc:
            self.catalogue.say(exc.text(self.language))
            return
        self.go_to(screen)
        screen.refresh()
        screen.open_config(tried.path)
        lines = [starting_line(tried.changes, self.language)]
        if tried.window is not None:
            start, end = (date_text(day, self.language) for day in tried.window)
            lines.insert(0, tr("catalogue.window", self.language, start=start, end=end))
        if tried.done:
            lines.insert(0, tr("catalogue.done", self.language))
        self.status.showMessage(" ".join(line for line in lines if line), MESSAGE_MS)

    def config_of(self, run: RunEntry) -> Path | None:
        """Return the settings file a run can be done again from; ``None`` when there is none.

        An analysis of a lab project is run from the project, which keeps its parts in step.
        """
        root = self.workspace.root
        if root is None or run.kind not in self.kinds:
            return None
        found = list_configs(root, kinds=self.kinds, only=(run.kind,), projects=False)
        return _config_behind(run, [e for e in found if e.valid])

    def show_help(self) -> None:
        """Open the help of the screen shown (F1)."""
        key = self.page_keys[self.stack.currentIndex()]
        kinds = dict(ANALYSIS_SCREENS).get(key, ())
        folder = methodology_folder()
        title = tr("help.title", self.language, screen=tr(key, self.language))
        markdown = help_markdown(key, kinds, self.language, folder)
        self.help_view = HelpView(markdown, folder, title, self.language)
        self.help_view.show()

    def run_current(self) -> None:
        """Run the config selected on the analysis screen shown (Ctrl+R), when it can run."""
        page = self.stack.currentWidget()
        if isinstance(page, ExperimentScreen) and page.run_button.isEnabled():
            page.run_button.click()

    def _build_analysis(self, position: int) -> ExperimentScreen:
        """Build an analysis screen and put it in its empty place in the stack."""
        key, names = ANALYSIS_SCREENS[position]
        screen = ExperimentScreen(
            ExperimentViewModel(self.workspace, kinds=self.kinds, kind_names=names),
            self.dialogs,
            self.language,
            self.queue,
            self.tick,
            about=tr(f"help.{key}", self.language),
        )
        screen.starting = self.settings.starting_values
        screen.open_project = self.show_lab_project
        screen.show_catalogue = partial(self._show_catalogue, key)
        screen.open_data = partial(self.go_to_key, "nav.data")
        screen.show_all(self.version == "advanced")
        index = self.page_keys.index(key)
        place = self.stack.widget(index)
        assert place is not None  # the empty page put there when the window was built
        self.stack.removeWidget(place)
        place.deleteLater()
        self.stack.insertWidget(index, screen)
        if self.workspace.root is not None:
            screen.refresh()
        return screen

    def _calculated(self) -> None:
        """Draw the comparison again when *Calculate* ends while it is in sight."""
        if self.stack.currentWidget() is self.lab:
            self.lab.shown()

    def _refresh_analysis(self, position: int) -> None:
        self.analysis[position].refresh()

    def restore_session(self) -> None:
        """Reopen the last workspace on the screen shown last, if its folder is still there."""
        recent = self.settings.recent()
        if not recent or not recent[0].exists:
            return
        try:
            self.workspace.open(recent[0].path)
        except Exception:  # AppError or OSError: Home stays, with the recent list
            return
        self.workspace_opened()
        last = _RENAMED.get(str(self.last_screen), self.last_screen)
        shown = {key for _, keys in self.sections for key in keys} | set(FOOTER)
        if last in shown:  # a page of the other version would change the one chosen
            self.go_to_key(last)

    def start(self, project: Path | None = None) -> None:
        """Restore the last session, then open the project given at start-up, if any (14.6c)."""
        self.restore_session()
        if project is not None:
            self.open_project(project)
        self.warm_up()

    def open_project(self, path: Path) -> None:
        """Open a project file given from outside the app: a double click on it (14.6c).

        A project in a workspace's ``lab/`` folder opens that workspace (unless it is open) on
        the Lab screen. One anywhere else is copied into a workspace's ``lab/`` if the user
        chooses so; the file itself is never moved or changed.
        """
        try:
            root = lab_workspace(path)
        except Exception as exc:  # ValidationError (not a project file) or OSError
            text = tr("start.cannot_open", self.language, path=path, message=str(exc))
            self.home.message.setText(text)
            self.go_to(self.home)
            return
        if root is None:
            self._copy_project(Path(path))
            return
        if not self._is_open(root):
            self.home.open_folder(root)
            if not self._is_open(root):  # the user stayed, or it failed: Home says why
                self._tell_home()
                return
        self.go_to(self.lab)
        self.lab.refresh()
        self.lab.show_project(Path(path).stem)

    def _is_open(self, root: Path) -> bool:
        current = self.workspace.root
        return current is not None and Path(current).resolve() == Path(root).resolve()

    def _copy_project(self, path: Path) -> None:
        """Offer to copy a project from outside every workspace into one."""
        options = []
        if self.workspace.root is not None:
            options.append(tr("start.copy_here", self.language, folder=self.workspace.root))
        choose = tr("start.choose", self.language)
        options.append(choose)
        answer = self.dialogs.ask_choice(
            tr("start.outside", self.language, name=path.name), options
        )
        if answer is None:
            return
        if answer == choose:
            folder = self.dialogs.pick_folder(tr("start.choose_title", self.language))
            if folder is None:
                return
            if not self.home.open_folder(folder):
                self._tell_home()
                return
        self.go_to(self.lab)
        self.lab.import_project(path)

    def run_examples(self) -> int:
        """Put the workspace's examples without results in the queue; return how many."""
        added = []
        for config in self.home.model.example_configs_to_run():
            try:
                added.append(self.queue.add(config))
            except AppError:  # already in line, or unreadable: shown on its own screen
                continue
        if added:
            self.tick(added)
        return len(added)

    def screen_for(self, kind: str) -> ExperimentScreen:
        """Return the analysis screen that shows ``kind``."""
        for position, (_, names) in enumerate(ANALYSIS_SCREENS):
            if kind in names:
                return self.analysis[position]
        raise KeyError(kind)

    def open_report(self, path: Path, kind: str) -> None:
        """Show a config created on the Portfolio screen, on the screen of its kind."""
        screen = self.screen_for(kind)
        screen.open_config(path)
        self.go_to(screen)

    def tick(self, changed: Sequence[QueueEntry] = ()) -> None:
        """Collect the running run's outcome, start the next one and show what changed.

        Called by the timer, and by a screen with the entries it added or cancelled.
        """
        changed = [*changed, *self.queue.step()]
        for screen in self.analysis.built():
            screen.queue_changed(changed)
        self.lab.queue_changed(changed)
        self.calculator.queue_changed(changed)
        self._notify_ended(changed)
        running = next((e for e in self.queue.active() if e.started is not None), None)
        seconds = -1 if running is None else self.queue.elapsed(running)
        if changed or seconds != self._shown_seconds:
            self._shown_seconds = seconds
            self.activity.refresh_now()
            self._status(seconds)
        if self.workspace.root is not None and any(e.result is not None for e in changed):
            self.activity.refresh()

    def confirm_leave(self, busy_key: str | None) -> bool:
        """Settle runs and unsaved edits before leaving; ``False`` means stay.

        With runs waiting or running, a ``busy_key`` refuses and says why; without one the
        user is asked whether to cancel them, and they are cancelled only once every unsaved
        edit is settled too.
        """
        active = self.queue.active()
        if active and busy_key is not None:
            self.dialogs.inform(tr(busy_key, self.language))
            return False
        if active and not self.dialogs.confirm(tr("queue.leave", self.language, count=len(active))):
            return False
        if (
            not self.portfolios.confirm_discard()
            or not self.lab.confirm_discard()
            or not all(screen.confirm_discard() for screen in self.analysis.built())
        ):
            return False
        if active:
            self.queue.cancel_all()
            self.tick(active)
        return True

    def workspace_opened(self) -> None:
        """Reset every screen to the workspace just opened."""
        self._drawn_pages.clear()
        for screen in self.analysis.built():
            screen.reset()
        self.portfolios.reset()
        self.lab.reset()
        self.simple.reset()
        self.calculator.reset()
        self.try_page.answers = None
        self._fill_folder_menu()
        self.home.show_workspace()
        self._drawn_pages[self.stack.indexOf(self.home)] = self._page_stamp(self.home)
        self.settings_screen.refresh()
        if self.warms:
            self.warm_up()
        # The page in sight; the others are read when they are shown (design note 22.13).
        shown = self.stack.currentWidget()
        if shown is self.data:
            self.data.refresh()
        elif shown is self.activity:
            self.activity.refresh()
        self._title()

    def refresh_current(self) -> None:
        """Reload the screen on show (F5)."""
        self._refreshers[self.stack.currentIndex()]()

    def change_language(self, language: str) -> bool:
        """Apply a new language by rebuilding the window; ``False`` when it was refused."""
        if not self.confirm_leave("settings.busy"):
            return False
        self.settings.set_language(language)
        if self.on_language is not None:
            self.on_language(language)
        return True

    def change_look(self) -> None:
        """Draw the window again with the appearance just chosen (design note 22.10d).

        With runs waiting or running it is not drawn again: the choice is kept for the next
        start, and the window says so.
        """
        if self.on_look is not None and self.confirm_leave("settings.busy_look"):
            self.on_look()

    def set_runs(self, count: int) -> None:
        """Let ``count`` runs go at the same time, from the next start on."""
        self.queue.limit = count
        self.tick([])

    def set_ready(self, ready: bool) -> None:
        """Keep a process ready for the next run, or not, from now on (design note 22.22)."""
        if isinstance(self.starter, ProcessStarter):
            self.starter.set_ready(ready)

    def save_geometry(self) -> None:
        """Remember the window's size and position."""
        self.settings.set_geometry(bytes(self.saveGeometry().toHex().data()).decode("ascii"))

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Ask about runs and unsaved edits before closing; remember the geometry."""
        if not self.confirm_leave(None):
            event.ignore()
            return
        self.timer.stop()
        self.warming.stop()
        self.save_geometry()
        for screen in self.analysis.built():
            if screen.explorer is not None:
                screen.explorer.close_session()
        event.accept()

    def _title(self) -> None:
        root = self.workspace.root
        self.setWindowTitle(
            tr("app.title", self.language)
            if root is None
            else tr("app.title_workspace", self.language, name=root.name)
        )

    def _show_index(self, index: int) -> None:
        """Show the page at stack ``index``, with its section marked and its tab chosen.

        A page the easy version does not list brings the full one, for this session only: the
        choice kept in the settings is the user's (design note 22.15, B).
        """
        section = self._section_of(index)
        if section is None and self.page_keys[index] not in FOOTER:
            self._use_version("advanced")
            section = self._section_of(index)
        blocked = self.navigation.blockSignals(True)
        self.navigation.setCurrentRow(self._row_of(index))
        self.navigation.blockSignals(blocked)
        if section is not None:
            self._closed.discard(section)  # the page shown is always in sight
        self._fold_sections()
        self._draw_tabs(section)
        if section is not None:
            self._last_page[section] = index
        if section is not None and self.tabs.count():
            blocked = self.tabs.blockSignals(True)
            self.tabs.setCurrentIndex(self.sections[section][1].index(self.page_keys[index]))
            self.tabs.blockSignals(blocked)
        names = [k for k, _ in ANALYSIS_SCREENS]
        if self.page_keys[index] in names:  # built now, if never shown: it takes its place
            self.analysis[names.index(self.page_keys[index])]
        for key, button in self.footer.items():
            button.setChecked(self.page_keys[index] == key)
        self.stack.setCurrentIndex(index)
        key = self.page_keys[index]
        self.settings.set_last_screen(key)
        self.page_title.setText(tr(key, self.language))
        self.page_question.setText(tr(f"{key}.question", self.language))
        self._read_page(index)
        if self.stack.currentWidget() is self.activity:
            self.activity.refresh()
        settle_layout()

    def _read_page(self, index: int) -> None:
        """Read a page of the open folder when it needs it."""
        page = self.stack.widget(index)
        if self.page_keys[index] in (names := [k for k, _ in ANALYSIS_SCREENS]):
            page = self.analysis[names.index(self.page_keys[index])]  # built now, if never shown
        if self.workspace.root is None:
            if page is self.catalogue:  # readable without a folder too
                self.catalogue.refresh()
            return
        if isinstance(page, ExperimentScreen):
            page.shown()  # never an empty page (design note 22.9)
        elif isinstance(page, HomeScreen | DataScreen | TryScreen | LabScreen | CatalogueScreen):
            self._show_if_changed(index, page)

    def _show_if_changed(
        self, index: int, page: HomeScreen | DataScreen | TryScreen | LabScreen | CatalogueScreen
    ) -> None:
        """Read a page again only when the workspace changed since it was drawn (22.13).

        The project and the portfolio selected count too: these pages share them. F5 always
        reads again.
        """
        if self._drawn_pages.get(index) == self._page_stamp(page):
            return
        if isinstance(page, LabScreen):
            page.shown()
        else:
            page.refresh()
        self._drawn_pages[index] = self._page_stamp(page)  # after: drawing may write a comparison

    def _page_stamp(self, page: QWidget) -> tuple[object, ...]:
        lab = self.lab.model
        today = self.now().date()  # the data's age is in days
        shared: tuple[object, ...] = ()
        if isinstance(page, HomeScreen | TryScreen | LabScreen):
            shared = (lab.selected, lab.text)
        if isinstance(page, TryScreen):
            shared = (*shared, self.simple.portfolio)
        elif isinstance(page, HomeScreen | LabScreen):
            shared = (*shared, *self.simple.ticked)
        return (today, shared, workspace_stamp(self.workspace.require()))

    def _notify_ended(self, changed: Sequence[QueueEntry]) -> None:
        """Say that a run ended when the window is behind others; a cancelled run is not news."""
        if self.notify is None or self.isActiveWindow():
            return
        ended = {id(e): e for e in changed if e.state in (DONE, FAILED)}
        for entry in ended.values():
            succeeded = entry.result is not None and entry.result.succeeded
            key = "notify.done" if succeeded else "notify.failed"
            text = tr(key, self.language, name=entry.config.stem)
            self.notify(tr("app.title", self.language), text)

    def _status(self, seconds: int) -> None:
        """Say in the status bar what is running and what waits."""
        active = self.queue.active()
        running = next((e for e in active if e.started is not None), None)
        waiting = len(active) - (running is not None)
        if running is None and not waiting:
            text = tr("status.idle", self.language)
        elif running is None:
            text = tr("status.waiting", self.language, count=waiting)
        else:
            text = tr("status.running", self.language, name=running.config.stem,
                      seconds=max(seconds, 0), count=waiting)  # fmt: skip
        self.status_text.setText(text)


class AppShell:
    """Owns the current main window and rebuilds it when the language changes.

    The workspace survives the rebuild, so the new window shows the same folder on the same
    screen; unsaved edits were settled and no run was waiting or running (``change_language``).
    """

    def __init__(
        self,
        *,
        kinds: Mapping[str, ExperimentKind],
        dialogs: Dialogs,
        settings: SettingsViewModel,
        now: Callable[[], datetime],
        starter: RunStarter,
        settings_file: str,
        notify: Notifier | None = None,
    ) -> None:
        """Build the first window (not shown yet); ``notify`` is passed to every window."""
        self._kinds = kinds
        self._dialogs = dialogs
        self._settings = settings
        self._now = now
        self._starter = starter
        self._settings_file = settings_file
        self._notify = notify
        self.workspace = WorkspaceViewModel()
        self.window = self._build()

    def _build(self) -> MainWindow:
        return MainWindow(
            kinds=self._kinds,
            dialogs=self._dialogs,
            settings=self._settings,
            now=self._now,
            starter=self._starter,
            workspace=self.workspace,
            settings_file=self._settings_file,
            on_language=self.rebuild,
            notify=self._notify,
            on_look=self.restyle,
        )

    def restyle(self) -> None:
        """Apply the appearance chosen in the settings and draw the window again."""
        chosen = self._settings.preferences()
        preferences.use(chosen)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_preferences(app, chosen)
        self.rebuild(self._settings.language)

    def later_start(self, message: str) -> None:
        """Answer a later start of the app (22.12, B8): come to the front, open its project.

        ``message`` is the project file the later start was given, or empty for none.
        """
        window = self.window
        if window.isMinimized():
            window.showNormal()
        window.show()
        window.raise_()
        window.activateWindow()
        if message:
            window.open_project(Path(message))

    def rebuild(self, language: str) -> None:
        """Replace the window by one in ``language`` (already saved in the settings)."""
        old = self.window
        page = old.stack.currentIndex()
        old.save_geometry()
        new = self._build()
        if self.workspace.root is not None:
            new.workspace_opened()
        new.show_version(old.version)
        new.go_to_key(old.page_keys[page])
        new.settings_screen.show_group(old.settings_screen.groups.currentRow())
        if old.warms:
            new.warm_up()
        self.window = new
        if old.isVisible():
            new.show()
        old.close()
        old.deleteLater()
