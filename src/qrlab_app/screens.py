"""The app's screens: Home, the analysis screens, Data, Queue, History and Settings."""

from __future__ import annotations

import platform
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from PySide6.QtCore import Qt, qVersion
from PySide6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.dataset_names import dataset_name
from qrlab.experiments.examples import WorkspaceData
from qrlab.experiments.workspace import RawFileEntry, RunEntry, enclosing_workspace
from qrlab_app.app_settings import PreferencesPanel
from qrlab_app.compare_widgets import CompareView
from qrlab_app.display import date_text, run_time_text, timestamp_text
from qrlab_app.download_widgets import DownloadRunner
from qrlab_app.downloads import DownloadResult
from qrlab_app.explorer import ExplorerInputs, keep
from qrlab_app.explorer_widgets import ExplorerView, Submit
from qrlab_app.form import FormModel
from qrlab_app.preferences import starting_line
from qrlab_app.runs import ACTIVE, CANCELLED, RUNNING, WAITING, QueueEntry, RunQueue
from qrlab_app.settings_view import SettingsView
from qrlab_app.strings import LANGUAGES, tr, tr_value
from qrlab_app.viewmodels import (
    AppError,
    DataViewModel,
    ExperimentViewModel,
    HistoryViewModel,
    HomeViewModel,
    ResultView,
    RunChoice,
    SettingsViewModel,
    WorkspaceViewModel,
)
from qrlab_app.widgets import Dialogs, FirstStep, ResultsPanel, fill_table, striped

__all__ = [
    "DataScreen",
    "ExperimentScreen",
    "HistoryScreen",
    "HomeScreen",
    "QueueScreen",
    "SettingsScreen",
    "app_version",
]

_PATH_ROLE = 256  # Qt.ItemDataRole.UserRole


def app_version() -> str:
    """Return the installed package version, or ``unknown`` when it is not installed."""
    try:
        return version("quant-research-lab")
    except PackageNotFoundError:  # pragma: no cover - the tests run on an installed package
        return "unknown"


def _section(text: str) -> QLabel:
    """Return a section heading (the theme's ``section`` role)."""
    label = QLabel(text)
    label.setProperty("role", "section")
    return label


def empty_note(text: str) -> QLabel:
    """Return what an empty list says to do next; hidden until the list is empty (R5)."""
    label = QLabel(text)
    label.setWordWrap(True)
    label.setProperty("role", "caption")
    label.setVisible(False)
    return label


class HomeScreen(QWidget):
    """What do you want to understand today? (design note 14.6b, R5).

    Without a workspace: open the examples (made from the files shipped with the program),
    open or create a workspace, or reopen a recent one. With one: four questions leading to
    their screens, the latest results, and the state of the building blocks' data. Every
    empty list says what to do next, next to the button that does it.
    """

    QUESTIONS = (
        ("nav.future", "home.q.future"),
        ("nav.lab", "home.q.past"),
        ("nav.risk", "home.q.risk"),
        ("nav.shocks", "home.q.shocks"),
    )
    LATEST = 5  # results shown

    def __init__(
        self,
        workspace: WorkspaceViewModel,
        settings: SettingsViewModel,
        dialogs: Dialogs,
        language: str,
        *,
        can_leave: Callable[[], bool],
        on_change: Callable[[], None],
        home: HomeViewModel,
        go_to_key: Callable[[str], None],
        open_run: Callable[[RunEntry], None],
        run_examples: Callable[[], int],
    ) -> None:
        """Build the screen; ``can_leave`` guards a change, ``on_change`` runs after one."""
        super().__init__()
        self.workspace = workspace
        self.settings = settings
        self.dialogs = dialogs
        self.language = language
        self.can_leave = can_leave
        self.on_change = on_change
        self.model = home
        self.go_to_key = go_to_key
        self.open_run = open_run
        self.run_examples = run_examples
        self.path_label = QLabel(tr("home.none", language))
        self.path_label.setProperty("role", "workspace")
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.examples_button = QPushButton(tr("home.examples", language))
        self.examples_button.setProperty("role", "primary")
        self.open_button = QPushButton(tr("home.open", language))
        self.create_button = QPushButton(tr("home.create", language))
        self.examples_button.clicked.connect(self._examples)
        self.open_button.clicked.connect(lambda: self._choose(create=False))
        self.create_button.clicked.connect(lambda: self._choose(create=True))
        disclaimer = QLabel(tr("app.disclaimer", language))
        disclaimer.setWordWrap(True)
        disclaimer.setProperty("role", "caption")

        # The questions, each a card leading to its screen.
        self.question_buttons: list[QPushButton] = []
        questions = QGridLayout()
        for position, (key, question) in enumerate(self.QUESTIONS):
            card = QFrame()
            card.setProperty("role", "card")
            inner = QVBoxLayout(card)
            title = QLabel(tr(f"{question}.title", language))
            title.setProperty("role", "card_title")
            title.setWordWrap(True)
            text = QLabel(tr(f"{question}.text", language))
            text.setWordWrap(True)
            text.setProperty("role", "caption")
            go = QPushButton(tr("home.go", language, screen=tr(key, language)))
            go.clicked.connect(lambda _=False, k=key: self.go_to_key(k))
            self.question_buttons.append(go)
            inner.addWidget(title)
            inner.addWidget(text)
            inner.addWidget(go, alignment=Qt.AlignmentFlag.AlignRight)  # its own width (22.11)
            questions.addWidget(card, position // 2, position % 2)
        self.need_workspace = QLabel(tr("home.need_workspace", language))
        self.need_workspace.setProperty("role", "caption")

        # The latest results, or what to do when there are none.
        self.latest = QListWidget()
        self.latest.setMaximumHeight(150)
        self.latest.itemClicked.connect(self._run_clicked)
        self.no_runs = QLabel(tr("home.no_runs", language))
        self.no_runs.setProperty("role", "caption")
        self.run_examples_button = QPushButton(tr("home.run_examples", language))
        self.run_examples_button.clicked.connect(self._run_examples)

        # The building blocks' data.
        self.data_label = QLabel("")
        self.data_label.setWordWrap(True)
        self.data_button = QPushButton(tr("home.go_data", language))
        self.data_button.clicked.connect(lambda: self.go_to_key("nav.data"))

        # Recent workspaces.
        self.recent = QListWidget()
        self.recent.setMaximumHeight(120)
        self.recent.itemClicked.connect(self._recent_clicked)
        self.no_recent = QLabel(tr("home.no_recent", language))
        self.no_recent.setProperty("role", "caption")

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.addWidget(disclaimer)
        layout.addWidget(self.path_label, alignment=Qt.AlignmentFlag.AlignLeft)
        buttons = QHBoxLayout()
        for button in (self.examples_button, self.open_button, self.create_button):
            buttons.addWidget(button)
        buttons.addStretch(1)  # buttons at their own width, not stretched (22.11)
        layout.addLayout(buttons)
        layout.addWidget(self.message)
        layout.addWidget(self.need_workspace)
        layout.addLayout(questions)
        # What a workspace has: shown once one is open.
        self.opened_part = QWidget()
        opened = QVBoxLayout(self.opened_part)
        opened.setContentsMargins(0, 0, 0, 0)
        opened.addWidget(_section(tr("home.latest", language)))
        opened.addWidget(self.latest)
        row = QHBoxLayout()
        row.addWidget(self.no_runs, 1)
        row.addWidget(self.run_examples_button)
        opened.addLayout(row)
        opened.addWidget(_section(tr("home.data", language)))
        data_row = QHBoxLayout()
        data_row.addWidget(self.data_label, 1)
        data_row.addWidget(self.data_button)
        opened.addLayout(data_row)
        layout.addWidget(self.opened_part)
        layout.addWidget(_section(tr("home.recent", language)))
        layout.addWidget(self.recent)
        layout.addWidget(self.no_recent)
        layout.addStretch()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(area)
        self.refresh()

    # ------------------------------------------------------------------------ showing
    def refresh(self) -> None:
        """Show the workspace, the questions, the latest results, the data and the recents."""
        self.refresh_recent()
        opened = self.workspace.root is not None
        for button in self.question_buttons:
            button.setEnabled(opened)
        self.need_workspace.setVisible(not opened)
        self.opened_part.setVisible(opened)
        self.latest.clear()
        runs = self.model.latest(self.LATEST) if opened else []
        for run in runs:
            item = QListWidgetItem(self._run_text(run))
            item.setData(_PATH_ROLE, str(run.output_dir))
            self.latest.addItem(item)
        self.latest.setVisible(bool(runs))
        self.no_runs.setVisible(not runs)
        examples = opened and self.model.examples_to_run() > 0
        self.run_examples_button.setVisible(examples)
        self.data_label.setText(self._data_text() if opened else "")
        self.data_button.setVisible(opened)

    def _run_text(self, run: RunEntry) -> str:
        return tr(
            "home.run_line",
            self.language,
            name=run.name,
            screen=self.model.screen_name(run.kind, self.language),
            when=timestamp_text(run.finished, self.language),
            status=tr_value("status", run.status, self.language),
        )

    def _data_text(self) -> str:
        state = self.model.data()
        lang = self.language
        lines = [_data_summary(state, lang)]
        if state.missing:
            shown = ", ".join(dataset_name(d, lang) for d in state.missing[:3])
            lines.append(tr("home.data_missing", lang, count=len(state.missing), examples=shown))
        if state.other:
            lines.append(tr("home.data_other", lang, count=state.other))
        return "\n".join(lines)

    def refresh_recent(self) -> None:
        """List the recent workspaces; missing folders are greyed out and cannot be opened."""
        self.recent.clear()
        entries = self.settings.recent()
        for entry in entries:
            text = str(entry.path)
            item = QListWidgetItem(
                text if entry.exists else tr("home.missing", self.language, path=text)
            )
            item.setData(_PATH_ROLE, text)
            if not entry.exists:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.recent.addItem(item)
        # As tall as its rows, up to the old 120 px: no large empty box (design note 22.11).
        row = self.recent.sizeHintForRow(0) if entries else 0
        self.recent.setFixedHeight(min(120, len(entries) * row + 2 * self.recent.frameWidth() + 8))
        self.recent.setVisible(bool(entries))
        self.no_recent.setVisible(not entries)

    def show_workspace(self) -> None:
        """Show the open workspace's name, and everything that depends on it.

        The pill shows the folder's name; the whole path is in its tooltip (22.12, B7).
        """
        root = self.workspace.require()
        self.path_label.setText(tr("home.current", self.language, path=root.name or str(root)))
        self.path_label.setToolTip(str(root))
        self.path_label.setAccessibleDescription(str(root))
        self.refresh()

    # ------------------------------------------------------------------------ actions
    def open_folder(self, folder: Path, *, create: bool = False) -> bool:
        """Open (or create) ``folder`` after the other screens agree to leave.

        A folder inside a workspace opens that workspace. One that is not part of any is made a
        workspace only if the user says so (design note 22.9). ``False`` when nothing was opened.
        """
        lang = self.language
        if not create and folder.is_dir() and enclosing_workspace(folder) is None:
            if not self.dialogs.confirm(tr("home.not_workspace", lang, folder=folder)):
                self.message.setText(tr("home.left_alone", lang, folder=folder))
                return False
            create = True
        if not self.can_leave():
            return False
        try:
            self.workspace.create(folder) if create else self.workspace.open(folder)
        except AppError as exc:
            self.message.setText(exc.text(lang))
            return False
        root = self.workspace.require()
        self.settings.remember(root)
        inside = root.resolve() != folder.resolve()
        self.message.setText(
            tr("home.inside", lang, chosen=folder.name, path=root) if inside else ""
        )
        self.show_workspace()
        self.on_change()
        return True

    def choose(self) -> None:
        """Ask for a folder and open it (also from Settings)."""
        self._choose(create=False)

    def _choose(self, *, create: bool) -> None:
        key = "home.create" if create else "home.open"
        folder = self.dialogs.pick_folder(tr(key, self.language))
        if folder is not None:
            self.open_folder(folder, create=create)

    def _examples(self) -> None:
        """Make the example workspace in a chosen folder (or reopen it there) and open it."""
        parent = self.dialogs.pick_folder(tr("home.examples_where", self.language))
        if parent is None:
            return
        try:
            folder = self.model.make_examples(parent, tr("home.examples_folder", self.language))
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.open_folder(folder)
        if self.workspace.root == folder:
            self.message.setText(tr("home.examples_made", self.language, path=folder))

    def _run_examples(self) -> None:
        count = self.run_examples()
        self.message.setText(tr("home.queued", self.language, count=count))
        self.refresh()

    def _recent_clicked(self, item: QListWidgetItem) -> None:
        if item.flags() & Qt.ItemFlag.ItemIsEnabled:
            self.open_folder(Path(str(item.data(_PATH_ROLE))))

    def _run_clicked(self, item: QListWidgetItem) -> None:
        folder = Path(str(item.data(_PATH_ROLE)))
        run = next((r for r in self.model.runs if r.output_dir == folder), None)
        if run is not None:
            self.open_run(run)


class ExperimentScreen(QWidget):
    """Configs of some kinds, their settings as a page or as TOML, and the results.

    The two tabs edit the same text (design 12.1b; 22.10a). *Settings* is the page built from
    the kind's schema, *TOML* the file. Opening the page reads the text; a text the page cannot
    show stays in the TOML tab with the reason. Every change on the page writes the text again,
    as TOML without comments: saving it asks first when the file has comments.
    """

    FORM_TAB = 0
    TOML_TAB = 1
    RESULTS_VIEW = 0
    SETTINGS_VIEW = 1
    EXPLORE_VIEW = 2  # the Options screen only (design note 17.7c)

    def __init__(
        self,
        model: ExperimentViewModel,
        dialogs: Dialogs,
        language: str,
        queue: RunQueue,
        on_queue: Callable[[list[QueueEntry]], None],
        *,
        explore: bool = False,
        submit: Submit | None = None,
    ) -> None:
        """Build the screen around its view-model.

        *Run* adds the selected config to ``queue`` (design 12.2b); ``on_queue`` is called
        with the entries this screen changed, so the window can start the next run. With
        ``explore``, the screen gains the options explorer's tab (17.7c), whose runs start
        through ``submit`` (a worker thread by default).
        """
        super().__init__()
        self.starting: Callable[[], Mapping[str, object]] = dict  # the settings' values
        self.model = model
        self.dialogs = dialogs
        self.language = language
        self.queue = queue
        self.on_queue = on_queue
        self._loading = False
        self.configs = QListWidget()
        self.configs.itemClicked.connect(self._selected)
        # Long names are cut with an ellipsis, not scrolled sideways (at 200 %, R11).
        self.configs.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.configs.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.configs.setWordWrap(True)  # a long name wraps instead of being cut (22.12, B6)
        self.new_button = QPushButton(tr("screen.new", language))
        self.duplicate_button = QPushButton(tr("screen.duplicate", language))
        self.refresh_button = QPushButton(tr("screen.refresh", language))
        self.new_button.clicked.connect(self._new)
        self.duplicate_button.clicked.connect(self._duplicate)
        self.refresh_button.clicked.connect(self.refresh)
        self.editor = QPlainTextEdit()
        self.editor.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.editor.textChanged.connect(self._edited)
        self.form = SettingsView(
            language, dialogs.pick_file, self._form_changed, model.workspace_root,
            ask_text=dialogs.ask_text, confirm=dialogs.confirm,
        )  # fmt: skip
        self.tabs = QTabWidget()
        self.tabs.addTab(self.form, tr("screen.form", language))
        self.tabs.addTab(self.editor, tr("screen.toml", language))
        self.tabs.currentChanged.connect(self._tab_changed)
        self.save_button = QPushButton(tr("screen.save", language))
        self.validate_button = QPushButton(tr("screen.validate", language))
        self.run_button = QPushButton(tr("screen.run", language))
        self.run_button.setProperty("role", "primary")
        self.run_button.setToolTip(tr("screen.run_tip", language))
        self.cancel_button = QPushButton(tr("screen.cancel", language))
        self.save_button.clicked.connect(self._save)
        self.validate_button.clicked.connect(self._validate)
        self.run_button.clicked.connect(self._run)
        self.cancel_button.clicked.connect(self._cancel)
        self.save_shortcut = QShortcut(QKeySequence.StandardKey.Save, self)
        self.save_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.save_shortcut.activated.connect(self._save)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.results = ResultsPanel(language, dialogs.open_path, dialogs.pick_save_file)
        # The analysis's runs, the latest first, and two of them compared (design 14.6b, R10).
        self.choices: list[RunChoice] = []
        self.compare_view: CompareView | None = None
        self.run_picker = QComboBox()
        self.run_picker.currentIndexChanged.connect(self._run_picked)
        self.compare_button = QPushButton(tr("runs.compare", language))
        self.compare_button.clicked.connect(self._compare)
        self.earlier_note = QLabel("")
        self.earlier_note.setProperty("role", "banner")
        self.earlier_note.setWordWrap(True)
        self.earlier_note.setVisible(False)
        self.runs_row = QWidget()
        runs_layout = QHBoxLayout(self.runs_row)
        runs_layout.setContentsMargins(0, 0, 0, 0)
        runs_layout.addWidget(QLabel(tr("runs.label", language)))
        runs_layout.addWidget(self.run_picker, 1)
        runs_layout.addWidget(self.compare_button)
        results_page = QWidget()
        results_layout = QVBoxLayout(results_page)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.addWidget(self.runs_row)
        results_layout.addWidget(self.earlier_note)
        results_layout.addWidget(self.results, 1)

        self.empty = empty_note(tr("screen.empty", language))
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(_section(tr("screen.configs", language)))
        left_layout.addWidget(self.configs)
        left_layout.addWidget(self.empty)
        for button in (self.new_button, self.duplicate_button, self.refresh_button):
            left_layout.addWidget(button)
        centre = QWidget()
        centre_layout = QVBoxLayout(centre)
        centre_layout.addWidget(self.tabs)
        row = QHBoxLayout()
        for button in (self.save_button, self.validate_button, self.run_button):
            row.addWidget(button)
        row.addWidget(self.cancel_button)
        centre_layout.addLayout(row)
        # The results take the whole width; the settings have their own tab (14.6b, R3).
        self.views = QTabWidget()
        self.views.addTab(results_page, tr("screen.results_tab", language))
        self.views.addTab(centre, tr("screen.settings_tab", language))
        self.explorer: ExplorerView | None = None
        if explore:
            self.explorer = ExplorerView(language, self.keep_explored, submit=submit)
            self.views.addTab(self.explorer, tr("screen.explore_tab", language))
        splitter = QSplitter()
        for part in (left, self.views):
            splitter.addWidget(part)
        splitter.setSizes([240, 1040])
        self.first_step = FirstStep(
            tr("screen.nothing_title", language),
            tr("screen.nothing_yet", language),
            tr("screen.new", language),
            self._new,
        )
        self.pages = QStackedWidget()  # without an analysis, only the first step (22.9)
        self.pages.addWidget(splitter)
        self.pages.addWidget(self.first_step)
        layout = QVBoxLayout(self)
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.message)
        self._enable()

    # ------------------------------------------------------------------------ actions
    def _show_result(self, view: ResultView | None) -> None:
        """Show a result in the Results tab, or the settings when there is none."""
        self.results.show_result(view)
        self.views.setCurrentIndex(self.RESULTS_VIEW if view is not None else self.SETTINGS_VIEW)
        self._fill_runs()

    def _fill_runs(self) -> None:
        """List the selected analysis's runs, the latest first and shown."""
        language = self.language
        self.choices = self.model.runs()
        self.run_picker.blockSignals(True)
        self.run_picker.clear()
        for choice in self.choices:
            key = "runs.latest" if choice.latest else "runs.earlier"
            time = run_time_text(choice.finished, language)
            status = tr_value("status", choice.status, language)
            self.run_picker.addItem(tr(key, language, time=time, status=status))
        self.run_picker.blockSignals(False)
        self.runs_row.setVisible(bool(self.choices))
        successful = sum(choice.status == "success" for choice in self.choices)
        self.compare_button.setEnabled(successful >= 2)
        self.compare_button.setToolTip("" if successful >= 2 else tr("runs.need_two", language))
        self.earlier_note.setVisible(False)

    def _run_picked(self, index: int) -> None:
        """Show the run picked: the latest as it is, an earlier one under a banner."""
        choice = self.choices[index]
        if choice.latest:
            self.results.show_result(self.model.result)
            self.earlier_note.setVisible(False)
            return
        try:
            view = self.model.open_run(choice.folder)
        except AppError as exc:  # deleted since the list was made
            self.message.setText(exc.text(self.language))
            return
        self.results.show_result(view)
        time = run_time_text(choice.finished, self.language)
        self.earlier_note.setText(tr("runs.viewing_earlier", self.language, time=time))
        self.earlier_note.setVisible(True)

    def _compare(self) -> None:
        """Open two successful runs side by side: the latest and the one before it."""
        successful = [choice for choice in self.choices if choice.status == "success"]
        self.compare_view = CompareView(self.model.compare, successful, self.language)
        self.compare_view.show()

    def refresh(self) -> None:
        """Reload the list of configs."""
        try:
            entries = self.model.refresh()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.configs.clear()
        language = self.language
        for summary in self.model.summaries():  # by name, with the last run (14.6b, R10)
            mark = "" if summary.valid else "  ⚠"
            if summary.finished is None or summary.status is None:
                last = full = tr("screen.never_run", language)
            else:
                status = tr_value("status", summary.status, language)
                # To the minute in the list, to the second in the tooltip (22.12, B6).
                last = f"{timestamp_text(summary.finished, language)} \N{MIDDLE DOT} {status}"
                full = f"{run_time_text(summary.finished, language)} \N{MIDDLE DOT} {status}"
            item = QListWidgetItem(f"{summary.name}{mark}\n{last}")
            item.setData(_PATH_ROLE, str(summary.path))
            item.setToolTip(summary.error or f"{summary.name}\n{full}\n{summary.path.name}")
            self.configs.addItem(item)
            if summary.path == self.model.selected:
                self.configs.setCurrentItem(item)
        self.empty.setVisible(not entries)
        # The Options page has its explorer, useful without any analysis.
        self.pages.setCurrentIndex(0 if entries or self.explorer is not None else 1)
        self._enable()

    def shown(self) -> None:
        """Show an analysis when the page comes in sight: never an empty page (design 22.9).

        The one selected, else the one that ran last on its results; when none ever ran, the
        first one on its settings.
        """
        if self.model.selected is not None:
            return
        self.refresh()
        summaries = self.model.summaries()
        if not summaries:
            return
        ran = [s for s in summaries if s.finished is not None]
        chosen = max(ran, key=lambda s: str(s.finished)) if ran else summaries[0]
        self.open_config(chosen.path)
        if not ran:
            self.message.setText(tr("screen.first_run", self.language))

    def open_config(self, path: Path) -> None:
        """Show ``path`` in the editor (a config another screen created)."""
        if not self.confirm_discard():
            return
        self.refresh()
        self.message.setText("")
        self._show_text(self.model.select(path))
        self._show_result(self.model.result)
        self.refresh()

    def reset(self) -> None:
        """Forget the selection and reload (another workspace was opened)."""
        self.model.clear()
        self._show_text("")
        self._show_result(None)
        self.message.setText("")
        self.refresh()

    def confirm_discard(self) -> bool:
        """Ask what to do with unsaved edits; ``False`` means the user cancelled."""
        if not self.model.dirty or self.model.selected is None:
            return True
        answer = self.dialogs.ask_save(
            tr("screen.unsaved", self.language, name=self.model.selected.name)
        )
        if answer == "save":
            if not self._may_save():
                return False
            self.model.save()
        elif answer == "discard":
            self._show_text(self.model.revert())
        return answer is not None

    def _show_text(self, text: str) -> None:
        self._loading = True
        self.editor.setPlainText(text)
        self._loading = False
        if self.tabs.currentIndex() != self.TOML_TAB:
            self._load_form()

    def _load_form(self) -> None:
        """Show the text on the settings page, or go to the TOML tab with the reason it cannot."""
        if self.model.selected is None:
            self.form.show_model(None)
            return
        try:
            form = FormModel.from_text(self.model.text, self.model.kinds)
        except AppError as exc:
            self.form.show_model(None)
            self.tabs.blockSignals(True)
            self.tabs.setCurrentIndex(self.TOML_TAB)
            self.tabs.blockSignals(False)
            self.message.setText(exc.text(self.language))
            return
        example = self._example(form.kind.name, self.model.selected)
        self.form.show_model(form, self.model.selected, example)

    def _example(self, kind: str, selected: Path) -> FormModel | None:
        """Return the example to compare with, as a form, or None.

        An example config is its own example; any other config is compared with the
        workspace's first example of its kind.
        """
        if selected.name.startswith("example_"):
            text: str | None = self.model.saved_text
        else:
            text = self.model.example_text(kind)
        if text is None:
            return None
        try:
            return FormModel.from_text(text, self.model.kinds)
        except AppError:  # an example the form cannot show marks nothing
            return None

    def _tab_changed(self, index: int) -> None:
        if index != self.TOML_TAB:
            self.message.setText("")
            self._load_form()

    def _form_changed(self) -> None:
        form = self.form.model
        assert form is not None  # a form changes only while it shows a config
        self.model.set_form_text(form.to_text())
        self._loading = True
        self.editor.setPlainText(self.model.text)
        self._loading = False

    def _may_save(self) -> bool:
        """Ask before a save that drops the file's comments; ``False`` means do not save."""
        if not self.model.loses_comments or self.model.selected is None:
            return True
        name = self.model.selected.name
        return self.dialogs.confirm(tr("screen.comments", self.language, name=name))

    def _edited(self) -> None:
        if not self._loading:
            self.model.set_text(self.editor.toPlainText())

    def _selected(self, item: QListWidgetItem) -> None:
        path = Path(str(item.data(_PATH_ROLE)))
        if path == self.model.selected:
            return
        if not self.confirm_discard():
            self.refresh()  # the highlight goes back to the config being edited
            return
        self.message.setText("")
        self._show_text(self.model.select(path))
        self._show_result(self.model.result)
        self.show_state()

    def _new(self) -> None:
        if not self.confirm_discard():
            return
        kinds = self.model.kind_names
        kind = (
            kinds[0]
            if len(kinds) == 1
            else self.dialogs.ask_choice(tr("screen.kind", self.language), kinds)
        )
        name = None if kind is None else self.dialogs.ask_text(tr("screen.new_name", self.language))
        if kind is None or name is None:
            return
        examples = self.model.examples(kind)
        if not examples:
            self._guard(lambda: self.model.new_from_template(kind, name))
            return
        empty = tr("screen.empty_template", self.language)
        options = [*(e.name for e in examples), empty]
        start = self.dialogs.ask_choice(tr("screen.start_from", self.language), options)
        if start is None:
            return
        if start == empty:
            self._guard(lambda: self.model.new_from_template(kind, name))
        else:
            chosen = examples[options.index(start)]
            starting = self.starting()
            self._guard(lambda: self.model.new_from_example(name, chosen, starting=starting))
            line = starting_line(self.model.starting_changes, self.language)
            if line:
                self.message.setText(line)

    def keep_explored(self, inputs: ExplorerInputs) -> None:
        """Save the explorer's inputs as an analysis of this screen and show its settings."""
        if not self.confirm_discard():
            return
        name = self.dialogs.ask_text(tr("explore.keep_name", self.language))
        if name is None:
            return
        try:
            path = keep(inputs, self.model, name)
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.refresh()
        self._show_text(self.model.text)
        self._show_result(self.model.result)
        self.views.setCurrentIndex(self.SETTINGS_VIEW)
        self.message.setText(tr("explore.kept", self.language, name=path.stem))

    def _duplicate(self) -> None:
        if not self.confirm_discard():
            return
        name = self.dialogs.ask_text(tr("screen.new_name", self.language))
        if name is not None:
            self._guard(lambda: self.model.duplicate(name))

    def _guard(self, action: Callable[[], object]) -> None:
        try:
            action()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.refresh()
        self._show_text(self.model.text)
        self._show_result(self.model.result)

    def _save(self) -> None:
        if self.model.selected is not None and not self._active() and self._may_save():
            self.model.save()

    def _validate(self) -> None:
        if not self._may_save():
            return
        ok, message = self.model.validate()
        if ok:
            name, _, kind = message.rpartition(" (")
            text = tr("screen.valid", self.language, name=name, kind=kind.rstrip(")"))
        else:
            text = tr("screen.invalid", self.language, error=message)
        self.message.setText(text)

    def _run(self) -> None:
        if not self._may_save():
            return
        if self.model.output_exists() and self.model.selected is not None:
            question = tr("screen.overwrite", self.language, name=self.model.selected.name)
            if not self.dialogs.confirm(question):
                return
        try:
            entry = self.queue.add(self.model.prepare_run())
        except AppError as exc:
            self.model.status = "idle"
            self.message.setText(exc.text(self.language))
            self._enable()
            return
        self.on_queue([entry])

    def _cancel(self) -> None:
        entry = self._entry()
        if entry is not None and entry.state in ACTIVE:
            self.queue.cancel(entry)
            self.on_queue([entry])

    # ------------------------------------------------------------------------ the queue
    def queue_changed(self, changed: list[QueueEntry]) -> None:
        """Follow the queue: show how a run of the selected config ended, or its state."""
        selected = self.model.selected
        ended = [e for e in changed if e.state not in ACTIVE and e.kind in self.model.kind_names]
        for entry in ended:
            if entry.config == selected:
                self._ended(entry)
        if ended:
            self.refresh()
        self.show_state()

    def show_state(self) -> None:
        """Show the place in line, or the seconds run, of the selected config's entry."""
        entry = self._entry()
        if entry is not None and entry.state == WAITING:
            self.model.status = WAITING
            position = self.queue.position(entry)
            self.message.setText(tr("screen.waiting", self.language, position=position))
        elif entry is not None and entry.state == RUNNING:
            self.model.status = RUNNING
            seconds = self.queue.elapsed(entry)
            self.message.setText(tr("screen.running", self.language, seconds=seconds))
        self._enable()

    def _ended(self, entry: QueueEntry) -> None:
        if entry.result is not None:
            view = self.model.finish(entry.result)
            self._show_result(view)
            if self.model.status == "done":
                status = tr_value("status", view.status, self.language)
                text = tr("screen.done", self.language, status=status)
                text = f"{text} {entry.note_text(self.language)}".strip()  # e.g. cancelled too late
            else:
                text = tr("screen.failed", self.language, error=self.model.error)
            self.message.setText(text)
        elif entry.state == CANCELLED:
            self.model.status = CANCELLED
            self.message.setText(entry.note_text(self.language))
        else:
            self.model.fail(entry.note_text(self.language))
            self.message.setText(tr("screen.failed", self.language, error=self.model.error))

    def _entry(self) -> QueueEntry | None:
        selected = self.model.selected
        return None if selected is None else self.queue.latest(selected)

    def _active(self) -> bool:
        entry = self._entry()
        return entry is not None and entry.state in ACTIVE

    def _enable(self) -> None:
        selected = self.model.selected is not None
        idle = not self._active()
        for button in (self.save_button, self.validate_button, self.duplicate_button):
            button.setEnabled(selected and idle)
        self.run_button.setEnabled(selected and idle)
        self.cancel_button.setEnabled(not idle)
        self.new_button.setEnabled(self.model.workspace.root is not None)
        self.editor.setReadOnly(not idle or not selected)
        self.form.setEnabled(idle and selected)


class QueueScreen(QWidget):
    """The session's runs: waiting, running and finished, with *Cancel* (design 12.2b)."""

    def __init__(
        self,
        queue: RunQueue,
        dialogs: Dialogs,
        language: str,
        on_queue: Callable[[list[QueueEntry]], None],
    ) -> None:
        """Build the screen; ``on_queue`` is called with the entries it cancelled."""
        super().__init__()
        self.queue = queue
        self.dialogs = dialogs
        self.language = language
        self.on_queue = on_queue
        self.table = striped(QTableWidget())
        self.cancel_button = QPushButton(tr("queue.cancel", language))
        self.open_button = QPushButton(tr("queue.open", language))
        self.clear_button = QPushButton(tr("queue.clear", language))
        self.cancel_button.clicked.connect(self._cancel)
        self.open_button.clicked.connect(self._open)
        self.clear_button.clicked.connect(self._clear)
        buttons = QHBoxLayout()
        for button in (self.cancel_button, self.open_button, self.clear_button):
            buttons.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addLayout(buttons)

    def refresh(self) -> None:
        """Show every entry with its state, time and note; the selected row stays."""
        row = self.table.currentRow()
        lang = self.language
        rows = [
            (
                e.number,
                e.config.name,
                e.kind,
                tr_value("state", e.state, lang),
                self.queue.elapsed(e),
                e.note_text(lang),
            )
            for e in self.queue.entries
        ]
        fill_table(self.table, tr("queue.columns", lang).split("|"), rows, lang)
        if 0 <= row < len(rows):
            self.table.setCurrentCell(row, 0)

    def _selected(self) -> QueueEntry | None:
        row = self.table.currentRow()
        return self.queue.entries[row] if 0 <= row < len(self.queue.entries) else None

    def _cancel(self) -> None:
        entry = self._selected()
        if entry is not None and entry.state in ACTIVE:
            self.queue.cancel(entry)
            self.on_queue([entry])

    def _open(self) -> None:
        entry = self._selected()
        if entry is not None and entry.output_dir.is_dir():
            self.dialogs.open_path(entry.output_dir)

    def _clear(self) -> None:
        self.queue.clear_finished()
        self.refresh()


class HistoryScreen(QWidget):
    """Every recorded run, newest first."""

    def __init__(self, model: HistoryViewModel, dialogs: Dialogs, language: str) -> None:
        """Build the screen."""
        super().__init__()
        self.model = model
        self.dialogs = dialogs
        self.language = language
        self.table = striped(QTableWidget())
        self.message = QLabel("")
        self.open_button = QPushButton(tr("history.open", language))
        self.open_button.clicked.connect(self._open)
        self.empty = empty_note(tr("history.empty", language))
        layout = QVBoxLayout(self)
        layout.addWidget(self.empty)
        layout.addWidget(self.table)
        layout.addWidget(self.open_button)
        layout.addWidget(self.message)

    def refresh(self) -> None:
        """Reload the records."""
        try:
            runs = self.model.refresh()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.message.setText("")
        lang = self.language
        rows = [
            (
                timestamp_text(r.finished, lang),
                r.name,
                r.kind,
                tr_value("status", r.status, lang),
                r.configurations_tried,
                r.output_dir,
                r.error,
            )
            for r in runs
        ]
        fill_table(self.table, tr("history.columns", lang).split("|"), rows, lang)
        self.empty.setVisible(not rows)

    def _open(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self.model.runs):
            self.dialogs.open_path(self.model.runs[row].output_dir)


class DataScreen(QWidget):
    """The workspace's data in plain words; the files with provenance under *Details*.

    Each dataset is shown by its name, how long ago it was updated, its source and its terms
    of use; what the workspace's analyses need and miss comes next (design note 14.6b, R11).
    The technical listing (every file, its size and SHA-256) is folded under *Details*. Files
    downloaded by hand are imported here.
    """

    def __init__(self, model: DataViewModel, dialogs: Dialogs, language: str) -> None:
        """Build the screen."""
        super().__init__()
        self.model = model
        self.dialogs = dialogs
        self.language = language
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.plain = QTreeWidget()  # the datasets by name, under their source (design 22.9)
        self.plain.setHeaderLabels(tr("data.by_source", language).split("|"))
        self.plain.setUniformRowHeights(True)
        self.needs = QLabel("")
        self.needs.setWordWrap(True)
        self.table = striped(QTableWidget())  # the technical listing
        self.details_button = QPushButton(tr("data.details", language))
        self.details_button.setCheckable(True)
        self.details_button.toggled.connect(self.table.setVisible)
        self.table.setVisible(False)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.import_button = QPushButton(tr("data.import", language))
        self.import_button.clicked.connect(self._import)
        # Downloads from the official sites, in the background (design note 14.6b, R7b).
        self.download_hint = QLabel(tr("data.download_hint", language))
        self.download_hint.setWordWrap(True)
        self.download_hint.setProperty("role", "caption")
        self.missing_button = QPushButton("")
        self.missing_button.setProperty("role", "primary")
        self.missing_button.clicked.connect(self._download_missing)
        self.refresh_data_button = QPushButton("")
        self.refresh_data_button.clicked.connect(self._download_stored)
        self.by_hand = QLabel("")
        self.by_hand.setWordWrap(True)
        self.progress = QLabel("")
        self.progress.setWordWrap(True)
        self.runner = DownloadRunner(self._downloaded, self._downloads_done)
        self._missing: tuple[str, ...] = ()
        self._stored: tuple[str, ...] = ()
        layout = QVBoxLayout(self)
        self.empty = empty_note(tr("data.empty", language))
        layout.addWidget(self.empty)
        layout.addWidget(self.summary)
        layout.addWidget(self.plain, 2)
        layout.addWidget(_section(tr("data.needs", language)))
        layout.addWidget(self.needs)
        layout.addWidget(self.details_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.table, 2)
        layout.addWidget(_section(tr("data.download_section", language)))
        layout.addWidget(self.download_hint)
        downloads = QHBoxLayout()
        downloads.addWidget(self.missing_button)
        downloads.addWidget(self.refresh_data_button)
        downloads.addWidget(self.import_button)
        downloads.addStretch(1)
        layout.addLayout(downloads)
        layout.addWidget(self.by_hand)
        layout.addWidget(self.progress)
        layout.addWidget(self.message)

    def _import(self) -> None:
        path = self.dialogs.pick_file(tr("data.import", self.language))
        dataset = None if path is None else self.dialogs.ask_text(tr("data.dataset", self.language))
        if path is None or dataset is None:
            return
        try:
            self.model.import_file(path, dataset)
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.refresh()
        self.message.setText(
            tr("data.imported", self.language, name=path.name, dataset=dataset.strip())
        )

    def refresh(self) -> None:
        """Reload the raw store listing."""
        try:
            files = self.model.refresh()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        lang = self.language
        rows = [
            (
                f.source,
                f.dataset,
                date_text(f.retrieved_at.date(), lang),
                f.age_days,
                tr("data.latest", lang) if f.latest else "",
                f.size_bytes,
                f.sha256[:12],
                f.terms,
            )
            for f in files
        ]
        fill_table(self.table, tr("data.columns", lang).split("|"), rows, lang)
        state = self.model.state()
        self.empty.setVisible(not rows and not state.broken_link)
        if state.broken_link:  # said instead of "no data yet" (22.12, B9)
            self.message.setText(_data_summary(state, lang))
        self._show_sources([f for f in files if f.latest])
        for part in (self.summary, self.plain, self.needs, self.details_button):
            part.setVisible(bool(rows))
        self.table.setVisible(bool(rows) and self.details_button.isChecked())
        self.summary.setText(_data_summary(state, lang))
        needs = self.model.needs()
        lines = [
            tr("data.needs_line", lang, name=name,
               datasets=", ".join(dataset_name(d, lang) for d in missing))
            for name, missing in needs
        ]  # fmt: skip
        self.needs.setText("\n".join(lines) if lines else tr("data.needs_none", lang))
        self._show_downloads()

    def _show_sources(self, newest: Sequence[RawFileEntry]) -> None:
        """List the newest file of each dataset under its source, both by name.

        A dataset no analysis uses yet has no name in words: those are counted, not listed
        (the technical details have them all).
        """
        lang = self.language
        sources: dict[str, list[RawFileEntry]] = {}
        for f in newest:
            sources.setdefault(tr_value("source", f.source, lang), []).append(f)
        self.plain.clear()
        for source, files in sorted(sources.items()):
            age = age_text(min(f.age_days for f in files), lang)
            count = len(files)
            top = QTreeWidgetItem([tr("data.source_line", lang, source=source, count=count), age])
            font = top.font(0)
            font.setBold(True)
            top.setFont(0, font)
            named = [(dataset_name(f.dataset, lang), f) for f in files]
            for name, f in sorted((n, f) for n, f in named if n != f.dataset):
                item = QTreeWidgetItem([name, age_text(f.age_days, lang), f.terms])
                item.setToolTip(2, f.terms)
                top.addChild(item)
            unused = sum(name == f.dataset for name, f in named)
            if unused:
                item = QTreeWidgetItem([tr("data.unused", lang, count=unused)])
                item.setToolTip(0, tr("data.unused_tip", lang))
                top.addChild(item)
            self.plain.addTopLevelItem(top)
            top.setExpanded(True)
        self.plain.setColumnWidth(0, 460)
        self.plain.resizeColumnToContents(1)

    # ------------------------------------------------------------------------ downloads
    def _show_downloads(self) -> None:
        """Offer what the analyses miss and the datasets that can be updated."""
        lang = self.language
        self._missing, by_hand = self.model.missing_downloads()
        self._stored = self.model.stored_downloads()
        self.missing_button.setText(tr("data.download_missing", lang, count=len(self._missing)))
        self.refresh_data_button.setText(tr("data.download_refresh", lang,
                                            count=len(self._stored)))  # fmt: skip
        running = self.runner.running
        self.missing_button.setEnabled(bool(self._missing) and not running)
        self.refresh_data_button.setEnabled(bool(self._stored) and not running)
        names = ", ".join(dataset_name(d, lang) for d in by_hand)
        self.by_hand.setText(tr("data.by_hand", lang, datasets=names) if by_hand else "")
        self.by_hand.setVisible(bool(by_hand))

    def _download_missing(self) -> None:
        self._start_download(self._missing)

    def _download_stored(self) -> None:
        self._start_download(self._stored)

    def _start_download(self, datasets: tuple[str, ...]) -> None:
        self.runner.start(self.model.download_job(datasets))
        self.missing_button.setEnabled(False)
        self.refresh_data_button.setEnabled(False)
        self.progress.setText(tr("download.started", self.language, count=len(datasets)))

    def _downloaded(self, result: DownloadResult) -> None:
        name = dataset_name(result.dataset, self.language)
        key = "download.one_ok" if result.ok else "download.one_failed"
        line = tr(key, self.language, name=name, error=result.error or "")
        self.progress.setText(f"{self.progress.text()}\n{line}")

    def _downloads_done(self, results: list[DownloadResult]) -> None:
        ok = sum(r.ok for r in results)
        line = tr("download.done", self.language, ok=ok, count=len(results))
        self.progress.setText(f"{self.progress.text()}\n{line}")
        self.refresh()


def age_text(days: int, language: str) -> str:
    """Say how long ago a file was updated: *today*, *yesterday*, *3 days ago*."""
    if days <= 0:
        return tr("data.age_today", language)
    if days == 1:
        return tr("data.age_yesterday", language)
    return tr("data.age_days", language, days=days)


def _data_summary(state: WorkspaceData, language: str) -> str:
    """Say how many building-block datasets the workspace holds and how old (Home and Data).

    A broken link to the data comes first: it is not an empty store (22.12, B9).
    """
    if state.broken_link:
        return tr("home.data_broken", language, target=state.broken_link)
    if not state.stored:
        return tr("home.data_none", language)
    ages = [age for _, age in state.stored]
    return tr("home.data_state", language, count=len(state.stored), newest=min(ages),
              oldest=max(ages))  # fmt: skip


class SettingsScreen(QWidget):
    """Language, recent workspaces and information about the app."""

    def __init__(
        self,
        settings: SettingsViewModel,
        workspace: WorkspaceViewModel,
        language: str,
        *,
        settings_file: str,
        on_language: Callable[[str], bool],
        on_recent_change: Callable[[], None],
        open_other: Callable[[], None],
        on_look: Callable[[], None] = lambda: None,
        on_runs: Callable[[int], None] = lambda _count: None,
        pick_folder: Callable[[str], Path | None] = lambda _title: None,
    ) -> None:
        """Build the screen.

        ``on_language`` applies a choice and returns ``False`` when it was refused;
        ``open_other`` asks for another working folder; ``on_look`` draws the window again
        with a new appearance and ``on_runs`` lets more runs go at once (design note 22.10d).
        """
        super().__init__()
        self.settings = settings
        self.workspace = workspace
        self.language = language
        self.on_language = on_language
        self.on_recent_change = on_recent_change
        self.languages = QComboBox()
        for code in LANGUAGES:
            self.languages.addItem(tr(f"language.{code}", language), code)
        self.languages.setCurrentIndex(LANGUAGES.index(language))
        self.languages.currentIndexChanged.connect(self._language_chosen)
        self.folder = QLabel("")
        self.folder.setWordWrap(True)
        self.open_button = QPushButton(tr("settings.open_other", language))
        self.open_button.clicked.connect(open_other)
        self.recent = QListWidget()
        self.recent.setMaximumHeight(160)
        self.remove_button = QPushButton(tr("settings.remove", language))
        self.clear_button = QPushButton(tr("settings.clear", language))
        self.remove_button.clicked.connect(self._remove)
        self.clear_button.clicked.connect(self._clear)
        self.about = QLabel(
            tr(
                "settings.version",
                language,
                version=app_version(),
                python=platform.python_version(),
                qt=qVersion(),
            )
        )
        self.file_label = QLabel(tr("settings.file", language, path=settings_file))
        self.file_label.setWordWrap(True)
        disclaimer = QLabel(tr("app.disclaimer", language))
        disclaimer.setWordWrap(True)
        buttons = QHBoxLayout()
        buttons.addWidget(self.remove_button)
        buttons.addWidget(self.clear_button)
        content = QWidget()
        area = QScrollArea()  # a small window scrolls: it is never forced to grow
        area.setWidgetResizable(True)
        area.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(area)
        layout = QVBoxLayout(content)
        layout.setSpacing(8)
        layout.addWidget(_section(tr("settings.language", language)))
        layout.addWidget(self.languages, alignment=Qt.AlignmentFlag.AlignLeft)
        self.preferences = PreferencesPanel(
            settings, language, on_look=on_look, on_runs=on_runs, pick_folder=pick_folder
        )
        layout.addWidget(self.preferences)
        layout.addWidget(_section(tr("settings.folder", language)))
        layout.addWidget(self.folder)
        layout.addWidget(self.open_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(_section(tr("settings.recent", language)))
        layout.addWidget(self.recent)
        layout.addLayout(buttons)
        layout.addWidget(_section(tr("settings.about", language)))
        layout.addWidget(self.about)
        layout.addWidget(disclaimer)
        layout.addWidget(self.file_label)
        layout.addStretch()
        self.refresh()

    def refresh(self) -> None:
        """Show the working folder, and list the recent workspaces."""
        current = self.workspace.root
        self.folder.setText(tr("home.none", self.language) if current is None else str(current))
        self.recent.clear()
        for entry in self.settings.recent():
            text = str(entry.path)
            item = QListWidgetItem(
                text if entry.exists else tr("home.missing", self.language, path=text)
            )
            item.setData(_PATH_ROLE, text)
            self.recent.addItem(item)

    def _language_chosen(self, index: int) -> None:
        code = str(self.languages.itemData(index))
        if code != self.language and not self.on_language(code):
            self.languages.blockSignals(True)
            self.languages.setCurrentIndex(LANGUAGES.index(self.language))
            self.languages.blockSignals(False)

    def _remove(self) -> None:
        item = self.recent.currentItem()
        if item is not None:
            self.settings.forget(Path(str(item.data(_PATH_ROLE))))
            self.refresh()
            self.on_recent_change()

    def _clear(self) -> None:
        self.settings.clear_recent()
        self.refresh()
        self.on_recent_change()
