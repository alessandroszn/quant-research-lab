"""The page of one kind of analysis: its configs, their settings and their results."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from qrlab_app import preferences
from qrlab_app.compare_widgets import CompareView
from qrlab_app.controls import ListPicker, ViewSwitch, show_when
from qrlab_app.display import (
    readable_name,
    run_time_text,
    timestamp_text,
    utc_text,
)
from qrlab_app.explorer import ExplorerInputs, keep
from qrlab_app.explorer_widgets import ExplorerView, Submit
from qrlab_app.form import FormModel
from qrlab_app.preferences import Preferences
from qrlab_app.runs import ACTIVE, CANCELLED, RUNNING, WAITING, QueueEntry, RunQueue
from qrlab_app.screen_parts import PATH_ROLE, empty_note
from qrlab_app.settings_view import SettingsView
from qrlab_app.starting_words import starting_line
from qrlab_app.strings import tr, tr_value
from qrlab_app.viewmodels import (
    AppError,
    ConfigSummary,
    ExperimentViewModel,
    ResultView,
    RunChoice,
)
from qrlab_app.widgets import Dialogs, FirstStep, ResultsPanel

__all__ = ["ExperimentScreen", "config_title"]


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
        about: str = "",
    ) -> None:
        """Build the screen around its view-model.

        *Run* adds the selected config to ``queue`` (design 12.2b); ``on_queue`` is called
        with the entries this screen changed, so the window can start the next run. With
        ``explore``, the screen gains the options explorer's tab (17.7c), whose runs start
        through ``submit`` (a worker thread by default). ``about`` is what the page is for, said
        while it has no analysis (design note 22.15, D).
        """
        super().__init__()
        self.starting: Callable[[], Mapping[str, object]] = dict  # the settings' values
        self.model = model
        self.dialogs = dialogs
        self.language = language
        self.queue = queue
        self.on_queue = on_queue
        self._loading = False
        # Opens a lab project on its own page; set by the window (design note 22.13).
        self.open_project: Callable[[str], None] = lambda name: None
        # Leads to the catalogue; False without one: the page then asks (design note 22.18, C).
        self.show_catalogue: Callable[[], bool] = lambda: False
        self.open_data: Callable[[], None] = lambda: None  # the page *Data*, after a failure
        self._form_due = False  # the settings page still shows an earlier text
        self.everything = True  # the full version: see show_all
        self.configs = QListWidget()
        self.configs.itemClicked.connect(self._selected)
        # The list opens from a drop-down; the projects have one of their own (22.15, E).
        self.picker = ListPicker(self.configs, tr("screen.configs", language))
        self.configs.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.configs.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.configs.setWordWrap(True)  # a long name wraps instead of being cut (22.12, B6)
        self.groups = QComboBox()
        self.groups.setAccessibleName(tr("screen.groups", language))
        self.groups.setToolTip(tr("screen.groups", language))
        self.groups.setMinimumWidth(120)  # gives way before the buttons do
        self.groups.activated.connect(self._group_picked)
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
        self.results.failure.act = self._help_after_failure
        # The analysis's runs, the latest first, and two of them compared (design 14.6b, R10).
        self.choices: list[RunChoice] = []
        self._listed: list[ConfigSummary] = []
        self.compare_view: CompareView | None = None
        self.run_picker = QComboBox()
        self.run_picker.setAccessibleName(tr("runs.label", language))
        self.run_picker.setToolTip(tr("runs.label", language))
        # Gives way to the analysis's name: the open list shows a run's time whole.
        self.run_picker.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.run_picker.setMinimumContentsLength(12)
        self.run_picker.currentIndexChanged.connect(self._run_picked)
        self.compare_button = QPushButton(tr("runs.compare", language))
        self.compare_button.clicked.connect(self._compare)
        self.invented_note = QLabel(tr("catalogue.invented", language))
        self.invented_note.setProperty("role", "banner")
        self.invented_note.setWordWrap(True)
        self.invented_note.setVisible(False)
        self.earlier_note = QLabel("")
        self.earlier_note.setProperty("role", "banner")
        self.earlier_note.setWordWrap(True)
        self.earlier_note.setVisible(False)
        self.runs_row = QWidget()
        runs_layout = QHBoxLayout(self.runs_row)
        runs_layout.setContentsMargins(0, 0, 0, 0)
        runs_layout.addWidget(self.run_picker, 1)
        runs_layout.addWidget(self.compare_button)
        results_page = QWidget()
        results_layout = QVBoxLayout(results_page)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.addWidget(self.invented_note)
        results_layout.addWidget(self.earlier_note)
        results_layout.addWidget(self.results, 1)

        # An analysis of a lab project is shown here and changed there (design note 22.13, C1).
        self.project_note = QLabel("")
        self.project_note.setWordWrap(True)
        self.project_button = QPushButton(tr("screen.open_project", language))
        self.project_button.clicked.connect(lambda: self.open_project(self.model.project))
        self.project_row = QWidget()
        project_layout = QHBoxLayout(self.project_row)
        project_layout.setContentsMargins(0, 0, 0, 0)
        project_layout.addWidget(self.project_note, 1)
        project_layout.addWidget(self.project_button)

        self.empty = empty_note(tr("screen.empty", language))
        centre = QWidget()
        centre_layout = QVBoxLayout(centre)
        centre_layout.addWidget(self.tabs)
        row = QHBoxLayout()
        for button in (self.save_button, self.validate_button, self.duplicate_button,
                       self.refresh_button):  # fmt: skip
            row.addWidget(button)
        row.addStretch(1)
        centre_layout.addLayout(row)
        # One view at a time, in place of the others: its buttons are in the top row (22.15, E).
        self.views = QTabWidget()
        self.views.addTab(results_page, tr("screen.results_tab", language))
        self.views.addTab(centre, tr("screen.settings_tab", language))
        self.explorer: ExplorerView | None = None
        if explore:
            self.explorer = ExplorerView(language, self.keep_explored, submit=submit)
            self.views.addTab(self.explorer, tr("screen.explore_tab", language))
        self.views.currentChanged.connect(lambda _: self._settle_form())
        self.views.currentChanged.connect(lambda _: self._show_runs())
        self.switch = ViewSwitch(
            self.views, [self.views.tabText(i) for i in range(self.views.count())]
        )
        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(self.groups)
        top.addWidget(self.picker, 1)
        # On the same line, unless a larger text needs the width (a window of 1,280 pixels).
        one_line = preferences.current().text_points <= Preferences().text_points
        if one_line:
            top.addWidget(self.runs_row, 1)
        top.addWidget(self.new_button)
        for part in (self.switch, self.cancel_button, self.run_button):
            top.addWidget(part)
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(10)
        page_layout.addLayout(top)
        if not one_line:
            page_layout.addWidget(self.runs_row)
        page_layout.addWidget(self.empty)
        page_layout.addWidget(self.project_row)
        page_layout.addWidget(self.views, 1)
        self.first_step = FirstStep(
            tr("screen.nothing_title", language),
            "\n\n".join(t for t in (about, tr("screen.nothing_yet", language)) if t),
            tr("screen.new", language),
            self._new,
        )
        self.pages = QStackedWidget()  # without an analysis, only the first step (22.9)
        self.pages.addWidget(page)
        self.pages.addWidget(self.first_step)
        layout = QVBoxLayout(self)
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.message)
        self._enable()

    # ------------------------------------------------------------------------ the two versions
    def show_all(self, everything: bool) -> None:
        """Show the file's text and the earlier runs, or not (design note 22.15, B)."""
        self.everything = everything
        self._show_file_tab()
        self._show_runs()

    def _show_runs(self) -> None:
        """Offer the runs beside the analysis's name, where their results are in sight."""
        there = self.views.currentIndex() == self.RESULTS_VIEW
        show_when(self.runs_row, self.everything and there and bool(self.choices))

    def _show_file_tab(self) -> None:
        """Hide the file's text in the easy version, unless the settings page cannot show it."""
        needed = self.everything or self.tabs.currentIndex() == self.TOML_TAB
        self.tabs.setTabVisible(self.TOML_TAB, needed)

    # ------------------------------------------------------------------------ actions
    def _show_result(self, view: ResultView | None) -> None:
        """Show a result in the Results tab, or the settings when there is none."""
        self.results.show_result(view)
        self.views.setCurrentIndex(self.RESULTS_VIEW if view is not None else self.SETTINGS_VIEW)
        show_when(self.invented_note, view is not None and self.model.invented)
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
        self._show_runs()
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
        self._listed = self.model.summaries()
        for summary in self._listed:  # by name, with the last run (14.6b, R10)
            mark = "" if summary.valid else "  ⚠"
            if summary.finished is None or summary.status is None:
                last = full = tr("screen.never_run", language)
            else:
                status = tr_value("status", summary.status, language)
                # To the minute in the list, to the second in the tooltip (22.12, B6).
                last = f"{timestamp_text(summary.finished, language)} \N{MIDDLE DOT} {status}"
                full = f"{utc_text(summary.finished, language)} \N{MIDDLE DOT} {status}"
            item = QListWidgetItem(f"{config_title(summary)}{mark}\n{last}")
            item.setData(PATH_ROLE, str(summary.path))
            item.setToolTip(summary.error or f"{summary.name}\n{full}\n{summary.path.name}")
            self.configs.addItem(item)
            if summary.path == self.model.selected:
                self.configs.setCurrentItem(item)
        self._fill_groups()
        self.empty.setVisible(not entries)
        # The Options page has its explorer, useful without any analysis.
        self.pages.setCurrentIndex(0 if entries or self.explorer is not None else 1)
        self._enable()

    # ------------------------------------------------------------------------ the projects
    def _project_of(self, path: str) -> str:
        """Return the project of a listed analysis; empty for one of the folder's own."""
        return next((s.project for s in self._listed if str(s.path) == path), "")

    def _fill_groups(self) -> None:
        """List the projects with an analysis here; one alone needs no choice."""
        names = sorted({s.project for s in self._listed})
        self.groups.clear()
        for name in names:
            words = readable_name(name) if name else tr("screen.own", self.language)
            self.groups.addItem(words, name)
        show_when(self.groups, len(names) > 1)
        self._show_group()

    def _show_group(self) -> None:
        """Keep in the list the analyses of the project of the one shown."""
        self.groups.setCurrentIndex(self.groups.findData(self.model.project))
        chosen = self.groups.currentData()
        for row in range(self.configs.count()):
            path = str(self.configs.item(row).data(PATH_ROLE))
            other = chosen is not None and self._project_of(path) != chosen
            self.configs.setRowHidden(row, self.model.selected is not None and other)
        self.picker.show_current()

    def _group_picked(self, _index: int) -> None:
        """Show the analysis of the project chosen that ran last, or its first."""
        name = str(self.groups.currentData())
        inside = [s for s in self._listed if s.project == name]
        if name != self.model.project and inside:
            chosen = max(inside, key=lambda s: str(s.finished or ""))
            row = next(
                r
                for r in range(self.configs.count())
                if str(self.configs.item(r).data(PATH_ROLE)) == str(chosen.path)
            )
            self._selected(self.configs.item(row))
        self._show_group()  # also puts the box back when the user stayed

    def shown(self) -> None:
        """Show an analysis when the page comes in sight: never an empty page (design 22.9).

        The one selected, else the one that ran last on its results; when none ever ran, the
        first one on its settings.
        """
        if self.model.selected is None:
            self.show_newest()

    def show_newest(self) -> None:
        """Show the analysis that ran last, a project's included: Home's questions lead here."""
        self.refresh()
        summaries = self.model.summaries()
        if not summaries:
            return
        ran = [s for s in summaries if s.finished is not None]
        chosen = max(ran, key=lambda s: str(s.finished)) if ran else summaries[0]
        if chosen.path != self.model.selected:
            if not self.confirm_discard():
                return
            self._open(chosen.path)
        if not ran:
            self.message.setText(tr("screen.first_run", self.language))

    def open_config(self, path: Path) -> None:
        """Show ``path`` in the editor (a config another screen created)."""
        if not self.confirm_discard():
            return
        self.refresh()
        self._open(path)

    def _open(self, path: Path) -> None:
        """Select ``path`` in the list just read, and show it."""
        self.message.setText("")
        self._show_text(self.model.select(path))
        self._show_result(self.model.result)
        for row in range(self.configs.count()):
            item = self.configs.item(row)
            if str(item.data(PATH_ROLE)) == str(self.model.selected):
                self.configs.setCurrentItem(item)
        self._show_group()
        self._enable()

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
        self._form_due = True
        self._settle_form()

    def _settle_form(self) -> None:
        """Build the settings page when it is in sight, not under the results (22.13)."""
        there = self.views.currentIndex() == self.SETTINGS_VIEW
        if self._form_due and there and self.tabs.currentIndex() != self.TOML_TAB:
            self._load_form()

    def _load_form(self) -> None:
        """Show the text on the settings page, or go to the TOML tab with the reason it cannot."""
        self._form_due = False
        if self.model.selected is None:
            self.form.show_model(None)
            return
        try:
            form = FormModel.from_text(self.model.text, self.model.kinds)
        except AppError as exc:
            self.form.show_model(None)
            self.tabs.blockSignals(True)
            self.tabs.setTabVisible(self.TOML_TAB, True)  # the only place left to correct it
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
        path = Path(str(item.data(PATH_ROLE)))
        if path == self.model.selected:
            return
        if not self.confirm_discard():
            self.refresh()  # the highlight goes back to the config being edited
            return
        self.message.setText("")
        self.configs.setCurrentItem(item)
        self._show_text(self.model.select(path))
        self._show_result(self.model.result)
        self._show_group()
        self.show_state()

    def _new(self) -> None:
        """Show this page's analyses in the catalogue; ask here where there is none."""
        if not self.show_catalogue():
            self.new_from(choices=True)

    def new_from(self, *, choices: bool) -> None:
        """Ask for a name and start an analysis: from an example too with ``choices``."""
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
        examples = self.model.examples(kind) if choices else []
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
            self.results.show_failure(str(self.model.error))
            self.views.setCurrentIndex(self.RESULTS_VIEW)

    def _help_after_failure(self, what: str) -> None:
        """Lead where a failed run can be put right (design note 22.22)."""
        if what == "data":
            self.open_data()
        elif what == "ledger":
            try:
                done = self.model.repair_ledger()
            except AppError as exc:
                self.message.setText(exc.text(self.language))
                return
            self.results.failure.setVisible(False)
            self.message.setText(
                tr("ledger.repaired", self.language, kept=done.kept, unreadable=done.unreadable,
                   restored=done.restored, file=done.set_aside.name)
            )  # fmt: skip
        else:
            self.views.setCurrentIndex(self.SETTINGS_VIEW)

    def _entry(self) -> QueueEntry | None:
        selected = self.model.selected
        return None if selected is None else self.queue.latest(selected)

    def _active(self) -> bool:
        entry = self._entry()
        return entry is not None and entry.state in ACTIVE

    def _enable(self) -> None:
        selected = self.model.selected is not None
        idle = not self._active()
        project = self.model.project
        own = selected and not project
        for button in (self.save_button, self.validate_button, self.run_button):
            button.setEnabled(own and idle)
        self.duplicate_button.setEnabled(selected and idle)
        self.project_row.setVisible(bool(project))
        if project:
            name = readable_name(project)
            self.project_note.setText(tr("screen.of_project", self.language, name=name))
        self.cancel_button.setEnabled(not idle)
        show_when(self.cancel_button, not idle)
        self.new_button.setEnabled(self.model.workspace.root is not None)
        self.editor.setReadOnly(not idle or not own)
        self.form.setEnabled(idle and own)


def config_title(summary: ConfigSummary) -> str:
    """Return an analysis's name in words; a project's says the project and the portfolio."""
    if not summary.project:
        return readable_name(summary.name)
    _, _, candidate = summary.path.stem.partition("-")  # history-classico_60_40, future
    project = readable_name(summary.project)
    return f"{project} \N{MIDDLE DOT} {readable_name(candidate)}" if candidate else project
