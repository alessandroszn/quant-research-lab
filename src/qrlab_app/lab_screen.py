"""The Lab screen: compare candidate portfolios across the analyses (14.6, 14.6b step R7).

The screen shows a project and forwards every edit to :class:`qrlab_app.lab.LabViewModel`;
checking it, its configs, the candidates' sums and the comparison are the library's. *Run
all* writes the project's configs and puts them in the same queue as every other run.

The *Protection* box (design note 17.7c, step 17.7d) lists the project's protected sleeves;
its dialog (:class:`SleeveDialog`) only writes a sleeve's table, which the library checks on
*Check*. A sleeve is one more row of the weights table.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.dataset_names import dataset_name
from qrlab.experiments.guided import block_facts
from qrlab.experiments.lab_cards import LabCard, LabQuestion
from qrlab.experiments.lab_projects import ANALYSES, EURO_HISTORY_CHOICES
from qrlab.experiments.labels import format_value
from qrlab.experiments.setting_names import choice_help, choice_name, setting_name
from qrlab_app.block_picker import BlockPicker
from qrlab_app.chart_widgets import ChartView
from qrlab_app.charts import ChartModel
from qrlab_app.controls import ListPicker, ViewSwitch, show_when
from qrlab_app.display import readable_name, readable_names
from qrlab_app.download_widgets import DownloadRunner
from qrlab_app.downloads import DownloadResult
from qrlab_app.guided import percent_text
from qrlab_app.lab import MAX_CANDIDATES, MAX_SLEEVES, SHARED, LabViewModel
from qrlab_app.runs import ACTIVE, QueueEntry, RunQueue
from qrlab_app.settings_view import SettingsView
from qrlab_app.simple_screen import CompareScreen
from qrlab_app.strings import tr, tr_value
from qrlab_app.theme import current_palette
from qrlab_app.viewmodels import AppError
from qrlab_app.widgets import Dialogs, fill_table

__all__ = ["LabScreen", "SleeveAsker", "SleeveDialog"]

SleeveAsker = Callable[
    [list[str], str | None, Mapping[str, Any] | None], tuple[str, dict[str, Any]] | None
]
"""Ask for a sleeve: the project's blocks, the name and table to edit (``None``: a new one)."""


_EURO_KEY = ("euro_before_1999",)
_NAME_ROLE = Qt.ItemDataRole.UserRole  # a project's own name, under the words shown


class LabScreen(QWidget):
    """A project at a time: in brief, every analysis, or its settings in tabs."""

    BRIEF_VIEW = 0
    COMPARE_VIEW = 1
    PROJECT_VIEW = 2
    CANDIDATES_TAB = 1

    def __init__(
        self,
        model: LabViewModel,
        dialogs: Dialogs,
        language: str,
        queue: RunQueue,
        on_queue: Callable[[list[QueueEntry]], None],
        brief: CompareScreen,
    ) -> None:
        """Build the screen; *Run all* adds to ``queue`` and tells ``on_queue``.

        ``brief`` is the first view: the same few numbers side by side (design note 22.13, C2).
        """
        super().__init__()
        self.model = model
        self.dialogs = dialogs
        self.language = language
        self.queue = queue
        self.on_queue = on_queue
        self.brief = brief
        self._loading = False
        self._drawn: str | None = None  # the project the tabs show
        self._redraw_pending = False  # a redraw waits for the next turn of the loop
        self.configs: set[Path] = set()  # this screen's runs in the queue
        lang = language
        self.everything = True  # the full version: see show_all
        # ---- at the top: the projects, in a drop-down (design note 22.15, E)
        self.projects = QListWidget()
        self.picker = ListPicker(self.projects, tr("lab.projects", lang))
        self.projects.itemClicked.connect(self._selected)
        self.new_button = QPushButton(tr("lab.new", lang))
        self.duplicate_button = QPushButton(tr("screen.duplicate", lang))
        self.example_button = QPushButton(tr("lab.example", lang))
        self.new_button.clicked.connect(self._new)
        self.duplicate_button.clicked.connect(self._duplicate)
        self.example_button.clicked.connect(self._example)
        self.empty = QLabel(tr("lab.empty", lang))
        self.empty.setWordWrap(True)
        self.empty.setProperty("role", "caption")
        # ---- the project: portfolio
        self.blocks = BlockPicker(lang)
        self.blocks.setMinimumHeight(260)
        self.blocks.changed.connect(self._blocks_changed)
        self.currency = QComboBox()
        self.currency.setEditable(True)
        self.currency.addItems(["EUR", "USD", "GBP", "JPY", "native"])
        self.currency.currentTextChanged.connect(self._currency_changed)
        self.real = QCheckBox(tr("lab.real", lang))
        self.real.toggled.connect(self._real_changed)
        portfolio = QWidget()
        portfolio_layout = QVBoxLayout(portfolio)
        portfolio_layout.addWidget(QLabel(tr("lab.blocks", lang)))
        portfolio_layout.addWidget(self.blocks, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("lab.currency", lang)))
        row.addWidget(self.currency)
        self.euro_history = QComboBox()
        for value in EURO_HISTORY_CHOICES:
            self.euro_history.addItem(choice_name(_EURO_KEY, value, lang), value)
            place = self.euro_history.count() - 1
            tip = choice_help(_EURO_KEY, value, lang)
            self.euro_history.setItemData(place, tip, Qt.ItemDataRole.ToolTipRole)
        self.euro_history.activated.connect(self._euro_history_changed)
        euro_label = QLabel(setting_name("history_lab", _EURO_KEY, lang) + ":")
        euro_label.setBuddy(self.euro_history)
        row.addWidget(euro_label)
        row.addWidget(self.euro_history)
        row.addWidget(self.real)
        row.addStretch(1)
        portfolio_layout.addLayout(row)
        self.euro_help = QLabel("")
        self.euro_help.setWordWrap(True)
        self.euro_help.setProperty("role", "caption")
        portfolio_layout.addWidget(self.euro_help)
        self.ask_sleeve: SleeveAsker = self._ask_sleeve
        self.sleeves = QTableWidget()
        self.sleeves.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.add_sleeve_button = QPushButton(tr("lab.add_sleeve", lang))
        self.edit_sleeve_button = QPushButton(tr("lab.edit_sleeve", lang))
        self.remove_sleeve_button = QPushButton(tr("lab.remove_sleeve", lang))
        self.add_sleeve_button.clicked.connect(self._add_sleeve)
        self.edit_sleeve_button.clicked.connect(self._edit_sleeve)
        self.remove_sleeve_button.clicked.connect(self._remove_sleeve)
        protection = QGroupBox(tr("lab.protection", lang))
        protection_layout = QVBoxLayout(protection)
        hint = QLabel(tr("lab.protection_hint", lang))
        hint.setWordWrap(True)
        hint.setProperty("role", "caption")
        protection_layout.addWidget(hint)
        protection_layout.addWidget(self.sleeves)
        sleeve_buttons = QHBoxLayout()
        for button in (self.add_sleeve_button, self.edit_sleeve_button,
                       self.remove_sleeve_button):  # fmt: skip
            sleeve_buttons.addWidget(button)
        sleeve_buttons.addStretch(1)
        protection_layout.addLayout(sleeve_buttons)
        portfolio_layout.addWidget(protection)
        # ---- the project: candidates
        self.weights = QTableWidget()
        self.weights.itemChanged.connect(self._weight_changed)
        self.add_candidate_button = QPushButton(tr("lab.add_candidate", lang))
        self.add_portfolio_button = QPushButton(tr("lab.add_portfolio", lang))
        self.remove_candidate_button = QPushButton(tr("lab.remove_candidate", lang))
        self.add_candidate_button.clicked.connect(self._add_candidate)
        self.add_portfolio_button.clicked.connect(self._add_portfolio)
        self.remove_candidate_button.clicked.connect(self._remove_candidate)
        candidates = QWidget()
        candidates_layout = QVBoxLayout(candidates)
        candidates_layout.addWidget(QLabel(tr("lab.weights_hint", lang)))
        candidates_layout.addWidget(self.weights, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_candidate_button)
        buttons.addWidget(self.add_portfolio_button)
        buttons.addWidget(self.remove_candidate_button)
        buttons.addStretch(1)
        candidates_layout.addLayout(buttons)
        # ---- the project: analyses, each with its short form
        self.ticks: dict[str, QCheckBox] = {}
        self.forms: dict[str, SettingsView] = {}
        analyses = QWidget()
        analyses_layout = QVBoxLayout(analyses)
        for analysis in ANALYSES:
            tick = QCheckBox(tr(f"lab.analysis.{analysis}", lang))
            tick.toggled.connect(partial(self._analysis_ticked, analysis))
            form = SettingsView(lang, dialogs.pick_file, partial(self._form_changed, analysis),
                                lambda: None, skip=SHARED, whole=False)  # fmt: skip
            form.setVisible(False)
            form.setMinimumHeight(420)  # each form scrolls inside the tab: room to read it
            self.ticks[analysis] = tick
            self.forms[analysis] = form
            analyses_layout.addWidget(tick)
            analyses_layout.addWidget(form)
        analyses_layout.addStretch(1)
        analyses_scroll = QScrollArea()
        analyses_scroll.setWidgetResizable(True)
        analyses_scroll.setWidget(analyses)
        # ---- the project: its file
        self.editor = QPlainTextEdit()
        self.editor.textChanged.connect(self._text_edited)
        self.tabs = QTabWidget()
        portfolio_scroll = QScrollArea()  # the Protection box must not raise the window's minimum
        portfolio_scroll.setWidgetResizable(True)
        portfolio_scroll.setWidget(portfolio)
        self.tabs.addTab(portfolio_scroll, tr("lab.portfolio", lang))
        self.tabs.addTab(candidates, tr("lab.candidates", lang))
        self.tabs.addTab(analyses_scroll, tr("lab.analyses", lang))
        self.tabs.addTab(self.editor, tr("screen.toml", lang))
        self.tabs.currentChanged.connect(self._tab_changed)
        self.save_button = QPushButton(tr("screen.save", lang))
        self.check_button = QPushButton(tr("lab.check", lang))
        self.run_button = QPushButton(tr("lab.run_all", lang))
        self.run_button.setProperty("role", "primary")
        self.save_button.clicked.connect(self._save)
        self.check_button.clicked.connect(self._check)
        self.run_button.clicked.connect(self._run_all)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        # The data a project misses, downloaded in one go (design note 14.6b, R7b).
        self.download_button = QPushButton("")
        self.download_button.setProperty("role", "primary")
        self.download_button.setVisible(False)
        self.download_button.clicked.connect(self._download)
        self.runner = DownloadRunner(self._downloaded, self._downloads_done)
        self._missing: tuple[str, ...] = ()
        project = QWidget()
        project_layout = QVBoxLayout(project)
        project_layout.addWidget(self.tabs, 1)
        actions = QHBoxLayout()
        for button in (self.save_button, self.check_button, self.duplicate_button,
                       self.example_button):  # fmt: skip
            actions.addWidget(button)
        actions.addStretch(1)
        actions.addWidget(self.run_button)
        project_layout.addLayout(actions)
        # ---- the comparison
        self.compare_note = QLabel("")
        self.compare_note.setWordWrap(True)
        self.compare_area = QVBoxLayout()
        self.chart: ChartView | None = None
        self.details_button = QPushButton(tr("results.details", lang))
        self.details_button.setCheckable(True)
        self.details = QTableWidget()
        self.details.setVisible(False)
        self.details_button.toggled.connect(self.details.setVisible)
        compare = QWidget()
        compare_layout = QVBoxLayout(compare)
        compare_layout.addWidget(self.compare_note)
        compare_layout.addLayout(self.compare_area)
        compare_layout.addWidget(self.details_button)
        compare_layout.addWidget(self.details)
        compare_layout.addStretch(1)
        compare_scroll = QScrollArea()
        compare_scroll.setWidgetResizable(True)
        compare_scroll.setWidget(compare)
        self.views = QTabWidget()
        self.views.addTab(brief, tr("lab.brief_tab", lang))
        self.views.addTab(compare_scroll, tr("lab.compare_tab", lang))
        self.views.addTab(project, tr("lab.project_tab", lang))
        self.switch = ViewSwitch(
            self.views, [self.views.tabText(i) for i in range(self.views.count())]
        )
        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(self.picker, 1)
        top.addWidget(self.new_button)
        top.addStretch(1)
        top.addWidget(self.switch)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addLayout(top)
        layout.addWidget(self.empty)
        layout.addWidget(self.views, 1)
        layout.addWidget(self.message)
        layout.addWidget(self.download_button)
        self._render()
        self._show_comparison()

    def show_all(self, everything: bool) -> None:
        """Offer the project's analyses and settings, or the comparison in brief alone (22.15)."""
        self.everything = self.switch.on = everything
        if not everything:
            self.views.setCurrentIndex(self.BRIEF_VIEW)
        self.switch.show_state()
        show_when(self.new_button, everything)
        show_when(self.empty, everything and not self.model.names)

    # ------------------------------------------------------------------------ projects
    def refresh(self) -> None:
        """Reload the list of projects."""
        try:
            names = self.model.refresh()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            names = []
        self.projects.clear()
        for name, words in readable_names(names).items():
            item = QListWidgetItem(words)
            item.setData(_NAME_ROLE, name)
            item.setToolTip(f"{name}.qrlab")
            self.projects.addItem(item)
            if name == self.model.selected:
                self.projects.setCurrentItem(item)
        self.picker.show_current()
        show_when(self.picker, bool(names))
        show_when(self.empty, self.everything and not names)
        self._enable()

    def shown(self) -> None:
        """Show a project when the page comes in sight: never an empty page (design 22.9).

        The project selected (the quick pages may have changed it), else the one saved last,
        on its comparison when it has results and on its weights otherwise.
        """
        self.refresh()
        known = self._drawn
        if self.model.selected is None:
            latest = self.model.latest() if self.model.workspace.root is not None else None
            if latest is None or not self.show_project(latest):
                self.brief.refresh()  # it says how to start
                return
        else:
            self._render()
            self._show_comparison()
        if self.model.selected != known:
            there = self.compared and self.model.content() is not None
            brief = there or not self.everything
            self.views.setCurrentIndex(self.BRIEF_VIEW if brief else self.PROJECT_VIEW)

    def reset(self) -> None:
        """Forget the selection and reload (another workspace was opened)."""
        self.model.clear()
        self.configs = set()
        self.message.setText("")
        self._render()
        self.refresh()

    def confirm_discard(self) -> bool:
        """Ask what to do with unsaved edits; ``False`` means the user cancelled."""
        if not self.model.dirty or self.model.selected is None:
            return True
        answer = self.dialogs.ask_save(tr("screen.unsaved", self.language,
                                          name=f"{self.model.selected}.qrlab"))  # fmt: skip
        if answer == "save":
            self.model.save()
        elif answer == "discard":
            self.model.revert()
        return answer is not None

    def show_project(self, name: str) -> bool:
        """Select a project of ``lab/`` as a click in the list would (a double click, 14.6c)."""
        if not self.confirm_discard():
            return False
        try:
            self.model.select(name)
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            self._mark()  # the list shows what is selected, not the file that failed
            return False
        self.message.setText("")
        self._mark()
        self._render()
        self._show_comparison()
        return True

    def _mark(self) -> None:
        """Highlight the selected project in the list (without rebuilding it)."""
        for row in range(self.projects.count()):
            item = self.projects.item(row)
            if item.data(_NAME_ROLE) == self.model.selected:
                self.projects.setCurrentItem(item)
                break
        else:
            self.projects.setCurrentRow(-1)
        self.picker.show_current()

    def import_project(self, source: Path) -> bool:
        """Copy a project file from outside the workspace into ``lab/`` and select it (14.6c).

        A name already taken by a different file asks for another name, as often as needed;
        cancelling copies nothing.
        """
        if not self.confirm_discard():
            return False
        name: str | None = None
        while True:
            try:
                stem = self.model.import_project(source, name)
            except AppError as exc:
                if exc.key != "lab.name_taken":
                    self.message.setText(exc.text(self.language))
                    return False
                name = self.dialogs.ask_text(
                    tr("lab.import_rename", self.language, name=exc.values["name"])
                )
                if name is None:
                    return False
                continue
            break
        self.refresh()
        self._render()
        self._show_comparison()
        self.message.setText(tr("lab.imported", self.language, source=source, name=stem))
        return True

    def _selected(self, item: QListWidgetItem) -> None:
        name = str(item.data(_NAME_ROLE))
        if name != self.model.selected:
            self.show_project(name)

    def _new(self) -> None:
        if not self.confirm_discard():
            return
        name = self.dialogs.ask_text(tr("lab.new_name", self.language))
        if name is not None:
            self._guard(lambda: self.model.create(name))

    def _duplicate(self) -> None:
        name = self.dialogs.ask_text(tr("lab.new_name", self.language))
        if name is not None:
            self._guard(lambda: self.model.duplicate(name))

    def _example(self) -> None:
        if self.confirm_discard():
            self._guard(self.model.copy_example)

    def _guard(self, action: Callable[[], object]) -> bool:
        try:
            action()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return False
        self.message.setText("")
        self.refresh()
        self._render()
        self._show_comparison()
        return True

    # ------------------------------------------------------------------------ editing
    def _edit(self, action: Callable[[], object]) -> None:
        """Forward an edit; the tabs are drawn again from the text it wrote."""
        if self._loading:
            return
        try:
            action()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
        self._render()

    def _blocks_changed(self) -> None:
        chosen = self.blocks.chosen()
        self._edit(lambda: self.model.set_blocks(chosen))

    def _currency_changed(self, text: str) -> None:
        self._edit(lambda: self.model.set_currency(text))

    def _euro_history_changed(self, _index: int) -> None:
        euro = str(self.euro_history.currentData())
        self._edit(lambda: self.model.set_euro_history(euro))

    def _real_changed(self, on: bool) -> None:
        self._edit(lambda: self.model.set_real(on))

    def _weight_changed(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        content = self.model.content()
        assert content is not None  # the table is drawn only from text it can edit
        candidate = list(content["candidates"])[item.column()]
        block = self.model.weight_rows()[item.row()]  # a block, or a sleeve
        try:
            self.model.set_weight(candidate, block, item.text())
        except AppError as exc:
            self.message.setText(exc.text(self.language))
        self._render_later()

    def _render_later(self) -> None:
        """Redraw on the next turn of the event loop, never inside a cell's own signal.

        Redrawing clears the weights table, which deletes the item still emitting
        ``itemChanged``: Qt would then go on with freed memory (fix 2026-12).
        """
        if not self._redraw_pending:
            self._redraw_pending = True
            QTimer.singleShot(0, self, self._redraw)

    def _redraw(self) -> None:
        self._redraw_pending = False
        self._render()

    def _add_candidate(self) -> None:
        name = self.dialogs.ask_text(tr("lab.candidate_name", self.language))
        if name is not None:
            self._edit(lambda: self.model.add_candidate(name))

    def _add_portfolio(self) -> None:
        try:
            runs = self.model.portfolio_runs()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        if not runs:
            self.message.setText(tr("lab.no_portfolio_runs", self.language))
            return
        run = self.dialogs.ask_choice(tr("lab.portfolio_runs", self.language), runs)
        if run is None:
            return
        name = self.dialogs.ask_text(tr("lab.candidate_name", self.language))
        if name is not None:
            self._edit(lambda: self.model.add_portfolio(run, name))

    def _remove_candidate(self) -> None:
        content = self.model.content()
        names = [] if content is None else list(content["candidates"])
        name = self.dialogs.ask_choice(tr("lab.remove_which", self.language), names)
        if name is not None:
            self._edit(lambda: self.model.remove_candidate(name))

    # ------------------------------------------------------------------------ sleeves
    def _ask_sleeve(
        self, blocks: list[str], name: str | None, table: Mapping[str, Any] | None
    ) -> tuple[str, dict[str, Any]] | None:  # pragma: no cover - needs a user
        dialog = SleeveDialog(self.language, blocks, name, table, self)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        return dialog.result_table() if accepted else None

    def _project_blocks(self) -> list[str]:
        content = self.model.content()
        return [] if content is None else list(content["portfolio"]["blocks"])

    def _add_sleeve(self) -> None:
        answer = self.ask_sleeve(self._project_blocks(), None, None)
        if answer is not None:
            name, table = answer
            self._edit(lambda: self.model.set_sleeve(name, table))

    def _edit_sleeve(self) -> None:
        sleeves = self.model.sleeves()
        old = self.dialogs.ask_choice(tr("lab.edit_which", self.language), list(sleeves))
        if old is None:
            return
        answer = self.ask_sleeve(self._project_blocks(), old, sleeves[old])
        if answer is not None:
            name, table = answer
            self._edit(lambda: self.model.set_sleeve(name, table, old=old))

    def _remove_sleeve(self) -> None:
        names = list(self.model.sleeves())
        name = self.dialogs.ask_choice(tr("lab.remove_sleeve_which", self.language), names)
        if name is not None:
            self._edit(lambda: self.model.remove_sleeve(name))

    def _analysis_ticked(self, analysis: str, on: bool) -> None:
        self._edit(lambda: self.model.set_analysis(analysis, on))

    def _form_changed(self, analysis: str) -> None:
        form = self.forms[analysis].model
        assert form is not None  # a form changes only while it shows an analysis
        self.model.apply_form(analysis, form)
        self._loading = True
        self.editor.setPlainText(self.model.text)  # the form itself is not redrawn while typed
        self._loading = False

    def _text_edited(self) -> None:
        if not self._loading:
            self.model.set_text(self.editor.toPlainText())

    def _tab_changed(self, index: int) -> None:
        if index != self.tabs.indexOf(self.editor) and not self._loading:
            self._render()

    # ------------------------------------------------------------------------ drawing
    def _render(self) -> None:
        """Draw every tab from the project's text; edits are not forwarded while drawing."""
        self._loading = True
        try:
            self._draw()
        finally:  # a drawing that fails must not leave every later edit ignored
            self._loading = False
        self._enable()

    def _draw(self) -> None:
        content = self.model.content() if self.model.selected is not None else None
        if self.editor.toPlainText() != self.model.text:
            self.editor.setPlainText(self.model.text)
        editable = content is not None
        forced = not self.tabs.isTabEnabled(0)  # only the file's tab could be shown so far
        for index in range(self.tabs.count() - 1):
            self.tabs.setTabEnabled(index, editable)
        if editable and forced and self.model.selected != self._drawn:
            self.tabs.setCurrentIndex(self.CANDIDATES_TAB)  # a project opens on its weights
        self._drawn = self.model.selected
        if self.model.selected is not None and not editable:
            self.tabs.setCurrentWidget(self.editor)
            self.message.setText(tr("lab.bad_text", self.language))
        portfolio = {} if content is None else content["portfolio"]
        chosen = list(portfolio.get("blocks", []))
        self.blocks.choose(chosen)
        self.currency.setCurrentText(str(portfolio.get("currency", "")))
        self.real.setChecked(bool(portfolio.get("real", False)))
        euro = str(portfolio.get("euro_before_1999", EURO_HISTORY_CHOICES[0]))
        self.euro_history.setCurrentIndex(self.euro_history.findData(euro))
        self.euro_help.setText(choice_help(_EURO_KEY, euro, self.language))
        sleeves = self.model.sleeves() if content is not None else {}
        self._render_sleeves(sleeves)
        self._render_weights(content, chosen, sleeves)
        analyses = {} if content is None else content["analyses"]
        for analysis, tick in self.ticks.items():
            tick.setChecked(analysis in analyses)
            form = self.forms[analysis]
            form.setVisible(analysis in analyses)
            try:
                form.show_model(
                    self.model.analysis_form(analysis) if analysis in analyses else None
                )
            except AppError as exc:  # a table the short form cannot show: the TOML tab can
                form.show_model(None)
                self.message.setText(exc.text(self.language))

    def _render_sleeves(self, sleeves: Mapping[str, Mapping[str, Any]]) -> None:
        lang = self.language
        names = {f.id: f.name(lang) for f in block_facts()}
        self.sleeves.clear()
        self.sleeves.setColumnCount(6)
        self.sleeves.setHorizontalHeaderLabels(tr("lab.sleeve_columns", lang).split("|"))
        self.sleeves.setRowCount(len(sleeves))
        for row, (name, table) in enumerate(sleeves.items()):
            block = str(table.get("block", ""))
            cells = (name, names.get(block, block), _strategy_text(table, lang),
                     _strikes_text(table, lang), tr("lab.sleeve_roll", lang,
                     months=table.get("roll_every", "")), _rule_text(table, lang))  # fmt: skip
            for column, text in enumerate(cells):
                self.sleeves.setItem(row, column, QTableWidgetItem(text))
        self.sleeves.resizeColumnsToContents()

    def _render_weights(
        self,
        content: dict[str, object] | None,
        blocks: list[str],
        sleeves: Mapping[str, Mapping[str, Any]],
    ) -> None:
        candidates = {} if content is None else content["candidates"]
        assert isinstance(candidates, dict)
        names = {f.id: f.name(self.language) for f in block_facts()}
        self.weights.clear()
        self.weights.setColumnCount(len(candidates))
        rows = [*blocks, *sleeves]
        self.weights.setRowCount(len(rows) + 1)
        sources = self.model.sources() if content is not None else {}
        words = readable_names(candidates)
        self.weights.setHorizontalHeaderLabels([
            words[name] if name not in sources
            else f"{words[name]}\n{tr('lab.portfolio_on', self.language, date=sources[name])}"
            for name in candidates
        ])  # fmt: skip
        labels = [names.get(b, b) for b in blocks] + [
            tr("lab.sleeve_row", self.language, name=s,
               block=names.get(str(t.get("block", "")), str(t.get("block", ""))))
            for s, t in sleeves.items()
        ]  # fmt: skip
        self.weights.setVerticalHeaderLabels([*labels, tr("lab.total", self.language)])
        totals = self.model.totals() if content is not None else {}
        for column, (name, weights) in enumerate(candidates.items()):
            for row, block in enumerate(rows):
                text = percent_text(weights.get(block), self.language)
                item = QTableWidgetItem(text)
                if name in sources:  # a portfolio from a report keeps the report's weights
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.weights.setItem(row, column, item)
            total, problem = totals.get(name, (None, ""))
            shown = "" if total is None else f"{percent_text(total, self.language)} %"
            cell = QTableWidgetItem(shown)
            cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
            cell.setToolTip(problem)
            cell.setData(Qt.ItemDataRole.UserRole, problem)
            if problem:
                cell.setForeground(QColor(current_palette(QApplication.instance()).danger))  # type: ignore[arg-type]
            self.weights.setItem(len(rows), column, cell)
        self.weights.resizeColumnsToContents()

    def _enable(self) -> None:
        open_workspace = self.model.workspace.root is not None
        selected = self.model.selected is not None
        for button in (self.new_button, self.example_button):
            button.setEnabled(open_workspace)
        for button in (self.duplicate_button, self.save_button, self.check_button,
                       self.run_button, self.add_candidate_button, self.add_portfolio_button,
                       self.remove_candidate_button, self.add_sleeve_button,
                       self.edit_sleeve_button, self.remove_sleeve_button):  # fmt: skip
            button.setEnabled(selected)
        content = self.model.content() if selected else None
        if content is not None:
            room = len(content["candidates"]) < MAX_CANDIDATES
            self.add_candidate_button.setEnabled(room)
            self.add_portfolio_button.setEnabled(room)
            self.add_sleeve_button.setEnabled(len(self.model.sleeves()) < MAX_SLEEVES)

    # ------------------------------------------------------------------------ actions
    def _save(self) -> None:
        self._guard(self.model.save)

    def _check(self) -> None:
        self.download_button.setVisible(False)
        try:
            names = self.model.check()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            self._offer_downloads()
            return
        self.message.setText(tr("lab.checked", self.language, count=len(names)))

    # ------------------------------------------------------------------------ downloads
    def _offer_downloads(self) -> None:
        """Offer to download every dataset the project misses that qrlab downloads itself."""
        self._missing, by_hand = self.model.missing()
        lang = self.language
        if by_hand:
            names = ", ".join(dataset_name(d, lang) for d in by_hand)
            self.message.setText(
                f"{self.message.text()}\n{tr('data.by_hand', lang, datasets=names)}"
            )
        if self._missing and not self.runner.running:
            self.download_button.setText(tr("lab.download_missing", lang,
                                             count=len(self._missing)))  # fmt: skip
            self.download_button.setVisible(True)

    def _download(self) -> None:
        self.download_button.setEnabled(False)
        self.message.setText(tr("download.started", self.language, count=len(self._missing)))
        self.runner.start(self.model.download_job(self._missing))

    def _downloaded(self, result: DownloadResult) -> None:
        name = dataset_name(result.dataset, self.language)
        key = "download.one_ok" if result.ok else "download.one_failed"
        line = tr(key, self.language, name=name, error=result.error or "")
        self.message.setText(f"{self.message.text()}\n{line}")

    def _downloads_done(self, results: list[DownloadResult]) -> None:
        self.download_button.setEnabled(True)
        if all(r.ok for r in results):
            self._check()  # everything arrived: check again at once
            return
        ok = sum(r.ok for r in results)
        line = tr("download.done", self.language, ok=ok, count=len(results))
        self.message.setText(f"{self.message.text()}\n{line}")

    def _run_all(self) -> None:
        try:
            configs = self.model.run_all()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        added = []
        for config in configs:
            try:
                added.append(self.queue.add(config))
            except AppError:  # already in line
                continue
        self.configs = {Path(c) for c in configs}
        self.message.setText(tr("lab.queued", self.language, count=len(added)))
        self.on_queue(added)

    def queue_changed(self, changed: list[QueueEntry]) -> None:
        """Show the comparison again once the last of this project's runs has ended."""
        ours = [e for e in changed if Path(e.config) in self.configs]
        still = [e for e in self.queue.active() if Path(e.config) in self.configs]
        if ours and not still and all(e.state not in ACTIVE for e in ours):
            self._show_comparison()
            self.views.setCurrentIndex(self.COMPARE_VIEW)

    # ------------------------------------------------------------------------ comparison
    def _show_comparison(self) -> None:
        """Draw the comparison's cards, the history paths and the full table."""
        while self.compare_area.count():
            item = self.compare_area.takeAt(0)
            widget = None if item is None else item.widget()
            assert widget is not None  # the area holds only the questions' boxes
            widget.hide()  # out of sight now, deleted when the event loop resumes
            widget.deleteLater()
        self.chart = None
        found = None if self.model.selected is None else self.model.comparison()
        self.compared = found is not None and any(c.numbers for q in found[0] for c in q.cards)
        if self.model.selected is not None:
            self.brief.refresh()
        if found is None:
            self.compare_note.setText(tr("lab.compare_none", self.language))
            self.details.clear()
            self.details_button.setVisible(False)
            return
        questions, table, paths = found
        self.compare_note.setText(tr("lab.compare_note", self.language))
        for question in questions:
            self.compare_area.addWidget(self._question_box(question, paths))
        headers = tr("lab.columns", self.language).split("|")
        rows = [[str(v) for v in line] for line in table.itertuples(index=False)]
        fill_table(self.details, headers, rows, self.language)
        self.details_button.setVisible(True)

    def _question_box(self, question: LabQuestion, paths: pd.DataFrame) -> QGroupBox:
        box = QGroupBox(question.text(self.language))
        layout = QVBoxLayout(box)
        if question.notice(self.language):  # e.g. the histories cover different periods
            notice = QLabel(question.notice(self.language))
            notice.setProperty("role", "banner")
            notice.setWordWrap(True)
            layout.addWidget(notice)
        grid = QGridLayout()
        for position, card in enumerate(question.cards):
            grid.addWidget(self._card(card), position // 3, position % 3)
        layout.addLayout(grid)
        if question.analysis == "history" and not paths.empty:
            real = [c for c in paths.columns if str(c).endswith("_net_real")]
            shown = paths[real] if real else paths
            suffix = "_net_real" if real else "_net"
            names = [str(c).removesuffix(suffix) for c in shown.columns]
            words = readable_names(names)
            frame = shown.set_axis([words[n] for n in names], axis=1)
            chart = ChartModel.from_frame(frame)
            if chart is not None:
                self.chart = ChartView(chart, self.language)
                self.chart.setMinimumHeight(280)
                layout.addWidget(self.chart)
        return box

    def _card(self, card: LabCard) -> QFrame:
        frame = QFrame()
        frame.setProperty("role", "card")
        layout = QVBoxLayout(frame)
        name = readable_name(card.candidate)
        title = QLabel(name)
        title.setToolTip(card.candidate)
        title.setProperty("role", "section")
        layout.addWidget(title)
        spoken = [name]
        for number in card.numbers:
            words = QLabel(number.text(self.language))
            words.setProperty("role", "card_label")
            words.setWordWrap(True)
            value = QLabel(format_value(number.value, number.unit, self.language))
            value.setProperty("role", "value")
            tag = QLabel(tr_value("tag", number.tag, self.language))
            tag.setProperty("badge", number.tag)
            layout.addWidget(words)
            layout.addWidget(value)
            layout.addWidget(tag, alignment=Qt.AlignmentFlag.AlignLeft)
            spoken.append(f"{words.text()}: {value.text()} ({tag.text()})")
        if card.status != "current":
            key = f"lab.status.{card.status.replace(' ', '_')}"
            text = (
                tr(key, self.language, reason=card.reason(self.language))
                if card.reason(self.language)
                else tr(key, self.language)
            )
            status = QLabel(text)
            status.setProperty("role", "banner")
            status.setWordWrap(True)
            layout.addWidget(status)
            spoken.append(status.text())
        frame.setAccessibleName("; ".join(spoken))
        return frame


# ---------------------------------------------------------------------------- sleeves
_STRATEGIES = ("put", "collar", "zero_cost_collar")
_ROLLS = (1, 3, 6, 12)
_RULES = ("scaled", "constant")
_RATES = ("euro_cash", "fixed")


def _number(value: object, language: str) -> str:
    """Return a number as typed (``1.2``, ``1,2`` in Italian); anything else as it is."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return str(value)
    text = f"{value:.10g}"
    return text.replace(".", ",") if language == "it" else text


def _strategy_text(table: Mapping[str, Any], language: str) -> str:
    strategy = str(table.get("strategy", ""))
    key = f"sleeve.strategy.{strategy}"
    return tr(key, language) if strategy in _STRATEGIES else strategy


def _strikes_text(table: Mapping[str, Any], language: str) -> str:
    put = percent_text(table.get("put_strike"), language)
    if table.get("strategy") == "collar":
        call = percent_text(table.get("call_strike"), language)
        return tr("lab.sleeve_strikes_call", language, put=put, call=call)
    return tr("lab.sleeve_strikes", language, put=put)


def _rule_text(table: Mapping[str, Any], language: str) -> str:
    volatility = table.get("volatility")
    if not isinstance(volatility, Mapping):
        return str(volatility)
    rule = volatility.get("rule")
    if rule == "scaled":
        return tr("lab.sleeve_scaled", language, ratio=_number(volatility.get("ratio"), language),
                  window=volatility.get("window", ""))  # fmt: skip
    if rule == "constant":
        return tr("lab.sleeve_constant", language,
                  value=percent_text(volatility.get("value"), language))  # fmt: skip
    return str(rule)


def _spin(low: float, high: float, decimals: int, value: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)
    box.setValue(value)
    return box


def _choose(box: QComboBox, value: object) -> None:
    """Select ``value`` in ``box``, adding it when the list lacks it (the library judges it)."""
    index = box.findData(value)
    if index < 0:
        box.addItem(str(value), value)
        index = box.count() - 1
    box.setCurrentIndex(index)


def _fraction(percent: float) -> float:
    return round(percent / 100.0, 10)


class SleeveDialog(QDialog):
    """A protected sleeve's fields; it writes the table and checks nothing (the library does).

    Strikes, a constant volatility and a fixed rate are typed in percent; the defaults are the
    note's sleeve: a 90 % put rolled every 3 months, the block's volatility scaled by 1.2 over
    36 months, a skew of 0.15, a spread of 1 point and the euro cash rate.
    """

    def __init__(
        self,
        language: str,
        blocks: Sequence[str],
        name: str | None = None,
        table: Mapping[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Show ``table`` under ``name``, or a new sleeve on the first of ``blocks``."""
        super().__init__(parent)
        lang = language
        self.setWindowTitle(tr("sleeve.title", lang))
        names = {f.id: f.name(lang) for f in block_facts()}
        self.name = QLineEdit(name or "")
        self.block = QComboBox()
        for item in blocks:
            self.block.addItem(names.get(item, item), item)
        self.strategy = QComboBox()
        for strategy in _STRATEGIES:
            self.strategy.addItem(tr(f"sleeve.strategy.{strategy}", lang), strategy)
        self.put_strike = _spin(1.0, 200.0, 2, 90.0)
        self.call_strike = _spin(1.0, 300.0, 2, 110.0)
        self.roll_every = QComboBox()
        for months in _ROLLS:
            self.roll_every.addItem(str(months), months)
        self.rule = QComboBox()
        for rule in _RULES:
            self.rule.addItem(tr(f"sleeve.rule.{rule}", lang), rule)
        self.ratio = _spin(0.001, 10.0, 3, 1.2)
        self.window_months = QSpinBox()
        self.window_months.setRange(2, 600)
        self.window_months.setValue(36)
        self.value = _spin(0.01, 300.0, 2, 18.0)
        self.skew = _spin(0.0, 5.0, 3, 0.15)
        self.spread_points = _spin(0.0, 50.0, 2, 1.0)
        self.rate = QComboBox()
        for source in _RATES:
            self.rate.addItem(tr(f"sleeve.rate.{source}", lang), source)
        self.rate_value = _spin(-50.0, 50.0, 3, 2.0)
        _choose(self.roll_every, 3)
        form = QFormLayout()
        for key, widget in (
            ("sleeve.name", self.name), ("sleeve.block", self.block),
            ("sleeve.strategy", self.strategy), ("sleeve.put_strike", self.put_strike),
            ("sleeve.call_strike", self.call_strike), ("sleeve.roll_every", self.roll_every),
            ("sleeve.rule", self.rule), ("sleeve.ratio", self.ratio),
            ("sleeve.window", self.window_months), ("sleeve.value", self.value),
            ("sleeve.skew", self.skew), ("sleeve.spread_points", self.spread_points),
            ("sleeve.rate", self.rate), ("sleeve.rate_value", self.rate_value),
        ):  # fmt: skip
            form.addRow(tr(key, lang), widget)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)
        if table is not None:
            self.load(table)
        for box in (self.strategy, self.rule, self.rate):
            box.currentIndexChanged.connect(self._enable)
        self._enable()

    def load(self, table: Mapping[str, Any]) -> None:
        """Show a sleeve's table; a value the lists lack is added, for the library to judge."""
        _choose(self.block, table.get("block"))
        _choose(self.strategy, table.get("strategy"))
        self.put_strike.setValue(100.0 * float(table.get("put_strike", 0.9)))
        if "call_strike" in table:
            self.call_strike.setValue(100.0 * float(table["call_strike"]))
        _choose(self.roll_every, table.get("roll_every"))
        volatility = table.get("volatility", {})
        _choose(self.rule, volatility.get("rule"))
        if "ratio" in volatility:
            self.ratio.setValue(float(volatility["ratio"]))
        if "window" in volatility:
            self.window_months.setValue(int(volatility["window"]))
        if "value" in volatility:
            self.value.setValue(100.0 * float(volatility["value"]))
        self.skew.setValue(float(table.get("skew", 0.15)))
        self.spread_points.setValue(float(table.get("spread_points", 1.0)))
        rate = table.get("rate", {})
        _choose(self.rate, rate.get("source"))
        if "value" in rate:
            self.rate_value.setValue(100.0 * float(rate["value"]))

    def _enable(self) -> None:
        self.call_strike.setEnabled(self.strategy.currentData() == "collar")
        scaled = self.rule.currentData() == "scaled"
        self.ratio.setEnabled(scaled)
        self.window_months.setEnabled(scaled)
        self.value.setEnabled(not scaled)
        self.rate_value.setEnabled(self.rate.currentData() == "fixed")

    def result_table(self) -> tuple[str, dict[str, Any]]:
        """Return the name and the table, as the project's ``[protection]`` holds them."""
        strategy = self.strategy.currentData()
        table: dict[str, Any] = {
            "block": self.block.currentData(),
            "strategy": strategy,
            "put_strike": _fraction(self.put_strike.value()),
        }
        if strategy == "collar":
            table["call_strike"] = _fraction(self.call_strike.value())
        table["roll_every"] = self.roll_every.currentData()
        if self.rule.currentData() == "scaled":
            table["volatility"] = {"rule": "scaled", "ratio": self.ratio.value(),
                                   "window": self.window_months.value()}  # fmt: skip
        else:
            table["volatility"] = {"rule": self.rule.currentData(),
                                   "value": _fraction(self.value.value())}  # fmt: skip
        table["skew"] = self.skew.value()
        table["spread_points"] = self.spread_points.value()
        if self.rate.currentData() == "fixed":
            table["rate"] = {"source": "fixed", "value": _fraction(self.rate_value.value())}
        else:
            table["rate"] = {"source": self.rate.currentData()}
        return self.name.text().strip(), table
