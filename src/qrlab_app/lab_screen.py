"""The Lab screen: compare candidate portfolios across the analyses (14.6, 14.6b step R7).

The screen shows a project and forwards every edit to :class:`qrlab_app.lab.LabViewModel`;
checking it, its configs, the candidates' sums and the comparison are the library's. *Run
all* writes the project's configs and puts them in the same queue as every other run.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.dataset_names import dataset_name
from qrlab.experiments.guided import block_facts
from qrlab.experiments.lab_cards import LabCard, LabQuestion
from qrlab.experiments.lab_projects import ANALYSES
from qrlab.experiments.labels import format_value
from qrlab_app.chart_widgets import ChartView
from qrlab_app.charts import ChartModel
from qrlab_app.download_widgets import DownloadRunner
from qrlab_app.downloads import DownloadResult
from qrlab_app.guided import percent_text
from qrlab_app.guided_widgets import GuidedView
from qrlab_app.lab import MAX_CANDIDATES, SHARED, LabViewModel
from qrlab_app.runs import ACTIVE, QueueEntry, RunQueue
from qrlab_app.strings import tr, tr_value
from qrlab_app.theme import current_palette
from qrlab_app.viewmodels import AppError
from qrlab_app.widgets import Dialogs, fill_table

__all__ = ["LabScreen"]

_CLASS_NAMES = {
    "equity": ("equities", "azioni"),
    "government_bond": ("government bonds", "titoli di Stato"),
    "cash": ("cash", "liquidità"),
    "inflation": ("inflation", "inflazione"),
}


class LabScreen(QWidget):
    """Projects on the left; the project in tabs; the comparison as cards."""

    PROJECT_VIEW = 0
    COMPARE_VIEW = 1

    def __init__(
        self,
        model: LabViewModel,
        dialogs: Dialogs,
        language: str,
        queue: RunQueue,
        on_queue: Callable[[list[QueueEntry]], None],
    ) -> None:
        """Build the screen; *Run all* adds to ``queue`` and tells ``on_queue``."""
        super().__init__()
        self.model = model
        self.dialogs = dialogs
        self.language = language
        self.queue = queue
        self.on_queue = on_queue
        self._loading = False
        self.configs: set[Path] = set()  # this screen's runs in the queue
        lang = language
        # ---- left: the projects
        self.projects = QListWidget()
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
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel(tr("lab.projects", lang)))
        left_layout.addWidget(self.projects)
        left_layout.addWidget(self.empty)
        for button in (self.new_button, self.duplicate_button, self.example_button):
            left_layout.addWidget(button)
        # ---- the project: portfolio
        self.blocks = QListWidget()
        self.blocks.itemChanged.connect(self._blocks_changed)
        for fact in block_facts():
            klass = _CLASS_NAMES.get(fact.asset_class, (fact.asset_class,) * 2)[lang == "it"]
            text = tr("lab.block_line", lang, name=fact.name(lang), klass=klass,
                      currency=fact.currency, first=fact.first_month)  # fmt: skip
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, fact.id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.blocks.addItem(item)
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
        row.addWidget(self.real)
        row.addStretch(1)
        portfolio_layout.addLayout(row)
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
        self.forms: dict[str, GuidedView] = {}
        analyses = QWidget()
        analyses_layout = QVBoxLayout(analyses)
        for analysis in ANALYSES:
            tick = QCheckBox(tr(f"lab.analysis.{analysis}", lang))
            tick.toggled.connect(partial(self._analysis_ticked, analysis))
            form = GuidedView(lang, dialogs.pick_file, partial(self._form_changed, analysis),
                              lambda: None, skip=SHARED, show_data=False)  # fmt: skip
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
        self.tabs.addTab(portfolio, tr("lab.portfolio", lang))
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
        for button in (self.save_button, self.check_button, self.run_button):
            actions.addWidget(button)
        project_layout.addLayout(actions)
        project_layout.addWidget(self.message)
        project_layout.addWidget(self.download_button)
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
        self.views.addTab(project, tr("lab.project_tab", lang))
        self.views.addTab(compare_scroll, tr("lab.compare_tab", lang))
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(self.views)
        splitter.setSizes([240, 1040])
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)
        self._render()
        self._show_comparison()

    # ------------------------------------------------------------------------ projects
    def refresh(self) -> None:
        """Reload the list of projects."""
        try:
            names = self.model.refresh()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            names = []
        self.projects.clear()
        for name in names:
            item = QListWidgetItem(name)
            self.projects.addItem(item)
            if name == self.model.selected:
                self.projects.setCurrentItem(item)
        self.empty.setVisible(not names)
        self._enable()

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
            if item.text() == self.model.selected:
                self.projects.setCurrentItem(item)
                return
        self.projects.setCurrentRow(-1)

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
        if item.text() != self.model.selected:
            self.show_project(item.text())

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

    def _blocks_changed(self, item: QListWidgetItem) -> None:
        if self._loading:
            return
        chosen = [
            str(self.blocks.item(r).data(Qt.ItemDataRole.UserRole))
            for r in range(self.blocks.count())
            if self.blocks.item(r).checkState() == Qt.CheckState.Checked
        ]
        self._edit(lambda: self.model.set_blocks(chosen))

    def _currency_changed(self, text: str) -> None:
        self._edit(lambda: self.model.set_currency(text))

    def _real_changed(self, on: bool) -> None:
        self._edit(lambda: self.model.set_real(on))

    def _weight_changed(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        content = self.model.content()
        assert content is not None  # the table is drawn only from text it can edit
        candidate = list(content["candidates"])[item.column()]
        block = content["portfolio"]["blocks"][item.row()]
        self._edit(lambda: self.model.set_weight(candidate, block, item.text()))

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
        if index != self.tabs.indexOf(self.editor):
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
        for index in range(self.tabs.count() - 1):
            self.tabs.setTabEnabled(index, editable)
        if self.model.selected is not None and not editable:
            self.tabs.setCurrentWidget(self.editor)
            self.message.setText(tr("lab.bad_text", self.language))
        portfolio = {} if content is None else content["portfolio"]
        chosen = list(portfolio.get("blocks", []))
        for row in range(self.blocks.count()):
            item = self.blocks.item(row)
            on = item.data(Qt.ItemDataRole.UserRole) in chosen
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self.currency.setCurrentText(str(portfolio.get("currency", "")))
        self.real.setChecked(bool(portfolio.get("real", False)))
        self._render_weights(content, chosen)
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

    def _render_weights(self, content: dict[str, object] | None, blocks: list[str]) -> None:
        candidates = {} if content is None else content["candidates"]
        assert isinstance(candidates, dict)
        names = {f.id: f.name(self.language) for f in block_facts()}
        self.weights.clear()
        self.weights.setColumnCount(len(candidates))
        self.weights.setRowCount(len(blocks) + 1)
        sources = self.model.sources() if content is not None else {}
        self.weights.setHorizontalHeaderLabels([
            name if name not in sources
            else f"{name}\n{tr('lab.portfolio_on', self.language, date=sources[name])}"
            for name in candidates
        ])  # fmt: skip
        self.weights.setVerticalHeaderLabels([names.get(b, b) for b in blocks]
                                             + [tr("lab.total", self.language)])  # fmt: skip
        totals = self.model.totals() if content is not None else {}
        for column, (name, weights) in enumerate(candidates.items()):
            for row, block in enumerate(blocks):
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
            self.weights.setItem(len(blocks), column, cell)
        self.weights.resizeColumnsToContents()

    def _enable(self) -> None:
        open_workspace = self.model.workspace.root is not None
        selected = self.model.selected is not None
        for button in (self.new_button, self.example_button):
            button.setEnabled(open_workspace)
        for button in (self.duplicate_button, self.save_button, self.check_button,
                       self.run_button, self.add_candidate_button, self.add_portfolio_button,
                       self.remove_candidate_button):  # fmt: skip
            button.setEnabled(selected)
        content = self.model.content() if selected else None
        if content is not None:
            room = len(content["candidates"]) < MAX_CANDIDATES
            self.add_candidate_button.setEnabled(room)
            self.add_portfolio_button.setEnabled(room)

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
        grid = QGridLayout()
        for position, card in enumerate(question.cards):
            grid.addWidget(self._card(card), position // 3, position % 3)
        layout.addLayout(grid)
        if question.analysis == "history" and not paths.empty:
            real = [c for c in paths.columns if str(c).endswith("_net_real")]
            shown = paths[real] if real else paths
            suffix = "_net_real" if real else "_net"
            frame = shown.rename(columns=lambda c: str(c).removesuffix(suffix))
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
        title = QLabel(card.candidate)
        title.setProperty("role", "section")
        layout.addWidget(title)
        spoken = [card.candidate]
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
            status = QLabel(tr(f"lab.status.{card.status.replace(' ', '_')}", self.language))
            status.setProperty("role", "banner")
            status.setWordWrap(True)
            layout.addWidget(status)
            spoken.append(status.text())
        frame.setAccessibleName("; ".join(spoken))
        return frame
