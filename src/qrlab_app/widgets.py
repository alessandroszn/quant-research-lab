"""Reusable Qt pieces: tables, the results panel, dialogs and the settings file."""

from __future__ import annotations

import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd
from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QPersistentModelIndex,
    Qt,
    QUrl,
)
from PySide6.QtGui import QDesktopServices, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.failures import failure_help
from qrlab.experiments.headlines import Headline
from qrlab.experiments.history import HISTORY
from qrlab.experiments.labels import (
    Unit,
    column_label,
    kind_notes,
    scalar_label,
    shown_value,
    table_title,
)
from qrlab_app.bar_widgets import BarView
from qrlab_app.chart_widgets import ChartView
from qrlab_app.charts import ChartModel
from qrlab_app.controls import PageArea
from qrlab_app.display import cell_text, date_text, readable_name
from qrlab_app.pdf import export_pdf
from qrlab_app.settings_store import QtSettingsStore
from qrlab_app.strings import tr, tr_value
from qrlab_app.viewmodels import ResultView

__all__ = [
    "Dialogs",
    "FrameModel",
    "QtSettingsStore",
    "ResultsPanel",
    "default_dialogs",
    "fill_table",
]

_WIDTH_ROWS = 20  # the rows measured for a table's column widths
_ModelIndex = QModelIndex | QPersistentModelIndex


class FrameModel(QAbstractTableModel):
    """Read-only view of a DataFrame (index as the first column), formatted for a language.

    With the ``kind`` and ``table`` it came from, each column shows its label and its values
    in their unit (:mod:`qrlab.experiments.labels`), a recorded text in words (22.17); a column
    without a label shows its name, and its numbers as recorded.
    """

    def __init__(self, frame: pd.DataFrame, language: str, kind: str = "", table: str = "") -> None:
        """Show ``frame`` with its index as the first column (a plain row count is left out)."""
        super().__init__()
        index = frame.index
        plain = index.name is None and index.equals(pd.RangeIndex(len(frame)))
        # A row count (0, 1, 2, ...) says nothing the row numbers do not; shown as a column it
        # would also be read as data (design note 14.6b, R2: it showed as 0 % to 600 %).
        self._frame = frame.reset_index(drop=plain)
        self._language = language
        self._kind, self._table = kind, table
        self._labels = [
            column_label(kind, table, str(column)) if kind else None
            for column in self._frame.columns
        ]

    def rowCount(self, parent: _ModelIndex = QModelIndex()) -> int:  # noqa: N802, B008
        """Return the number of rows."""
        return 0 if parent.isValid() else len(self._frame)

    def columnCount(self, parent: _ModelIndex = QModelIndex()) -> int:  # noqa: N802, B008
        """Return the number of columns."""
        return 0 if parent.isValid() else len(self._frame.columns)

    def data(self, index: _ModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        """Cell text, and numbers aligned to the right (design note 22.11)."""
        if role == Qt.ItemDataRole.TextAlignmentRole and index.isValid():
            value = self._frame.iloc[index.row(), index.column()]
            return NUMBER_ALIGNMENT if is_number(value) else None
        if role != Qt.ItemDataRole.DisplayRole or not index.isValid():
            return None
        value = self._frame.iloc[index.row(), index.column()]
        label = self._labels[index.column()]
        if label is None and not (self._kind and isinstance(value, str)):
            return cell_text(value, self._language)
        unit = Unit.TEXT if label is None else label.unit
        column = str(self._frame.columns[index.column()])
        return shown_value(self._kind, self._table, column, value, unit, self._language)

    def headerData(  # noqa: N802
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        """Column labels (their help as a tooltip) and row numbers."""
        horizontal = orientation == Qt.Orientation.Horizontal
        label = self._labels[section] if horizontal else None
        if role == Qt.ItemDataRole.ToolTipRole and label is not None:
            return (label.help_it if self._language == "it" else label.help_en) or None
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if horizontal:
            return label.text(self._language) if label else str(self._frame.columns[section])
        return str(section + 1)


NUMBER_ALIGNMENT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
"""Where a number sits in its cell: on the right, so that digits line up (design note 22.11)."""


def is_number(value: object) -> bool:
    """Return whether a cell holds a number (a bool is not one)."""
    # numbers.Real covers NumPy's ints and floats; NumPy's bool is not registered with it.
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


_Table = TypeVar("_Table", bound=QTableView)


def striped(table: _Table) -> _Table:
    """Give a table of results alternate row colours, and return it (design note 22.11)."""
    table.setAlternatingRowColors(True)
    return table


def fill_table(
    table: QTableWidget,
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    language: str,
    tips: Sequence[Mapping[int, str]] = (),
) -> None:
    """Replace a table widget's content with cells formatted for ``language``.

    ``tips`` gives, for each row, the tooltips of some of its columns.
    """
    table.clear()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = QTableWidgetItem(cell_text(value, language))
            if is_number(value):
                item.setTextAlignment(NUMBER_ALIGNMENT)
            if tips and c in tips[r]:
                item.setToolTip(tips[r][c])
            table.setItem(r, c, item)
    table.resizeColumnsToContents()


def _scalar_row(
    kind: str, name: str, value: object, tag: str, language: str
) -> tuple[str, str, str]:
    """Return a scalar's label, its value in its unit and its tag (its name if undeclared)."""
    label = scalar_label(name)
    if label is None:
        return name, cell_text(value, language), tag
    shown = shown_value(kind, "scalars", name, value, label.unit, language)
    return label.text(language), shown, tag


def _card(kind: str, headline: Headline, language: str) -> QFrame:
    """Return one headline number as a card: its words, its value, its tag."""
    card = QFrame()
    card.setProperty("role", "card")
    layout = QVBoxLayout(card)
    words = QLabel(headline.text(language))
    words.setProperty("role", "card_label")
    words.setWordWrap(True)
    value = QLabel(shown_value(kind, "", "", headline.value, headline.unit, language))
    value.setProperty("role", "value")
    tag = QLabel(tr_value("tag", headline.tag, language))
    tag.setProperty("badge", headline.tag)
    # Read out as one sentence by a screen reader (design note 14.6b, R11).
    card.setAccessibleName(f"{words.text()}: {value.text()} ({tag.text()})")
    for widget in (words, value):
        layout.addWidget(widget)
    layout.addWidget(tag, alignment=Qt.AlignmentFlag.AlignLeft)
    return card


class FailureNote(QFrame):
    """Why a run failed, where its results would be, with the button that helps (22.22)."""

    def __init__(self, language: str) -> None:
        """Build the note; ``act`` is called with what may help when the button is clicked."""
        super().__init__()
        self._language = language
        self.help = "settings"
        self.act: Callable[[str], None] = lambda _help: None
        self.setProperty("role", "card")
        title = QLabel(tr("failure.title", language))
        title.setProperty("role", "card_title")
        self.advice = QLabel("")
        self.reason = QLabel("")
        self.reason.setProperty("role", "caption")
        self.reason.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.button = QPushButton("")
        self.button.clicked.connect(lambda: self.act(self.help))
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        for label in (title, self.advice, self.reason):
            label.setWordWrap(True)
            layout.addWidget(label)
        layout.addWidget(self.button, alignment=Qt.AlignmentFlag.AlignLeft)

    def say(self, reason: str) -> None:
        """Show a run's ``reason`` as recorded, and what may help."""
        self.help = failure_help(reason)
        self.advice.setText(tr(f"failure.{self.help}", self._language))
        self.reason.setText(tr("failure.reason", self._language, reason=reason))
        self.button.setText(tr(f"failure.{self.help}.button", self._language))


_CARDS_BESIDE = 860  # pixels: from this width on the cards stand on the chart's right
_CARDS_WIDTH = 232
_CHART_LEAST, _CHART_MOST = 300, 820
_UNDER_CHART = 64  # pixels left in sight under the chart: the page goes on


class ResultsPanel(QWidget):
    """The answer first: its sentence, the main chart with the headline cards, the notice.

    The chart is as tall as the window allows, and the cards stand on its right, or above it in
    a narrow window (design note 22.22). A run that failed says why in their place.

    The details are every table (with its sample tag), the scalars, the figures, the full
    notice and the links to the report and folder. A dated table also gets a Chart view next
    to its Table view (design note 12.3b); those charts are in :attr:`charts`, the main chart
    in :attr:`main_chart`.
    """

    def __init__(
        self,
        language: str,
        open_path: Callable[[Path], None],
        pick_save_file: Callable[[str, str], Path | None] | None = None,
        today: Callable[[], date] = date.today,
    ) -> None:
        """Build an empty panel; without ``pick_save_file`` a report cannot be exported."""
        super().__init__()
        self._language = language
        self._open_path = open_path
        self._pick_save_file = pick_save_file
        self._today = today
        self._view: ResultView | None = None
        self.charts: list[ChartView] = []
        self.title = QLabel("")
        self.answer = QLabel("")  # the result in a sentence (design note 14.6b, R9)
        self.answer.setWordWrap(True)
        self.answer.setProperty("role", "answer")
        self.answer.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.notice = QLabel("")
        self.notice.setWordWrap(True)
        self.full_notice = QLabel("")
        self.full_notice.setWordWrap(True)
        self.full_notice.setProperty("role", "caption")
        self.full_notice.setVisible(False)
        self.full_notice_button = QPushButton(tr("results.full_notice", language))
        self.full_notice_button.setCheckable(True)
        self.full_notice_button.toggled.connect(self.full_notice.setVisible)
        self.tabs = QTabWidget()
        self.tabs.setMinimumHeight(320)
        self.failure = FailureNote(language)
        self.cards = QGridLayout()
        self.cards.setSpacing(10)
        self.cards_box = QWidget()
        beside = QVBoxLayout(self.cards_box)
        beside.setContentsMargins(0, 0, 0, 0)
        beside.addLayout(self.cards)
        beside.addStretch(1)
        self.main_chart: ChartView | BarView | None = None
        self.chart_box = QWidget()
        self.main_chart_box = QVBoxLayout(self.chart_box)
        self.main_chart_box.setContentsMargins(0, 0, 0, 0)
        self.front = QGridLayout()  # the chart and the cards, side by side or one over the other
        self.front.setSpacing(12)
        self.beside = False
        self.front.addWidget(self.cards_box, 0, 0)
        self.front.addWidget(self.chart_box, 1, 0)
        self.front.setColumnStretch(0, 1)
        self.details_button = QPushButton(tr("results.details", language))
        self.details_button.setCheckable(True)
        self.details = QWidget()
        self.details_button.toggled.connect(self.details.setVisible)
        self.report_button = QPushButton(tr("screen.open_report", language))
        self.folder_button = QPushButton(tr("screen.open_folder", language))
        self.pdf_button = QPushButton(tr("results.export_pdf", language))
        self.report_button.clicked.connect(self._open_report)
        self.folder_button.clicked.connect(self._open_folder)
        self.pdf_button.clicked.connect(self._export_pdf)
        self.export_message = QLabel("")
        self.export_message.setWordWrap(True)
        buttons = QHBoxLayout()
        buttons.addWidget(self.report_button)
        buttons.addWidget(self.pdf_button)
        buttons.addWidget(self.folder_button)
        details = QVBoxLayout(self.details)
        details.setContentsMargins(0, 0, 0, 0)
        details.addWidget(self.full_notice_button)
        details.addWidget(self.full_notice)
        details.addWidget(self.tabs)
        details.addLayout(buttons)
        details.addWidget(self.export_message)
        content = QWidget()
        column = QVBoxLayout(content)
        column.addWidget(self.title)
        column.addWidget(self.failure)
        column.addWidget(self.answer)
        column.addLayout(self.front)
        column.addWidget(self.notice)
        column.addWidget(self.details_button)
        column.addWidget(self.details)
        column.addStretch(1)
        self.area = scroll = PageArea(content)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)
        self.show_result(None)

    def show_result(self, view: ResultView | None) -> None:
        """Display a result, or clear the panel."""
        self._view = view
        self.tabs.clear()
        self.charts = []
        has_report = view is not None and view.report is not None
        self.report_button.setEnabled(has_report)
        self.pdf_button.setEnabled(has_report and self._pick_save_file is not None)
        self.export_message.setText("")
        self.folder_button.setEnabled(view is not None)
        points = kind_notes(view.kind, self._language) if view is not None and view.kind else ()
        recorded = "" if view is None or not view.notice else view.notice
        self.notice.setText("\n".join(f"• {p}" for p in points) if points else recorded)
        self.full_notice.setText(recorded if points else "")
        self.full_notice_button.setChecked(False)
        self.full_notice_button.setVisible(bool(points and recorded))
        self._show_answer(view)
        failed = view is not None and bool(view.error)
        self.failure.setVisible(False)
        if view is not None and failed:
            self.show_failure(str(view.error))
        if view is None:
            self.title.setText("")
            return
        language = self._language
        name = view.output_dir.name
        if view.output_dir.parent.parent.name == HISTORY:  # an earlier run (design 14.6b, R10)
            name = view.output_dir.parent.name
        self.title.setText(f"{readable_name(name)}: {tr_value('status', view.status, language)}")
        for table in view.tables:
            grid = striped(QTableView())
            grid.setModel(FrameModel(table.frame, language, view.kind, table.name))
            # The first rows give the widths: every cell of a long table took a second (22.13).
            grid.horizontalHeader().setResizeContentsPrecision(_WIDTH_ROWS)
            grid.resizeColumnsToContents()
            chart = ChartModel.for_table(view.kind, table.name, table.frame, language)
            widget: QWidget = grid
            if chart is not None:
                views = QTabWidget()
                views.addTab(grid, tr("results.table", language))
                chart_view = ChartView(chart, language)
                views.addTab(chart_view, tr("results.chart", language))
                self.charts.append(chart_view)
                widget = views
            title = table_title(view.kind, table.name, language) or table.name
            title = title.replace("&", "&&")  # a tab reads "&" as a shortcut: "P&L" lost it
            self.tabs.addTab(widget, f"{title} · {tr_value('tag', table.tag, language)}")
        if view.scalars:
            scalars = striped(QTableWidget())
            rows = [
                _scalar_row(view.kind, name, value, tr_value("tag", tag, language), language)
                for name, value, tag in view.scalars
            ]
            fill_table(scalars, tr("results.scalar_columns", language).split("|"), rows, language)
            self.tabs.addTab(scalars, tr("results.scalars", language))
        if view.figures:
            box = QWidget()
            column = QVBoxLayout(box)
            for figure in view.figures:
                label = QLabel()
                label.setPixmap(QPixmap(str(figure)))
                column.addWidget(label)
            scroll = QScrollArea()
            scroll.setWidget(box)
            self.tabs.addTab(scroll, tr("results.figures", language))

    def _show_answer(self, view: ResultView | None) -> None:
        """Show the sentence, the headline cards and the main chart; fold the details then."""
        said = None if view is None else view.answer
        text = "" if said is None else said.text(self._language)
        self.answer.setText(text.replace(" %", "\N{NO-BREAK SPACE}%"))  # never a % on its own line
        self.answer.setAccessibleName(tr("results.answer", self._language))
        self.answer.setVisible(said is not None)
        while self.cards.count():  # the grid holds only cards
            item = self.cards.takeAt(0)
            card = None if item is None else item.widget()
            assert card is not None
            card.hide()  # out of sight now: it is deleted only when the event loop resumes
            card.deleteLater()
        if self.main_chart is not None:
            self.main_chart_box.removeWidget(self.main_chart)
            self.main_chart.hide()
            self.main_chart.deleteLater()
            self.main_chart = None
        kind, headlines = ("", ()) if view is None else (view.kind, view.headlines)
        cards = [_card(kind, headline, self._language) for headline in headlines]
        chart = self._main_chart_model(view)
        if chart is not None:
            self.main_chart = ChartView(chart, self._language)
        elif view is not None and view.bars is not None:
            self.main_chart = BarView(view.kind, view.bars, self._language)
        if self.main_chart is not None:
            around = self.main_chart.layout()
            assert around is not None
            around.setContentsMargins(0, 0, 0, 0)  # in line with the sentence over it
            self.main_chart_box.addWidget(self.main_chart)
        for place, box in ((bool(cards), self.cards_box), (chart is not None, self.chart_box)):
            box.setVisible(place or (box is self.chart_box and self.main_chart is not None))
        self._place(cards)
        shown = said is not None or bool(headlines) or self.main_chart is not None
        self.details_button.setVisible(view is not None and shown)
        self.details_button.setChecked(not shown)
        self.details.setVisible(not shown)

    def show_failure(self, reason: str) -> None:
        """Say why the last run failed, over what is shown: a refused run changes nothing."""
        self.failure.say(reason)
        self.failure.setVisible(True)
        self.area.verticalScrollBar().setValue(0)

    # ------------------------------------------------------------------------ the room
    def _place(self, cards: Sequence[QWidget]) -> None:
        """Put the cards beside the chart, in a column, or over it, three in a row."""
        width = self.area.viewport().width()
        self.beside = self.main_chart is not None and width >= _CARDS_BESIDE
        self.front.removeWidget(self.cards_box)
        self.front.removeWidget(self.chart_box)
        columns = 1 if self.beside else 3
        for position, card in enumerate(cards):
            self.cards.addWidget(card, position // columns, position % columns)
        for column in range(3):
            self.cards.setColumnStretch(column, 0 if self.beside else 1)
        if self.beside:
            self.cards_box.setFixedWidth(_CARDS_WIDTH)
            self.front.addWidget(self.chart_box, 0, 0)
            self.front.addWidget(self.cards_box, 0, 1)
        else:
            self.cards_box.setMinimumWidth(0)
            self.cards_box.setMaximumWidth(16777215)
            self.front.addWidget(self.cards_box, 0, 0)
            self.front.addWidget(self.chart_box, 1, 0)
        self._stretch_chart()

    def _stretch_chart(self) -> None:
        """Give the chart the height the window has left under the sentence."""
        if self.main_chart is None:
            return
        width = max(self.area.viewport().width() - 40, 200)
        over = self.title.sizeHint().height() + 40
        if not self.answer.isHidden():
            over += self.answer.heightForWidth(width)
        room = self.area.viewport().height() - over - _UNDER_CHART
        most = _CHART_MOST
        if isinstance(self.main_chart, BarView):  # a few bars do not need the whole window
            most = min(most, self.main_chart.canvas.maximumHeight() + 40)
        self.main_chart.setMinimumHeight(max(_CHART_LEAST, min(room, most)))

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Place the cards and size the chart again for the new window."""
        super().resizeEvent(event)
        width = self.area.viewport().width()
        if self.beside != (self.main_chart is not None and width >= _CARDS_BESIDE):
            held = []
            while self.cards.count():
                item = self.cards.takeAt(0)
                card = None if item is None else item.widget()
                assert card is not None  # the grid holds only cards
                held.append(card)
            self._place(held)
        self._stretch_chart()

    def _main_chart_model(self, view: ResultView | None) -> ChartModel | None:
        """Return the kind's main chart as the library plans it, its lines named by labels."""
        plan = None if view is None else view.chart
        if view is None or plan is None:
            return None
        table = next(t for t in view.tables if t.name == plan.table)
        return ChartModel.for_main(view.kind, plan, table.frame, self._language)

    def output_name(self) -> str:
        """Return the name of the shown result's output folder (empty when none is shown)."""
        return "" if self._view is None else self._view.output_dir.name

    def _open_report(self) -> None:
        if self._view is not None and self._view.report is not None:
            self._open_path(self._view.report)

    def _open_folder(self) -> None:
        if self._view is not None:
            self._open_path(self._view.output_dir)

    def _export_pdf(self) -> None:
        """Ask where to save, then print the report to a PDF there (design note 12.4)."""
        view, language = self._view, self._language
        if view is None or view.report is None or self._pick_save_file is None:
            return
        if not view.report.is_file():
            self.export_message.setText(tr("pdf.missing", language, path=view.report))
            return
        folder = view.output_dir.name
        target = self._pick_save_file(tr("results.export_pdf", language), f"{folder}.pdf")
        if target is None:
            return
        header = tr("pdf.header", language, folder=folder, day=date_text(self._today(), language))
        try:
            export_pdf(view.report, target, header=header, title=folder)
        except OSError as exc:
            self.export_message.setText(tr("pdf.failed", language, error=exc))
            return
        self.export_message.setText(tr("pdf.saved", language, path=target))


@dataclass(frozen=True)
class Dialogs:
    """Everything that needs a user's answer (replaced by fakes in tests).

    ``ask_save`` answers ``"save"``, ``"discard"`` or ``None`` (cancel).
    """

    pick_folder: Callable[[str], Path | None]
    ask_text: Callable[[str], str | None]
    ask_choice: Callable[[str, Sequence[str]], str | None]
    confirm: Callable[[str], bool]
    ask_save: Callable[[str], str | None]
    inform: Callable[[str], None]
    open_path: Callable[[Path], None]
    pick_file: Callable[[str], Path | None]
    pick_save_file: Callable[[str, str], Path | None]  # title, suggested file name


def default_dialogs(parent: QWidget | None) -> Dialogs:  # pragma: no cover - needs a user
    """Real Qt dialogs."""

    def pick_folder(title: str) -> Path | None:
        folder = QFileDialog.getExistingDirectory(parent, title)
        return Path(folder) if folder else None

    def ask_text(prompt: str) -> str | None:
        text, ok = QInputDialog.getText(parent, "", prompt)
        return text if ok else None

    def ask_choice(prompt: str, options: Sequence[str]) -> str | None:
        item, ok = QInputDialog.getItem(parent, "", prompt, list(options), 0, False)
        return item if ok else None

    def confirm(question: str) -> bool:
        answer = QMessageBox.question(parent, "", question)
        return bool(answer == QMessageBox.StandardButton.Yes)

    def ask_save(question: str) -> str | None:
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            parent, "", question, buttons.Save | buttons.Discard | buttons.Cancel, buttons.Save
        )
        return {buttons.Save: "save", buttons.Discard: "discard"}.get(answer)

    def inform(message: str) -> None:
        QMessageBox.information(parent, "", message)

    def open_path(path: Path) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def pick_file(title: str) -> Path | None:
        file, _ = QFileDialog.getOpenFileName(parent, title)
        return Path(file) if file else None

    def pick_save_file(title: str, name: str) -> Path | None:
        file, _ = QFileDialog.getSaveFileName(parent, title, name, "PDF (*.pdf)")
        return Path(file) if file else None

    return Dialogs(
        pick_folder,
        ask_text,
        ask_choice,
        confirm,
        ask_save,
        inform,
        open_path,
        pick_file,
        pick_save_file,
    )


_READING_WIDTH = 520  # pixels: the text of an empty page


class FirstStep(QWidget):
    """What an empty page shows: a sentence, what to do, and the one button that does it."""

    def __init__(self, title: str, text: str, button: str, action: Callable[[], None]) -> None:
        """Build the page; ``action`` is what the button does."""
        super().__init__()
        self.title = QLabel(title)
        self.title.setProperty("role", "lead")
        self.text = QLabel(text)
        for label in (self.title, self.text):
            label.setWordWrap(True)
        self.button = QPushButton(button)
        self.button.setProperty("role", "primary")
        self.button.clicked.connect(lambda: action())
        for label in (self.title, self.text):
            label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        # A column of its own width, for short lines; the row around it lets a long text take as
        # many lines as it needs at that width.
        column = QWidget()
        column.setFixedWidth(_READING_WIDTH)
        words = QVBoxLayout(column)
        words.setContentsMargins(0, 0, 0, 0)
        words.setSpacing(12)
        words.addWidget(self.title)
        words.addWidget(self.text)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(column)
        row.addStretch(1)
        layout = QVBoxLayout(self)  # centred on the page (design note 22.11)
        layout.setSpacing(12)
        layout.addStretch(1)
        layout.addLayout(row)
        layout.addWidget(self.button, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(2)
