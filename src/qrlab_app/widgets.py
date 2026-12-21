"""Reusable Qt pieces: tables, the results panel, dialogs and the settings file."""

from __future__ import annotations

import numbers
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd
from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QPersistentModelIndex,
    QSettings,
    Qt,
    QUrl,
)
from PySide6.QtGui import QDesktopServices, QPixmap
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

from qrlab.experiments.headlines import Headline
from qrlab.experiments.history import HISTORY
from qrlab.experiments.labels import (
    column_label,
    format_value,
    kind_notes,
    scalar_label,
    table_title,
)
from qrlab_app.chart_widgets import ChartView
from qrlab_app.charts import ChartModel
from qrlab_app.display import cell_text, date_text
from qrlab_app.pdf import export_pdf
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

_ModelIndex = QModelIndex | QPersistentModelIndex


class FrameModel(QAbstractTableModel):
    """Read-only view of a DataFrame (index as the first column), formatted for a language.

    With the ``kind`` and ``table`` it came from, each column shows its label and its values
    in their unit (:mod:`qrlab.experiments.labels`); a column without a label shows its name
    and its values as recorded.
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
        if label is None:
            return cell_text(value, self._language)
        return format_value(value, label.unit, self._language)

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
) -> None:
    """Replace a table widget's content with cells formatted for ``language``."""
    table.clear()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = QTableWidgetItem(cell_text(value, language))
            if is_number(value):
                item.setTextAlignment(NUMBER_ALIGNMENT)
            table.setItem(r, c, item)
    table.resizeColumnsToContents()


def _scalar_row(name: str, value: object, tag: str, language: str) -> tuple[str, str, str]:
    """Return a scalar's label, its value in its unit and its tag (its name if undeclared)."""
    label = scalar_label(name)
    if label is None:
        return name, cell_text(value, language), tag
    return label.text(language), format_value(value, label.unit, language), tag


def _card(headline: Headline, language: str) -> QFrame:
    """Return one headline number as a card: its words, its value, its tag."""
    card = QFrame()
    card.setProperty("role", "card")
    layout = QVBoxLayout(card)
    words = QLabel(headline.text(language))
    words.setProperty("role", "card_label")
    words.setWordWrap(True)
    value = QLabel(format_value(headline.value, headline.unit, language))
    value.setProperty("role", "value")
    tag = QLabel(tr_value("tag", headline.tag, language))
    tag.setProperty("badge", headline.tag)
    # Read out as one sentence by a screen reader (design note 14.6b, R11).
    card.setAccessibleName(f"{words.text()}: {value.text()} ({tag.text()})")
    for widget in (words, value):
        layout.addWidget(widget)
    layout.addWidget(tag, alignment=Qt.AlignmentFlag.AlignLeft)
    return card


class ResultsPanel(QWidget):
    """The answer first: headline cards, the main chart and the notice; then the details.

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
        self.cards = QGridLayout()
        self.cards.setSpacing(10)
        self.main_chart: ChartView | None = None
        self.main_chart_box = QVBoxLayout()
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
        column.addWidget(self.answer)
        column.addLayout(self.cards)
        column.addLayout(self.main_chart_box)
        column.addWidget(self.notice)
        column.addWidget(self.details_button)
        column.addWidget(self.details)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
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
        if view is None:
            self.title.setText("")
            return
        language = self._language
        name = view.output_dir.name
        if view.output_dir.parent.parent.name == HISTORY:  # an earlier run (design 14.6b, R10)
            name = view.output_dir.parent.name
        self.title.setText(f"{name}: {tr_value('status', view.status, language)}")
        for table in view.tables:
            grid = striped(QTableView())
            grid.setModel(FrameModel(table.frame, language, view.kind, table.name))
            grid.resizeColumnsToContents()
            chart = ChartModel.for_table(view.kind, table.name, table.frame)
            widget: QWidget = grid
            if chart is not None:
                views = QTabWidget()
                views.addTab(grid, tr("results.table", language))
                chart_view = ChartView(chart, language)
                views.addTab(chart_view, tr("results.chart", language))
                self.charts.append(chart_view)
                widget = views
            title = table_title(view.kind, table.name, language) or table.name
            self.tabs.addTab(widget, f"{title} · {tr_value('tag', table.tag, language)}")
        if view.scalars:
            scalars = striped(QTableWidget())
            rows = [
                _scalar_row(name, value, tr_value("tag", tag, language), language)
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
        self.answer.setText("" if said is None else said.text(self._language))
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
        headlines = view.headlines if view is not None else ()
        for position, headline in enumerate(headlines):
            self.cards.addWidget(_card(headline, self._language), position // 3, position % 3)
        chart = self._main_chart_model(view)
        if chart is not None:
            self.main_chart = ChartView(chart, self._language)
            self.main_chart.setMinimumHeight(280)
            self.main_chart_box.addWidget(self.main_chart)
        shown = said is not None or bool(headlines) or chart is not None
        self.details_button.setVisible(view is not None and shown)
        self.details_button.setChecked(not shown)
        self.details.setVisible(not shown)

    def _main_chart_model(self, view: ResultView | None) -> ChartModel | None:
        """Return the kind's main chart as the library plans it, its lines named by labels."""
        plan = None if view is None else view.chart
        if view is None or plan is None:
            return None
        table = next(t for t in view.tables if t.name == plan.table)
        language = self._language
        names = {}
        for column in plan.lines:
            label = column_label(view.kind, plan.table, column)
            names[column] = label.text(language) if label else column
        first = column_label(view.kind, plan.table, plan.lines[0])
        marks = None if plan.markers is None else column_label(view.kind, plan.table, plan.markers)
        x_unit = None
        index = str(table.frame.index.name)
        if plan.by is not None or pd.api.types.is_numeric_dtype(table.frame.index):
            # a numeric axis: the index's own label and unit (17.1c)
            x_label = column_label(view.kind, plan.table, index)
            names[index] = x_label.text(language) if x_label else index
            x_unit = None if x_label is None else x_label.unit
        return ChartModel.from_plan(
            table.frame,
            plan,
            names,
            unit=None if first is None else first.unit,
            markers_label="" if marks is None else marks.text(language),
            references=[(r.axis, r.text(language), value) for r, value in plan.references],
            x_unit=x_unit,
        )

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


class QtSettingsStore:
    """Settings in an INI file through ``QSettings`` (never the Windows registry)."""

    def __init__(self, settings: QSettings) -> None:
        """Wrap ``settings``, which must use the INI format."""
        if settings.format() != QSettings.Format.IniFormat:
            raise ValueError("settings must use the INI format")
        self._settings = settings

    @classmethod
    def at(cls, path: Path) -> QtSettingsStore:
        """Use the INI file at ``path`` (tests)."""
        return cls(QSettings(str(path), QSettings.Format.IniFormat))

    @classmethod
    def for_user(cls) -> QtSettingsStore:  # pragma: no cover - writes to the user's profile
        """Use the user's file (on Windows ``%APPDATA%/qrlab/qrlab-app.ini``)."""
        return cls(
            QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "qrlab", "qrlab-app")
        )

    @property
    def file_name(self) -> str:
        """Where the settings are written."""
        return self._settings.fileName()

    def get(self, key: str) -> str | None:
        """Return the stored value or ``None``."""
        value = self._settings.value(key)
        return None if value is None else str(value)

    def set(self, key: str, value: str) -> None:
        """Store a value and write the file."""
        self._settings.setValue(key, value)
        self._settings.sync()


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
        layout = QVBoxLayout(self)  # centred on the page (design note 22.11)
        layout.setSpacing(12)
        layout.addStretch(1)
        layout.addWidget(self.title)
        layout.addWidget(self.text)
        layout.addWidget(self.button, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(2)
