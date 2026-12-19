"""The app's own settings on the Settings page (design note 22.10d).

Appearance, numbers, charts, runs, folders and the starting values of new analyses. The panel
only stores what is chosen (:class:`qrlab_app.viewmodels.SettingsViewModel`) and calls back: the
window draws itself again for a change of appearance, the queue takes a new number of runs at
once. Starting values are checked by the library (:mod:`qrlab.experiments.starting_values`); a
refusal is shown next to them.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

from PySide6.QtCore import QDate, QLocale, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.starting_values import STARTING_VALUES, starting_name
from qrlab_app.preferences import CHOICES
from qrlab_app.strings import tr
from qrlab_app.viewmodels import AppError, SettingsViewModel

__all__ = ["LOOK", "PreferencesPanel"]

LOOK = ("theme", "text_points", "density", "digits", "chart_colours", "chart_height")
"""The settings that need the window drawn again."""
_SECTIONS = (
    ("settings.look", ("theme", "text_points", "density")),
    ("settings.numbers", ("digits",)),
    ("settings.charts", ("chart_colours", "chart_height")),
    ("settings.runs", ("parallel_runs",)),
)
_BOX_WIDTH = 260  # pixels: every box of the panel, so that they line up
_FIRST = {  # what an unticked starting value's box shows: nothing is applied until it is ticked
    "currency": "EUR",
    "capital_gains_tax": 0.26,
    "proportional_cost": 0.001,
    "initial_value": 10_000.0,
    "window_start": date(2000, 1, 1),
    "window_end": date(2024, 12, 31),
}


def _heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "section")
    return label


def _choice_text(name: str, value: object, language: str) -> str:
    if name == "text_points":
        return tr("settings.points", language, points=value)
    if isinstance(value, int):
        return str(value)
    return tr(f"settings.{name}.{value}", language)


class PreferencesPanel(QWidget):
    """The app's settings: a box per setting, and the starting values with a tick each."""

    def __init__(
        self,
        settings: SettingsViewModel,
        language: str,
        *,
        on_look: Callable[[], None],
        on_runs: Callable[[int], None],
        pick_folder: Callable[[str], Path | None],
    ) -> None:
        """Build the panel from the stored settings."""
        super().__init__()
        self.settings = settings
        self.language = language
        self.on_look = on_look
        self.on_runs = on_runs
        self.pick_folder = pick_folder
        chosen = settings.preferences()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        grid = QGridLayout()  # one grid: every box starts at the same place
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(2, 1)
        layout.addLayout(grid)
        self._grid = grid
        self._row = 0
        self.boxes: dict[str, QComboBox] = {}
        for title, names in _SECTIONS:
            self._span(_heading(tr(title, language)))
            for name in names:
                box = QComboBox()
                for value in CHOICES[name]:
                    box.addItem(_choice_text(name, value, language), value)
                box.setCurrentIndex(list(CHOICES[name]).index(getattr(chosen, name)))
                box.currentIndexChanged.connect(lambda _i, n=name: self._chosen(n))
                box.setMinimumWidth(_BOX_WIDTH)
                self._pair(QLabel(tr(f"settings.{name}", language)), box)
                self.boxes[name] = box
            if title == "settings.look":
                self._span(self._caption("settings.look_note"))
            if title == "settings.runs":
                self._span(self._caption("settings.parallel_note"))
        self._span(_heading(tr("settings.folders", language)))
        self.folder = QLabel("")
        self.folder.setWordWrap(True)
        self.folder.setMinimumWidth(_BOX_WIDTH)
        self.choose = QPushButton(tr("settings.choose", language))
        self.forget = QPushButton(tr("settings.forget", language))
        self.choose.clicked.connect(self._choose_folder)
        self.forget.clicked.connect(self._forget_folder)
        line = QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.folder)
        line.addWidget(self.choose)
        line.addWidget(self.forget)
        line.addStretch()
        holder = QWidget()
        holder.setLayout(line)
        self._pair(QLabel(tr("settings.report_folder", language)), holder, span=True)
        self._span(_heading(tr("settings.starting", language)))
        self._span(self._caption("settings.starting_note"))
        self.ticks: dict[str, QCheckBox] = {}
        self.editors: dict[str, QWidget] = {}
        stored = settings.starting_values()
        for name in STARTING_VALUES:
            tick = QCheckBox(starting_name(name, language))
            editor = self._editor(name, stored.get(name, _FIRST[name]))
            editor.setMinimumWidth(_BOX_WIDTH)
            tick.setChecked(name in stored)
            editor.setEnabled(name in stored)
            tick.toggled.connect(lambda _on, n=name: self._ticked(n))
            self._pair(tick, editor)
            self.ticks[name] = tick
            self.editors[name] = editor
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setProperty("role", "warning_text")
        self._span(self.message)
        self._show_folder()

    # ------------------------------------------------------------------ helpers
    def _span(self, widget: QWidget) -> None:
        grid = self._grid
        grid.addWidget(widget, self._row, 0, 1, 3)
        self._row += 1

    def _pair(self, label: QWidget, control: QWidget, *, span: bool = False) -> None:
        grid = self._grid
        grid.addWidget(label, self._row, 0)
        grid.addWidget(control, self._row, 1, 1, 2 if span else 1)
        self._row += 1

    def _caption(self, key: str) -> QLabel:
        label = QLabel(tr(key, self.language))
        label.setWordWrap(True)
        label.setProperty("role", "caption")
        return label

    def _locale(self) -> QLocale:
        italian = QLocale(QLocale.Language.Italian, QLocale.Country.Italy)
        return italian if self.language == "it" else QLocale(QLocale.Language.English)

    def _editor(self, name: str, value: object) -> QWidget:
        if name == "currency":
            line = QLineEdit(str(value))
            line.setMaxLength(3)
            line.editingFinished.connect(lambda: self._edited("currency"))
            return line
        if isinstance(value, date):
            day = QDateEdit(QDate(value.year, value.month, value.day))
            day.setCalendarPopup(True)
            day.setDisplayFormat("dd/MM/yyyy" if self.language == "it" else "yyyy-MM-dd")
            day.dateChanged.connect(lambda _d, n=name: self._edited(n))
            return day
        spin = QDoubleSpinBox()
        spin.setLocale(self._locale())
        spin.setProperty("role", "plain")  # no arrows, as the app's other number boxes
        if name == "initial_value":
            spin.setRange(1.0, 1e12)
            spin.setDecimals(0)
            spin.setSingleStep(1000.0)
            spin.setGroupSeparatorShown(True)
            spin.setValue(float(value))  # type: ignore[arg-type]
        else:
            spin.setRange(0.0, 99.999)
            spin.setDecimals(3)
            spin.setSingleStep(0.05)
            spin.setSuffix(" %")
            spin.setValue(float(value) * 100.0)  # type: ignore[arg-type]
        spin.valueChanged.connect(lambda _v, n=name: self._edited(n))
        return spin

    def value(self, name: str) -> object:
        """Return the value a starting value's box shows."""
        editor = self.editors[name]
        if isinstance(editor, QLineEdit):
            return editor.text().strip().upper()
        if isinstance(editor, QDateEdit):
            day = editor.date()
            return date(day.year(), day.month(), day.day())
        assert isinstance(editor, QDoubleSpinBox)
        if name == "initial_value":
            return float(editor.value())
        return round(float(editor.value()) / 100.0, 10)

    # ------------------------------------------------------------------ events
    def _chosen(self, name: str) -> None:
        value = self.boxes[name].currentData()
        self.settings.set_preference(name, value)
        if name == "parallel_runs":
            self.on_runs(int(value))
        else:
            self.on_look()

    def _store(self, name: str, value: object) -> bool:
        try:
            self.settings.set_starting_value(name, value)
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return False
        self.message.setText("")
        return True

    def _ticked(self, name: str) -> None:
        on = self.ticks[name].isChecked()
        self.editors[name].setEnabled(on)
        if not on:
            self._store(name, None)
        elif not self._store(name, self.value(name)):
            self.ticks[name].blockSignals(True)
            self.ticks[name].setChecked(False)
            self.ticks[name].blockSignals(False)
            self.editors[name].setEnabled(False)

    def _edited(self, name: str) -> None:
        if name == "currency":
            line = self.editors[name]
            assert isinstance(line, QLineEdit)
            line.setText(line.text().strip().upper())
        if self.ticks[name].isChecked():
            self._store(name, self.value(name))

    def _show_folder(self) -> None:
        folder = self.settings.preferences().report_folder
        self.folder.setText(folder or tr("settings.report_none", self.language))
        self.folder.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.forget.setEnabled(bool(folder))

    def _choose_folder(self) -> None:
        folder = self.pick_folder(tr("settings.report_folder", self.language))
        if folder is not None:
            self.settings.set_preference("report_folder", str(folder))
            self._show_folder()

    def _forget_folder(self) -> None:
        self.settings.set_preference("report_folder", "")
        self._show_folder()
