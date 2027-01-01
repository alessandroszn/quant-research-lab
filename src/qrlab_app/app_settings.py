"""The app's own settings on the Settings page (design notes 22.10d and 22.18, E).

Appearance, numbers, charts, runs, folders and the starting values of new analyses, a card for
each group. The panel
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
    QFrame,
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

__all__ = ["LOOK", "PreferencesPanel", "SettingsCard", "caption"]

LOOK = ("theme", "text_points", "density", "digits", "chart_colours", "chart_height")
"""The settings that need the window drawn again."""
_CHOICES = {  # group of the settings page -> the settings with a fixed list of values
    "look": ("theme", "text_points", "density"),
    "numbers": ("digits", "chart_colours", "chart_height"),
    "analyses": ("parallel_runs", "ready_runs"),
}
_BOX_WIDTH = 260  # pixels: every box of the panel, so that they line up
_FIRST = {  # what an unticked starting value's box shows: nothing is applied until it is ticked
    "currency": "EUR",
    "capital_gains_tax": 0.26,
    "proportional_cost": 0.001,
    "initial_value": 10_000.0,
    "window_start": date(2000, 1, 1),
    "window_end": date(2024, 12, 31),
}


class SettingsCard(QFrame):
    """A card of settings: on each line a name, what it does and its control (note 22.18, E)."""

    def __init__(self) -> None:
        """Build an empty card."""
        super().__init__()
        self.setProperty("role", "card")
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(18, 14, 18, 14)
        self._grid.setHorizontalSpacing(24)
        self._grid.setVerticalSpacing(14)
        self._grid.setColumnStretch(0, 1)
        self._row = 0

    def add(self, name: str | QWidget, note: str, control: QWidget) -> None:
        """Add a setting: its name (or a tick with it), its explanation and its control."""
        words = QVBoxLayout()
        words.setSpacing(2)
        title = QLabel(name) if isinstance(name, str) else name
        if isinstance(title, QLabel):
            title.setProperty("role", "group_title")
        words.addWidget(title)
        if note:
            words.addWidget(caption(note))
            control.setAccessibleDescription(note)
        if isinstance(name, str) and not control.accessibleName():
            control.setAccessibleName(name)
        self._grid.addLayout(words, self._row, 0)
        self._grid.addWidget(control, self._row, 1, alignment=Qt.AlignmentFlag.AlignRight)
        self._row += 1

    def span(self, widget: QWidget) -> None:
        """Add a widget as wide as the card."""
        self._grid.addWidget(widget, self._row, 0, 1, 2)
        self._row += 1


def caption(text: str) -> QLabel:
    """Return a line of explanation, wrapped."""
    label = QLabel(text)
    label.setWordWrap(True)
    label.setProperty("role", "caption")
    return label


def _choice_text(name: str, value: object, language: str) -> str:
    if name == "text_points":
        return tr("settings.points", language, points=value)
    if isinstance(value, int):
        return str(value)
    return tr(f"settings.{name}.{value}", language)


class PreferencesPanel:
    """The app's settings by group: a card each, and the starting values with a tick each."""

    def __init__(
        self,
        settings: SettingsViewModel,
        language: str,
        *,
        on_look: Callable[[], None],
        on_runs: Callable[[int], None],
        on_ready: Callable[[bool], None],
        pick_folder: Callable[[str], Path | None],
    ) -> None:
        """Build the cards from the stored settings."""
        self.settings = settings
        self.language = language
        self.on_look = on_look
        self.on_runs = on_runs
        self.on_ready = on_ready
        self.pick_folder = pick_folder
        chosen = settings.preferences()
        self.cards = {group: SettingsCard() for group in (*_CHOICES, "starting", "folders")}
        self.boxes: dict[str, QComboBox] = {}
        for group, names in _CHOICES.items():
            for name in names:
                box = QComboBox()
                for value in CHOICES[name]:
                    box.addItem(_choice_text(name, value, language), value)
                box.setCurrentIndex(list(CHOICES[name]).index(getattr(chosen, name)))
                box.currentIndexChanged.connect(lambda _i, n=name: self._chosen(n))
                box.setMinimumWidth(_BOX_WIDTH)
                self.cards[group].add(
                    tr(f"settings.{name}", language), tr(f"settings.{name}_note", language), box
                )
                self.boxes[name] = box
        self.folder = QLabel("")
        self.folder.setWordWrap(True)
        self.folder.setMinimumWidth(_BOX_WIDTH)
        self.choose = QPushButton(tr("settings.choose", language))
        self.forget = QPushButton(tr("settings.forget", language))
        self.choose.clicked.connect(self._choose_folder)
        self.forget.clicked.connect(self._forget_folder)
        holder = QWidget()
        line = QHBoxLayout(holder)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.choose)
        line.addWidget(self.forget)
        self.cards["folders"].add(
            tr("settings.report_folder", language), tr("settings.report_note", language), holder
        )
        self.cards["folders"].span(self.folder)
        self.ticks: dict[str, QCheckBox] = {}
        self.editors: dict[str, QWidget] = {}
        stored = settings.starting_values()
        for name in STARTING_VALUES:
            tick = QCheckBox(starting_name(name, language))
            editor = self._editor(name, stored.get(name, _FIRST[name]))
            editor.setMinimumWidth(_BOX_WIDTH)
            editor.setAccessibleName(starting_name(name, language))
            tick.setChecked(name in stored)
            editor.setEnabled(name in stored)
            tick.toggled.connect(lambda _on, n=name: self._ticked(n))
            self.cards["starting"].add(tick, "", editor)
            self.ticks[name] = tick
            self.editors[name] = editor
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setProperty("role", "warning_text")
        self.cards["starting"].span(self.message)
        self._show_folder()

    # ------------------------------------------------------------------ helpers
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
        elif name == "ready_runs":
            self.on_ready(value == "on")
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
