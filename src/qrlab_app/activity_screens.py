"""What is running now, and everything that ran."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.workspace import RunEntry
from qrlab_app.display import (
    readable_name,
    timestamp_text,
    utc_text,
)
from qrlab_app.runs import ACTIVE, QueueEntry, RunQueue
from qrlab_app.screen_parts import empty_note, kind_text
from qrlab_app.strings import tr, tr_value
from qrlab_app.viewmodels import (
    AppError,
    HistoryViewModel,
)
from qrlab_app.widgets import Dialogs, fill_table, striped

__all__ = ["HistoryScreen", "QueueScreen"]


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
        self.screens: Mapping[str, str] = {}  # kind -> its page; set by the window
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
                readable_name(e.config.stem),
                kind_text(e.kind, self.screens, lang),
                tr_value("state", e.state, lang),
                self.queue.elapsed(e),
                e.note_text(lang),
            )
            for e in self.queue.entries
        ]
        tips = [{1: str(e.config), 2: str(e.kind)} for e in self.queue.entries]
        fill_table(self.table, tr("queue.columns", lang).split("|"), rows, lang, tips)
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
        self.screens: Mapping[str, str] = {}  # kind -> its page; set by the window
        self.table = striped(QTableWidget())
        self.message = QLabel("")
        # Leads to the run's page; set by the window (design note 22.15, C).
        self.show_run: Callable[[RunEntry], None] = lambda run: None
        self.show_button = QPushButton(tr("history.show", language))
        self.show_button.clicked.connect(lambda: self._show(self.table.currentRow()))
        self.table.cellDoubleClicked.connect(lambda row, _column: self._show(row))
        self.open_button = QPushButton(tr("history.open", language))
        self.open_button.clicked.connect(self._open)
        self.empty = empty_note(tr("history.empty", language))
        layout = QVBoxLayout(self)
        layout.addWidget(self.empty)
        layout.addWidget(self.table)
        buttons = QHBoxLayout()
        buttons.addWidget(self.show_button)
        buttons.addWidget(self.open_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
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
                readable_name(r.name),
                kind_text(r.kind, self.screens, lang),
                tr_value("status", r.status, lang),
                r.configurations_tried,
                r.output_dir,
                r.error,
            )
            for r in runs
        ]
        tips = [{0: utc_text(r.finished, lang), 1: r.name, 2: r.kind} for r in runs]
        fill_table(self.table, tr("history.columns", lang).split("|"), rows, lang, tips)
        self.empty.setVisible(not rows)

    def _show(self, row: int) -> None:
        if 0 <= row < len(self.model.runs):
            self.show_run(self.model.runs[row])

    def _open(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self.model.runs):
            self.dialogs.open_path(self.model.runs[row].output_dir)
