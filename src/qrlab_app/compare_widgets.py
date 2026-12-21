"""Two runs of one analysis side by side (design note 14.6b, step R10).

The window shows the two runs' sentences (R9), their headline numbers with the differences
B - A, and what changed between them: parameters, input data, seed and code. Every number but
the differences is copied from the runs; the comparison itself is made in the library
(:func:`qrlab.experiments.history.compare_runs`).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QVBoxLayout,
)

from qrlab.experiments.history import RunComparison
from qrlab.experiments.labels import Unit, format_value
from qrlab_app.display import MISSING, run_time_text
from qrlab_app.strings import tr, tr_value
from qrlab_app.viewmodels import AppError, RunChoice
from qrlab_app.widgets import fill_table, striped

__all__ = ["CompareView"]


def _value(value: object, unit: Unit, language: str) -> str:
    return MISSING if value is None else format_value(value, unit, language)


def _parameter(value: object) -> str:
    """Write a parameter as the config has it; ``—`` where a run does not have it."""
    if value is None:
        return MISSING
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


class CompareView(QDialog):
    """Pick two runs, A and B, and see them side by side."""

    def __init__(
        self,
        compare: Callable[[Path, Path], RunComparison],
        choices: Sequence[RunChoice],
        language: str,
    ) -> None:
        """Offer ``choices`` (newest first); A starts on the second, B on the first."""
        super().__init__()
        self._compare = compare
        self._language = language
        self.setWindowTitle(tr("compare.title", language))
        self.resize(960, 640)
        self.a = QComboBox()
        self.b = QComboBox()
        for box in (self.a, self.b):
            for choice in choices:  # as the screen's run picker names them
                key = "runs.latest" if choice.latest else "runs.earlier"
                time = run_time_text(choice.finished, language)
                status = tr_value("status", choice.status, language)
                box.addItem(tr(key, language, time=time, status=status), str(choice.folder))
        self.a.setCurrentIndex(min(1, len(choices) - 1))
        self.b.setCurrentIndex(0)
        self.message = QLabel("")
        self.message.setProperty("role", "error")
        self.message.setWordWrap(True)
        self.sentences = QLabel("")
        self.sentences.setWordWrap(True)
        self.sentences.setProperty("role", "answer")
        self.table = QTableWidget()
        self.note = QLabel(tr("compare.note", language))
        self.note.setProperty("role", "caption")
        self.note.setWordWrap(True)
        self.changed = QLabel("")
        self.changed.setWordWrap(True)
        self.parameters = QTableWidget()
        for table in (self.table, self.parameters):
            striped(table)
            table.verticalHeader().setVisible(False)
        pick = QHBoxLayout()
        for key, box in (("compare.a", self.a), ("compare.b", self.b)):
            pick.addWidget(QLabel(tr(key, language)))
            pick.addWidget(box, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(pick)
        layout.addWidget(self.message)
        layout.addWidget(self.sentences)
        layout.addWidget(self.table, 2)
        layout.addWidget(self.note)
        changed = QLabel(tr("compare.changed", language))
        changed.setProperty("role", "section")
        layout.addWidget(changed)
        layout.addWidget(self.changed)
        layout.addWidget(self.parameters, 1)
        self.a.currentIndexChanged.connect(self.refresh)
        self.b.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        """Compare the two runs chosen now."""
        language = self._language
        try:
            found = self._compare(Path(self.a.currentData()), Path(self.b.currentData()))
        except AppError as exc:
            self.message.setText(exc.text(language))
            self.message.setVisible(True)
            for part in (self.sentences, self.table, self.note, self.changed, self.parameters):
                part.setVisible(False)
            return
        self.message.setVisible(False)
        said = [
            f"{side} {a.text(language)}"
            for side, a in zip(("A:", "B:"), found.answers, strict=True)
            if a is not None
        ]
        self.sentences.setText("\n".join(said))
        self.sentences.setVisible(bool(said))
        rows = [
            [
                h.text(language),
                _value(h.a, h.unit, language),
                _value(h.b, h.unit, language),
                h.difference_text(language),
            ]
            for h in found.headlines
        ]
        fill_table(self.table, tr("compare.columns", language).split("|"), rows, language)
        self.table.setVisible(True)
        self.note.setVisible(True)
        self.changed.setText("\n".join(self._changes(found)))
        self.changed.setVisible(True)
        parameters = [[path, _parameter(a), _parameter(b)] for path, a, b in found.parameters]
        headers = tr("compare.parameter_columns", language).split("|")
        fill_table(self.parameters, headers, parameters, language)
        self.parameters.setVisible(bool(parameters))

    def _changes(self, found: RunComparison) -> list[str]:
        """Say what changed besides the parameters, or that nothing (or only the seed) did."""
        language = self._language
        if found.same_setup:
            return [tr("compare.same", language)]
        lines = []
        if found.inputs:
            lines.append(tr("compare.inputs", language, names=", ".join(found.inputs)))
        if found.seed is not None:
            lines.append(tr("compare.seed", language, a=found.seed[0], b=found.seed[1]))
        if found.code:
            lines.append(tr("compare.code", language, names=", ".join(found.code)))
        if found.seed is not None and not (found.parameters or found.inputs or found.code):
            lines.append(tr("compare.seed_only", language))
        return lines
