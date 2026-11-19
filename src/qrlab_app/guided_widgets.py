"""The guided form: a kind's few questions, in plain words (14.6b, step R4).

It is a :class:`FormView` that shows only the questions the library declares for the kind
(:mod:`qrlab.experiments.guided`), each under its plain label. Most reuse the full form's own
widget; four are asked differently:

- percentages (``26`` for ``0.26``);
- building blocks ticked from the catalogue by name;
- a weight per block, in percent, with the total;
- candidate portfolios as a table of blocks by portfolios, with each portfolio's total.

A value equal to the workspace's example is marked as an example value. For analyses on
building blocks, a line says which of the workspace's stored files the analysis reads and what
is missing; ticking blocks, or changing the currency or *real*, sets those files as the
config's inputs, and *Use this workspace's data* does it on request.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.guided import (
    BLOCK_KINDS,
    Control,
    Question,
    StoredInputs,
    block_names,
    workspace_inputs,
)
from qrlab.experiments.labels import Unit, format_value
from qrlab.experiments.schema import Field
from qrlab_app.form import SCALARS, FieldPath, FormModel, help_text
from qrlab_app.form_widgets import FormView
from qrlab_app.guided import (
    add_candidate,
    apply_inputs,
    example_paths,
    percent_text,
    question_fields,
    remove_candidate,
    set_blocks,
    set_percent,
    set_weight,
    weight_sum,
)
from qrlab_app.strings import tr
from qrlab_app.viewmodels import AppError

__all__ = ["GuidedView"]

_BLOCK_ID = Qt.ItemDataRole.UserRole
_LIST_HEIGHT = 220  # pixels; the catalogue scrolls
_DATA_KEYS = {("parameters", "currency"), ("parameters", "real")}


class GuidedView(FormView):
    """The guided form of one config, over the same :class:`FormModel` as the full form."""

    def __init__(
        self,
        language: str,
        pick_file: Callable[[str], Path | None],
        on_change: Callable[[], None],
        workspace: Callable[[], Path | None],
        *,
        skip: frozenset[str] = frozenset(),
        show_data: bool = True,
    ) -> None:
        """Build an empty guided form; ``workspace`` gives the open workspace's folder.

        ``skip`` names keys of ``[parameters]`` not to ask (the Lab's project supplies them,
        design note 14.6b, R7); without ``show_data`` the form says nothing of the stored data.
        """
        super().__init__(language, pick_file, on_change)
        self.workspace = workspace
        self.skip = skip
        self.show_data = show_data
        self.example: FormModel | None = None
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # fit width
        self.sums: dict[FieldPath, QLabel] = {}
        self.data = QLabel("")
        self.data.setWordWrap(True)
        self.data.setProperty("role", "caption")
        self.use_data = QPushButton(tr("guided.use_data", language))
        self.use_data.clicked.connect(self._use_data)
        layout = self.layout()
        assert isinstance(layout, QVBoxLayout)
        layout.insertWidget(layout.count() - 1, self.data)
        layout.insertWidget(layout.count() - 1, self.use_data)

    def show_model(
        self,
        model: FormModel | None,
        config_path: Path | None = None,
        example: FormModel | None = None,
    ) -> None:
        """Show ``model``; values equal to ``example``'s are marked as example values."""
        self.example = example
        super().show_model(model, config_path)

    # ------------------------------------------------------------------------ building
    def rebuild(self) -> None:
        """Build the questions again from the model, keeping the scroll position."""
        bar = self.area.verticalScrollBar()
        position = bar.value()
        old = self.area.takeWidget()
        if old is not None:
            old.deleteLater()
        self.editors = {}
        self.sums = {}
        self.marked = None
        inner = QWidget()
        form = QFormLayout(inner)
        model = self.model
        asked = [] if model is None else question_fields(model)
        asked = [item for item in asked if item[2][1] not in self.skip]
        if model is None:
            self.kind_label.setText("")
        elif not asked:
            self.kind_label.setText(tr("guided.none", self.language))
        else:
            marks = example_paths(model, self.example)
            mark = tr("guided.example_mark", self.language)
            note = tr("guided.examples", self.language, mark=f"«{mark}»") if marks else ""
            self.kind_label.setText(note)
            for question, spec, path in asked:
                form.addRow(self._question_label(question, spec, path in marks), self._ask(
                    question, spec, path))  # fmt: skip
        self.area.setWidget(inner)
        QTimer.singleShot(0, lambda: bar.setValue(position))
        self._show_data()
        self.show_error(None if model is None else model.check())

    def _question_label(self, question: Question, spec: Field, example: bool) -> QLabel:
        text = question.text(self.language)
        if example:
            text = f"{text}  ·  {tr('guided.example_mark', self.language)}"
        label = QLabel(text)
        label.setWordWrap(True)
        extra = question.help(self.language)
        tip = help_text(spec, self.language)
        label.setToolTip(f"{extra}\n{tip}" if extra else tip)
        return label

    def _ask(self, question: Question, spec: Field, path: FieldPath) -> QWidget:
        control = question.control
        if control is Control.PERCENT:
            return self._percent(spec, path)
        if control is Control.BLOCKS:
            return self._blocks(spec, path)
        if control is Control.WEIGHTS:
            return self._weights(spec, path)
        if control is Control.CANDIDATES:
            return self._candidates(spec, path)
        if spec.kind in SCALARS:
            return self._scalar(spec, path)
        box = self._group(spec, path)
        box.setTitle("")  # the question's label stands beside it
        return box

    def _percent(self, spec: Field, path: FieldPath) -> QWidget:
        edit = QLineEdit(percent_text(self._require().value(path), self.language))
        edit.textEdited.connect(lambda t: self._change(lambda m: set_percent(m, path, spec, t)))
        edit.setToolTip(help_text(spec, self.language))
        self.editors[path] = edit
        return _with_unit(edit, "%")

    def _blocks(self, spec: Field, path: FieldPath) -> QWidget:
        chosen = self._require().value(path)
        ticked = set(chosen) if isinstance(chosen, list) else set()
        names = QListWidget()
        names.setMaximumHeight(_LIST_HEIGHT)
        for block, name in block_names(self.language):
            item = QListWidgetItem(name)
            item.setData(_BLOCK_ID, block)
            item.setToolTip(block)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            on = block in ticked
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            names.addItem(item)
        names.itemChanged.connect(lambda _: self._tick(names, spec, path))
        self.editors[path] = names
        shown = dict(block_names(self.language))
        chosen_names = (
            [shown.get(str(x), str(x)) for x in chosen] if isinstance(chosen, list) else []
        )
        summary = QLabel(tr("guided.chosen", self.language, count=len(chosen_names),
                            names="; ".join(chosen_names)))  # fmt: skip
        summary.setWordWrap(True)
        summary.setProperty("role", "caption")
        box = QWidget()
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(names)
        column.addWidget(summary)
        return box

    def _tick(self, names: QListWidget, spec: Field, path: FieldPath) -> None:
        chosen = {
            str(names.item(i).data(_BLOCK_ID))
            for i in range(names.count())
            if names.item(i).checkState() == Qt.CheckState.Checked
        }

        def change(model: FormModel) -> None:
            set_blocks(model, path, spec, chosen)
            self._apply_data(model)

        QTimer.singleShot(0, lambda: self._structure(change))  # after the list's own signal

    def _blocks_of(self) -> list[str]:
        value = self._require().value(("parameters", "blocks"))
        return [x for x in value if isinstance(x, str)] if isinstance(value, list) else []

    def _weights(self, spec: Field, path: FieldPath) -> QWidget:
        blocks = self._blocks_of()
        weights = self._require().value(path)
        weights = weights if isinstance(weights, dict) else {}
        names = dict(block_names(self.language))
        grid = QTableWidget(len(blocks), 1)
        grid.setHorizontalHeaderLabels([tr("guided.weight", self.language)])
        grid.setVerticalHeaderLabels([names.get(x, x) for x in blocks])
        for row, block in enumerate(blocks):
            grid.setItem(row, 0, QTableWidgetItem(percent_text(weights.get(block), self.language)))
        grid.itemChanged.connect(
            lambda item: self._change(
                lambda m: set_weight(m, path, spec, blocks[item.row()], item.text())
            )
        )
        _fit(grid)
        self.editors[path] = grid
        total = QLabel(self._sum_text(path))
        self.sums[path] = total
        box = QWidget()
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(grid)
        column.addWidget(total)
        return box

    def _candidates(self, spec: Field, path: FieldPath) -> QWidget:
        blocks = self._blocks_of()
        value = self._require().value(path)
        candidates = value if isinstance(value, dict) else {}
        names = list(candidates)
        grid = QTableWidget(len(blocks) + 1, len(names))
        grid.setHorizontalHeaderLabels(names)
        block_name = dict(block_names(self.language))
        total = tr("guided.total", self.language)
        grid.setVerticalHeaderLabels([*(block_name.get(x, x) for x in blocks), total])
        for column, name in enumerate(names):
            weights = candidates[name] if isinstance(candidates[name], dict) else {}
            for row, block in enumerate(blocks):
                cell = QTableWidgetItem(percent_text(weights.get(block), self.language))
                grid.setItem(row, column, cell)
            grid.setItem(len(blocks), column, self._total_cell((*path, name)))  # the totals
        assert spec.item is not None  # a map of candidates has one

        def edited(item: QTableWidgetItem) -> None:
            if item.row() < len(blocks):
                where = (*path, names[item.column()])
                self._change(
                    lambda m: set_weight(m, where, spec.item, blocks[item.row()], item.text())  # type: ignore[arg-type]
                )
                grid.blockSignals(True)
                grid.setItem(len(blocks), item.column(), self._total_cell(where))
                grid.blockSignals(False)

        grid.itemChanged.connect(edited)
        _fit(grid)
        self.editors[path] = grid
        new_name = QLineEdit()
        new_name.setPlaceholderText(tr("guided.new_candidate", self.language))
        add = QPushButton(tr("guided.add_candidate", self.language))
        add.clicked.connect(lambda: self._add_candidate(path, spec, new_name.text()))
        which = QComboBox()
        which.addItems(names)
        remove = QPushButton(tr("guided.remove_candidate", self.language))
        remove.setEnabled(bool(names))
        remove.clicked.connect(
            lambda: self._structure(lambda m: remove_candidate(m, path, which.currentText()))
        )
        buttons = QHBoxLayout()
        for widget in (new_name, add, which, remove):
            buttons.addWidget(widget)
        box = QWidget()
        column_layout = QVBoxLayout(box)
        column_layout.setContentsMargins(0, 0, 0, 0)
        column_layout.addWidget(grid)
        column_layout.addLayout(buttons)
        return box

    def _total_cell(self, path: FieldPath) -> QTableWidgetItem:
        cell = QTableWidgetItem(self._sum_text(path, cell=True))
        cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
        return cell

    def _sum_text(self, path: FieldPath, *, cell: bool = False) -> str:
        """Return a total in words; in a table's total row, the number (and if it is off)."""
        total = weight_sum(self._require(), path)
        if total is None:
            return ""
        shown = format_value(total, Unit.PERCENT, self.language)
        off = abs(total - 1.0) >= 1e-9
        if cell:
            return tr("guided.cell_off", self.language, total=shown) if off else shown
        return tr("guided.sum_off" if off else "guided.sum", self.language, total=shown)

    # ------------------------------------------------------------------------ the data
    def _show_data(self) -> None:
        model = self.model
        self.use_data.setVisible(False)
        if model is None or model.kind.name not in BLOCK_KINDS or not self.show_data:
            self.data.setText("")
            return
        root = self.workspace()
        if root is None:  # pragma: no cover - the screen shows a config only in a workspace
            self.data.setText("")
            return
        stored = _stored(model, root)
        lines = []
        if stored.problem:
            lines.append(tr("guided.data_problem", self.language, problem=stored.problem))
        elif not stored.found and not stored.missing:
            lines.append(tr("guided.data_none", self.language))
        else:
            if stored.found:
                lines.append(tr("guided.data_found", self.language, count=len(stored.found)))
            if stored.missing:
                missing = ", ".join(stored.missing)
                lines.append(tr("guided.data_missing", self.language, datasets=missing))
        self.data.setText("\n".join(lines))
        self.use_data.setVisible(bool(stored.found) and self.config_path is not None)

    def _apply_data(self, model: FormModel) -> None:
        root = self.workspace()
        if model.kind.name not in BLOCK_KINDS or root is None or self.config_path is None:
            return
        stored = _stored(model, root)
        if not stored.problem:
            apply_inputs(model, stored, self.config_path)

    def _use_data(self) -> None:
        self._structure(self._apply_data)

    # ------------------------------------------------------------------------ changes
    def _change(self, change: Callable[[FormModel], None]) -> None:
        """Apply a change of a value (the form keeps its shape) and report it."""
        model = self._require()
        change(model)
        for path, label in self.sums.items():
            label.setText(self._sum_text(path))
        self.show_error(model.check())
        self.on_change()

    def _set_text(self, path: FieldPath, spec: Field, text: str, entry: bool) -> None:
        super()._set_text(path, spec, text, entry)
        if path in _DATA_KEYS:  # the currency and *real* decide the data files too
            self._apply_data(self._require())
            self._show_data()
            self.on_change()

    def _add_candidate(self, path: FieldPath, spec: Field, name: str) -> None:
        try:
            add_candidate(self._require(), path, spec, name)
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self._structure(lambda m: None)


def _stored(model: FormModel, root: Path) -> StoredInputs:
    """Return the workspace's files for the model's blocks, currency and *real*."""
    parameters = model.value(("parameters",))
    return workspace_inputs(model.kind.name, parameters if isinstance(parameters, dict) else {},
                            root)  # fmt: skip


def _with_unit(edit: QLineEdit, unit: str) -> QWidget:
    row = QWidget()
    line = QHBoxLayout(row)
    line.setContentsMargins(0, 0, 0, 0)
    line.addWidget(edit)
    line.addWidget(QLabel(unit))
    return row


def _fit(grid: QTableWidget) -> None:
    """Show every row of a small table, no more and no less, without its own scroll bar."""
    height = grid.horizontalHeader().sizeHint().height() + grid.verticalHeader().length()
    grid.setFixedHeight(height + 2 * grid.frameWidth() + 2)
    grid.horizontalHeader().setStretchLastSection(True)
