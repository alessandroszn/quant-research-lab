"""The *Benchmark* tab of *My funds* (design note 20.3, D): blocks, weights, a rule and a name.

The widget shows the benchmark of :class:`qrlab_app.portfolio.PortfolioViewModel` and forwards
edits to it. The library checks it, writes it and adds up its weights.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.benchmark_files import REBALANCING_CHOICES
from qrlab.experiments.guided import block_names
from qrlab_app.block_picker import BlockDialog
from qrlab_app.controls import Choice
from qrlab_app.portfolio import PortfolioViewModel
from qrlab_app.strings import tr

__all__ = ["BenchmarkTab"]

_BLOCK = Qt.ItemDataRole.UserRole


class BenchmarkTab(QWidget):
    """The benchmark of the selected portfolio: a name, a rule and a weight for each block."""

    def __init__(
        self,
        model: PortfolioViewModel,
        language: str,
        *,
        open_dialog: Callable[[QDialog], bool],
    ) -> None:
        """Build the tab; ``open_dialog`` shows a form and says whether it was accepted."""
        super().__init__()
        self.model = model
        self.language = language
        self.open_dialog = open_dialog
        self._names = dict(block_names(language))
        self._drawing = False
        hint = QLabel(tr("benchmark.hint", language))
        hint.setWordWrap(True)
        hint.setProperty("role", "caption")
        self.name = QLineEdit()
        self.name.setMaximumWidth(360)
        self.name.textEdited.connect(lambda text: self.model.set_benchmark(name=text))
        self.rebalancing = Choice(
            [(rule, tr(f"benchmark.{rule}", language)) for rule in reversed(REBALANCING_CHOICES)],
            model.benchmark.rebalancing,
            blank="",
        )
        self.rebalancing.removeItem(0)  # there is always a rule
        self.rebalancing.setMaximumWidth(240)
        self.rebalancing.activated.connect(
            lambda _: self.model.set_benchmark(rebalancing=self.rebalancing.value())
        )
        form = QFormLayout()
        form.addRow(tr("benchmark.name", language), self.name)
        form.addRow(tr("benchmark.rebalancing", language), self.rebalancing)
        self.weights = QTableWidget()
        self.weights.setAccessibleName(tr("portfolio.benchmark", language))
        self.weights.verticalHeader().setVisible(False)
        self.weights.itemChanged.connect(self._typed)
        self.choose_button = QPushButton(tr("benchmark.choose", language))
        self.choose_button.clicked.connect(self._choose)
        self.total = QLabel("")
        self.total.setWordWrap(True)
        self.total.setProperty("role", "caption")
        row = QHBoxLayout()
        row.addWidget(self.choose_button)
        row.addWidget(self.total, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(hint)
        layout.addLayout(form)
        layout.addWidget(self.weights, 1)
        layout.addLayout(row)
        self.render_model()

    def remove_current(self) -> None:
        """Take the block of the current row out of the benchmark."""
        item = self.weights.item(self.weights.currentRow(), 0)
        if item is not None:
            self.model.remove_benchmark_block(str(item.data(_BLOCK)))
            self.render_model()

    def render_model(self) -> None:
        """Show the model's benchmark."""
        benchmark = self.model.benchmark
        if self.name.text() != benchmark.name:
            self.name.setText(benchmark.name)
        self.rebalancing.setCurrentIndex(self.rebalancing.findData(benchmark.rebalancing))
        self._drawing = True
        try:
            self.weights.clear()
            self.weights.setColumnCount(2)
            self.weights.setHorizontalHeaderLabels(
                [tr("benchmark.block", self.language), tr("benchmark.weight", self.language)]
            )
            header = self.weights.horizontalHeader()
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            self.weights.setRowCount(len(benchmark.weights))
            for r, (block, text) in enumerate(benchmark.weights.items()):
                name = QTableWidgetItem(self._names.get(block, block))
                name.setData(_BLOCK, block)
                name.setToolTip(block)
                name.setFlags(name.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.weights.setItem(r, 0, name)
                shown = text.replace(".", ",") if self.language == "it" else text
                self.weights.setItem(r, 1, QTableWidgetItem(shown))
        finally:
            self._drawing = False
        self._show_total()

    def _show_total(self) -> None:
        if not self.model.benchmark.weights:
            self.total.setText(tr("benchmark.empty", self.language))
            return
        total = self.model.benchmark_total()
        text = "?" if total is None else f"{total:.6g} %"
        if self.language == "it":
            text = text.replace(".", ",")
        key = "guided.sum" if total == 100 else "guided.sum_off"
        self.total.setText(tr(key, self.language, total=text))

    def _typed(self, item: QTableWidgetItem) -> None:
        if self._drawing or item.column() != 1:
            return
        name = self.weights.item(item.row(), 0)
        assert name is not None  # both cells of a row are drawn together
        self.model.set_benchmark_weight(str(name.data(_BLOCK)), item.text().replace(",", "."))
        self._show_total()

    def _choose(self) -> None:
        dialog = BlockDialog(self.language, list(self.model.benchmark.weights), self)
        if not self.open_dialog(dialog):
            return
        for block in dialog.added():
            self.model.set_benchmark_weight(block, "")
        if self.model.benchmark.weights and not self.model.benchmark.name:
            self.model.set_benchmark(name=tr("benchmark.default_name", self.language))
        self.render_model()
