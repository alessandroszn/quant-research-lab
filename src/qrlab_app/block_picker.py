"""Choosing building blocks from the catalogue, in groups and with a search (design note 22.9).

The groups, their titles and the search rule are the library's
(:mod:`qrlab.experiments.block_groups`); this widget draws them. Each block shows its currency
and the year its data begin, and its name in the catalogue in a tool tip.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.block_groups import BlockGroup, block_groups, matches
from qrlab.experiments.guided import BlockFact, block_facts
from qrlab_app.strings import tr

__all__ = ["BlockDialog", "BlockPicker"]

_ID = Qt.ItemDataRole.UserRole


class BlockPicker(QWidget):
    """A search line over the catalogue's groups, each block with a tick box.

    ``changed`` is emitted once after the user ticks or clears a block, on the next turn of
    the event loop, so that the receiver may redraw the picker safely.
    """

    changed = Signal()

    def __init__(self, language: str, *, monthly: bool = False, easy: bool = False) -> None:
        """Build the picker; ``monthly``: what a monthly portfolio can hold; ``easy``: fewer."""
        super().__init__()
        self.language = language
        self._filling = False
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("blocks.search", language))
        self.search.setAccessibleName(tr("blocks.search", language))
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        self.tree = QTreeWidget()
        self.tree.setAccessibleName(tr("blocks.list", language))
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(tr("blocks.columns", language).split("|"))
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.nothing = QLabel(tr("blocks.nothing", language))
        self.nothing.setProperty("role", "caption")
        self.nothing.setVisible(False)
        self.items: dict[str, QTreeWidgetItem] = {}
        self._groups: list[tuple[QTreeWidgetItem, BlockGroup, list[BlockFact]]] = []
        for group in block_groups(monthly=monthly, easy=easy):
            self._add_group(group)
        self.tree.itemChanged.connect(self._ticked)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.search)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.nothing)
        self._filter("")

    def _add_group(self, group: BlockGroup) -> None:
        top = QTreeWidgetItem([""])
        top.setFlags(Qt.ItemFlag.ItemIsEnabled)
        self.tree.addTopLevelItem(top)
        top.setFirstColumnSpanned(True)
        font = top.font(0)
        font.setBold(True)
        top.setFont(0, font)
        for fact in group.blocks:
            since = fact.first_month.split("-")[0]
            item = QTreeWidgetItem([fact.name(self.language), fact.currency, since])
            item.setData(0, _ID, fact.id)
            item.setToolTip(0, fact.id)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                          | Qt.ItemFlag.ItemIsUserCheckable)  # fmt: skip
            item.setCheckState(0, Qt.CheckState.Unchecked)
            top.addChild(item)
            self.items[fact.id] = item
        self._groups.append((top, group, list(group.blocks)))

    # ------------------------------------------------------------------------ the choice
    def chosen(self) -> list[str]:
        """Return the ticked blocks, in the catalogue's order."""
        on = {b for b, item in self.items.items() if item.checkState(0) == Qt.CheckState.Checked}
        return [f.id for f in block_facts() if f.id in on]

    def choose(self, blocks: Collection[str]) -> None:
        """Tick exactly ``blocks``; nothing is emitted."""
        self._filling = True
        for name, item in self.items.items():
            on = name in blocks
            item.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self._filling = False
        self._titles()
        for top, _, facts in self._groups:  # a group opened by hand stays open
            if any(f.id in blocks for f in facts):
                top.setExpanded(True)

    def state(self) -> tuple[str, tuple[int, ...], int]:
        """Return the search, the open groups and the scroll position, for :meth:`restore`."""
        opened = tuple(i for i, (top, _, _) in enumerate(self._groups) if top.isExpanded())
        return self.search.text(), opened, self.tree.verticalScrollBar().value()

    def restore(self, state: tuple[str, tuple[int, ...], int]) -> None:
        """Show again what another picker showed (a form that is drawn anew at each tick)."""
        text, opened, position = state
        self.search.setText(text)
        for i, (top, _, _) in enumerate(self._groups):
            top.setExpanded(i in opened)
        QTimer.singleShot(0, self, lambda: self.tree.verticalScrollBar().setValue(position))

    def lock(self, blocks: Sequence[str]) -> None:
        """Show ``blocks`` as already there: ticked, and not to be cleared here."""
        self._filling = True
        for name in blocks:
            if name in self.items:
                self.items[name].setCheckState(0, Qt.CheckState.Checked)
                self.items[name].setFlags(Qt.ItemFlag.NoItemFlags)
        self._filling = False
        self._filter(self.search.text())

    def shown(self) -> list[str]:
        """Return the blocks the search leaves in sight, as listed."""
        return [name for name, item in self.items.items() if not item.isHidden()]

    def _ticked(self, item: QTreeWidgetItem, _column: int) -> None:
        if self._filling or item.data(0, _ID) is None:
            return
        self._titles()
        QTimer.singleShot(0, self, self.changed.emit)

    # ------------------------------------------------------------------------ the search
    def _filter(self, text: str) -> None:
        """Show the blocks that answer the search, opening their groups.

        Without a search only the groups that hold a ticked block are open.
        """
        searching = bool(text.strip())
        found = 0
        for top, group, facts in self._groups:
            ticked = in_sight = 0
            for fact in facts:
                item = self.items[fact.id]
                shown = matches(fact, group, text)
                item.setHidden(not shown)
                in_sight += shown
                ticked += item.checkState(0) == Qt.CheckState.Checked
            top.setHidden(in_sight == 0)
            top.setExpanded(searching or ticked > 0)
            found += in_sight
        self.nothing.setVisible(found == 0)
        self._titles()

    def _titles(self) -> None:
        """Write each group's title with how many of its blocks are ticked."""
        for top, group, facts in self._groups:
            ticked = sum(self.items[f.id].checkState(0) == Qt.CheckState.Checked for f in facts)
            title = group.title(self.language)
            key = "blocks.group_some" if ticked else "blocks.group"
            filling, self._filling = self._filling, True
            top.setText(0, tr(key, self.language, title=title, count=len(facts), chosen=ticked))
            self._filling = filling


class BlockDialog(QDialog):
    """Pick blocks to add to a portfolio: those it has are ticked and cannot be cleared."""

    def __init__(
        self,
        language: str,
        present: Sequence[str],
        parent: QWidget | None,
        *,
        easy: bool = False,
    ) -> None:
        """Build the dialog for a portfolio that already holds ``present``."""
        super().__init__(parent)
        self.setWindowTitle(tr("blocks.add_title", language))
        self.present = list(present)
        self.picker = BlockPicker(language, monthly=True, easy=easy)
        self.picker.lock(self.present)
        hint = QLabel(tr("blocks.add_hint", language))
        hint.setWordWrap(True)
        hint.setProperty("role", "caption")
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("blocks.add", language))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(
            tr("blocks.cancel", language)
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(hint)
        layout.addWidget(self.picker, 1)
        layout.addWidget(buttons)
        self.resize(620, 560)

    def added(self) -> list[str]:
        """Return the blocks ticked besides those already there."""
        return [b for b in self.picker.chosen() if b not in self.present]
