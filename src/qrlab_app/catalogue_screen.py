"""The page "What can I do": every analysis on a card, to try with one click (note 22.18, C)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.catalogue import STATUSES, CatalogueItem
from qrlab.experiments.dataset_names import dataset_name
from qrlab_app import preferences
from qrlab_app.catalogue import STUDIES, CatalogueViewModel, Entry
from qrlab_app.catalogue_texts import card
from qrlab_app.controls import PageArea, show_when
from qrlab_app.screen_parts import empty_note, section
from qrlab_app.strings import tr

__all__ = ["AnalysisCard", "CatalogueScreen"]

_CARD_WIDTH = 30  # pixels a point of the text: the least a card needs side by side
_SPACING = 12
_BADGES = {"ready": "out_of_sample", "own": "descriptive", "download": "descriptive",
           "invented": "warning"}  # fmt: skip


class AnalysisCard(QFrame):
    """One analysis: its question, a line about it, what it needs and the button that does it."""

    def __init__(self, item: CatalogueItem, language: str) -> None:
        """Build the card; :meth:`show_state` says what the open folder has for it."""
        super().__init__()
        self.item = item
        self.language = language
        self.setProperty("role", "card")
        words = card(item.id, language)
        self.question = QLabel(words.question)
        self.question.setProperty("role", "tile_title")
        self.line = QLabel(words.line)
        self.line.setProperty("role", "subtitle")
        self.note = QLabel("")
        self.note.setProperty("role", "caption")
        for label in (self.question, self.line, self.note):
            label.setWordWrap(True)
        self.badge = QLabel("")
        self.button = QPushButton("")
        row = QHBoxLayout()
        row.addWidget(self.badge)
        row.addStretch(1)
        row.addWidget(self.button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 13, 16, 13)
        layout.setSpacing(5)
        layout.addWidget(self.question)
        layout.addWidget(self.line)
        layout.addWidget(self.note)
        layout.addStretch(1)
        layout.addLayout(row)

    def show_state(self, entry: Entry) -> None:
        """Write the mark, what is missing and the button."""
        lang, state = self.language, entry.state
        status = "" if state is None else state.status
        self.badge.setText(tr(f"catalogue.status.{status}", lang) if status else "")
        self.badge.setToolTip(tr(f"catalogue.status.{status}.tip", lang) if status else "")
        self.badge.setProperty("badge", _BADGES.get(status, ""))
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)
        show_when(self.badge, bool(status))
        key = f"catalogue.do.{status}" if status in ("own", "download") else "catalogue.try"
        self.button.setText(tr(key, lang))
        self.button.setAccessibleName(f"{tr(key, lang)}: {self.question.text()}")
        self.button.setProperty("role", "primary" if key == "catalogue.try" else "")
        self.button.style().unpolish(self.button)
        self.button.style().polish(self.button)
        note = ""
        if state is not None and state.missing:
            names = ", ".join(dataset_name(d, lang) for d in state.missing)
            exact = "catalogue.exact" if state.files else "catalogue.missing"
            note = tr(exact, lang, datasets=names)
        self.note.setText(note)
        show_when(self.note, bool(note))


class _Group(QWidget):
    """A page's cards under its name, as many side by side as the width allows."""

    def __init__(self, title: str, cards: list[AnalysisCard], note: str = "") -> None:
        super().__init__()
        self.cards = cards
        self._shown: list[AnalysisCard] = []
        self._columns = 0
        self._gaps: list[QWidget] = []  # in the places a short row leaves empty
        self.grid = QGridLayout()
        self.grid.setSpacing(_SPACING)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 10)
        layout.addWidget(section(title))
        if note:
            words = QLabel(note)
            words.setWordWrap(True)
            words.setProperty("role", "caption")
            layout.addWidget(words)
        layout.addLayout(self.grid)

    def show_cards(self, shown: list[AnalysisCard]) -> None:
        """Show some of the cards; the whole group hides without any."""
        if shown != self._shown:
            self._shown, self._columns = shown, 0
            self._place(self.width())
        for one in self.cards:
            show_when(one, one in shown)
        show_when(self, bool(shown))

    def _place(self, width: int) -> None:
        least = _CARD_WIDTH * preferences.current().text_points
        columns = max(1, (width + _SPACING) // (least + _SPACING))
        if columns == self._columns:
            return
        for one in (*self.cards, *self._gaps):
            self.grid.removeWidget(one)
        for gap in self._gaps:
            gap.deleteLater()
        self._gaps = [QWidget() for _ in range(columns - len(self._shown))]
        for old in range(self.grid.columnCount()):
            self.grid.setColumnStretch(old, 0)
        self._columns = columns
        for number, one in enumerate(self._shown):
            self.grid.addWidget(one, number // columns, number % columns)
        for number, gap in enumerate(self._gaps, start=len(self._shown)):
            self.grid.addWidget(gap, 0, number)
        for column in range(columns):  # a lone card is as wide as the others
            self.grid.setColumnStretch(column, 1)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Put more or fewer cards side by side."""
        super().resizeEvent(event)
        self._place(event.size().width())


class CatalogueScreen(QWidget):
    """Every analysis the program can do, with a search and two filters."""

    def __init__(self, model: CatalogueViewModel, language: str) -> None:
        """Build the page; the cards are made the first time it is shown."""
        super().__init__()
        self.model = model
        self.language = language
        # Set by the window: run a copy, lead to a page, start from an empty sheet.
        self.on_try: Callable[[CatalogueItem], None] = lambda item: None
        self.on_own: Callable[[], None] = lambda: None
        self.on_data: Callable[[Entry], None] = lambda entry: None
        self.on_empty: Callable[[str], None] = lambda page: None
        self.cards: dict[str, AnalysisCard] = {}
        self._groups: dict[str, _Group] = {}
        self._entries: dict[str, Entry] = {}
        self.words = QLineEdit()
        self.words.setPlaceholderText(tr("catalogue.search", language))
        self.words.setAccessibleName(tr("catalogue.search", language))
        self.words.setClearButtonEnabled(True)
        self.words.setMinimumWidth(150)
        self.words.setMaximumWidth(340)
        self.words.textChanged.connect(self._filter)
        self.pages = QComboBox()
        self.pages.setAccessibleName(tr("catalogue.pages", language))
        self.pages.addItem(tr("catalogue.pages", language), "")
        for group in model.groups:
            self.pages.addItem(self._title(group), group)
        self.pages.currentIndexChanged.connect(self._filter)
        self.status = QComboBox()
        self.status.setAccessibleName(tr("catalogue.statuses", language))
        self.status.addItem(tr("catalogue.statuses", language), "")
        for status in STATUSES:
            self.status.addItem(tr(f"catalogue.status.{status}", language), status)
        self.status.currentIndexChanged.connect(self._filter)
        self.count = QLabel("")
        self.count.setProperty("role", "caption")
        self.empty_button = QPushButton(tr("catalogue.empty_sheet", language))
        self.empty_button.setToolTip(tr("catalogue.empty_sheet_tip", language))
        self.empty_button.clicked.connect(lambda: self.on_empty(self.group))
        filters = QHBoxLayout()
        filters.setSpacing(8)
        for part in (self.words, self.pages, self.status):
            filters.addWidget(part)
        filters.addWidget(self.count)
        filters.addStretch(1)
        filters.addWidget(self.empty_button)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setProperty("role", "banner")
        show_when(self.message, False)
        self.nothing = empty_note(tr("catalogue.no_match", language))
        content = QWidget()
        self.content = QVBoxLayout(content)
        self.content.setContentsMargins(4, 0, 12, 8)
        self.content.setSpacing(4)
        self.content.addWidget(self.nothing)
        self.content.addStretch(1)
        self.area = PageArea(content)
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 8)
        layout.addLayout(filters)
        layout.addWidget(self.message)
        layout.addWidget(self.area, 1)

    @property
    def group(self) -> str:
        """Return the page chosen in the filter; empty for every page."""
        return str(self.pages.currentData() or "")

    def _title(self, group: str) -> str:
        return tr("catalogue.studies" if group == STUDIES else group, self.language)

    def refresh(self) -> None:
        """Read what the folder has; make the cards the first time."""
        entries = self.model.refresh()
        self._entries = {entry.item.id: entry for entry in entries}
        if not self.cards:
            self._make_cards(entries)
        for name, entry in self._entries.items():
            self.cards[name].show_state(entry)
        if not entries:
            self.say(tr("catalogue.none_shipped", self.language))
        self._filter()

    def _make_cards(self, entries: list[Entry]) -> None:
        for group in self.model.groups:
            cards = []
            for entry in entries:
                if entry.group == group:
                    one = AnalysisCard(entry.item, self.language)
                    one.button.clicked.connect(lambda _=False, i=entry.item.id: self._press(i))
                    self.cards[entry.item.id] = one
                    cards.append(one)
            note = tr("catalogue.studies_note", self.language) if group == STUDIES else ""
            self._groups[group] = _Group(self._title(group), cards, note)
            self.content.insertWidget(self.content.count() - 1, self._groups[group])

    def _press(self, name: str) -> None:
        """Do what a card's button says."""
        entry = self._entries[name]
        self.say("")
        status = "" if entry.state is None else entry.state.status
        if status == "own":
            self.on_own()
        elif status == "download":
            self.on_data(entry)
        else:
            self.on_try(entry.item)

    def _filter(self) -> None:
        """Show the cards looked for."""
        words, status = self.words.text(), str(self.status.currentData() or "")
        shown: dict[str, list[AnalysisCard]] = {group: [] for group in self._groups}
        for name, entry in self._entries.items():
            if self.model.fits(entry, self.language, words=words, group=self.group, status=status):
                shown[entry.group].append(self.cards[name])
        for group, cards in shown.items():
            self._groups[group].show_cards(cards)
        found = sum(map(len, shown.values()))
        every = len(self._entries)
        self.count.setText(tr("activity.count", self.language, shown=found, count=every))
        show_when(self.nothing, bool(every) and not found)
        show_when(self.empty_button, self.group not in ("", STUDIES))

    def show_page(self, group: str) -> None:
        """Show one page's analyses: "New analysis" on that page leads here."""
        self.words.clear()
        self.status.setCurrentIndex(0)
        self.pages.setCurrentIndex(max(self.pages.findData(group), 0))
        self.say("")

    def say(self, text: str) -> None:
        """Write a line over the cards; empty puts it away."""
        self.message.setText(text)
        show_when(self.message, bool(text))
