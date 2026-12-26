"""The Activity page: what runs now, and everything that ran, day by day (note 22.18, D)."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    QRect,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QKeyEvent, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QMenu,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.workspace import RunEntry
from qrlab_app.activity import (
    RunFilter,
    by_day,
    day_heading,
    duration_text,
    outcome_line,
    run_seconds,
    shown_now,
    usual_seconds,
)
from qrlab_app.controls import flowing, show_when
from qrlab_app.display import MISSING, local_day, readable_name, timestamp_text
from qrlab_app.runs import ACTIVE, RUNNING, QueueEntry, RunQueue
from qrlab_app.screen_parts import empty_note, kind_text, section
from qrlab_app.strings import tr, tr_value
from qrlab_app.theme import Palette, current_palette
from qrlab_app.viewmodels import AppError, HistoryViewModel
from qrlab_app.widgets import Dialogs

__all__ = ["ActivityScreen", "RunCard", "RunList"]

_Index = QModelIndex | QPersistentModelIndex
_MARGIN = 14  # pixels: inside a line, left and right
_BADGE = 96  # pixels: every outcome has the same room, so that the names line up
_MORE = 34  # pixels: the three dots at the end of a line
_CARD_WIDTH = 330


class RunCard(QFrame):
    """One run of this session: how it goes, and the button that ends it or puts it away."""

    def __init__(self, entry: QueueEntry, language: str) -> None:
        """Build the card; :meth:`show_state` writes what changes."""
        super().__init__()
        self.entry = entry
        self.language = language
        self.setProperty("role", "card")
        self.setFixedWidth(_CARD_WIDTH)
        self.title = QLabel(readable_name(entry.config.stem))
        self.title.setProperty("role", "tile_title")
        self.title.setWordWrap(True)
        self.title.setToolTip(str(entry.config))
        self.line = QLabel("")
        self.line.setWordWrap(True)
        self.line.setProperty("role", "subtitle")
        self.badge = QLabel("")
        self.badge.setProperty("badge", "descriptive")
        self.button = QPushButton("")
        row = QHBoxLayout()
        row.addWidget(self.badge)
        row.addStretch(1)
        row.addWidget(self.button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.addWidget(self.title)
        layout.addWidget(self.line)
        layout.addStretch(1)
        layout.addLayout(row)

    def show_state(self, page: str, elapsed: int, usual: float | None) -> None:
        """Write the run's state, how long it has gone and how long it usually takes."""
        lang, entry = self.language, self.entry
        if entry.state == RUNNING:
            text = tr("activity.running", lang, time=duration_text(elapsed))
            if usual is not None:
                usually = tr("activity.usually", lang, time=duration_text(usual))
                text = f"{text} \N{MIDDLE DOT} {usually}"
        elif entry.state in ACTIVE:
            text = tr("activity.waiting", lang)
        else:
            text = entry.note_text(lang)
        self.line.setText(f"{page}\n{text}")
        self.badge.setText(tr_value("state", entry.state, lang))
        self.badge.setProperty(
            "badge", {"running": "descriptive", "waiting": "changed"}.get(entry.state, "warning")
        )
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)
        key = "activity.stop" if entry.state in ACTIVE else "activity.put_away"
        self.button.setText(tr(key, lang))
        self.button.setAccessibleName(f"{tr(key, lang)}: {self.title.text()}")


class _Runs(QAbstractListModel):
    """The lines of the list: a day's title, or a run. A run's sentence is read when it is seen."""

    def __init__(self, language: str) -> None:
        super().__init__()
        self.language = language
        self.lines: list[str | RunEntry] = []
        self.pages: Mapping[str, str] = {}
        self._shared: Collection[str] = ()
        self._sentences: dict[tuple[Path, str], str] = {}

    def show_lines(
        self, lines: list[str | RunEntry], pages: Mapping[str, str], shared: Collection[str] = ()
    ) -> None:
        """Replace the lines; the sentences already read are kept.

        ``shared`` are the names that several analyses have, as the settings of one study: those
        runs say their folder too.
        """
        self.beginResetModel()
        self.lines = lines
        self._shared = shared
        self.pages = pages
        self.endResetModel()

    def rowCount(self, parent: _Index = QModelIndex()) -> int:  # noqa: N802, B008
        return 0 if parent.isValid() else len(self.lines)

    def flags(self, index: _Index) -> Qt.ItemFlag:
        if self.run_at(index) is None:
            return Qt.ItemFlag.NoItemFlags  # a day's title is not chosen
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable

    def run_at(self, index: _Index) -> RunEntry | None:
        """Return the run of a line; ``None`` for a day's title."""
        line = self.lines[index.row()] if index.isValid() else None
        return line if isinstance(line, RunEntry) else None

    def title(self, run: RunEntry) -> tuple[str, str]:
        """Return a run's name and its page."""
        name = readable_name(run.name)
        if run.name in self._shared:
            name = f"{name} ({readable_name(run.output_dir.name)})"
        return name, kind_text(run.kind, self.pages, self.language)

    def sentence(self, run: RunEntry) -> str:
        """Return a run's answer, or why it failed."""
        key = (run.output_dir, run.finished)
        if key not in self._sentences:
            self._sentences[key] = outcome_line(run, self.language)
        return self._sentences[key]

    def data(self, index: _Index, role: int = Qt.ItemDataRole.DisplayRole) -> object:
        run = self.run_at(index)
        if role == Qt.ItemDataRole.DisplayRole:
            if run is None:
                return self.lines[index.row()] if index.isValid() else None
            return " \N{MIDDLE DOT} ".join(self.title(run))
        if run is None:
            return None
        if role == Qt.ItemDataRole.AccessibleTextRole:
            status = tr_value("status", run.status, self.language)
            parts = (*self.title(run), status, duration_text(run_seconds(run)), self.sentence(run))
            return ". ".join(part for part in parts if part)
        if role == Qt.ItemDataRole.ToolTipRole:
            when = timestamp_text(run.finished, self.language)
            return "\n".join(part for part in (when, self.sentence(run)) if part)
        return None


class _Line(QStyledItemDelegate):
    """Draws a line of the list: the outcome, the name, the sentence, the duration, the menu."""

    def __init__(self, runs: _Runs) -> None:
        super().__init__()
        self.runs = runs

    @staticmethod
    def _fonts(option: QStyleOptionViewItem) -> tuple[QFont, QFont]:
        bold = QFont(option.font)
        bold.setBold(True)
        return bold, QFont(option.font)

    def sizeHint(self, option: QStyleOptionViewItem, index: _Index) -> QSize:  # noqa: N802
        high = QFontMetrics(option.font).height()
        return QSize(200, high + 18 if self.runs.run_at(index) is None else 2 * high + 20)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: _Index) -> None:
        colours = current_palette(QApplication.instance())  # type: ignore[arg-type]
        bold, plain = self._fonts(option)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        run = self.runs.run_at(index)
        area = option.rect
        if run is None:
            painter.setFont(bold)
            painter.setPen(QColor(colours.text_secondary))
            text = str(index.data())
            low = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom
            painter.drawText(area.adjusted(2, 0, 0, -5), low, text)
        else:
            self._paint_run(painter, option, run, colours, bold, plain)
        painter.restore()

    def _paint_run(
        self, painter: QPainter, option: QStyleOptionViewItem, run: RunEntry, colours: Palette,
        bold: QFont, plain: QFont,
    ) -> None:  # fmt: skip
        area = option.rect.adjusted(1, 1, -1, -3)
        chosen = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.setPen(QPen(QColor(colours.accent if chosen else colours.border), 1))
        painter.setBrush(QColor(colours.surface))
        painter.drawRoundedRect(area, 8, 8)
        middle = Qt.AlignmentFlag.AlignVCenter
        good = run.status == "success"
        # The outcome, in words: the colour alone would not reach everyone.
        metrics = QFontMetrics(plain)
        status = tr_value("status", run.status, self.runs.language)
        wide = max(_BADGE, metrics.horizontalAdvance(status) + 16)
        badge = QRect(area.left() + _MARGIN, 0, wide, metrics.height() + 6)
        badge.moveTop(area.center().y() - badge.height() // 2)
        painter.setPen(Qt.PenStyle.NoPen if good else QPen(QColor(colours.danger), 1))
        painter.setBrush(QColor(colours.success_bg if good else colours.surface))
        painter.drawRoundedRect(badge, 5, 5)
        painter.setFont(plain)
        painter.setPen(QColor(colours.success_text if good else colours.danger))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, status)
        # The duration and the menu's dots, on the right.
        lasted = duration_text(run_seconds(run))
        dots = QRect(area.right() - _MORE, area.top(), _MORE, area.height())
        painter.setPen(QColor(colours.text_secondary))
        painter.drawText(dots, Qt.AlignmentFlag.AlignCenter, "\N{HORIZONTAL ELLIPSIS}")
        time_wide = metrics.horizontalAdvance(lasted)
        time = QRect(dots.left() - time_wide - 6, area.top(), time_wide, area.height())
        painter.drawText(time, middle | Qt.AlignmentFlag.AlignRight, lasted)
        # The name and its page, then the sentence.
        left = badge.right() + _MARGIN
        room = max(time.left() - left - _MARGIN, 10)
        name, page = self.runs.title(run)
        line = metrics.height()
        top = QRect(left, area.center().y() - line, room, line)
        painter.setFont(bold)
        painter.setPen(QColor(colours.text))
        shown = QFontMetrics(bold).elidedText(name, Qt.TextElideMode.ElideRight, room)
        painter.drawText(top, middle, shown)
        used = QFontMetrics(bold).horizontalAdvance(shown)
        painter.setFont(plain)
        painter.setPen(QColor(colours.text_secondary))
        if room - used > 40:
            rest = metrics.elidedText(
                f" \N{MIDDLE DOT} {page}", Qt.TextElideMode.ElideRight, room - used
            )
            painter.drawText(top.adjusted(used, 0, 0, 0), middle, rest)
        said = self.runs.sentence(run) or MISSING
        sentence = metrics.elidedText(said, Qt.TextElideMode.ElideRight, room)
        painter.drawText(top.translated(0, line + 1), middle, sentence)


class RunList(QListView):
    """The recorded runs; Enter or a double click opens one, the dots open its menu."""

    opened = Signal(object)
    asked = Signal(object, QPoint)

    def __init__(self, runs: _Runs) -> None:
        """Show the lines of ``runs``."""
        super().__init__()
        self.runs = runs
        self.setObjectName("runs")
        self.setModel(runs)
        self._line = _Line(runs)  # kept: the view does not own its delegate
        self.setItemDelegate(self._line)
        self.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu_asked)
        self.doubleClicked.connect(self._open)

    def current(self) -> RunEntry | None:
        """Return the run chosen."""
        return self.runs.run_at(self.currentIndex())

    def choose(self, number: int) -> None:
        """Choose the ``number``-th run, from 0 (the days' titles do not count)."""
        rows = [n for n, line in enumerate(self.runs.lines) if isinstance(line, RunEntry)]
        self.setCurrentIndex(self.runs.index(rows[number]))

    def _open(self, index: QModelIndex) -> None:
        run = self.runs.run_at(index)
        if run is not None:
            self.opened.emit(run)

    def _menu_asked(self, point: QPoint) -> None:
        index = self.indexAt(point)
        run = self.runs.run_at(index if index.isValid() else self.currentIndex())
        if run is not None:
            self.asked.emit(run, self.viewport().mapToGlobal(point))

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        """Open the run chosen with Enter."""
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._open(self.currentIndex())
            return
        super().keyPressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Open the menu when the dots of a line are clicked."""
        super().mouseReleaseEvent(event)
        point = event.position().toPoint()
        on_dots = point.x() >= self.viewport().width() - _MORE
        if event.button() == Qt.MouseButton.LeftButton and on_dots:
            self._menu_asked(point)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        """Count the lines' heights again when the text changes size."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self.scheduleDelayedItemsLayout()


class ActivityScreen(QWidget):
    """What runs now, on cards; what ran, day by day, with a search and two filters."""

    def __init__(
        self,
        queue: RunQueue,
        model: HistoryViewModel,
        dialogs: Dialogs,
        language: str,
        on_queue: Callable[[list[QueueEntry]], None],
        *,
        now: Callable[[], datetime],
    ) -> None:
        """Build the page; ``on_queue`` is called with the entries it cancelled or added."""
        super().__init__()
        self.queue = queue
        self.model = model
        self.dialogs = dialogs
        self.language = language
        self.on_queue = on_queue
        self.now = now
        self.screens: Mapping[str, str] = {}  # kind -> its page; set by the window
        # Set by the window: open a run's page, find its settings file, lead to the analyses.
        self.show_run: Callable[[RunEntry], None] = lambda run: None
        self.config_of: Callable[[RunEntry], Path | None] = lambda run: None
        self.go_to_analyses: Callable[[], None] = lambda: None
        self.cards: dict[int, RunCard] = {}  # by the entry's identity
        self.now_box, self.now_flow = flowing(spacing=12)
        self.nothing = QLabel(tr("activity.nothing", language))
        self.nothing.setProperty("role", "subtitle")
        self.start_button = QPushButton(tr("activity.start", language))
        self.start_button.clicked.connect(lambda: self.go_to_analyses())
        self.idle = QFrame()
        self.idle.setProperty("role", "card")
        idle = QHBoxLayout(self.idle)
        idle.setContentsMargins(16, 10, 16, 10)
        idle.addWidget(self.nothing, 1)
        idle.addWidget(self.start_button)

        self.words = QLineEdit()
        self.words.setPlaceholderText(tr("activity.search", language))
        self.words.setAccessibleName(tr("activity.search", language))
        self.words.setClearButtonEnabled(True)
        self.words.setMaximumWidth(320)
        self.words.textChanged.connect(self._show_done)
        self.page = QComboBox()
        self.page.setAccessibleName(tr("activity.pages", language))
        self.page.currentIndexChanged.connect(self._show_done)
        self.status = QComboBox()
        self.status.setAccessibleName(tr("activity.outcomes", language))
        for value in ("", "success", "failure"):
            text = (
                tr_value("status", value, language) if value else tr("activity.outcomes", language)
            )
            self.status.addItem(text, value)
        self.status.currentIndexChanged.connect(self._show_done)
        self.count = QLabel("")
        self.count.setProperty("role", "caption")
        filters = QHBoxLayout()
        filters.setSpacing(8)
        for part in (self.words, self.page, self.status):
            filters.addWidget(part)
        filters.addStretch(1)
        filters.addWidget(self.count)

        self.runs = _Runs(language)
        self.list = RunList(self.runs)
        self.list.setAccessibleName(tr("activity.done", language))
        self.list.opened.connect(lambda run: self.show_run(run))
        self.list.asked.connect(self._open_menu)
        self.empty = empty_note(tr("history.empty", language))
        self.no_match = empty_note(tr("activity.no_match", language))
        self.message = QLabel("")
        self.message.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 8)
        layout.addWidget(section(tr("activity.now", language)))
        layout.addWidget(self.idle)
        layout.addWidget(self.now_box)
        layout.addWidget(section(tr("activity.done", language)))
        layout.addLayout(filters)
        layout.addWidget(self.empty)
        layout.addWidget(self.no_match)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.message)
        self.refresh_now()

    # ------------------------------------------------------------------------ now
    def refresh_now(self) -> None:
        """Write the session's runs: a card each; a card stays the same while its run goes."""
        entries = shown_now(self.queue.entries)
        alive = {id(entry) for entry in entries}
        for key in [k for k in self.cards if k not in alive]:
            card = self.cards.pop(key)
            self.now_flow.removeWidget(card)
            card.hide()
            card.deleteLater()
        for entry in entries:
            if id(entry) not in self.cards:
                card = RunCard(entry, self.language)
                card.button.clicked.connect(lambda _=False, e=entry: self._end(e))
                self.cards[id(entry)] = card
                self.now_flow.addWidget(card)
                card.show()
            self.cards[id(entry)].show_state(
                kind_text(entry.kind, self.screens, self.language),
                self.queue.elapsed(entry),
                usual_seconds(self.model.runs, entry.kind),
            )
        show_when(self.now_box, bool(entries))
        show_when(self.idle, not entries)

    def _end(self, entry: QueueEntry) -> None:
        """Stop an active run, or put away the card of one that left no record."""
        if entry.state in ACTIVE:
            self.queue.cancel(entry)
            self.on_queue([entry])
        else:
            self.queue.forget(entry)
        self.refresh_now()

    # ------------------------------------------------------------------------ done
    def refresh(self) -> None:
        """Read the records again."""
        self.refresh_now()
        try:
            runs = self.model.refresh()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.message.setText("")
        chosen = self.page.currentData() or ""
        self.page.blockSignals(True)
        self.page.clear()
        self.page.addItem(tr("activity.pages", self.language), "")
        used = {self.screens[run.kind] for run in runs if run.kind in self.screens}
        for key in dict.fromkeys(self.screens.values()):  # in the side bar's order
            if key in used:
                self.page.addItem(tr(key, self.language), key)
        self.page.setCurrentIndex(max(self.page.findData(chosen), 0))
        self.page.blockSignals(False)
        self._show_done()

    def _show_done(self) -> None:
        """List the runs looked for under their days; the one chosen stays chosen."""
        lang, before = self.language, self.list.current()
        wanted = RunFilter(
            self.words.text(), self.page.currentData() or "", self.status.currentData() or ""
        )
        found = [run for run in self.model.runs if wanted.fits(run, self.screens, lang)]
        today = local_day(self.now().isoformat())
        assert today is not None  # the clock has a zone
        lines: list[str | RunEntry] = []
        for day, runs in by_day(found):
            lines += [day_heading(day, today, lang), *runs]
        folders: dict[str, set[Path]] = {}
        for run in self.model.runs:
            folders.setdefault(run.name, set()).add(run.output_dir)
        shared = {name for name, places in folders.items() if len(places) > 1}
        self.runs.show_lines(lines, self.screens, shared)
        if before in found:
            self.list.choose(found.index(before))
        every = len(self.model.runs)
        self.count.setText(tr("activity.count", lang, shown=len(found), count=every))
        show_when(self.empty, not every)
        show_when(self.no_match, bool(every) and not found)
        show_when(self.list, bool(found))
        show_when(self.count, bool(every))

    def menu_for(self, run: RunEntry) -> QMenu:
        """Return what can be done with a run."""
        lang = self.language
        menu = QMenu(self)
        menu.addAction(tr("history.show", lang), lambda: self.show_run(run))
        again = menu.addAction(tr("activity.again", lang), lambda: self._again(run))
        again.setEnabled(self.config_of(run) is not None)
        folder = menu.addAction(
            tr("activity.folder", lang), lambda: self.dialogs.open_path(run.output_dir)
        )
        folder.setEnabled(run.output_dir.is_dir())
        menu.addAction(
            tr("activity.copy_path", lang),
            lambda: QApplication.clipboard().setText(str(run.output_dir)),
        )
        return menu

    def _open_menu(self, run: RunEntry, point: QPoint) -> None:
        self.menu_for(run).popup(point)

    def _again(self, run: RunEntry) -> None:
        """Put a run's analysis in line once more, with its settings as they are now."""
        config = self.config_of(run)
        if config is None:
            return
        question = tr("activity.again_ask", self.language, name=readable_name(run.name))
        if not self.dialogs.confirm(question):
            return
        try:
            entry = self.queue.add(config)
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.message.setText("")
        self.on_queue([entry])
        self.refresh_now()
