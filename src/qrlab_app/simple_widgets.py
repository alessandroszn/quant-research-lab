"""The pieces of the quick pages (design note 22.9): they draw, nothing else.

:class:`WeightRow` is one building block with its slider; :class:`NumberCard` one number of an
answer, large; :class:`Cards` lays cards out in as many columns as fit; :class:`Bars` draws the
bars of an answer; :class:`Calculator` puts the configs that are out of date in the queue,
follows them, and downloads the data they miss.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import QEvent, QLocale, QObject, QRectF, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QResizeEvent
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.dataset_names import dataset_name
from qrlab.experiments.simple_answers import SimpleBar, SimpleNumber
from qrlab_app.controls import show_when
from qrlab_app.download_widgets import DownloadRunner
from qrlab_app.downloads import DownloadResult
from qrlab_app.runs import ACTIVE, CANCELLED, QueueEntry, RunQueue
from qrlab_app.simple import SimpleViewModel
from qrlab_app.strings import tr
from qrlab_app.theme import current_palette
from qrlab_app.viewmodels import AppError

__all__ = [
    "Bars",
    "Calculator",
    "Cards",
    "NumberCard",
    "WeightRow",
    "WheelGuard",
    "clear_layout",
    "locale_for",
]

_CARD_WIDTH = 190  # pixels: the least a card needs to show its number on one line


def locale_for(language: str) -> QLocale:
    """Return the locale that writes numbers as the app's texts do."""
    if language == "it":
        return QLocale(QLocale.Language.Italian, QLocale.Country.Italy)
    return QLocale(QLocale.Language.English, QLocale.Country.UnitedStates)


def clear_layout(layout: QLayout) -> None:
    """Take everything out of a layout; its widgets go when the event loop resumes."""
    while layout.count():
        item = layout.takeAt(0)
        widget = None if item is None else item.widget()
        if widget is not None:
            widget.hide()
            widget.deleteLater()


class WheelGuard(QObject):
    """Leaves the mouse wheel to the page: scrolling over a field never changes its value."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Pass a wheel turn on to the scroll area around the field."""
        if event.type() == QEvent.Type.Wheel:
            event.ignore()
            return True
        return super().eventFilter(watched, event)


class WeightRow(QWidget):
    """One building block: its name, a slider in whole points and the exact percentage."""

    moved = Signal(str, float)  # the row and its new percentage
    removed = Signal(str)

    def __init__(
        self, row: str, name: str, weight: float, language: str, *, read_only: bool
    ) -> None:
        """Build the row for ``weight`` (0.6 shows 60); ``read_only`` only shows it."""
        super().__init__()
        self.row = row
        self.name = QLabel(name)
        self.name.setWordWrap(True)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setPageStep(5)
        self.slider.setMinimumHeight(24)
        self.slider.setAccessibleName(tr("simple.weight_of", language, name=name))
        self.percent = QDoubleSpinBox()
        self.percent.setLocale(locale_for(language))
        self.percent.setRange(0.0, 100.0)
        self.percent.setDecimals(1)
        self.percent.setSuffix(" %" if language == "it" else "%")
        self.percent.setProperty("role", "plain")  # no arrows: the slider is there
        self.percent.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.percent.setFixedWidth(76)
        self.percent.setKeyboardTracking(False)  # a typed number counts when it is complete
        self.percent.setAccessibleName(tr("simple.weight_of", language, name=name))
        self.remove = QToolButton()
        self.remove.setText("\N{MULTIPLICATION SIGN}")
        self.remove.setAutoRaise(True)
        self.remove.setToolTip(tr("simple.remove_block", language, name=name))
        self.remove.setAccessibleName(tr("simple.remove_block", language, name=name))
        self.show_weight(weight)
        self._wheel = WheelGuard(self)
        for part in (self.slider, self.percent):
            part.setEnabled(not read_only)
            part.installEventFilter(self._wheel)
        show_when(self.remove, not read_only)
        self.slider.valueChanged.connect(self._slid)
        self.percent.valueChanged.connect(self._typed)
        self.remove.clicked.connect(lambda: self.removed.emit(self.row))
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.name, 1)
        top.addWidget(self.remove)
        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.addWidget(self.slider, 1)
        bottom.addWidget(self.percent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 6)
        layout.setSpacing(2)
        layout.addLayout(top)
        layout.addLayout(bottom)

    def show_weight(self, weight: float) -> None:
        """Show a weight without reporting a change."""
        with QSignalBlocker(self.slider), QSignalBlocker(self.percent):
            self.percent.setValue(weight * 100.0)
            self.slider.setValue(round(weight * 100.0))

    def _slid(self, value: int) -> None:
        with QSignalBlocker(self.percent):
            self.percent.setValue(float(value))
        self.moved.emit(self.row, float(value))

    def _typed(self, value: float) -> None:
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(value))
        self.moved.emit(self.row, value)


class NumberCard(QFrame):
    """One number of an answer: what it is, the number, what it means."""

    def __init__(self, number: SimpleNumber, language: str) -> None:
        """Build the card."""
        super().__init__()
        self.setProperty("role", "card")
        words = QLabel(number.text(language))
        words.setProperty("role", "card_label")
        self.value = QLabel(number.shown(language))
        self.value.setProperty("role", "value")
        note = QLabel(number.note(language))
        note.setProperty("role", "caption")
        for label in (words, note):
            label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)
        for label in (words, self.value, note):
            layout.addWidget(label)
        layout.addStretch(1)
        self.setAccessibleName(f"{words.text()}: {self.value.text()}, {note.text()}")


class Cards(QWidget):
    """Cards in a row, or in as many columns as the width allows."""

    def __init__(self, cards: Sequence[QWidget]) -> None:
        """Lay out ``cards`` in their order."""
        super().__init__()
        self.cards = list(cards)
        self.columns = 0
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(10)
        self._arrange(len(self.cards))

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Choose the number of columns for the new width."""
        super().resizeEvent(event)
        self._arrange(event.size().width() // self._least())

    def _least(self) -> int:
        """Return the width a card needs: with a large text, that of its longest word or line."""
        return max(_CARD_WIDTH, *(c.minimumSizeHint().width() for c in self.cards))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        """Ask for the width of one card: the others go below it when the room is small."""
        return QSize(self._least(), super().minimumSizeHint().height())

    def _arrange(self, room: int) -> None:
        count = len(self.cards)
        columns = max(1, min(room, count))
        if columns < count and count % columns == 1 and columns > 2:
            columns -= 1  # three and one look like a mistake: two and two
        if columns == self.columns:
            return
        self.columns = columns
        for card in self.cards:
            self._grid.removeWidget(card)
        for position, card in enumerate(self.cards):
            self._grid.addWidget(card, position // columns, position % columns)
        for column in range(count):
            self._grid.setColumnStretch(column, 1 if column < columns else 0)


class _Bar(QWidget):
    """A horizontal bar as long as ``share`` of the room."""

    def __init__(self, share: float, colour: str) -> None:
        super().__init__()
        self.share = share
        self.colour = colour
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(160, 20)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        palette = current_palette(QApplication.instance())  # type: ignore[arg-type]
        box = QRectF(0, 3, self.width(), self.height() - 6)
        painter.setBrush(QColor(palette.surface_alt))
        painter.drawRoundedRect(box, 4, 4)
        box.setWidth(max(3.0, self.width() * self.share))
        painter.setBrush(QColor(self.colour))
        painter.drawRoundedRect(box, 4, 4)
        painter.end()


class Bars(QWidget):
    """The bars of an answer, each with its label and its value as text."""

    def __init__(self, bars: Sequence[SimpleBar], language: str, colour: str) -> None:
        """Draw ``bars`` to one scale: the longest fills the room."""
        super().__init__()
        largest = max(abs(bar.value) for bar in bars)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 4, 0, 4)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        self.values: list[QLabel] = []
        for row, bar in enumerate(bars):
            label = QLabel(bar.text(language))
            label.setWordWrap(True)
            label.setMinimumWidth(220)
            value = QLabel(bar.shown(language))
            value.setProperty("role", "bar_value")
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            drawn = _Bar(abs(bar.value) / largest if largest else 0.0, colour)
            drawn.setAccessibleName(
                tr("simple.accessible_bar", language, label=label.text(), value=value.text())
            )
            grid.addWidget(label, row, 0)
            grid.addWidget(drawn, row, 1)
            grid.addWidget(value, row, 2)
            self.values.append(value)


class Calculator(QObject):
    """*Calculate* for the quick pages: only what is out of date, in the app's one queue."""

    changed = Signal()  # the message, the progress or the missing data changed
    finished = Signal()  # the last of its runs ended: the answers may have changed

    def __init__(
        self,
        model: SimpleViewModel,
        queue: RunQueue,
        on_queue: Callable[[list[QueueEntry]], None],
        language: str,
    ) -> None:
        """Follow ``queue``; ``on_queue`` is told the entries added or cancelled here."""
        super().__init__()
        self.model = model
        self.queue = queue
        self.on_queue = on_queue
        self.language = language
        self.message = ""
        self.missing: tuple[str, ...] = ()
        self.entries: list[QueueEntry] = []
        self.runner = DownloadRunner(self._downloaded, self._downloads_done)

    @property
    def busy(self) -> bool:
        """Whether one of its runs is waiting or running, or a download is."""
        return self.runner.running or any(e.state in ACTIVE for e in self.entries)

    def reset(self) -> None:
        """Forget the last calculation (another workspace or project was opened)."""
        self.message, self.missing, self.entries = "", (), []
        self.changed.emit()

    def start(self) -> None:
        """Queue every config that is out of date, or say what stands in the way."""
        lang = self.language
        self.missing = ()
        try:
            self.missing, by_hand = self.model.missing()
            if self.missing or by_hand:
                self.message = self._missing_text(by_hand)
                self.changed.emit()
                return
            configs = self.model.prepare()
        except AppError as exc:
            self.message = exc.text(lang)
            self.changed.emit()
            return
        added, followed = [], []
        for config in configs:
            try:
                added.append(self.queue.add(config))
            except AppError:  # already in line, put there by the Lab
                entry = self.queue.latest(config)
                if entry is not None:
                    followed.append(entry)
        self.entries = [*followed, *added]
        self.message = "" if self.entries else tr("simple.up_to_date", lang)
        self._progress()
        self.on_queue(added)
        if not self.entries:
            self.finished.emit()

    def stop(self) -> None:
        """Cancel the runs that have not ended."""
        active = [e for e in self.entries if e.state in ACTIVE]
        for entry in active:
            self.queue.cancel(entry)
        self.on_queue(active)

    def queue_changed(self, changed: Sequence[QueueEntry]) -> None:
        """Follow the runs; once the last one has ended, say how it went."""
        ours = [e for e in changed if any(e is mine for mine in self.entries)]
        if not ours:
            return
        if any(e.state in ACTIVE for e in self.entries):
            self._progress()
            return
        self.message = self._ended()
        self.entries = []
        self.finished.emit()
        self.changed.emit()

    def _progress(self) -> None:
        if self.entries:
            done = sum(e.state not in ACTIVE for e in self.entries)
            count = len(self.entries)
            self.message = tr("simple.working", self.language, done=done, count=count)
        self.changed.emit()

    def _ended(self) -> str:
        lang = self.language
        for entry in self.entries:
            if entry.state == CANCELLED:
                return tr("simple.stopped", lang)
            if entry.result is None or not entry.result.succeeded:
                reason = (
                    entry.note_text(lang) if entry.result is None else entry.result.record["error"]
                )
                return tr("simple.failed", lang, name=entry.config.stem, error=reason or "")
        return ""

    # ------------------------------------------------------------------------ downloads
    def _missing_text(self, by_hand: Sequence[str]) -> str:
        lang, lines = self.language, []
        if self.missing:
            lines.append(tr("simple.missing", lang, count=len(self.missing)))
        if by_hand:
            names = ", ".join(dataset_name(d, lang) for d in by_hand)
            lines.append(tr("data.by_hand", lang, datasets=names))
        return "\n".join(lines)

    def download(self) -> None:
        """Download the missing data, then calculate."""
        datasets, self.missing = self.missing, ()
        self.message = tr("download.started", self.language, count=len(datasets))
        self.runner.start(self.model.lab.download_job(datasets))
        self.changed.emit()

    def _downloaded(self, result: DownloadResult) -> None:
        name = dataset_name(result.dataset, self.language)
        key = "download.one_ok" if result.ok else "download.one_failed"
        self.message = tr(key, self.language, name=name, error=result.error or "")
        self.changed.emit()

    def _downloads_done(self, results: list[DownloadResult]) -> None:
        failed = [r for r in results if not r.ok]
        if failed:  # say which one and why; Calculate offers the rest again
            self._downloaded(failed[0])
            return
        self.start()
