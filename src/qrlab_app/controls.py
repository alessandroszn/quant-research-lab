"""The controls of the settings page (design note 22.10a): they draw and report, nothing else.

- :class:`Flow` lays widgets out in lines and wraps them, for buttons and chips.
- :class:`Segments` is a row of buttons of which one, or none, is on; :class:`Ticks` lets many.
- :class:`Choice` is a drop-down list that the wheel does not change in passing.
- :class:`TextBox` is a line edit with its unit; :class:`IntegerBox` adds minus and plus, and
  :class:`DateBox` a calendar. All can be left blank: a blank box is a setting not given.
- :class:`Chips` edits a short list, one small box per item.
- :class:`Fold` is a section that opens and closes, with a line that sums it up when closed.
- :class:`Switch` turns an optional group on and off.
- :class:`ListPicker` folds a list into a drop-down, :class:`ViewSwitch` turns the tabs of a page
  into buttons for the views not in sight, and :class:`ActionTile` is a large button that says
  what it does (design note 22.15).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date

from PySide6.QtCore import (
    QCoreApplication,
    QDate,
    QEvent,
    QLocale,
    QObject,
    QPoint,
    QRect,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import QFocusEvent, QFontMetrics, QIcon, QMouseEvent, QResizeEvent, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QCalendarWidget,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QLineEdit,
    QListWidget,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyleOptionComboBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from qrlab_app.strings import tr
from qrlab_app.theme import current_palette, icon

__all__ = [
    "ActionTile",
    "Chips",
    "Choice",
    "DateBox",
    "Elided",
    "Flow",
    "Fold",
    "IntegerBox",
    "ListPicker",
    "PageArea",
    "Segments",
    "SideList",
    "Switch",
    "TextBox",
    "Ticks",
    "ViewSwitch",
    "flowing",
    "settle_layout",
    "show_when",
    "small_button",
    "small_icon",
]

_CHIP_LEAST = 34  # pixels: the width of a chip's box when it is empty


def _quiet_colour() -> str:
    """Return the colour of the small icons, in the app's theme."""
    app = QApplication.instance()
    return current_palette(app if isinstance(app, QApplication) else None).text_secondary


def small_icon(name: str) -> QIcon:
    """Return an icon in the colour of secondary text."""
    return icon(name, _quiet_colour())


def show_when(widget: QWidget, shown: bool) -> None:
    """Show or hide a part of a page, also before the page has taken it.

    A widget made visible while it has no parent is a window of its own: it flashed on the
    desktop at every click (step 22.15). One left alone is shown together with its page.
    """
    if not shown or widget.parent() is not None:
        widget.setVisible(shown)


def small_button(name: str, tip: str) -> QToolButton:
    """Return a small flat button that shows an icon; ``tip`` says what it does."""
    button = QToolButton()
    button.setIcon(small_icon(name))
    button.setProperty("role", "flat")
    button.setToolTip(tip)
    button.setAccessibleName(tip)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


# ------------------------------------------------------------------------------ layout
class Flow(QLayout):
    """Widgets side by side, going to a new line when the width ends."""

    def __init__(self, parent: QWidget | None = None, *, spacing: int = 6) -> None:
        """Build an empty layout."""
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        """Add an item at the end (Qt's own call)."""
        self._items.append(item)

    def count(self) -> int:
        """Return the number of items."""
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        """Return an item, or None."""
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        """Remove and return an item, or None."""
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        """Say that a narrow place needs more lines."""
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        """Return the height the items take at ``width``."""
        return self._place(QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        """Place the items."""
        super().setGeometry(rect)
        self._place(rect, move=True)

    def sizeHint(self) -> QSize:  # noqa: N802
        """Return the size of one line."""
        sizes = [item.sizeHint() for item in self._items]
        width = sum(s.width() for s in sizes) + self.spacing() * max(len(sizes) - 1, 0)
        return QSize(width, max((s.height() for s in sizes), default=0))

    def minimumSize(self) -> QSize:  # noqa: N802
        """Return the size of the widest item."""
        sizes = [item.minimumSize() for item in self._items]
        return QSize(max((s.width() for s in sizes), default=0),
                     max((s.height() for s in sizes), default=0))  # fmt: skip

    def _place(self, rect: QRect, *, move: bool) -> int:
        x, y, line = rect.x(), rect.y(), 0
        for item in self._items:
            size = item.sizeHint()
            if x > rect.x() and x + size.width() > rect.x() + rect.width():
                x, y, line = rect.x(), y + line + self.spacing(), 0
            if move:
                item.setGeometry(QRect(QPoint(x, y), size))
            x += size.width() + self.spacing()
            line = max(line, size.height())
        return y + line - rect.y()


def flowing(*, spacing: int = 6) -> tuple[QWidget, Flow]:
    """Return a widget that wraps what it holds, as tall as it needs."""
    holder = QWidget()
    policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    policy.setHeightForWidth(True)
    holder.setSizePolicy(policy)
    return holder, Flow(holder, spacing=spacing)


# ------------------------------------------------------------------------------ choices
class _Buttons(QWidget):
    """Buttons that stay down, wrapped; the base of :class:`Segments` and :class:`Ticks`."""

    changed = Signal()

    def __init__(self, options: Sequence[tuple[str, str]], on: Sequence[str]) -> None:
        super().__init__()
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        layout = Flow(self, spacing=4)
        self.buttons: dict[str, QPushButton] = {}
        for value, text in options:
            button = QPushButton(text)
            button.setCheckable(True)
            button.setChecked(value in on)
            button.setProperty("role", "segment")
            button.clicked.connect(lambda _=False, v=value: self._clicked(v))
            self.buttons[value] = button
            layout.addWidget(button)

    def _clicked(self, value: str) -> None:
        raise NotImplementedError


class Segments(_Buttons):
    """One choice out of a few, all in sight; a second click on it clears it."""

    def value(self) -> str:
        """Return the value that is on, or the empty text."""
        return next((v for v, b in self.buttons.items() if b.isChecked()), "")

    def _clicked(self, value: str) -> None:
        for other, button in self.buttons.items():
            if other != value:
                button.setChecked(False)
        self.changed.emit()


class Ticks(_Buttons):
    """Any number of choices, all in sight; they keep the order they were chosen in."""

    def __init__(self, options: Sequence[tuple[str, str]], on: Sequence[str]) -> None:
        """Build the buttons; ``on`` gives the chosen values in order."""
        super().__init__(options, on)
        self._order = [v for v in on if v in self.buttons]

    def values(self) -> list[str]:
        """Return the values that are on."""
        return list(self._order)

    def _clicked(self, value: str) -> None:
        if value in self._order:
            self._order.remove(value)
        else:
            self._order.append(value)
        self.changed.emit()


_FRAME, _WIDEST = 42, 240  # pixels: a closed list's edges and arrow; the widest one in a table


class Choice(QComboBox):
    """A drop-down list; scrolling the page over it does not change it."""

    def __init__(self, options: Sequence[tuple[str, str]], value: str, *, blank: str) -> None:
        """Build the list; the first line, ``blank``, stands for a setting not given."""
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # A long name must not make the page wider: the list shows it whole when it opens.
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(10)
        self.addItem(blank, "")
        for key, text in options:
            self.addItem(text, key)
        self.setCurrentIndex(max(self.findData(value), 0))
        rows = [self.fontMetrics().horizontalAdvance(self.itemText(i)) for i in range(self.count())]
        self.view().setMinimumWidth(min(max(rows) + 40, 520))

    def show_whole(self) -> None:
        """Make the closed list wide enough for its first line (the prompt of a picker)."""
        self.setMinimumContentsLength(len(self.itemText(0)))

    def fit(self) -> None:
        """Make the closed list as wide as its names ask (in a table), within reason."""
        self.ensurePolished()  # the theme's typeface decides the width
        names = [self.itemText(i) for i in range(self.count()) if i or not self.value()]
        longest = max(self.fontMetrics().horizontalAdvance(name) for name in names)
        self.setFixedWidth(min(longest + _FRAME, _WIDEST))

    def value(self) -> str:
        """Return the value chosen, or the empty text."""
        return str(self.currentData() or "")

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        """Let the page scroll."""
        event.ignore()


class Switch(QCheckBox):
    """A tick box drawn as a switch."""

    def __init__(self, text: str, *, on: bool) -> None:
        """Build the switch with its text."""
        super().__init__(text)
        self.setProperty("role", "switch")
        self.setChecked(on)
        self.setCursor(Qt.CursorShape.PointingHandCursor)


# ------------------------------------------------------------------------------ boxes
class TextBox(QWidget):
    """A line edit with its unit after it."""

    def __init__(self, text: str, unit: str = "", *, width: int = 0) -> None:
        """Build the box; ``width`` fixes the edit's width (0: as wide as there is room)."""
        super().__init__()
        self.edit = QLineEdit(text)
        if width:
            self.edit.setFixedWidth(width)
        self.line = QHBoxLayout(self)
        self.line.setContentsMargins(0, 0, 0, 0)
        self.line.setSpacing(6)
        self.line.addWidget(self.edit, 0 if width else 1)
        if unit:
            label = QLabel(unit)
            label.setProperty("role", "unit")
            self.line.addWidget(label)
        if width:
            self.line.addStretch(1)
        self.setFocusProxy(self.edit)


class IntegerBox(TextBox):
    """A whole number with minus and plus; a blank box starts from the least value allowed."""

    def __init__(
        self, text: str, unit: str, *, least: int | None, most: int | None, language: str
    ) -> None:
        """Build the box; the buttons stop at ``least`` and ``most``."""
        super().__init__(text, unit, width=90)
        self.least, self.most = least, most
        self.minus = small_button("minus", tr("form.less", language))
        self.plus = small_button("plus", tr("form.more", language))
        self.minus.clicked.connect(lambda: self._step(-1))
        self.plus.clicked.connect(lambda: self._step(1))
        self.line.insertWidget(1, self.minus)
        self.line.insertWidget(2, self.plus)

    def _step(self, by: int) -> None:
        try:
            value = int(self.edit.text().strip()) + by
        except ValueError:
            value = self.least if self.least is not None else 0
        if self.least is not None:
            value = max(value, self.least)
        if self.most is not None:
            value = min(value, self.most)
        self.edit.setText(str(value))
        self.edit.textEdited.emit(self.edit.text())


class DateBox(TextBox):
    """A date typed, or picked from a calendar."""

    def __init__(
        self, text: str, *, read: Callable[[str], date | None], write: Callable[[date], str],
        language: str,
    ) -> None:  # fmt: skip
        """Build the box; ``read`` and ``write`` turn a text into a date and back."""
        super().__init__(text, width=110)
        self._read, self._write = read, write
        self._locale = QLocale(QLocale.Language.Italian if language == "it"
                               else QLocale.Language.English)  # fmt: skip
        self.button = small_button("calendar", tr("form.calendar", language))
        self.button.clicked.connect(self.open)
        self.line.insertWidget(1, self.button)
        self.edit.setPlaceholderText(tr("form.date_hint", language))

    def open(self) -> QMenu:
        """Show the calendar on the date typed, or on this month."""
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.calendar = QCalendarWidget(menu)
        self.calendar.setLocale(self._locale)
        self.calendar.setFirstDayOfWeek(Qt.DayOfWeek.Monday)
        self.calendar.setVerticalHeaderFormat(QCalendarWidget.VerticalHeaderFormat.NoVerticalHeader)
        typed = self._read(self.edit.text())
        if typed is not None:
            self.calendar.setSelectedDate(QDate(typed.year, typed.month, typed.day))
        self.calendar.clicked.connect(self._picked)
        self.calendar.clicked.connect(menu.close)
        action = QWidgetAction(menu)
        action.setDefaultWidget(self.calendar)
        menu.addAction(action)
        menu.popup(self.edit.mapToGlobal(QPoint(0, self.edit.height() + 2)))
        return menu

    def _picked(self, day: QDate) -> None:
        self.edit.setText(self._write(date(day.year(), day.month(), day.day())))
        self.edit.textEdited.emit(self.edit.text())


class Chips(QWidget):
    """A short list: one small box per item, a cross on each, and *Add* at the end."""

    edited = Signal(int, str)
    removed = Signal(int)
    added = Signal()

    def __init__(self, texts: Sequence[str], unit: str, language: str) -> None:
        """Build the chips for ``texts``; ``unit`` is written once, at the end."""
        super().__init__()
        self.edits: list[QLineEdit] = []
        self.crosses: list[QToolButton] = []
        holder, flow = flowing()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(holder)
        for index, text in enumerate(texts):
            flow.addWidget(self._chip(index, text, language))
        self.add_button = small_button("plus", tr("form.add", language))
        self.add_button.clicked.connect(self.added)
        flow.addWidget(self.add_button)
        if unit:
            label = QLabel(unit)
            label.setProperty("role", "unit")
            label.setFixedHeight(self.add_button.sizeHint().height())
            flow.addWidget(label)

    def _chip(self, index: int, text: str, language: str) -> QFrame:
        chip = QFrame()
        chip.setProperty("role", "chip")
        line = QHBoxLayout(chip)
        line.setContentsMargins(8, 1, 2, 1)
        line.setSpacing(0)
        edit = QLineEdit(text)
        edit.setProperty("role", "chip")
        _fit(edit)
        edit.textEdited.connect(lambda t: self.edited.emit(index, t))
        edit.textChanged.connect(lambda _t: _fit(edit))
        cross = small_button("x", tr("form.remove", language))
        cross.setIconSize(QSize(12, 12))
        cross.clicked.connect(lambda: self.removed.emit(index))
        self.edits.append(edit)
        self.crosses.append(cross)
        line.addWidget(edit)
        line.addWidget(cross)
        return chip


def _fit(edit: QLineEdit) -> None:
    """Make a chip's box as wide as its text."""
    width = QFontMetrics(edit.font()).horizontalAdvance(edit.text() or "0")
    edit.setFixedWidth(max(width + 14, _CHIP_LEAST))


# ------------------------------------------------------------------------------ sections
class Elided(QLabel):
    """A label on one line, cut with an ellipsis; the whole text is its tool tip."""

    def __init__(self, text: str = "") -> None:
        """Build the label."""
        super().__init__()
        self._text = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.set_text(text)

    def set_text(self, text: str) -> None:
        """Show ``text``, cut to the width there is."""
        self._text = text
        self.setToolTip(text)
        self._cut()

    def full_text(self) -> str:
        """Return the text before any cut."""
        return self._text

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Cut the text again."""
        super().resizeEvent(event)
        self._cut()

    def _cut(self) -> None:
        width = max(self.width(), 10)
        super().setText(
            self.fontMetrics().elidedText(self._text, Qt.TextElideMode.ElideRight, width)
        )


class _Header(QFrame):
    """A section's title line: a click anywhere on it opens or closes the section."""

    pressed = Signal()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Report the click."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.pressed.emit()


class Fold(QFrame):
    """A section that opens and closes; closed, a line sums up what it holds."""

    toggled = Signal(bool)

    def __init__(self, title: str, *, opened: bool) -> None:
        """Build the section; its content goes in :attr:`body`."""
        super().__init__()
        self.setProperty("role", "fold")
        self.title = QLabel(title)
        self.title.setProperty("role", "fold_title")
        self.summary = Elided()
        self.summary.setProperty("role", "caption")
        self.count = QLabel("")
        self.count.setProperty("badge", "changed")
        self.count.setVisible(False)
        self.arrow = small_button("chevron-right", title)
        self.arrow.clicked.connect(self.toggle)
        header = _Header()
        header.setCursor(Qt.CursorShape.PointingHandCursor)
        header.pressed.connect(self.toggle)
        line = QHBoxLayout(header)
        line.setContentsMargins(8, 8, 14, 8)
        line.setSpacing(8)
        line.addWidget(self.arrow)
        line.addWidget(self.title)
        line.addWidget(self.summary, 1)
        line.addWidget(self.count)
        line.addStretch(0)
        self.holder = QWidget()
        self.body = QVBoxLayout(self.holder)
        self.body.setContentsMargins(20, 4, 16, 16)
        self.body.setSpacing(12)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(header)
        layout.addWidget(self.holder)
        self.opened = not opened
        self.set_open(opened)

    def toggle(self) -> None:
        """Open a closed section, close an open one, and say so."""
        self.set_open(not self.opened)
        self.toggled.emit(self.opened)

    def set_open(self, on: bool) -> None:
        """Open or close the section."""
        if on == self.opened:
            return
        self.opened = on
        self.holder.setVisible(on)
        self.summary.setVisible(not on)
        self.arrow.setAccessibleDescription("open" if on else "closed")
        name = "chevron-down-text" if on else "chevron-right"
        self.arrow.setIcon(small_icon(name))

    def set_changed(self, count: int, text: str) -> None:
        """Show how many of its settings were changed; nothing for none."""
        self.count.setVisible(count > 0)
        self.count.setText(text)


# ------------------------------------------------------------------------------ flat pages
def settle_layout() -> None:
    """Lay out now what was just drawn again.

    Qt lays it out on the next turn of the event loop, and may paint it before: for one frame the
    rows were on top of each other (design note 22.15).
    """
    windows = [w for w in QApplication.topLevelWidgets() if w.isVisible()]
    areas = [a for w in windows for a in w.findChildren(PageArea) if a.isVisible()]
    for area in areas:
        area.show_new_parts()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest.value)
    for area in areas:
        QCoreApplication.sendEvent(area, QEvent(QEvent.Type.LayoutRequest))


class PageArea(QScrollArea):
    """A page that scrolls and never squeezes what it holds.

    Qt counts the height a page needs when the page changes size, not when its words wrap or its
    cards go on two rows: a chart was then pressed into what was left (design note 22.15).
    """

    def __init__(self, content: QWidget) -> None:
        """Hold ``content``, as wide as the page."""
        super().__init__()
        self.setWidgetResizable(True)
        self.setWidget(content)

    def show_new_parts(self) -> None:
        """Show what was just added; Qt does it later, when the height is counted already."""
        window = self.window()
        for part in self.findChildren(QWidget):
            decided = part.testAttribute(Qt.WidgetAttribute.WA_WState_ExplicitShowHide)
            # The list of a drop-down is a window of its own, opened only by a click.
            if part.isHidden() and not decided and part.window() is window:
                part.show()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Count the height again after the content was laid out anew."""
        done = super().eventFilter(watched, event)
        if watched is self.widget() and event.type() == QEvent.Type.LayoutRequest:
            QCoreApplication.postEvent(self, QEvent(QEvent.Type.LayoutRequest))
        return done


_PICKER_LEAST = 140  # pixels


class ListPicker(QComboBox):
    """A list folded into a drop-down: the list stays the owner of its lines.

    A line may have a second row (when it ran last), shown only in the open list. Choosing a line
    emits the list's own ``itemClicked``, so a page handles a choice in one place.
    """

    def __init__(self, items: QListWidget, name: str) -> None:
        """Fold ``items``; ``name`` is what a screen reader says, and the text without a choice."""
        super().__init__()
        self.items = items
        self.setAccessibleName(name)
        self.setPlaceholderText(name)
        self.setModel(items.model())
        self.setView(items)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(24)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.activated.connect(self._chosen)

    def _chosen(self, row: int) -> None:
        item = self.items.item(row)
        if item is not None:
            self.items.itemClicked.emit(item)

    def show_current(self) -> None:
        """Show the list's current line."""
        self.setCurrentIndex(self.items.currentRow())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        """Give way before the buttons beside it do, on a small window or with a large text."""
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), _PICKER_LEAST), hint.height())

    def initStyleOption(self, option: QStyleOptionComboBox) -> None:  # noqa: N802
        """Write only the first row of the chosen line."""
        super().initStyleOption(option)
        option.currentText = option.currentText.partition("\n")[0]

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        """Leave the wheel to the page."""
        event.ignore()


class SideList(QListWidget):
    """A side bar's list: only the user chooses a line.

    Qt chooses the first line by itself when the list is focused and none is chosen. Coming back to
    the window on Activity, which has no line, then opened Home (design note 22.18).
    A click on a line that cannot be chosen, a section's name, is told apart (22.22).
    """

    resized = Signal()
    heading_clicked = Signal(int)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Say that the list has another height."""
        super().resizeEvent(event)
        self.resized.emit()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Report a click on a section's name."""
        super().mouseReleaseEvent(event)
        item = self.itemAt(event.position().toPoint())
        if item is not None and not item.flags() & Qt.ItemFlag.ItemIsEnabled:
            self.heading_clicked.emit(self.row(item))

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        """Take the focus and leave the choice as it was."""
        chosen = self.currentRow()
        blocked = self.blockSignals(True)
        super().focusInEvent(event)
        self.setCurrentRow(chosen)
        self.blockSignals(blocked)


class ViewSwitch(QWidget):
    """One button for each view of ``views`` that is not in sight, in place of its tabs."""

    def __init__(self, views: QTabWidget, words: Sequence[str]) -> None:
        """Hide the tabs; ``words`` are the buttons' texts, one a view."""
        super().__init__()
        self.views = views
        self.on = True  # off: only the first view, no buttons
        tabs = views.tabBar()
        tabs.hide()
        views.setDocumentMode(True)
        self.buttons: list[QPushButton] = []
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        for index, text in enumerate(words):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, i=index: views.setCurrentIndex(i))
            self.buttons.append(button)
            layout.addWidget(button)
        views.currentChanged.connect(lambda _: self.show_state())
        self.show_state()

    def show_state(self) -> None:
        """Offer the views that are not in sight."""
        for index, button in enumerate(self.buttons):
            show_when(button, self.on and index != self.views.currentIndex())


class ActionTile(QPushButton):
    """A large button: an icon, what it does, and a line about it."""

    def __init__(self, name: str, title: str, text: str) -> None:
        """Build the tile with the icon ``name``."""
        super().__init__()
        self.setProperty("role", "tile")
        self.setAccessibleName(f"{title}. {text}")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        picture = QLabel()
        palette = current_palette(QApplication.instance())  # type: ignore[arg-type]
        picture.setPixmap(icon(name, palette.accent, 24).pixmap(24, 24))
        self.heading = QLabel(title)
        self.heading.setProperty("role", "tile_title")
        self.words = QLabel(text)
        self.words.setProperty("role", "subtitle")
        for words in (self.heading, self.words):
            words.setWordWrap(True)
        column = QVBoxLayout()
        column.setSpacing(3)
        column.addWidget(self.heading)
        column.addWidget(self.words)
        column.addStretch(1)
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 14, 16, 14)
        row.setSpacing(12)
        row.addWidget(picture, alignment=Qt.AlignmentFlag.AlignTop)
        row.addLayout(column, 1)
        for part in (picture, self.heading, self.words):
            part.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def sizeHint(self) -> QSize:  # noqa: N802
        """Return the room its words need: a button alone counts only its own text."""
        inside = self.layout()
        assert inside is not None  # built above
        return inside.sizeHint().expandedTo(QSize(220, 84))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        """Return the least room for the words, on two lines."""
        return QSize(200, 84)
