"""Home: the project's portfolios at a glance, and what to do next (design note 22.15).

Without a working folder: what one is, three steps and the buttons to open one. With one: the
project's portfolios on one chart, a small table and three actions. Home computes nothing: its
numbers are the comparison's own, read by :class:`qrlab_app.simple.SimpleViewModel`.
"""

from __future__ import annotations

import html
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.labels import Unit, format_value
from qrlab.experiments.simple_answers import SimpleComparison, SimpleRow
from qrlab.experiments.workspace import enclosing_workspace
from qrlab_app.chart_widgets import COLOURS, ChartView
from qrlab_app.controls import ActionTile, PageArea, show_when
from qrlab_app.display import readable_name, readable_names
from qrlab_app.screen_parts import age_text, data_summary
from qrlab_app.simple import SimpleViewModel
from qrlab_app.simple_screen import history_chart
from qrlab_app.simple_widgets import Calculator, clear_layout
from qrlab_app.strings import tr
from qrlab_app.viewmodels import AppError, HomeViewModel, SettingsViewModel, WorkspaceViewModel
from qrlab_app.widgets import Dialogs

__all__ = ["HOME_COLUMNS", "HomeScreen"]

HOME_COLUMNS = (("past", 0, "home.col_return"), ("past", 1, "home.col_fall"),
                ("goal", 0, "home.col_goal"))  # fmt: skip
"""The table's columns: the comparison's question, the number's place in it, the heading."""


def _label(text: str, role: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    if role:
        label.setProperty("role", role)
    return label


class HomeScreen(QWidget):
    """The project's portfolios and three actions; how to start when no folder is open."""

    WELCOME, OPENED = 0, 1

    def __init__(
        self,
        workspace: WorkspaceViewModel,
        settings: SettingsViewModel,
        dialogs: Dialogs,
        language: str,
        *,
        can_leave: Callable[[], bool],
        on_change: Callable[[], None],
        home: HomeViewModel,
        simple: SimpleViewModel,
        calculator: Calculator,
        go_to_key: Callable[[str], None],
        ask: Callable[[str], None],
        show_project: Callable[[str], bool],
        run_examples: Callable[[], int],
    ) -> None:
        """Build the screen; ``can_leave`` guards a change, ``on_change`` runs after one.

        ``ask`` shows one of the four questions on *Try a portfolio*, and ``show_project`` selects
        another project once the changes to the present one are settled.
        """
        super().__init__()
        self.workspace = workspace
        self.settings = settings
        self.dialogs = dialogs
        self.language = language
        self.can_leave = can_leave
        self.on_change = on_change
        self.model = home
        self.simple = simple
        self.calculator = calculator
        self.go_to_key = go_to_key
        self.ask = ask
        self.show_project = show_project
        self.run_examples = run_examples
        self.found: SimpleComparison | None = None
        self.chart: ChartView | None = None
        self.message = _label("")
        self.stack = QStackedWidget()
        self.stack.addWidget(self._welcome())
        self.stack.addWidget(self._opened())
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 8, 12, 8)
        layout.addWidget(self.message)
        layout.addWidget(self.stack, 1)
        area = PageArea(content)
        area.setFrameShape(QFrame.Shape.NoFrame)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(area)
        calculator.changed.connect(self.show_state)
        calculator.finished.connect(self._calculated)
        self.refresh()

    # ------------------------------------------------------------------------ building
    def _welcome(self) -> QWidget:
        """Say what a working folder is, the three steps, and how to open one."""
        lang = self.language
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(18)
        layout.addStretch(1)
        layout.addWidget(_label(tr("home.start", lang), "title"))
        layout.addWidget(_label(tr("home.start_text", lang), "subtitle"))
        steps = QHBoxLayout()
        steps.setSpacing(14)
        for number in (1, 2, 3):
            card = QFrame()
            card.setProperty("role", "card")
            inner = QVBoxLayout(card)
            inner.setContentsMargins(18, 14, 18, 16)
            inner.addWidget(_label(str(number), "step"))
            inner.addWidget(_label(tr(f"home.step{number}", lang), "tile_title"))
            inner.addWidget(_label(tr(f"home.step{number}_text", lang), "subtitle"))
            inner.addStretch(1)
            steps.addWidget(card, 1)
        layout.addLayout(steps)
        self.create_button = QPushButton(tr("home.create", lang))
        self.create_button.setProperty("role", "primary")
        self.open_button = QPushButton(tr("home.open", lang))
        self.examples_button = QPushButton(tr("home.examples", lang))
        self.create_button.clicked.connect(lambda: self._choose(create=True))
        self.open_button.clicked.connect(lambda: self._choose(create=False))
        self.examples_button.clicked.connect(self._examples)
        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        for button in (self.create_button, self.open_button, self.examples_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        layout.addStretch(2)
        return page

    def _opened(self) -> QWidget:
        lang = self.language
        self.title = _label("", "title")
        self.subtitle = _label("", "subtitle")
        self.projects = QComboBox()
        self.projects.setAccessibleName(tr("home.projects", lang))
        self.projects.setToolTip(tr("home.projects", lang))
        self.projects.setMinimumWidth(190)
        self.projects.activated.connect(self._picked)
        words = QVBoxLayout()
        words.setSpacing(3)
        words.addWidget(self.title)
        words.addWidget(self.subtitle)
        head = QHBoxLayout()
        head.addLayout(words, 1)
        head.addWidget(self.projects, alignment=Qt.AlignmentFlag.AlignTop)
        self.note = _label("", "banner")

        chart_card = QFrame()
        chart_card.setProperty("role", "card")
        self.chart_box = QVBoxLayout(chart_card)
        self.chart_box.setContentsMargins(10, 10, 10, 6)
        table_card = QFrame()
        table_card.setProperty("role", "card")
        side = QVBoxLayout(table_card)
        side.setContentsMargins(18, 14, 18, 16)
        side.setSpacing(12)
        self.table = QGridLayout()
        self.table.setHorizontalSpacing(12)
        self.table.setVerticalSpacing(12)
        self.caution = _label(tr("home.caution", lang), "caption")
        self.dates_note = _label(tr("compare.other_dates", lang), "caption")
        self.compare_button = QPushButton(tr("home.compare", lang))
        self.compare_button.setProperty("role", "primary")
        self.compare_button.clicked.connect(lambda: self.go_to_key("nav.compare"))
        side.addLayout(self.table)
        side.addWidget(self.caution)
        side.addWidget(self.dates_note)
        side.addWidget(self.compare_button, alignment=Qt.AlignmentFlag.AlignLeft)
        side.addStretch(1)
        self.numbers = QWidget()  # the chart and the table: only with something to show
        both = QHBoxLayout(self.numbers)
        both.setContentsMargins(0, 0, 0, 0)
        both.setSpacing(14)
        both.addWidget(chart_card, 3)
        both.addWidget(table_card, 2)

        self.calculate_button = QPushButton(tr("simple.calculate", lang))
        self.calculate_button.setProperty("role", "primary")
        self.calculate_button.clicked.connect(self.calculator.start)
        self.run_examples_button = QPushButton(tr("home.run_examples", lang))
        self.run_examples_button.clicked.connect(self._run_examples)
        self.progress = _label("")
        row = QHBoxLayout()
        row.addWidget(self.calculate_button)
        row.addWidget(self.run_examples_button)
        row.addWidget(self.progress, 1)

        self.tiles = {
            "try": ActionTile("adjustments", tr("home.try", lang), tr("home.try_text", lang)),
            "funds": ActionTile("briefcase", tr("home.funds", lang), tr("home.funds_text", lang)),
            "catalogue": ActionTile(
                "search", tr("home.catalogue", lang), tr("home.catalogue_text", lang)
            ),
            "crash": ActionTile("bolt", tr("home.crash", lang), tr("home.crash_text", lang)),
        }
        self.tiles["try"].clicked.connect(lambda: self.go_to_key("nav.try"))
        self.tiles["funds"].clicked.connect(lambda: self.go_to_key("nav.portfolios"))
        self.tiles["catalogue"].clicked.connect(lambda: self.go_to_key("nav.catalogue"))
        self.tiles["crash"].clicked.connect(lambda: self.ask("crash"))
        tiles = QHBoxLayout()
        tiles.setSpacing(14)
        for tile in self.tiles.values():
            tiles.addWidget(tile, 1)
        self.data_label = _label("", "caption")

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        layout.addLayout(head)
        layout.addWidget(self.note)
        layout.addWidget(self.numbers)
        layout.addLayout(row)
        layout.addLayout(tiles)
        layout.addStretch(1)
        layout.addWidget(self.data_label)
        return page

    # ------------------------------------------------------------------------ showing
    def refresh(self) -> None:
        """Read the folder again: its project, the numbers side by side and the data's age."""
        opened = self.workspace.root is not None
        self.stack.setCurrentIndex(self.OPENED if opened else self.WELCOME)
        self.found = None
        if not opened:
            return
        names = []
        try:
            if self.simple.open() and self.simple.editable:
                names = self.simple.portfolios()
                self.found = self.simple.comparison()
        except AppError as exc:  # the project's file cannot be read
            self.message.setText(exc.text(self.language))
        self._draw_head(bool(names))
        self._draw_table()
        self._draw_chart()
        self.run_examples_button.setVisible(self.model.examples_to_run() > 0)
        self._draw_data()
        self.show_state()

    def show_all(self, everything: bool) -> None:
        """Show the way to the catalogue, a page of the advanced mode (design note 22.18)."""
        show_when(self.tiles["catalogue"], everything)

    def _draw_head(self, there: bool) -> None:
        lang, selected = self.language, self.simple.lab.selected
        projects = readable_names(self.simple.lab.names)
        self.projects.clear()
        for name, words in projects.items():
            self.projects.addItem(words, name)
        self.projects.setCurrentIndex(self.projects.findData(selected))
        self.projects.setVisible(len(projects) > 1)
        self.title.setText(readable_name(str(selected)) if there else tr("home.empty", lang))
        found = self.found
        title = "" if found is None else found.chart_title(lang)
        self.subtitle.setText(title or tr("home.ready" if there else "home.empty_text", lang))

    def _row(self, question: str, number: int) -> SimpleRow | None:
        rows = () if self.found is None else self.found.rows
        return next((r for r in rows if (r.question, r.number) == (question, number)), None)

    def _draw_table(self) -> None:
        """Write one line a portfolio: its name, and the few numbers of ``HOME_COLUMNS``."""
        clear_layout(self.table)
        found, lang = self.found, self.language
        self.numbers.setVisible(found is not None and bool(found.rows))
        if found is None or not found.rows:
            return
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        goal = self.simple.read_goal()
        words = readable_names(found.names)
        self.table.setColumnStretch(0, 1)
        for line, name in enumerate(found.names, start=1):
            colour = COLOURS[self.simple.colour(name) % len(COLOURS)]
            head = QLabel(
                f'<span style="color:{colour}">\N{BLACK CIRCLE}</span>&nbsp; '
                f"{html.escape(words[name])}"
            )
            head.setTextFormat(Qt.TextFormat.RichText)
            self.table.addWidget(head, line, 0)
        for column, (question, number, key) in enumerate(HOME_COLUMNS, start=1):
            row = self._row(question, number)
            amount = tr("home.goal", lang) if goal is None else format_value(
                goal.amount, Unit.MONEY, lang)  # fmt: skip
            title = _label(tr(key, lang, goal=amount), "caption")
            title.setAlignment(right)
            self.table.addWidget(title, 0, column)
            for line, name in enumerate(found.names, start=1):
                cell = None if row is None else row.cells[line - 1]
                value = QLabel("\N{EM DASH}" if cell is None else cell.shown(lang))
                value.setProperty("role", "home_cell")
                value.setAlignment(right)
                if cell is not None:
                    value.setToolTip(f"{cell.text(lang)}: {cell.note(lang)}")
                    value.setAccessibleName(f"{words[name]}, {cell.text(lang)}: {value.text()}")
                self.table.addWidget(value, line, column)

    def _draw_chart(self) -> None:
        clear_layout(self.chart_box)
        self.chart = None
        found = self.found
        if found is None or not found.rows:
            return
        if found.frame is not None:
            words = readable_names(found.names)
            colours = [self.simple.colour(n) for n in found.names]
            self.chart = history_chart(
                found.frame, [words[n] for n in found.names], colours, self.language
            )
        if self.chart is None:
            self.chart_box.addWidget(_label(tr("compare.no_chart", self.language), "subtitle"))
        else:
            self.chart_box.addWidget(self.chart)

    def _draw_data(self) -> None:
        """Say how old the data is; a broken link or no data at all comes first."""
        lang, state = self.language, self.model.data()
        if state.broken_link or not state.stored:
            text = data_summary(state, lang)
        else:
            newest = min(age for _, age in state.stored)
            text = tr("home.data_age", lang, age=age_text(newest, lang))
        self.data_label.setText(f"{text} {tr('simple.notice', lang)}")
        self.data_label.setProperty("role", "banner" if state.broken_link else "caption")
        self.data_label.style().unpolish(self.data_label)
        self.data_label.style().polish(self.data_label)

    def show_state(self) -> None:
        """Say what is missing or being calculated; the button that does it is next to it."""
        if self.workspace.root is None:
            return
        lang, busy = self.language, self.calculator.busy
        there = bool(self.simple.portfolios())
        needed = there and (self.found is None or bool(self.found.to_run))
        differ = self.found is not None and not self.found.same_dates
        self.dates_note.setVisible(differ)
        self.note.setText(tr("compare.to_run", lang))
        self.note.setVisible(needed)
        self.calculate_button.setVisible(needed or busy)
        self.calculate_button.setEnabled(not busy)
        self.progress.setText(self.calculator.message)
        self.progress.setVisible(bool(self.calculator.message))

    def _calculated(self) -> None:
        if self.isVisible():
            self.refresh()

    def show_workspace(self) -> None:
        """Show the folder just opened."""
        self.refresh()

    # ------------------------------------------------------------------------ actions
    def _picked(self, _index: int) -> None:
        name = str(self.projects.currentData())
        if name != self.simple.lab.selected:
            self.show_project(name)
        self.refresh()  # also puts the box back when the user stayed

    def open_folder(self, folder: Path, *, create: bool = False) -> bool:
        """Open (or create) ``folder`` after the other screens agree to leave.

        A folder inside a working folder opens that one. One that is not part of any is made a
        working folder only if the user says so (design note 22.9). ``False`` when nothing was
        opened.
        """
        lang = self.language
        if not create and folder.is_dir() and enclosing_workspace(folder) is None:
            if not self.dialogs.confirm(tr("home.not_workspace", lang, folder=folder)):
                self.message.setText(tr("home.left_alone", lang, folder=folder))
                return False
            create = True
        if not self.can_leave():
            return False
        try:
            self.workspace.create(folder) if create else self.workspace.open(folder)
        except AppError as exc:
            self.message.setText(exc.text(lang))
            return False
        root = self.workspace.require()
        self.settings.remember(root)
        inside = root.resolve() != folder.resolve()
        self.message.setText(
            tr("home.inside", lang, chosen=folder.name, path=root) if inside else ""
        )
        self.on_change()  # shows the folder here too: read once (design note 22.13)
        return True

    def choose(self, *, create: bool = False) -> None:
        """Ask for a folder and open it (also from the side bar and from Settings)."""
        self._choose(create=create)

    def _choose(self, *, create: bool) -> None:
        key = "home.create" if create else "home.open"
        folder = self.dialogs.pick_folder(tr(key, self.language))
        if folder is not None:
            self.open_folder(folder, create=create)

    def _examples(self) -> None:
        """Make the examples' folder where the user says (or reopen it there) and open it."""
        parent = self.dialogs.pick_folder(tr("home.examples_where", self.language))
        if parent is None:
            return
        try:
            folder = self.model.make_examples(parent, tr("home.examples_folder", self.language))
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.open_folder(folder)
        if self.workspace.root == folder:
            self.message.setText(tr("home.examples_made", self.language, path=folder))

    def _run_examples(self) -> None:
        count = self.run_examples()
        self.message.setText(tr("home.queued", self.language, count=count))
        self.refresh()
