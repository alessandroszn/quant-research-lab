"""The quick page *Try a portfolio*, and *Compare* in brief (design notes 22.9 and 22.13).

*Try a portfolio* has the portfolio on the left (sliders, one *Calculate* button) and one
question at a time on the right, with its numbers, its chart, a sentence and what to keep in
mind. *Compare* shows the same numbers of up to four portfolios side by side: it is the first
view of the page whose others are the lab project (:mod:`qrlab_app.lab_screen`). Both show what
:class:`qrlab_app.simple.SimpleViewModel` gives them; the numbers, the sentences and the
charts' data are the library's.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial

import pandas as pd
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.labels import Unit, format_value
from qrlab.experiments.simple import MAX_SIDE_BY_SIDE, STARTING_MIXES, Goal
from qrlab.experiments.simple_answers import (
    QUESTIONS,
    SimpleAnswer,
    SimpleComparison,
    SimpleRow,
    month_text,
)
from qrlab_app.block_picker import BlockDialog
from qrlab_app.chart_widgets import COLOURS, ChartView
from qrlab_app.charts import ChartModel
from qrlab_app.controls import PageArea, settle_layout
from qrlab_app.display import readable_name, readable_names
from qrlab_app.simple import SimpleViewModel
from qrlab_app.simple_widgets import (
    Bars,
    Calculator,
    Cards,
    NumberCard,
    WeightRow,
    WheelGuard,
    clear_layout,
    locale_for,
)
from qrlab_app.strings import tr
from qrlab_app.viewmodels import AppError, ResultView, load_result
from qrlab_app.widgets import Dialogs, ResultsPanel

__all__ = ["CompareScreen", "TryScreen", "history_chart"]

_REFRESH_MS = 250  # after the last move of a slider, before the answers are marked as old
_LEFT_WIDTH = 350


def _label(text: str, role: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    if role:
        label.setProperty("role", role)
    return label


def history_chart(
    frame: pd.DataFrame, names: Sequence[str], colours: Sequence[int], language: str
) -> ChartView | None:
    """Return a plain chart of histories in money, each in its portfolio's colour."""
    renamed = frame.set_axis(list(names), axis=1)
    chart = ChartModel.from_frame(renamed)
    if chart is None:
        return None
    return ChartView(replace(chart, unit=Unit.MONEY, groups=tuple(colours)), language, plain=True)


class TryScreen(QWidget):
    """A portfolio with its sliders, and one question at a time."""

    def __init__(
        self, model: SimpleViewModel, calculator: Calculator, dialogs: Dialogs, language: str
    ) -> None:
        """Build the page; nothing is shown until a workspace is open."""
        super().__init__()
        self.model = model
        self.calculator = calculator
        self.dialogs = dialogs
        self.language = language
        self.question = QUESTIONS[0]
        self.answers: dict[str, SimpleAnswer] | None = None
        self.old = False  # the weights changed since the answers were read
        self.rows: dict[str, WeightRow] = {}
        self.chart: ChartView | None = None
        self.bars: Bars | None = None
        self.cards: Cards | None = None
        self.details: QWidget | None = None
        self.everything = True  # False in the easy version: fewer blocks to pick from
        self.ask_blocks: Callable[[Sequence[str]], list[str] | None] = self._ask_blocks
        self._filling = False
        self._later = QTimer(self)
        self._later.setSingleShot(True)
        self._later.setInterval(_REFRESH_MS)
        self._later.timeout.connect(self.show_answers)
        self.stack = QStackedWidget()
        self.stack.addWidget(self._start_page())
        self.stack.addWidget(self._main_page())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.stack)
        calculator.changed.connect(self.show_state)
        calculator.finished.connect(self.refresh)
        self.show_state()

    # ------------------------------------------------------------------------ building
    def _start_page(self) -> QWidget:
        """Show the invented portfolios to start from, three in a row (design note 22.15, H)."""
        lang = self.language
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(_label(tr("simple.start", lang), "lead"))
        layout.addWidget(_label(tr("simple.start_note", lang), "subtitle"))
        self.start_buttons: list[QPushButton] = []
        grid = QGridLayout()
        grid.setSpacing(14)
        for index, mix in enumerate(STARTING_MIXES):
            card = QFrame()
            card.setProperty("role", "card")
            inner = QVBoxLayout(card)
            inner.setContentsMargins(18, 16, 18, 16)
            inner.addWidget(_label(mix.name(lang), "lead"))
            for block, weight in mix.weights.items():
                share = format_value(weight, Unit.PERCENT, lang)
                name = format_value(block, Unit.BLOCK, lang)
                inner.addWidget(_label(tr("simple.mix_part", lang, weight=share, name=name)))
            inner.addStretch(1)
            button = QPushButton(tr("simple.start_here", lang))
            button.clicked.connect(lambda _=False, i=index: self._start(i))
            inner.addWidget(button)
            self.start_buttons.append(button)
            grid.addWidget(card, index // 3, index % 3)
        layout.addSpacing(12)
        layout.addLayout(grid)
        for column in range(3):
            grid.setColumnStretch(column, 1)
        self.start_message = _label("", "error")
        layout.addWidget(self.start_message)
        layout.addStretch(1)
        return page

    def _main_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(20)
        layout.addWidget(self._left())
        layout.addWidget(self._right(), 1)
        return page

    def _left(self) -> QWidget:
        lang = self.language
        self.picker = QComboBox()
        self.picker.setAccessibleName(tr("simple.portfolio", lang))
        self.picker.activated.connect(self._picked)
        self.new_button = QPushButton(tr("simple.new", lang))
        menu = QMenu(self.new_button)
        self.new_actions = [
            menu.addAction(mix.name(lang), partial(self._start, i))
            for i, mix in enumerate(STARTING_MIXES)
        ]
        menu.addSeparator()
        self.copy_action = menu.addAction(tr("simple.copy", lang), self._copy)
        self.new_button.setMenu(menu)
        self.rename_button = QPushButton(tr("simple.rename", lang))
        self.rename_button.clicked.connect(self._rename)
        self.delete_button = QPushButton(tr("simple.delete", lang))
        self.delete_button.clicked.connect(self._delete)
        self.read_only_note = _label(tr("simple.from_funds", lang), "banner")
        self.weights_box = QVBoxLayout()
        self.weights_box.setSpacing(0)
        self.add_button = QPushButton(tr("simple.add_block", lang))
        self.add_button.clicked.connect(self._add_blocks)
        self.total = _label("", "total")
        self.calculate_button = QPushButton(tr("simple.calculate", lang))
        self.calculate_button.setProperty("role", "primary")
        self.calculate_button.setToolTip(tr("simple.calculate_tip", lang))
        self.calculate_button.setMinimumHeight(40)
        self.calculate_button.clicked.connect(self.calculator.start)
        self.stop_button = QPushButton(tr("simple.stop", lang))
        self.stop_button.clicked.connect(self.calculator.stop)
        self.download_button = QPushButton("")
        self.download_button.clicked.connect(self.calculator.download)
        self.message = _label("")
        self.period = _label("", "caption")
        self.tried = _label("", "caption")
        self.assumptions_button = QPushButton(tr("simple.assumptions", lang))
        self.assumptions_button.setCheckable(True)
        self.assumptions = _label("", "caption")
        self.assumptions.setVisible(False)
        self.assumptions_button.toggled.connect(self.assumptions.setVisible)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 10, 0)
        layout.addWidget(self.picker)
        row = QHBoxLayout()
        for button in (self.new_button, self.rename_button, self.delete_button):
            row.addWidget(button)
        layout.addLayout(row)
        layout.addWidget(self.read_only_note)
        layout.addSpacing(8)
        layout.addLayout(self.weights_box)
        layout.addWidget(self.add_button)
        layout.addSpacing(4)
        layout.addWidget(self.total)
        layout.addWidget(self.calculate_button)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.message)
        layout.addWidget(self.download_button)
        layout.addSpacing(8)
        self.notice = _label(tr("simple.notice", self.language), "caption")  # always in sight
        for widget in (self.period, self.tried, self.notice, self.assumptions_button):
            layout.addWidget(widget)
        layout.addWidget(self.assumptions)
        layout.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(content)
        area.setFixedWidth(_LEFT_WIDTH)
        return area

    def _right(self) -> QWidget:
        lang = self.language
        self.question_buttons: dict[str, QPushButton] = {}
        self._group = QButtonGroup(self)
        questions = []
        for question in QUESTIONS:
            button = QPushButton(tr(f"simple.q.{question}", lang))
            button.setProperty("role", "question")
            button.setCheckable(True)
            button.setChecked(question == self.question)
            button.clicked.connect(lambda _=False, q=question: self.ask(q))
            self._group.addButton(button)
            self.question_buttons[question] = button
            questions.append(button)
        self.goal_box = self._goal_box()
        self.old_note = _label(tr("simple.stale", lang), "banner")
        self.note = _label("", "subtitle")
        self.cards_box = QVBoxLayout()
        self.chart_title = _label("", "section")
        self.chart_box = QVBoxLayout()
        self.sentence = _label("", "answer")
        self.sentence.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.caution = _label("", "subtitle")
        self.details_button = QPushButton(tr("simple.details", lang))
        self.details_button.clicked.connect(self._details)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(12)
        layout.addWidget(Cards(questions))
        layout.addWidget(self.goal_box)
        layout.addWidget(self.old_note)
        layout.addWidget(self.note)
        layout.addWidget(self.sentence)
        layout.addLayout(self.cards_box)
        layout.addWidget(self.chart_title)
        layout.addLayout(self.chart_box)
        layout.addWidget(self.caution)
        layout.addWidget(self.details_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addStretch(1)
        area = PageArea(content)
        return area

    def _goal_box(self) -> QWidget:
        """Build the savings goal: four numbers the owner types."""
        lang = self.language
        locale = locale_for(lang)
        self.goal_fields: dict[str, QDoubleSpinBox | QSpinBox] = {}
        self._wheel = WheelGuard(self)
        self.goal_values = QWidget()
        row = QHBoxLayout(self.goal_values)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)
        for key, least, step in (("amount", 1, 10_000), ("today", 1, 1_000), ("monthly", 0, 50),
                                 ("years", 1, 1)):  # fmt: skip
            field: QDoubleSpinBox | QSpinBox
            if key == "years":
                field = QSpinBox()
                field.setRange(1, 60)
            else:
                field = QDoubleSpinBox()
                field.setDecimals(0)
                field.setRange(least, 1e9)
            field.setProperty("role", "plain")
            field.installEventFilter(self._wheel)
            field.setSingleStep(step)
            field.setLocale(locale)
            field.setGroupSeparatorShown(True)
            field.setKeyboardTracking(False)
            field.setAccessibleName(tr(f"simple.goal_{key}", lang))
            field.valueChanged.connect(self._goal_changed)
            self.goal_fields[key] = field
            column = QVBoxLayout()
            column.setSpacing(4)
            column.addWidget(_label(tr(f"simple.goal_{key}", lang), "card_label"))
            column.addWidget(field)
            row.addLayout(column, 1)
        self.goal_note = _label(tr("simple.goal_note", lang), "caption")
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.goal_values)
        layout.addWidget(self.goal_note)
        return box

    # ------------------------------------------------------------------------ showing
    def show_project(self, name: str, portfolio: str | None = None) -> None:
        """Show a project of the workspace, and one of its portfolios if it still has it."""
        try:
            self.model.open_project(name)
            if portfolio in self.model.portfolios():
                self.model.portfolio = portfolio
        except AppError as exc:
            self.calculator.message = exc.text(self.language)
        self.answers = None
        self.refresh()

    def refresh(self) -> None:
        """Show the project's portfolio and its answers; without a portfolio, how to start."""
        self._later.stop()
        if self.model.lab.workspace.root is None:
            self._enable_start(False)
            self.stack.setCurrentIndex(0)
            return
        self._enable_start(True)
        try:
            found = self.model.open()
        except AppError as exc:
            self.start_message.setText(exc.text(self.language))
            found = False
        if found and not self.model.editable:
            self.start_message.setText(
                tr("simple.bad_project", self.language, name=self.model.lab.selected)
            )
            self._enable_start(False)
        shown = found and self.model.editable and self.model.portfolio is not None
        self.stack.setCurrentIndex(1 if shown else 0)
        if shown:
            self.start_message.setText("")
            self.show_portfolio()
            self.show_answers()

    def _enable_start(self, on: bool) -> None:
        for button in self.start_buttons:
            button.setEnabled(on)

    def show_portfolio(self) -> None:
        """Draw the portfolio's name and its sliders."""
        model = self.model
        self.picker.clear()
        for name, words in readable_names(model.portfolios()).items():
            self.picker.addItem(words, name)
        self.picker.setCurrentIndex(self.picker.findData(model.portfolio))
        read_only = model.read_only
        self.read_only_note.setVisible(read_only)
        clear_layout(self.weights_box)
        self.rows = {}
        for name, weight in model.weights().items():
            row = WeightRow(name, model.row_name(name, self.language), weight, self.language,
                            read_only=read_only)  # fmt: skip
            row.moved.connect(self._moved)
            row.removed.connect(self._removed)
            self.weights_box.addWidget(row)
            self.rows[name] = row
        self.add_button.setVisible(not read_only)
        self.delete_button.setEnabled(len(model.portfolios()) > 1)
        for action in (*self.new_actions, self.copy_action):
            action.setEnabled(model.has_room)
        self._show_goal()
        self.show_state()

    def show_state(self) -> None:
        """Show the total, what is being calculated, and which buttons can be pressed."""
        lang, calculator = self.language, self.calculator
        total, full = self.model.total()
        if not self.rows:
            text = tr("simple.no_weights", lang)
        elif full or total is None:
            text = tr("simple.full", lang) if full else ""
        else:
            points = round(abs(1.0 - total) * 100.0, 1)
            shown = tr("unit.points", lang, value=format_value(points, Unit.NUMBER, lang))
            text = tr("simple.short" if total < 1.0 else "simple.over", lang, points=shown)
        self.total.setText(text)
        self.total.setProperty("state", "ok" if full else "off")
        self.total.style().unpolish(self.total)
        self.total.style().polish(self.total)
        busy = calculator.busy
        self.calculate_button.setEnabled(full and not busy)
        self.stop_button.setVisible(busy and not calculator.runner.running)
        self.message.setText(calculator.message)
        self.message.setVisible(bool(calculator.message))
        self.download_button.setVisible(bool(calculator.missing) and not busy)
        self.download_button.setText(tr("simple.download", lang, count=len(calculator.missing)))

    def show_answers(self) -> None:
        """Read the answers again and draw the question shown.

        While the weights do not add up there is nothing to read: the last answers stay, marked
        as old.
        """
        self._later.stop()
        found = self.model.answers()
        if found is None:
            self.old = self.answers is not None
        else:
            self.old = False
            self.answers = found
        self._show_period()
        self._draw_answer()

    def _show_period(self) -> None:
        lang, model = self.language, self.model
        period = model.period()
        lines = []
        if period is not None:
            start, end, years = period
            lines.append(tr("simple.period", lang, start=month_text(start, lang),
                            end=month_text(end, lang), years=years))  # fmt: skip
            names = model.limiting(lang)
            if names:
                lines.append(tr("simple.limited", lang, names="; ".join(names)))
        self.period.setText("\n".join(lines))
        self.period.setVisible(bool(lines))
        tried = model.tried()
        if tried is None:
            self.tried.setText(tr("simple.tried_unknown", lang))
        else:
            self.tried.setText(tr("simple.tried", lang, count=tried))
        self.tried.setVisible(tried is None or tried > 1)
        self.assumptions.setText("\n".join(model.assumptions(lang)))

    def ask(self, question: str) -> None:
        """Show another question."""
        self.question = question
        self.question_buttons[question].setChecked(True)
        self._draw_answer()

    def _draw_answer(self) -> None:
        """Draw the numbers, the chart and the words of the question shown."""
        lang = self.language
        for box in (self.cards_box, self.chart_box):
            clear_layout(box)
        self.chart = self.bars = self.cards = None
        answer = None if self.answers is None else self.answers[self.question]
        status = "not run" if answer is None else answer.status
        there = answer is not None and status in ("current", "newer data", "stale")
        self.goal_box.setVisible(self.question == "goal")
        changed = self.old or status == "stale"
        self.old_note.setText(tr("simple.stale" if changed else "simple.newer_data", lang))
        self.old_note.setVisible(there and (changed or status == "newer data"))
        notes = {"not run": "simple.not_run", "failed": "simple.run_failed",
                 "not applicable": "simple.not_applicable"}  # fmt: skip
        self.note.setText("" if there else tr(notes[status], lang))
        self.note.setVisible(not there)
        for part in (self.sentence, self.caution, self.chart_title, self.details_button):
            part.setVisible(there)
        if answer is None or not there:
            return
        self.sentence.setText(answer.text(lang))
        self.caution.setText(answer.caution(lang))
        self.cards = Cards([NumberCard(n, lang) for n in answer.numbers])
        self.cards_box.addWidget(self.cards)
        drawn = self._draw_chart(answer)
        self.chart_title.setText(answer.chart_title(lang))
        self.chart_title.setVisible(drawn is not None)
        if drawn is not None:
            self.chart_box.addWidget(drawn)
        settle_layout()

    def _draw_chart(self, answer: SimpleAnswer) -> QWidget | None:
        lang, name = self.language, str(self.model.portfolio)
        colour = self.model.colour(name)
        if answer.bars:
            self.bars = Bars(answer.bars, lang, COLOURS[colour % len(COLOURS)])
            return self.bars
        if answer.frame is None:
            return None
        if answer.plan is None:
            self.chart = history_chart(answer.frame, [readable_name(name)], [colour], lang)
            return self.chart
        plan = answer.plan
        chart = ChartModel.from_plan(
            answer.frame,
            plan,
            dict.fromkeys(plan.lines, readable_name(name)),
            unit=Unit.MONEY,
            markers_label="",
            references=[(r.axis, r.text(lang), value) for r, value in plan.references],
        )
        if chart is None:
            return None
        self.chart = ChartView(replace(chart, groups=(colour,)), lang, plain=True)
        return self.chart

    # ------------------------------------------------------------------------ editing
    def _may_edit(self) -> bool:
        """Ask before the first change that drops notes written inside the project's file."""
        if not self.model.loses_notes:
            return True
        name = f"{self.model.lab.selected}.qrlab"
        return self.dialogs.confirm(tr("simple.notes", self.language, name=name))

    def _edit(self, action: Callable[[], object]) -> None:
        """Make a change that redraws the portfolio."""
        if not self._may_edit():
            return
        try:
            action()
        except AppError as exc:
            self.calculator.message = exc.text(self.language)
            self.start_message.setText(exc.text(self.language))
            self.show_state()
            return
        self.calculator.message = ""
        self.answers = None  # another portfolio's, or of weights no longer there
        self.refresh()

    def _start(self, index: int) -> None:
        self._edit(lambda: self.model.start(index, self.language))

    def _copy(self) -> None:
        self._edit(self.model.copy)

    def _rename(self) -> None:
        prompt = tr("simple.rename_ask", self.language, name=self.model.portfolio)
        name = self.dialogs.ask_text(prompt)
        if name is not None:
            self._edit(lambda: self.model.rename(name))

    def _delete(self) -> None:
        question = tr("simple.delete_ask", self.language, name=self.model.portfolio)
        if self.dialogs.confirm(question):
            self._edit(self.model.delete)

    def _picked(self, _index: int) -> None:
        self.model.portfolio = str(self.picker.currentData())
        self.answers = None
        self.show_portfolio()
        self.show_answers()

    def _ask_blocks(self, present: Sequence[str]) -> list[str] | None:  # pragma: no cover - a user
        dialog = BlockDialog(self.language, present, self, easy=not self.everything)
        return dialog.added() if dialog.exec() == QDialog.DialogCode.Accepted else None

    def _add_blocks(self) -> None:
        blocks = self.ask_blocks(list(self.rows))
        if blocks:
            kept = self.answers
            self._edit(lambda: self.model.add_blocks(blocks))
            self.answers = self.answers or kept
            self.show_answers()

    def _removed(self, row: str) -> None:
        kept = self.answers
        # after the button's own signal: the row it sits in is about to be deleted
        QTimer.singleShot(0, self, lambda: self._remove(row, kept))

    def _remove(self, row: str, kept: dict[str, SimpleAnswer] | None) -> None:
        self._edit(lambda: self.model.remove_row(row))
        self.answers = self.answers or kept
        self.show_answers()

    def _moved(self, row: str, percent: float) -> None:
        if not self._may_edit():
            self.rows[row].show_weight(self.model.weights().get(row, 0.0))
            return
        self.model.set_weight(row, percent)
        self.calculator.message = ""
        self.show_state()
        self._later.start()

    # ------------------------------------------------------------------------ the goal
    def _show_goal(self) -> None:
        goal = self.model.read_goal()
        self.goal_values.setVisible(goal is not None)
        key = "simple.goal_note" if goal is not None else "simple.goal_custom"
        self.goal_note.setText(tr(key, self.language))
        if goal is None:
            return
        self._filling = True
        for key, field in self.goal_fields.items():
            value = getattr(goal, key)
            field.setValue(value)
        self._filling = False

    def _goal_changed(self) -> None:
        if self._filling:
            return
        if not self._may_edit():
            self._show_goal()
            return
        values = {key: field.value() for key, field in self.goal_fields.items()}
        try:
            goal = Goal(values["amount"], values["today"], values["monthly"], int(values["years"]))
        except (
            ValueError
        ):  # pragma: no cover - ValidationError; the fields' ranges allow only valid goals
            return
        self.model.change_goal(goal)
        self._later.start()

    # ------------------------------------------------------------------------ the details
    def _details(self) -> None:
        """Open everything the run behind this answer wrote, as its own page shows it."""
        assert self.answers is not None  # the button is shown only with an answer
        answer = self.answers[self.question]
        try:
            view = load_result(self.model.result_folder(answer))
        except AppError as exc:  # deleted since the page was drawn
            self.calculator.message = exc.text(self.language)
            self.show_state()
            return
        self.details = self._details_window(view, answer.run)
        self.details.show()

    def _details_window(self, view: ResultView, run: str) -> QWidget:
        window = ResultsPanel(self.language, self.dialogs.open_path, self.dialogs.pick_save_file)
        window.setObjectName("page")
        window.setWindowTitle(tr("simple.details_title", self.language, name=run))
        window.show_result(view)
        window.resize(1000, 760)
        return window


class CompareScreen(QWidget):
    """Up to four portfolios side by side: the same numbers, one column each."""

    def __init__(
        self, model: SimpleViewModel, calculator: Calculator, dialogs: Dialogs, language: str
    ) -> None:
        """Build the page."""
        super().__init__()
        self.model = model
        self.calculator = calculator
        self.confirm = dialogs.confirm
        self.language = language
        lang = language
        self.ticks: dict[str, QCheckBox] = {}
        self.found: SimpleComparison | None = None
        self.chart: ChartView | None = None
        self.choose = _label(tr("compare.choose", lang, count=MAX_SIDE_BY_SIDE), "section")
        self.ticks_row = QHBoxLayout()
        self.note = _label("", "banner")
        self.calculate_button = QPushButton(tr("simple.calculate", lang))
        self.calculate_button.setProperty("role", "primary")
        self.calculate_button.clicked.connect(calculator.start)
        self.stop_button = QPushButton(tr("simple.stop", lang))
        self.stop_button.clicked.connect(calculator.stop)
        self.message = _label("")
        self.table_frame = QFrame()
        self.table_frame.setProperty("role", "card")
        self.table = QGridLayout(self.table_frame)
        self.table.setContentsMargins(18, 14, 18, 14)
        self.table.setHorizontalSpacing(24)
        self.table.setVerticalSpacing(8)
        self.chart_title = _label(tr("compare.chart", lang), "section")
        self.chart_box = QVBoxLayout()
        self.caution = _label(tr("compare.caution", lang), "subtitle")
        # A goal every portfolio reaches says nothing about them (design note 22.13, C6).
        # Without a portfolio, the way to the first one; set by the window (22.15, D).
        self.go_to_try: Callable[[], None] = lambda: None
        self.first_button = QPushButton(tr("home.try", lang))
        self.first_button.setProperty("role", "primary")
        self.first_button.clicked.connect(lambda: self.go_to_try())
        self.dates_note = _label(tr("compare.other_dates", lang), "caption")
        self.goal_note = _label("", "banner")
        self.goal_button = QPushButton("")
        self.goal_button.clicked.connect(self._change_goal)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(10)
        layout.addWidget(self.choose)
        layout.addLayout(self.ticks_row)
        layout.addWidget(self.note)
        layout.addWidget(self.first_button, alignment=Qt.AlignmentFlag.AlignLeft)
        actions = QHBoxLayout()
        actions.addWidget(self.calculate_button)
        actions.addWidget(self.stop_button)
        actions.addWidget(self.message, 1)
        layout.addLayout(actions)
        layout.addWidget(self.goal_note)
        layout.addWidget(self.goal_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.table_frame)
        layout.addWidget(self.chart_title)
        layout.addLayout(self.chart_box)
        layout.addWidget(self.dates_note)
        layout.addWidget(self.caution)
        layout.addWidget(_label(tr("simple.notice", lang), "caption"))
        layout.addStretch(1)
        area = PageArea(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(area)
        calculator.changed.connect(self.show_state)
        calculator.finished.connect(self.refresh)
        self._draw()

    def refresh(self) -> None:
        """Read the project's portfolios and their numbers again."""
        if self.model.lab.workspace.root is None:
            return
        try:
            opened = self.model.open()
        except AppError as exc:
            self.note.setText(exc.text(self.language))
            return
        self.found = self.model.comparison() if opened and self.model.editable else None
        self._draw()

    def _draw(self) -> None:
        lang = self.language
        names = self.model.portfolios()
        chosen = self.model.compared()
        clear_layout(self.ticks_row)
        self.ticks = {}
        words = readable_names(names)
        for name in names:
            tick = QCheckBox(words[name])
            tick.setToolTip(name)
            tick.setChecked(name in chosen)
            tick.toggled.connect(lambda on, n=name: self._ticked(n, on))
            self.ticks[name] = tick
            self.ticks_row.addWidget(tick)
        self.ticks_row.addStretch(1)
        self.choose.setVisible(bool(names))
        self.first_button.setVisible(not names)
        self._draw_table()
        self._draw_goal()
        self._draw_chart()
        key = "compare.to_run" if names else "compare.none"
        needed = not names or self.found is None or bool(self.found.to_run)
        self.note.setText(tr(key, lang))
        self.note.setVisible(needed)
        self.show_state()
        settle_layout()

    def _draw_table(self) -> None:
        """One row a number, one column a portfolio, with a heading a question."""
        clear_layout(self.table)
        found, lang = self.found, self.language
        rows = () if found is None else found.rows
        self.table_frame.setVisible(bool(rows))
        if found is None or not rows:
            return
        words = readable_names(found.names)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for column, name in enumerate(found.names, start=1):
            colour = COLOURS[self.model.colour(name) % len(COLOURS)]
            head = QLabel(
                f'<span style="color:{colour}">\N{BLACK CIRCLE}</span> {html.escape(words[name])}'
            )
            head.setTextFormat(Qt.TextFormat.RichText)
            head.setProperty("role", "column")
            head.setAlignment(right)
            self.table.addWidget(head, 0, column)
        self.table.setColumnStretch(0, 2)
        line, question = 1, ""
        for row in rows:
            if row.question != question:
                question = row.question
                self.table.addWidget(_label(tr(f"simple.q.{question}", lang), "section"), line, 0)
                line += 1
            self.table.addWidget(self._row_label(row), line, 0)
            for column, cell in enumerate(row.cells, start=1):
                value = QLabel("\N{EM DASH}" if cell is None else cell.shown(lang))
                value.setProperty("role", "cell")
                value.setAlignment(right)
                if cell is not None:
                    value.setToolTip(cell.note(lang))
                    value.setAccessibleName(
                        f"{words[found.names[column - 1]]}, {cell.text(lang)}: {value.text()}"
                    )
                self.table.addWidget(value, line, column)
                self.table.setColumnStretch(column, 1)
            line += 1

    def _draw_goal(self) -> None:
        """Say when the goal tells nothing apart, and offer one that would."""
        found, lang = self.found, self.language
        flat = found is not None and not found.goal_tells_apart
        self.goal_note.setVisible(flat)
        self.goal_note.setText(tr("compare.goal_flat", lang) if flat else "")
        goal = self.model.read_goal() if flat else None
        amount = None if found is None else found.goal_that_would
        offered = goal is not None and amount is not None and amount != goal.amount
        self.goal_button.setVisible(offered)
        if goal is not None and amount is not None:
            higher = amount > goal.amount
            shown = format_value(amount, Unit.MONEY, lang)
            key = "compare.goal_raise" if higher else "compare.goal_lower"
            self.goal_button.setText(tr(key, lang, amount=shown))

    def _change_goal(self) -> None:
        """Put the offered goal in the project; the numbers wait for *Calculate*."""
        goal = self.model.read_goal()
        amount = None if self.found is None else self.found.goal_that_would
        if goal is None or amount is None:
            return
        if self.model.loses_notes and not self.confirm(
            tr("simple.notes", self.language, name=f"{self.model.lab.selected}.qrlab")
        ):
            return
        self.model.change_goal(replace(goal, amount=amount))
        self.refresh()

    def _row_label(self, row: SimpleRow) -> QWidget:
        """Return a row's words, with what the number means when it is the same for all."""
        lang = self.language
        notes = {cell.note(lang) for cell in row.cells if cell is not None}
        words = _label(row.label.text(lang))
        if len(notes) != 1:
            return words
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(words)
        layout.addWidget(_label(notes.pop(), "caption"))
        return box

    def _draw_chart(self) -> None:
        clear_layout(self.chart_box)
        self.chart = None
        found = self.found
        there = found is not None and bool(found.rows)
        self.chart_title.setVisible(there)
        self.dates_note.setVisible(found is not None and there and not found.same_dates)
        self.caution.setVisible(there)
        if found is None or not there:
            return
        if found.frame is not None:
            colours = [self.model.colour(n) for n in found.names]
            words = readable_names(found.names)
            self.chart = history_chart(
                found.frame, [words[n] for n in found.names], colours, self.language
            )
        if self.chart is None:
            self.chart_box.addWidget(_label(tr("compare.no_chart", self.language), "subtitle"))
        else:
            self.chart_box.addWidget(self.chart)

    def show_state(self) -> None:
        """Show what is being calculated."""
        busy = self.calculator.busy
        needed = self.found is None or bool(self.found.to_run)
        self.calculate_button.setEnabled(not busy)
        self.calculate_button.setVisible(bool(self.ticks) and (needed or busy))
        self.stop_button.setVisible(busy and not self.calculator.runner.running)
        self.message.setText(self.calculator.message)
        self.message.setVisible(bool(self.calculator.message))

    def _ticked(self, name: str, on: bool) -> None:
        self.model.tick(name, on)
        # after the box's own signal: it is drawn again (and goes back when four are ticked)
        QTimer.singleShot(0, self, self.refresh)
