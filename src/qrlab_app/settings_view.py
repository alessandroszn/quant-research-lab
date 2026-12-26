"""The settings of an analysis, as one page (design note 22.10a).

One page for all the analyses, built from the kind's schema. Its sections, the name of every
setting and what an analysis is about to do come from the library
(:mod:`qrlab.experiments.setting_names`, :mod:`qrlab.experiments.run_facts`); the page only
draws them and passes on what is typed to a :class:`FormModel`, the same config the TOML tab
shows. It never fills a value in by itself.

- Every setting has its name, its explanation and the control that suits it. The config's key
  stays in the tool tip.
- A change is checked at once, and what is wrong is said next to its box.
- Beside the page, a panel says what will run and explains the setting in use.
- A search, *changed only*, undo, and *back to the example's value* work on every setting.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.guided import (
    BLOCK_KINDS,
    StoredInputs,
    block_facts,
    block_names,
    workspace_inputs,
)
from qrlab.experiments.labels import Unit, format_value
from qrlab.experiments.option_builder import KIND as OPTIONS
from qrlab.experiments.option_builder import converted
from qrlab.experiments.plan_summary import flow_totals, period_unit
from qrlab.experiments.run_facts import FileFacts, file_facts, run_facts, unused_settings
from qrlab.experiments.schema import Field, FieldKind
from qrlab.experiments.setting_names import (
    Section,
    SettingFact,
    all_settings,
    choice_help,
    choice_name,
    find_settings,
    input_name,
    sections,
    selector_field,
    setting_name,
)
from qrlab.experiments.starting_values import turned_on
from qrlab_app.block_picker import BlockPicker
from qrlab_app.controls import (
    Chips,
    Choice,
    DateBox,
    Elided,
    Fold,
    IntegerBox,
    Segments,
    Switch,
    TextBox,
    Ticks,
    flowing,
    show_when,
    small_button,
    small_icon,
)
from qrlab_app.display import date_text
from qrlab_app.form import (
    SCALARS,
    FieldPath,
    FormModel,
    error_target,
    help_text,
    path_text,
    relative_path,
    scalar_text,
)
from qrlab_app.form_text import (
    number_text,
    problem_text,
    read_scalar,
    shown_choices,
    shown_scalar,
    unit_text,
    value_summary,
)
from qrlab_app.guided import apply_inputs, remove_entry, set_blocks, weight_sum
from qrlab_app.options_view import OptionsPanel
from qrlab_app.presets import apply_preset, list_presets, preset_path, save_preset
from qrlab_app.strings import tr
from qrlab_app.viewmodels import AppError

__all__ = ["MAX_MATRIX", "SettingsView"]

MAX_MATRIX = 50
"""The largest matrix the page edits (assets in a correlation matrix)."""

NAME_WIDTH = 170  # pixels of the column of names
SIDE_WIDTH = 260
_PICKER_HEIGHT = 300
_SEGMENTS = 4  # choices shown as buttons; more go in a drop-down list
_SEGMENT_LETTERS = 64
_UNDO = 100  # changes kept
_OPEN_FIRST = 2  # sections open at first
_TABLE_WIDTH = 330  # pixels of the columns of a table; a wider one is drawn as cards
_WIDTHS = {FieldKind.DATE: 150, FieldKind.TEXT: 120, FieldKind.CHOICE: 140, FieldKind.BOOLEAN: 140}
_SUMMED = 6  # settings named in a folded section's line
_WHOLE_ONLY = frozenset({"inputs", "experiment", "output"})
_DATA_KEYS = frozenset({("parameters", "currency"), ("parameters", "real")})
_CURRENCIES = (
    "EUR", "USD", "GBP", "CHF", "JPY", "AUD", "BRL", "CAD", "CNY", "CZK", "DKK", "HKD", "HUF",
    "IDR", "ILS", "INR", "ISK", "KRW", "MXN", "MYR", "NOK", "NZD", "PHP", "PLN", "RON", "SEK",
    "SGD", "THB", "TRY", "ZAR",
)  # fmt: skip
"""The currencies offered: those of the ECB's reference rates."""
_CATALOGUE = frozenset(fact.id for fact in block_facts())
_MONTHLY = tuple(fact.id for fact in block_facts() if "-" in fact.first_month)
_SOURCE_FILES = frozenset({"benchmark_data", "market_data"})
"""Groups of files keyed by the lab's names for its sources."""
_CASH = tuple(
    (f.id, f.currency) for f in block_facts() if f.asset_class == "cash" and "-" in f.first_month
)
"""The monthly cash blocks, with their currency: what a return above cash is above."""
_CLASS_OF = {fact.id: fact.asset_class for fact in block_facts()}
_TOTALS = frozenset({"weights", "reference", "initial_weights", "target_weights", "against",
                     "budgets", "market", "risk_budgets", "from"})  # fmt: skip
_BY_BLOCK = frozenset({"weights", "reference", "means", "volatilities", "budgets", "by_block",
                       "market", "risk_budgets", "from"})  # fmt: skip
_BY_COLUMN = frozenset({("initial_weights",), ("weights",)})
_FROM_COLUMNS = frozenset(
    {("strategy", "asset"), ("strategy", "cash"), ("strategy", "assets"), ("losses", "fund_assets")}
)
_FROM_BLOCKS = frozenset(
    {("protection", "block"), ("constraints", "groups", "blocks"), ("expected", "views", "long"),
     ("expected", "views", "short")}
)  # fmt: skip
_FROM_HELD = frozenset(
    {("strategies", "defensive"), ("strategies", "blocks"), ("risk_free",),
     ("limits", "groups", "blocks"), ("losses", "fund_assets")}
)  # fmt: skip
"""Settings that name something a portfolio can hold: a chosen block or an own series."""
_VARIED = ("validation", "grid", "strategy")
_RESHAPES = frozenset({_VARIED})
"""Settings whose value decides which others are shown."""
_LEGS = ("parameters", "legs")
_BLANKS: dict[tuple[str, ...], str] = {
    ("legs", "volatility"): "form.blank_model",
    ("legs", "style"): "form.blank_expiry",
}
"""What an option's setting left out stands for (the options lab)."""
_PANEL_SIZES = [360, 360]  # a strategy's live panel and its settings, at first
_FACT_NAME, _FACT_VALUE = 100, 112  # pixels of the two columns of *What will run*
_NEW_KEYS = {
    FieldKind.ISIN: "form.new_isin",
    FieldKind.CURRENCY: "form.new_currency",
    FieldKind.INTEGER: "form.new_year",
}


@dataclass(eq=False)
class _Row:
    """One setting on the page: its widgets, and the setting it stands inside."""

    path: FieldPath
    keys: tuple[str, ...]  # schema keys, for names
    spec: Field
    section: str
    widget: QWidget
    parent: _Row | None
    problem: QLabel
    title: str
    holder: QVBoxLayout | None = None  # where the control goes
    reset: QWidget | None = None
    name: QLabel | None = None
    children: list[_Row] = field(default_factory=list)


def _switched(model: FormModel, path: FieldPath, spec: Field, on: bool) -> None:
    """Turn an optional part on or off; some start from the examples' numbers (22.19)."""
    model.include(path, spec, on)
    names = tuple(str(step) for step in path)
    for where, value in turned_on(model.kind.name, names).items() if on else ():
        if model.value(where) in (None, "", {}):
            model.put(where, value)


class SettingsView(QWidget):
    """The page of one config's settings."""

    def __init__(
        self,
        language: str,
        pick_file: Callable[[str], Path | None],
        on_change: Callable[[], None],
        workspace: Callable[[], Path | None],
        *,
        ask_text: Callable[[str], str | None] = lambda _prompt: None,
        confirm: Callable[[str], bool] = lambda _question: False,
        skip: frozenset[str] = frozenset(),
        whole: bool = True,
    ) -> None:
        """Build an empty page.

        Parameters
        ----------
        language
            ``"en"`` or ``"it"``.
        pick_file
            Asks the user for a file.
        on_change
            Runs after every change the user makes.
        workspace
            The open workspace's folder, where the stored data are.
        ask_text, confirm
            Ask for a preset's name, and before replacing one.
        skip
            Keys of ``[parameters]`` not to show (a Lab project gives them to every analysis).
        whole
            Without it, only the parameters: no data files, name, results or side panel.
        """
        super().__init__()
        self.language = language
        self.pick_file = pick_file
        self.on_change = on_change
        self.workspace = workspace
        self.ask_text = ask_text
        self.confirm = confirm
        self.skip = skip
        self.whole = whole
        self.model: FormModel | None = None
        self.example: FormModel | None = None
        self.config_path: Path | None = None
        self.editors: dict[FieldPath, QWidget] = {}
        self.rows: list[_Row] = []
        self.folds: dict[str, Fold] = {}
        self.totals: dict[FieldPath, QLabel] = {}
        self.adders: dict[FieldPath, QWidget] = {}
        self.marked: _Row | None = None
        self._marked_editor: QWidget = self
        self.settings: tuple[SettingFact, ...] = ()
        self._names = dict(block_names(language))
        self._opened: dict[str, bool] = {}
        self._pickers: dict[FieldPath, tuple[str, tuple[int, ...], int]] = {}
        self._past: list[tuple[FieldPath | None, dict[str, object]]] = []
        self._files: dict[tuple[str, float, str], FileFacts] = {}
        self._all_inputs = False
        self._columns_drawn: tuple[str, ...] = ()
        self._section = ""

        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("form.search", language))
        self.search.setAccessibleName(tr("form.search", language))
        self.search.setClearButtonEnabled(True)
        self.search.addAction(small_icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.search.textChanged.connect(lambda _t: self._filter())
        self.changed_only = Switch(tr("form.changed_only", language), on=False)
        self.changed_only.toggled.connect(lambda _on: self._filter())
        self.undo_button = small_button("arrow-back-up", tr("form.undo", language))
        self.undo_button.clicked.connect(self.undo)
        self.undo_shortcut = QShortcut(QKeySequence.StandardKey.Undo, self)
        self.undo_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.undo_shortcut.activated.connect(self.undo)
        self.preset_button = small_button("bookmark", tr("preset.tip", language))
        self.preset_menu = QMenu(self.preset_button)
        self.preset_menu.aboutToShow.connect(self._fill_presets)
        self.preset_button.setMenu(self.preset_menu)
        self.preset_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        show_when(self.preset_button, whole)
        self.fold_button = QPushButton(tr("form.open_all", language))
        self.fold_button.setProperty("role", "flat")
        self.fold_button.clicked.connect(self._open_all)
        self.found = QLabel("")
        self.found.setProperty("role", "caption")
        self.bar = QWidget()
        bar = QHBoxLayout(self.bar)
        bar.setContentsMargins(0, 0, 0, 4)
        bar.addWidget(self.search, 1)
        bar.addWidget(self.found)
        bar.addWidget(self.changed_only)
        bar.addWidget(self.fold_button)
        bar.addWidget(self.preset_button)
        bar.addWidget(self.undo_button)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.go_button = QPushButton(tr("form.go", language))
        self.go_button.clicked.connect(self._go)
        self.side = self._side_panel()
        self.options: OptionsPanel | None = None  # over the settings of a strategy (22.10c)
        self.parts = QSplitter(Qt.Orientation.Vertical)
        self.parts.setChildrenCollapsible(False)
        self.parts.addWidget(self.area)
        main = QVBoxLayout()
        main.addWidget(self.bar)
        main.addWidget(self.parts, 1)
        if not whole:
            main.addWidget(self.message)
            self.side.setVisible(False)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(main, 1)
        outer.addWidget(self.side)
        self._idle()

    def _side_panel(self) -> QWidget:
        lang = self.language
        self.facts = QGridLayout()
        self.facts.setVerticalSpacing(6)
        self.facts.setColumnStretch(0, 1)
        self.data = QLabel("")
        self.data.setWordWrap(True)
        self.data.setProperty("role", "caption")
        self.use_data = QPushButton(tr("guided.use_data", lang))
        self.use_data.clicked.connect(lambda: self._structure(self._apply_data))
        self.left = _caption("")
        self.state = QLabel("")
        self.state.setWordWrap(True)
        self.about_title = QLabel("")
        self.about_title.setProperty("role", "fold_title")
        self.about_title.setWordWrap(True)
        self.about = QLabel(tr("form.about_empty", lang))
        self.about.setWordWrap(True)
        self.about_key = QLabel("")
        self.about_key.setProperty("role", "caption")
        self.about_key.setWordWrap(True)
        self.about_key.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.run_card, inside = _card(tr("form.will_run", lang))
        inside.addLayout(self.facts)
        inside.addWidget(self.data)
        inside.addWidget(self.use_data)
        check, inside = _card(tr("form.check", lang))
        inside.addWidget(self.state)
        if self.whole:
            inside.addWidget(self.message)
        inside.addWidget(self.go_button)
        inside.addWidget(self.left)
        about, inside = _card(tr("form.about", lang))
        for widget in (self.about_title, self.about, self.about_key):
            inside.addWidget(widget)
        content = QWidget()
        cards = QVBoxLayout(content)
        cards.setContentsMargins(0, 0, 4, 0)
        self.strategy_card, self.strategy = _card(tr("options.strategy", lang))
        self.strategy_card.setVisible(False)
        for card in (self.strategy_card, self.run_card, check, about):
            cards.addWidget(card)
        cards.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        panel = QWidget()
        panel.setFixedWidth(SIDE_WIDTH)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 0, 0, 0)
        layout.addWidget(scroll)
        return panel

    # ------------------------------------------------------------------------ showing
    def show_model(
        self,
        model: FormModel | None,
        config_path: Path | None = None,
        example: FormModel | None = None,
    ) -> None:
        """Show ``model`` (``None`` empties the page); ``example`` is what it is compared with."""
        if self.model is None or model is None or self.model.kind is not model.kind:
            self._opened = {}
        self.model = model
        self.config_path = config_path
        self.example = example
        self._past = []
        self._all_inputs = False
        self._pickers = {}
        self.settings = ()
        if model is not None and model.kind.schema is not None:
            found = all_settings(model.kind.name, model.kind.schema)
            self.settings = tuple(f for f in found if f.path[0] not in self.skip)
        self._options_panel(model)
        self.rebuild()

    def _options_panel(self, model: FormModel | None) -> None:
        """Show the live panel over a strategy's settings, and only there."""
        wanted = self.whole and model is not None and model.kind.name == OPTIONS
        if wanted and self.options is None:
            self.options = OptionsPanel(self.language, self._write_legs)
            self.parts.insertWidget(0, self.options)
            self.strategy.addWidget(self.options.figures)
            self.parts.setStretchFactor(0, 2)
            self.parts.setStretchFactor(1, 3)
            self.parts.setSizes(_PANEL_SIZES)
        if self.options is not None:
            self.options.setVisible(wanted)
            self.strategy_card.setVisible(wanted)

    def _write_legs(self, legs: list[object], held: object) -> None:
        """Put a ready shape's options, or the reversed ones, in the config."""

        def change(model: FormModel) -> None:
            model.put(_LEGS, legs)
            model.put(("parameters", "units_held"), held)

        self._structure(change)

    def rebuild(self) -> None:
        """Draw the page again from the model, where it was."""
        bar = self.area.verticalScrollBar()
        position = bar.value()
        old = self.area.takeWidget()
        if old is not None:
            old.deleteLater()  # it may be sending the signal that led here
        self.editors, self.rows, self.folds, self.totals, self.adders = {}, [], {}, {}, {}
        self.marked = None
        content = QWidget()
        page = QVBoxLayout(content)
        page.setContentsMargins(0, 0, 6, 0)
        page.setSpacing(8)
        if self.model is not None:
            self._columns_drawn = self._columns()
            for place, section in enumerate(self._sections(self.model)):
                opened = self._opened.setdefault(section.id, place < _OPEN_FIRST)
                fold = Fold(section.title(self.language), opened=opened)
                fold.toggled.connect(lambda on, s=section.id: self._opened.__setitem__(s, on))
                self.folds[section.id] = fold
                self._section = section.id
                for key in section.keys:
                    self._top(key, fold.body, section)
                page.addWidget(fold)
        page.addStretch(1)
        self.area.setWidget(content)
        QTimer.singleShot(0, self, lambda: bar.setValue(position))
        self._refresh()
        self._filter()

    def _sections(self, model: FormModel) -> list[Section]:
        schema = model.kind.schema
        assert schema is not None  # the model refuses a kind without one
        left_out = self.skip if self.whole else self.skip | _WHOLE_ONLY
        found = []
        for section in sections(model.kind.name, schema):
            keys = tuple(k for k in section.keys if k not in left_out)
            if keys:
                found.append(Section(section.id, keys))
        return found

    # ------------------------------------------------------------------------ building
    def _top(self, key: str, body: QVBoxLayout, section: Section) -> None:
        """Add a top-level key: one of ``[parameters]``, the data files, or a whole section."""
        model = self._require()
        top = {f.key: f for f in model.fields}
        if key == "inputs":
            self._inputs(top["inputs"], body)
            return
        if key in _WHOLE_ONLY:
            for child in top[key].fields:
                self._field(child, (key, child.key), (key, child.key), body, None)
            return
        spec = next(f for f in top["parameters"].fields if f.key == key)
        flat = spec.required and self._name((key,)) == section.title(self.language)
        self._field(spec, ("parameters", key), (key,), body, None, flat=flat)

    def _field(
        self, spec: Field, path: FieldPath, keys: tuple[str, ...], body: QVBoxLayout,
        parent: _Row | None, *, flat: bool = False,
    ) -> None:  # fmt: skip
        """Add one setting, whatever its kind."""
        if spec.kind in (FieldKind.TABLE, FieldKind.VARIANT):
            self._group(spec, path, keys, body, parent, flat=flat)
            return
        row = self._row(spec, path, keys, body, parent)
        if spec.kind in SCALARS:
            control = self._control(spec, path, keys)
        elif spec.kind is FieldKind.LIST:
            control = self._list(spec, path, keys, row)
        elif spec.kind is FieldKind.MAP:
            control = self._map(spec, path, keys, row)
        elif spec.kind is FieldKind.RECORDS:
            control = self._records(spec, path, keys, row)
        else:
            control = self._matrix(path)
        self._put(row, control)

    def _row(
        self, spec: Field, path: FieldPath, keys: tuple[str, ...], body: QVBoxLayout,
        parent: _Row | None, *, title: str = "", about_text: str | None = None,
    ) -> _Row:  # fmt: skip
        """Add a line: the name, room for the control, the explanation, what is wrong."""
        wide = spec.kind in (FieldKind.MAP, FieldKind.RECORDS, FieldKind.MATRIX) or (
            spec.kind is FieldKind.LIST and _is_blocks(spec)
        )
        title = title or self._name(keys)
        widget = QWidget()
        line = QGridLayout(widget)
        line.setContentsMargins(0, 0, 0, 0)
        line.setHorizontalSpacing(14)
        line.setVerticalSpacing(4)
        name = QLabel(title)
        name.setWordWrap(True)
        name.setProperty("role", "setting")
        name.setToolTip(self._tip(spec, path))
        reset = self._reset_button(path)
        right = QVBoxLayout()
        right.setSpacing(3)
        about = _caption(self._about(spec) if about_text is None else about_text)
        show_when(about, bool(about.text()))
        problem = _problem()
        right.addWidget(problem)
        top = Qt.AlignmentFlag.AlignTop
        if wide:
            head = QVBoxLayout()
            head.setSpacing(1)
            head.addWidget(name)
            head.addWidget(about)
            line.addLayout(head, 0, 0)
            line.addWidget(reset, 0, 1, top)
            line.addLayout(right, 1, 0, 1, 2)
            line.setColumnStretch(0, 1)
        else:
            name.setFixedWidth(NAME_WIDTH)
            right.addWidget(about)
            line.addWidget(name, 0, 0, top)
            line.addLayout(right, 0, 1)
            line.addWidget(reset, 0, 2, top)
            line.setColumnStretch(1, 1)
        body.addWidget(widget)
        return self._keep(
            _Row(path, keys, spec, self._section, widget, parent, problem, title,
                 right, reset, name)
        )  # fmt: skip

    def _keep(self, row: _Row) -> _Row:
        self.rows.append(row)
        if row.parent is not None:
            row.parent.children.append(row)
        return row

    def _put(self, row: _Row, control: QWidget) -> None:
        """Place a control in its line and explain the setting when it takes the focus."""
        assert row.holder is not None  # _row made it
        row.holder.insertWidget(0, control)
        self.editors.setdefault(row.path, control)
        self._explain(control, row)

    def _reset_button(self, path: FieldPath) -> QWidget:
        button = small_button("arrow-back-up", tr("form.reset", self.language))
        button.clicked.connect(lambda: self._reset(path))
        button.setVisible(False)
        return button

    def _cross(self, change: Callable[[FormModel], None]) -> QWidget:
        """Return the button that takes an entry away."""
        button = small_button("x", tr("form.remove", self.language))
        button.clicked.connect(lambda: self._structure(change))
        return button

    def _name(self, keys: Sequence[str]) -> str:
        return setting_name(self._require().kind.name, keys, self.language)

    def _label(self, key: str) -> str:
        """Return a free key as it reads: a block by its name, anything else as it is."""
        return self._names.get(key, key)

    def _about(self, spec: Field) -> str:
        return _first_sentence(spec.help.it if self.language == "it" else spec.help.en)

    def _tip(self, spec: Field, path: FieldPath) -> str:
        return f"{help_text(spec, self.language)}\n{path_text(path)}"

    def _group(
        self, spec: Field, path: FieldPath, keys: tuple[str, ...], body: QVBoxLayout,
        parent: _Row | None, *, flat: bool = False, title: str = "", cross: QWidget | None = None,
    ) -> None:  # fmt: skip
        """Add a table or a variant: a title (a switch when it is optional) and its settings."""
        model = self._require()
        optional = not spec.required and cross is None
        explained = None
        present = not optional or model.present(path)
        box = QFrame()
        box.setProperty("role", "flat_group" if flat else "group")
        inside = QVBoxLayout(box)
        inside.setContentsMargins(0 if flat else 14, 0, 0, 0)
        inside.setSpacing(10)
        title = title or self._name(keys)
        reset = None
        if not flat:
            head = QHBoxLayout()
            if optional:
                switch = Switch(title, on=present)
                switch.setToolTip(self._tip(spec, path))
                switch.toggled.connect(
                    lambda on: self._structure(lambda m: _switched(m, path, spec, on))
                )
                head.addWidget(switch)
                self.editors[path] = switch
                explained = switch
            else:
                name = QLabel(title)
                name.setProperty("role", "group_title")
                name.setToolTip(self._tip(spec, path))
                head.addWidget(name)
            head.addStretch(1)
            if cross is not None:
                head.addWidget(cross)
            else:
                reset = self._reset_button(path)
                head.addWidget(reset)
            inside.addLayout(head)
            # Inside another, an unused group is only its switch; an entry's map explains it.
            if (present or parent is None) and cross is None:
                inside.addWidget(_caption(self._about(spec)))
        problem = _problem()
        inside.addWidget(problem)
        self.editors.setdefault(path, box)
        body.addWidget(box)
        row = self._keep(
            _Row(path, keys, spec, self._section, box, parent, problem, title, reset=reset)
        )
        if explained is not None:
            self._explain(explained, row)
        if not present:
            return
        if spec.kind is FieldKind.VARIANT:
            self._variant(spec, path, keys, inside, row)
            return
        unused = unused_settings(model.kind.name, self._parameters(model), keys)
        for child in spec.fields:
            here = (*path, child.key)
            if child.key not in unused or model.value(here) is not None:
                self._field(child, here, (*keys, child.key), inside, row)

    def _variant(
        self, spec: Field, path: FieldPath, keys: tuple[str, ...], body: QVBoxLayout, row: _Row
    ) -> None:
        """Add a choice of method, then the settings of the method chosen."""
        choice = selector_field(spec)
        value = self._require().value(path)
        option = str(value.get(choice.key, "")) if isinstance(value, dict) else ""
        # The group has just given the variant's own explanation: say what the option means.
        told = choice_help((*keys, choice.key), option, self.language)
        line = self._row(choice, (*path, choice.key), (*keys, choice.key), body, row,
                         about_text=told)  # fmt: skip
        picked = self._chooser(choice, (*keys, choice.key), option)
        picked.told(lambda text: self._structure(lambda m: m.choose(path, spec, text)))
        self._put(line, picked.widget)
        for child in spec.variants.get(option, ()):
            self._field(child, (*path, child.key), (*keys, child.key), body, row)

    def _explain(self, control: QWidget, row: _Row) -> None:
        """Show the setting in the side panel when one of its boxes takes the focus."""
        place = self.rows.index(row)
        for widget in (control, *control.findChildren(QWidget)):
            if widget.focusPolicy() == Qt.FocusPolicy.NoFocus:
                continue
            if widget.property("setting") is None:  # a setting inside has spoken already
                widget.setProperty("setting", place)
                widget.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Explain the setting whose box takes the focus."""
        if event.type() == QEvent.Type.FocusIn:
            place = watched.property("setting")
            if isinstance(place, int) and place < len(self.rows):
                self.explain(self.rows[place])
        return super().eventFilter(watched, event)

    def explain(self, row: _Row) -> None:
        """Write a setting's explanation in the side panel."""
        self.about_title.setText(row.title)
        self.about.setText(help_text(row.spec, self.language))
        self.about_key.setText(tr("form.key", self.language, path=path_text(row.path)))
        self._fit_panel()

    # ------------------------------------------------------------------------ one value
    def _control(
        self, spec: Field, path: FieldPath, keys: tuple[str, ...], *, entry: bool = False,
        small: bool = False, narrow: bool = False,
    ) -> QWidget:  # fmt: skip
        """Return the control of one value; ``small`` is its form in a table, without its unit."""
        lang = self.language
        value = self._require().value(path)
        offered = self._offered(spec, keys)
        if offered is not None:
            picked = self._chooser(spec, keys, scalar_text(value), offered, small=small)
            picked.told(lambda text: self._set_text(path, spec, text, entry=entry))
            picked.widget.setAccessibleName(self._name(keys))
            self.editors[path] = picked.widget
            return picked.widget
        text = shown_scalar(keys, spec, value, lang)
        unit = "" if small else unit_text(keys, spec, lang, self._currency(), self._period())
        box: TextBox
        if spec.kind is FieldKind.DATE:
            box = DateBox(
                text, read=lambda t: self._date(keys, spec, t),
                write=lambda day: date_text(day, lang), language=lang,
            )  # fmt: skip
        elif spec.kind is FieldKind.INTEGER and not small:
            box = IntegerBox(
                text, unit, least=_whole(spec.minimum, above=spec.open_minimum),
                most=_whole(spec.maximum), language=lang,
            )  # fmt: skip
        elif spec.kind in (FieldKind.TEXT, FieldKind.DATETIME, FieldKind.ISIN):
            box = TextBox(text, unit, width=120 if small else 0)
        else:
            box = TextBox(text, unit, width=60 if narrow else 84 if small else 140)
        box.edit.textEdited.connect(
            lambda t: self._set_text(path, spec, read_scalar(keys, spec, t, lang), entry=entry)
        )
        box.edit.setAccessibleName(self._name(keys))
        self.editors[path] = box
        return box

    def _date(self, keys: Sequence[str], spec: Field, text: str) -> date | None:
        try:
            return date.fromisoformat(read_scalar(keys, spec, text, self.language).strip())
        except ValueError:
            return None

    def _currency(self) -> str:
        """Return the currency amounts are in, as far as the config says."""
        for keys in (("currency",), ("base_currency",), ("plan", "currency")):
            value = self._require().value(("parameters", *keys))
            if isinstance(value, str) and value != "native":
                return value
        return ""

    def _period(self) -> str:
        """Return what a period is here, ``months`` or ``years``; empty when it cannot be said."""
        return period_unit(self._require().value(("parameters", "blocks"))) or ""

    def _offered(self, spec: Field, keys: tuple[str, ...]) -> list[tuple[str, str]] | None:
        """Return the values to choose among, or None for a box to type in."""
        if spec.kind in (FieldKind.CHOICE, FieldKind.BOOLEAN):
            return shown_choices(keys, spec, self.language)
        if spec.kind is FieldKind.CURRENCY:
            names = [(x, choice_name(keys, x, self.language)) for x in spec.also]
            return [*names, *((c, c) for c in _CURRENCIES)]
        if spec.kind is not FieldKind.TEXT:
            return None
        if keys in _FROM_BLOCKS:
            return [(x, self._label(x)) for x in self._blocks_of()] or None
        explains = {"explain_lab": "currency", "explain_portfolio": "base_currency"}
        if keys == ("risk_free",) and self._require().kind.name in explains:
            named = explains[self._require().kind.name]
            currency = self._require().value(("parameters", named))
            return [(k, self._label(k)) for k, c in _CASH if c == currency] or None
        if keys in _FROM_HELD and self._require().kind.name in BLOCK_KINDS:
            return [(x, self._label(x)) for x in self._held()] or None
        if keys == _VARIED:
            return [(x, x) for x in self._entries(("parameters", "strategies"))] or None
        if keys in _FROM_COLUMNS and self._require().kind.name == "backtest":
            return [(c, c) for c in self._columns()] or None
        return None

    def _chooser(
        self, spec: Field, keys: tuple[str, ...], value: str,
        offered: list[tuple[str, str]] | None = None, *, small: bool = False,
    ) -> _Chooser:  # fmt: skip
        """Return buttons for a few choices, a list for more; a value not offered is kept."""
        options = shown_choices(keys, spec, self.language) if offered is None else list(offered)
        if value and value not in dict(options):
            options.append((value, value))
        letters = sum(len(text) for _, text in options)
        few = len(options) <= _SEGMENTS and letters <= _SEGMENT_LETTERS
        if few and not small and spec.kind is not FieldKind.CURRENCY:
            return _Chooser(Segments(options, [value]))
        choice = Choice(options, value, blank=self._blank(keys))
        if small:  # in a table, as wide as its names ask and no more
            choice.fit()
        return _Chooser(choice)

    # ------------------------------------------------------------------------ lists
    def _list(self, spec: Field, path: FieldPath, keys: tuple[str, ...], row: _Row) -> QWidget:
        """Return the control of a list: blocks to tick, choices to tick, or one box per item."""
        item = spec.item
        assert item is not None  # a list has one
        value = self._require().value(path)
        items = value if isinstance(value, list) else []
        if _is_blocks(spec):
            return self._blocks(spec, path, items)
        offered = self._offered(item, keys)
        if offered is not None:
            on = [scalar_text(x) for x in items]
            ticks = Ticks([*offered, *((x, x) for x in on if x and x not in dict(offered))], on)
            ticks.changed.connect(
                lambda: self._change(lambda m: _set_list(m, path, spec, ticks.values()), path)
            )
            self.editors[path] = ticks
            return ticks
        lang = self.language
        texts = [shown_scalar(keys, item, x, lang) for x in items]
        chips = Chips(texts, unit_text(keys, item, lang, self._currency(), self._period()), lang)
        chips.edited.connect(
            lambda i, t: self._set_text(
                (*path, i), item, read_scalar(keys, item, t, lang), entry=True
            )
        )
        chips.removed.connect(
            lambda i: self._structure(lambda m: remove_entry(m, (*path, i), spec))
        )
        chips.added.connect(lambda: self._add_chip(path, spec))
        for index, edit in enumerate(chips.edits):
            edit.setAccessibleName(f"{row.title} {index + 1}")
            self.editors[(*path, index)] = edit
        self.editors[path] = chips
        return chips

    def _add_chip(self, path: FieldPath, spec: Field) -> None:
        self._structure(lambda m: m.add_item(path, spec))
        chips = self.editors.get(path)
        if isinstance(chips, Chips) and chips.edits:
            chips.edits[-1].setFocus()

    def _blocks(self, spec: Field, path: FieldPath, chosen: list[object]) -> QWidget:
        picker = BlockPicker(self.language)
        picker.setFixedHeight(_PICKER_HEIGHT)
        picker.choose({x for x in chosen if isinstance(x, str)})
        if path in self._pickers:  # drawn again after a tick: the same search and groups
            picker.restore(self._pickers.pop(path))
        picker.changed.connect(lambda: self._tick(picker, spec, path))
        self.editors[path] = picker
        shown = [self._label(str(x)) for x in chosen]
        summary = QLabel(
            tr("guided.chosen", self.language, count=len(shown), names="; ".join(shown))
        )
        summary.setWordWrap(True)
        box, column = _column()
        column.addWidget(summary)
        column.addWidget(picker)
        return box

    def _tick(self, picker: BlockPicker, spec: Field, path: FieldPath) -> None:
        chosen = set(picker.chosen())
        self._pickers[path] = picker.state()

        def change(model: FormModel) -> None:
            set_blocks(model, path, spec, chosen)
            self._apply_data(model)

        self._structure(change)

    # ------------------------------------------------------------------------ maps
    def _map(self, spec: Field, path: FieldPath, keys: tuple[str, ...], row: _Row) -> QWidget:
        """Return the control of a map: amounts, portfolios side by side, a table or groups."""
        item = spec.item
        assert item is not None  # a map has one
        if item.kind in SCALARS:
            return self._amounts(spec, path, keys)
        if item.kind is FieldKind.MAP and path == ("parameters", "candidates"):
            return self._candidates(spec, path)
        if item.kind is FieldKind.TABLE and _plain(item.fields):
            entries = [(k, self._label(k)) for k in self._entries(path)]
            return self._table(spec, path, keys, item.fields, entries, row)
        box, column = _column(spacing=12)
        for key in self._entries(path):
            here = (*path, key)
            cross = self._cross(_removal(here, spec))
            title = self._class(key) if keys[-1] == "classes" else self._label(key)
            if item.kind in (FieldKind.TABLE, FieldKind.VARIANT):
                self._group(item, here, keys, column, row, title=title, cross=cross)
            else:
                self._entry(item, here, keys, column, row, title, cross)
        column.addWidget(self._adder(spec, path, keys))
        return box

    def _entry(
        self, item: Field, path: FieldPath, keys: tuple[str, ...], body: QVBoxLayout, parent: _Row,
        title: str, cross: QWidget,
    ) -> None:  # fmt: skip
        """Add one entry of a map of lists or of maps, under its own name."""
        box = QWidget()
        line = QHBoxLayout(box)
        line.setContentsMargins(0, 0, 0, 0)
        name = QLabel(title)
        name.setFixedWidth(NAME_WIDTH - 30)
        name.setWordWrap(True)
        problem = _problem()
        row = self._keep(_Row(path, keys, item, self._section, box, parent, problem, title))
        inside = (
            self._list(item, path, keys, row)
            if item.kind is FieldKind.LIST
            else self._map(item, path, keys, row)
        )
        self._explain(inside, row)
        right = QVBoxLayout()
        right.addWidget(inside)
        right.addWidget(problem)
        line.addWidget(name, 0, Qt.AlignmentFlag.AlignTop)
        line.addLayout(right, 1)
        line.addWidget(cross, 0, Qt.AlignmentFlag.AlignTop)
        self.editors.setdefault(path, box)
        body.addWidget(box)

    def _entries(self, path: FieldPath) -> list[str]:
        value = self._require().value(path)
        return [str(k) for k in value] if isinstance(value, dict) else []

    def _amounts(self, spec: Field, path: FieldPath, keys: tuple[str, ...]) -> QWidget:
        """Return one line per entry of a map of values: its name, its box, its cross."""
        item = spec.item
        assert item is not None  # a map has one
        fixed = self._expected(path, keys)
        entries = [*fixed, *(k for k in self._entries(path) if k not in fixed)]
        box = QWidget()
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(3, 1)
        for place, key in enumerate(entries):
            here = (*path, key)
            name = QLabel(self._label(key))
            name.setToolTip(key)
            grid.addWidget(name, place, 0)
            # An entry that has to be there loses its key when it is blank; another keeps it.
            control = self._control(item, here, keys, entry=key not in fixed)
            grid.addWidget(control, place, 1)
            if key not in fixed:
                grid.addWidget(self._cross(_removal(here, spec)), place, 2)
        if keys[-1] in _TOTALS:
            grid.addWidget(self._total(path), len(entries), 0, 1, 2)
        if not fixed:
            grid.addWidget(self._adder(spec, path, keys), len(entries) + 1, 0, 1, 4)
        self.editors[path] = box
        return box

    def _total(self, path: FieldPath) -> QLabel:
        label = QLabel()
        label.setProperty("role", "total")
        self.totals[path] = label
        return label

    def _expected(self, path: FieldPath, keys: tuple[str, ...]) -> list[str]:
        """Return the entries a map must have: the chosen blocks, or the columns of the file."""
        if self._require().kind.name in BLOCK_KINDS and keys[-1] in _BY_BLOCK:
            return self._held()
        if keys in _BY_COLUMN and path[0] == "parameters":
            return list(self._columns())
        return []

    def _held(self) -> list[str]:
        """Return what a portfolio can hold here: the chosen blocks and the user's own series."""
        own = self._entries(("parameters", "own_series"))
        return list(dict.fromkeys([*self._blocks_of(), *own]))

    def _class(self, key: str) -> str:
        return choice_name(("asset_class",), key, self.language)

    def _classes(self) -> list[str]:
        """Return the asset classes of what a portfolio can hold here."""
        found = [_CLASS_OF.get(x, "") for x in self._blocks_of()]
        for name in self._entries(("parameters", "own_series")):
            value = self._require().value(("parameters", "own_series", name, "asset_class"))
            found.append(value if isinstance(value, str) else "")
        return [x for x in dict.fromkeys(found) if x]

    def _adder(self, spec: Field, path: FieldPath, keys: tuple[str, ...]) -> QWidget:
        """Return the line that adds an entry to a map: its name, typed or picked, and *Add*."""
        lang = self.language
        box = QWidget()
        line = QHBoxLayout(box)
        line.setContentsMargins(0, 0, 0, 0)
        there = set(self._entries(path))
        # A real portfolio has no list of chosen blocks: its reference can take any monthly one.
        whole = self._require().kind.name == "explain_portfolio" and keys[-1] == "weights"
        offered = _MONTHLY if whole else self._blocks_of()
        names = [(x, self._label(x)) for x in offered if x not in there]
        classes = [(x, self._class(x)) for x in self._classes() if x not in there]
        read: Callable[[], str]
        if keys[-1] == "classes" and classes:
            pick = Choice(classes, "", blank=tr("form.pick_class", lang))
            pick.show_whole()
            read = pick.value
            line.addWidget(pick)
        elif names and (
            whole or keys[-1] in ("bounds", "blocks") or any(k in _CATALOGUE for k in there)
        ):
            pick = Choice(names, "", blank=tr("form.pick_block", lang))
            pick.show_whole()
            read = pick.value
            line.addWidget(pick)
        else:
            typed = QLineEdit()
            new = tr(_NEW_KEYS.get(spec.key_kind or FieldKind.TEXT, "form.new_name"), lang)
            typed.setPlaceholderText(new)
            typed.setAccessibleName(new)
            typed.setFixedWidth(220)
            typed.returnPressed.connect(lambda: self._add_entry(path, spec, typed.text()))
            read = typed.text
            line.addWidget(typed)
        add = QPushButton(tr("form.add", lang))
        add.clicked.connect(lambda: self._add_entry(path, spec, read()))
        line.addWidget(add)
        line.addStretch(1)
        self.adders[path] = box
        return box

    def _add_entry(self, path: FieldPath, spec: Field, key: str) -> None:
        before = self._require().to_config()
        try:
            self._require().add_entry(path, spec, key)
        except AppError as exc:
            self._say(path, exc.text(self.language))
            return
        self._past.append((None, before))
        self._redraw()

    def _candidates(self, spec: Field, path: FieldPath) -> QWidget:
        """Return the portfolios side by side: a line per block, a column each, the totals."""
        inner = spec.item
        assert inner is not None  # a map of portfolios has one
        assert inner.item is not None  # and so has a map of weights
        names = self._entries(path)
        held = [b for n in names for b in self._entries((*path, n))]
        blocks = list(dict.fromkeys([*self._held(), *held]))
        box, column = _column()
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(len(names) + 1, 1)
        last = len(blocks) + 1
        for line, block in enumerate(blocks, start=1):
            label = QLabel(self._label(block))
            label.setWordWrap(True)
            label.setMaximumWidth(NAME_WIDTH + 40)
            label.setToolTip(block)
            grid.addWidget(label, line, 0)
        for place, name in enumerate(names, start=1):
            head = QWidget()
            title = QHBoxLayout(head)
            title.setContentsMargins(0, 0, 0, 0)
            title.setSpacing(2)
            label = QLabel(name)
            label.setProperty("role", "group_title")
            title.addWidget(label)
            title.addWidget(self._cross(_removal((*path, name), spec)))
            title.addStretch(1)
            grid.addWidget(head, 0, place)
            for line, block in enumerate(blocks, start=1):
                control = self._control(
                    inner.item, (*path, name, block), ("candidates", "weight"), narrow=True
                )
                grid.addWidget(control, line, place)
            grid.addWidget(self._total((*path, name)), last, place)
        if names:
            label = QLabel(tr("guided.total", self.language))
            label.setProperty("role", "total")
            grid.addWidget(label, last, 0)
        column.addLayout(grid)
        column.addWidget(self._adder(spec, path, ("candidates",)))
        self.editors[path] = box
        return box

    # ------------------------------------------------------------------------ records
    def _records(self, spec: Field, path: FieldPath, keys: tuple[str, ...], row: _Row) -> QWidget:
        records = self._require().value(path)
        count = len(records) if isinstance(records, list) else 0
        entries = [(i, str(i + 1)) for i in range(count)]
        table = self._table(spec, path, keys, spec.fields, entries, row)
        if keys != ("flows",):
            return table
        # The plan's sums under its flows, before the run (22.12, B10).
        box, column = _column(spacing=6)
        column.addWidget(table)
        column.addWidget(self._total(path))
        return box

    def _table(
        self, spec: Field, path: FieldPath, keys: tuple[str, ...], fields: Sequence[Field],
        entries: Sequence[tuple[str | int, str]], row: _Row,
    ) -> QWidget:  # fmt: skip
        """Return a table: a line per entry, a column per setting; groups go under their line."""
        flat = [f for f in fields if f.kind in SCALARS or _pairs(f)]
        deep = [f for f in fields if f not in flat]
        box, column = _column(spacing=10)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(len(flat) + 2, 1)
        side_by_side = sum(_WIDTHS.get(f.kind, 84) for f in flat) <= _TABLE_WIDTH
        if side_by_side and entries:
            for place, child in enumerate(flat, start=1):
                head = self._head(child, (*path, child.key), (*keys, child.key))
                grid.addWidget(head, 0, place, Qt.AlignmentFlag.AlignBottom)
        for line, (key, text) in enumerate(entries):
            here = (*path, key)
            label = QLabel(text)
            label.setProperty("role", "caption" if isinstance(key, int) else "setting")
            problem = _problem()
            record = self._keep(
                _Row(here, keys, spec, self._section, label, row, problem, f"{row.title} {text}")
            )
            self.editors[here] = label
            controls = []
            for child in flat:
                below = (*keys, child.key)
                if child.kind is FieldKind.VARIANT:
                    controls.append(self._pair(child, (*here, child.key), below, record, problem))
                    continue
                control = self._control(child, (*here, child.key), below, small=True)
                cell = self._keep(
                    _Row((*here, child.key), below, child, self._section, control, record, problem,
                         self._name(below))
                )  # fmt: skip
                self._explain(control, cell)
                controls.append(control)
            cross = self._cross(_removal(here, spec))
            under, inside = _column(spacing=10)
            if side_by_side:
                first = 3 * line + 1
                grid.addWidget(label, first, 0)
                for place, control in enumerate(controls, start=1):
                    grid.addWidget(control, first, place)
                grid.addWidget(cross, first, len(flat) + 1)
                grid.addWidget(problem, first + 1, 1, 1, len(flat) + 2)
                grid.addWidget(under, first + 2, 1, 1, len(flat) + 2)
            else:
                heads = [self._head(c, (*here, c.key), (*keys, c.key)) for c in flat]
                column.addWidget(_record_card(label, cross, heads, controls, problem, under))
            for child in deep:
                self._field(child, (*here, child.key), (*keys, child.key), inside, record)
            show_when(under, bool(deep))
        column.addLayout(grid)
        if spec.kind is FieldKind.MAP:
            column.addWidget(self._adder(spec, path, keys))
        else:
            copied = self._is_leg(path) and bool(entries)
            add = QPushButton(tr("form.add_option" if copied else "form.add", self.language))
            add.clicked.connect(
                lambda: self._structure(lambda m: _add_record(m, path, spec, copied=copied))
            )
            column.addWidget(add, alignment=Qt.AlignmentFlag.AlignLeft)
            self.adders[path] = add
        self.editors[path] = box
        return box

    def _pair(
        self, spec: Field, path: FieldPath, keys: tuple[str, ...], record: _Row, problem: QLabel
    ) -> QWidget:
        """Return a variant with one value at most as one cell: the value, then how it is given.

        Changing how an option's strike, expiry or volatility is given keeps the option: the
        value is written again in the new way (:func:`qrlab.experiments.option_builder.converted`).
        """
        choice = selector_field(spec)
        value = self._require().value(path)
        option = str(value.get(choice.key, "")) if isinstance(value, dict) else ""
        box = QWidget()
        line = QHBoxLayout(box)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(4)
        row = self._keep(
            _Row(path, keys, spec, self._section, box, record, problem, self._name(keys))
        )
        for child in spec.variants.get(option, ()):
            here, below = (*path, child.key), (*keys, child.key)
            control = self._control(child, here, below, small=True)
            cell = self._keep(
                _Row(here, below, child, self._section, control, row, problem, self._name(below))
            )
            self._explain(control, cell)
            line.addWidget(control)
        names = shown_choices((*keys, choice.key), choice, self.language)
        how = Choice(names, option, blank=self._blank(keys))
        how.setAccessibleName(self._name((*keys, choice.key)))
        how.fit()
        how.currentIndexChanged.connect(
            lambda _i: self._structure(lambda m: self._give(m, path, spec, how.value()))
        )
        self._explain(how, row)
        line.addWidget(how)
        self.editors[path] = box
        self.editors[(*path, choice.key)] = how
        return box

    def _give(self, model: FormModel, path: FieldPath, spec: Field, how: str) -> None:
        """Choose how a cell's value is given, keeping an option as it is where that can be."""
        if not how and not spec.required:
            model.include(path, spec, on=False)
            return
        same = None
        if how and self._is_leg(path[:-2]):
            parameters = self._parameters(model)
            same = converted(parameters, int(path[-2]), str(path[-1]), how)
        if same is None:
            model.choose(path, spec, how)
        else:
            model.put(path, same)

    def _is_leg(self, path: FieldPath) -> bool:
        return path == _LEGS and self._require().kind.name == OPTIONS

    def _blank(self, keys: tuple[str, ...]) -> str:
        """Return what a setting left out is called."""
        text = _BLANKS.get(keys) if self._require().kind.name == OPTIONS else None
        return tr(text or "form.not_set", self.language)

    def _head(self, spec: Field, path: FieldPath, keys: tuple[str, ...]) -> QLabel:
        """Return the title over a setting of a table: its name and unit."""
        unit = unit_text(keys, spec, self.language, self._currency(), self._period())
        name = self._name(keys)
        head = QLabel(f"{name} ({unit})" if unit else name)
        head.setWordWrap(True)
        head.setProperty("role", "column_head")
        head.setToolTip(self._tip(spec, path))
        return head

    # ------------------------------------------------------------------------ matrix
    def _matrix(self, path: FieldPath) -> QWidget:
        """Return a square table; its lines are the assets or blocks it is about."""
        value = self._require().value(path)
        matrix = value if isinstance(value, list) else []
        names = self._entries((*path[:-1], "assets")) or self._held()
        box, column = _column()
        if len(names) != len(matrix) or not names:
            column.addLayout(self._matrix_size(path, len(matrix), len(names)))
        grid = QGridLayout()
        grid.setSpacing(6)
        grid.setColumnStretch(len(matrix) + 1, 1)
        if len(names) != len(matrix):
            names = [str(i + 1) for i in range(len(matrix))]
        for place, name in enumerate(names, start=1):
            for where in ((0, place), (place, 0)):
                label = QLabel(self._label(name))
                label.setWordWrap(True)
                label.setProperty("role", "column_head")
                grid.addWidget(label, *where)
        boxes: dict[tuple[int, int], QLineEdit] = {}
        for r, cells in enumerate(matrix):
            for c, cell in enumerate(cells):
                edit = QLineEdit(number_text(cell, self.language))
                edit.setFixedWidth(64)
                edit.setEnabled(r != c or cell != 1)
                boxes[(r, c)] = edit
                self.editors[(*path, r, c)] = edit
                edit.textEdited.connect(lambda t, r=r, c=c: self._cell(path, r, c, t, boxes))
                grid.addWidget(edit, r + 1, c + 1)
        column.addLayout(grid)
        self.editors[path] = box
        return box

    def _matrix_size(self, path: FieldPath, size: int, wanted: int) -> QHBoxLayout:
        """Return the line that sets a matrix's size, or fits it to the assets there are."""
        line = QHBoxLayout()
        if wanted > size:  # a matrix too large is cut by hand: which line goes is the user's call
            fit = QPushButton(tr("form.fit_matrix", self.language, count=wanted))
            fit.clicked.connect(lambda: self._structure(lambda m: _fit_matrix(m, path, wanted)))
            line.addWidget(fit)
        else:
            spin = QSpinBox()
            spin.setRange(0, MAX_MATRIX)
            spin.setValue(size)
            spin.valueChanged.connect(lambda n: self._structure(lambda m: _fit_matrix(m, path, n)))
            line.addWidget(QLabel(tr("form.size", self.language)))
            line.addWidget(spin)
        line.addStretch(1)
        return line

    def _cell(
        self, path: FieldPath, row: int, column: int, text: str,
        boxes: Mapping[tuple[int, int], QLineEdit],
    ) -> None:  # fmt: skip
        """Set a correlation, and its twin on the other side of the diagonal."""
        plain = text.replace(",", ".")

        def change(model: FormModel) -> None:
            model.set_cell(path, row, column, plain)
            model.set_cell(path, column, row, plain)

        twin = boxes[(column, row)]
        if row != column:
            with QSignalBlocker(twin):
                twin.setText(text)
        self._change(change, (*path, row, column))

    # ------------------------------------------------------------------------ the files
    def _inputs(self, spec: Field, body: QVBoxLayout) -> None:
        """Add the data files: what each one is, what is in it, and its path on request."""
        model = self._require()
        given = [f for f in spec.fields if f.required or model.present(("inputs", f.key))]
        others = [f for f in spec.fields if f not in given]
        if not given and model.kind.name in BLOCK_KINDS:
            body.addWidget(_caption(tr("form.no_files", self.language)))
        for child in given + (others if self._all_inputs else []):
            self._input(child, body)
        if others:
            key = "form.fewer_files" if self._all_inputs else "form.more_files"
            self.more_files = QPushButton(tr(key, self.language, count=len(others)))
            self.more_files.setProperty("role", "flat")
            self.more_files.clicked.connect(self._toggle_files)
            body.addWidget(self.more_files, alignment=Qt.AlignmentFlag.AlignLeft)

    def _toggle_files(self) -> None:
        self._all_inputs = not self._all_inputs
        self.rebuild()

    def _input(self, spec: Field, body: QVBoxLayout) -> None:
        path = ("inputs", spec.key)
        name = input_name(spec.key, self.language)
        if spec.kind is not FieldKind.MAP:
            self._file(spec, path, name, body, None, None)
            return
        row = self._row(spec, path, path, body, None, title=name)  # one file per free key
        assert spec.item is not None  # a map has one
        box, column = _column()
        for key in self._entries(path):
            here = (*path, key)
            named = input_name(key, self.language) if spec.key in _SOURCE_FILES else key
            self._file(spec.item, here, named, column, row, self._cross(_removal(here, spec)))
        column.addWidget(self._adder(spec, path, path))
        self._put(row, box)

    def _file(
        self, spec: Field, path: FieldPath, name: str, body: QVBoxLayout, parent: _Row | None,
        cross: QWidget | None,
    ) -> None:  # fmt: skip
        """Add one file: its name, its facts, *Choose*, and its path behind a button."""
        lang = self.language
        line = self._row(spec, path, ("inputs", spec.key), body, parent, title=name)
        edit = QLineEdit(scalar_text(self._require().value(path)))
        edit.setAccessibleName(name)
        edit.setVisible(False)
        about = Elided(self._file_text(path))
        choose = QPushButton(tr("form.choose", lang))
        show = QPushButton(tr("form.path", lang))
        show.setProperty("role", "flat")
        show.setCheckable(True)
        show.toggled.connect(edit.setVisible)

        def typed(text: str) -> None:
            self._set_text(path, spec, text, entry=len(path) > 2)
            about.set_text(self._file_text(path))
            if path == ("inputs", "returns"):  # its columns are offered elsewhere on the page
                QTimer.singleShot(0, self, self._columns_changed)

        def pick() -> None:
            chosen = self.pick_file(name)
            if chosen is not None:
                config = self.config_path
                text = chosen.as_posix() if config is None else relative_path(chosen, config)
                edit.setText(text)
                typed(text)

        edit.textEdited.connect(typed)
        choose.clicked.connect(pick)
        box, column = _column(spacing=4)
        top = QHBoxLayout()
        top.addWidget(about, 1)
        top.addWidget(show)
        top.addWidget(choose)
        if cross is not None:
            top.addWidget(cross)
        column.addLayout(top)
        column.addWidget(edit)
        self.editors[path] = edit
        self._put(line, box)

    def _columns_changed(self) -> None:
        """Draw the page again when the returns file now has other columns."""
        if self.model is not None and self._columns() != self._columns_drawn:
            self.rebuild()

    def _file_text(self, path: FieldPath) -> str:
        """Say what is known of an input: its dates and columns, or when it was downloaded."""
        lang = self.language
        if not self._require().value(path):
            return tr("form.file_none", lang)
        facts = self._facts_of(path)
        if not facts.found:
            return tr("form.file_missing", lang, name=facts.name)
        if facts.downloaded is not None:
            return tr("form.file_stored", lang, day=date_text(facts.downloaded, lang))
        if facts.first is not None and facts.last is not None:
            return tr(
                "form.file_returns", lang, name=facts.name, count=len(facts.columns),
                first=date_text(facts.first, lang), last=date_text(facts.last, lang),
            )  # fmt: skip
        return facts.name

    def _facts_of(self, path: FieldPath) -> FileFacts:
        """Return a file's facts, read again only when the file or its format changed."""
        model = self._require()
        base = Path() if self.config_path is None else self.config_path.parent
        where = base / scalar_text(model.value(path))
        returns = path == ("inputs", "returns")
        layout = model.value(("parameters", "returns_format")) if returns else None
        try:
            stamp = where.stat().st_mtime
        except OSError:
            stamp = 0.0
        key = (str(where), stamp, repr(layout))
        if key not in self._files:
            self._files[key] = file_facts(where, layout)
        return self._files[key]

    def _columns(self) -> tuple[str, ...]:
        """Return the assets: the returns file's columns, or else the user's own series.

        Without a returns file the returns are built from the own series' price files (design
        note 22.5), so the weights are theirs.
        """
        if not self._require().value(("inputs", "returns")):
            return tuple(self._entries(("parameters", "own_series")))
        return self._facts_of(("inputs", "returns")).columns

    # ------------------------------------------------------------------------ the stored data
    def _blocks_of(self) -> list[str]:
        value = self._require().value(("parameters", "blocks"))
        return [x for x in value if isinstance(x, str)] if isinstance(value, list) else []

    def _parameters(self, model: FormModel) -> Mapping[str, object]:
        parameters = model.value(("parameters",))
        return parameters if isinstance(parameters, dict) else {}

    def _stored(self, model: FormModel) -> StoredInputs | None:
        root = self.workspace()
        if not self.whole or root is None or model.kind.name not in BLOCK_KINDS:
            return None
        return workspace_inputs(model.kind.name, self._parameters(model), root)

    def _apply_data(self, model: FormModel) -> None:
        stored = self._stored(model)
        if stored is not None and not stored.problem and self.config_path is not None:
            apply_inputs(model, stored, self.config_path)

    def _show_data(self, model: FormModel) -> None:
        """Say which of the workspace's files the analysis can use, and what is missing."""
        lang = self.language
        stored = self._stored(model)
        self.use_data.setVisible(False)
        if stored is None:
            self.data.setText("")
            return
        lines = []
        if stored.problem:
            lines.append(tr("guided.data_problem", lang, problem=stored.problem))
        elif not stored.found and not stored.missing:
            lines.append(tr("guided.data_none", lang))
        else:
            if stored.found:
                lines.append(tr("guided.data_found", lang, count=len(stored.found)))
            if stored.missing:
                lines.append(tr("guided.data_missing", lang, datasets=", ".join(stored.missing)))
        self.data.setText("\n".join(lines))
        self.use_data.setVisible(bool(stored.found) and self.config_path is not None)

    # ------------------------------------------------------------------------ changes
    def _require(self) -> FormModel:
        assert self.model is not None  # widgets exist only while a model is shown
        return self.model

    def _remember(self, path: FieldPath | None) -> None:
        """Keep the config as it is before a change; letters typed in one box count as one."""
        if self._past and path is not None and self._past[-1][0] == path:
            return
        self._past.append((path, self._require().to_config()))
        del self._past[:-_UNDO]

    def undo(self) -> None:
        """Go back to the config before the last change."""
        if self._past:
            _, config = self._past.pop()
            self._require().restore(config)
            self._redraw()

    def _set_text(self, path: FieldPath, spec: Field, text: str, *, entry: bool) -> None:
        def change(model: FormModel) -> None:
            model.set_text(path, spec, text, entry=entry)
            if path in _DATA_KEYS:  # the currency and *real* decide the data files too
                self._apply_data(model)

        before = self._require().to_config().get("inputs") if path in _DATA_KEYS else None
        self._change(change, path)
        reshaped = path[0] == "parameters" and path[1:] in _RESHAPES
        if reshaped or (path in _DATA_KEYS and self._require().value(("inputs",)) != before):
            QTimer.singleShot(0, self, self.rebuild)

    def _change(self, change: Callable[[FormModel], None], path: FieldPath) -> None:
        """Apply a change of a value: the page keeps its shape."""
        self._remember(path)
        change(self._require())
        self._refresh()
        self.on_change()

    def _structure(self, change: Callable[[FormModel], None]) -> None:
        """Apply a change of the page's shape, draw it again and report it."""
        self._remember(None)
        change(self._require())
        self._redraw()

    def _redraw(self) -> None:
        self.rebuild()
        self.on_change()

    def _reset(self, path: FieldPath) -> None:
        """Put back the example's value of a setting; one the example has not leaves."""
        if self.example is not None:
            value = self.example.value(path)
            self._structure(lambda m: m.put(path, value))

    # ------------------------------------------------------------------------ presets
    def _fill_presets(self) -> None:
        """List what the menu can do: save the settings, or use some saved before."""
        menu, lang = self.preset_menu, self.language
        menu.clear()
        root = self.workspace()
        if self.model is None or root is None:
            menu.addAction(tr("preset.none", lang)).setEnabled(False)
            return
        menu.addAction(tr("preset.save", lang)).triggered.connect(lambda: self.save_preset())
        menu.addSeparator()
        names = list_presets(root, self.model.kind.name)
        if not names:
            menu.addAction(tr("preset.none", lang)).setEnabled(False)
        for name in names:
            action = menu.addAction(tr("preset.use", lang, name=name))
            action.triggered.connect(lambda _=False, n=name: self.use_preset(n))

    def save_preset(self) -> None:
        """Ask for a name and save the page's settings under it."""
        root = self.workspace()
        name = self.ask_text(tr("preset.ask", self.language))
        if root is None or name is None:
            return
        model = self._require()
        try:
            path = preset_path(root, model.kind.name, name)
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            self._fit_panel()
            return
        if path.exists() and not self.confirm(tr("preset.replace", self.language, name=path.stem)):
            return
        save_preset(path, model)
        self.message.setText(tr("preset.saved", self.language, name=path.stem))
        self._fit_panel()

    def use_preset(self, name: str) -> None:
        """Make the page's settings a preset's; *Undo* brings the others back."""
        root, model = self.workspace(), self._require()
        assert root is not None  # a preset is listed only in a workspace
        before = model.to_config()
        try:
            apply_preset(preset_path(root, model.kind.name, name), model)
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            self._fit_panel()
            return
        self._apply_data(model)
        self._past.append((None, before))
        self._redraw()

    # ------------------------------------------------------------------------ what is shown
    def _refresh(self) -> None:
        """Say what is wrong, what changed, the totals, the summaries and what will run."""
        model = self.model
        self.undo_button.setEnabled(bool(self._past))
        if model is None:
            self._idle()
            return
        self.show_error(model.check())
        for path, label in self.totals.items():
            self._show_total(path, label)
        changed = self._changed_rows()
        for row in self.rows:
            if row.reset is not None:
                row.reset.setVisible(row in changed)
            if row.name is not None:
                _mark(row.name, "changed", on=row in changed)
        left = self._from_example()
        self.left.setText(tr("form.example_left", self.language, count=left) if left else "")
        for section, fold in self.folds.items():
            fold.summary.set_text(self._summary(section))
            count = sum(r.section == section and r.parent is None for r in changed)
            fold.set_changed(count, tr("form.changed", self.language, count=count))
        self._show_facts(model)
        self._show_data(model)
        self._fit_panel()
        if self.options is not None and self.options.isVisibleTo(self):
            self.options.show_parameters(self._parameters(model), ready=self.marked is None)

    def _fit_panel(self) -> None:
        """Hide the panel's lines that have nothing to say."""
        for label in (
            self.message, self.state, self.data, self.about_title, self.about_key, self.left,
        ):  # fmt: skip
            label.setVisible(bool(label.text()))
        self.run_card.setVisible(self.facts.count() > 0 or bool(self.data.text()))

    def _idle(self) -> None:
        """Empty the panel: no config is open."""
        self._clear_facts()
        for label in (
            self.message, self.state, self.data, self.found, self.about_title, self.about_key,
            self.left,
        ):  # fmt: skip
            label.setText("")
        self.about.setText(tr("form.about_empty", self.language))
        self.go_button.setVisible(False)
        self.use_data.setVisible(False)
        self.undo_button.setEnabled(False)
        self._fit_panel()

    def _from_example(self) -> int:
        """Count the top settings of another config that still have the example's value."""
        example, model = self.example, self._require()
        if example is None or example.kind.name != model.kind.name or self._is_example:
            return 0
        rows = [r for r in self.rows if r.parent is None and r.path[0] == "parameters"]
        return sum(
            model.present(r.path) and model.value(r.path) == example.value(r.path) for r in rows
        )

    @property
    def _is_example(self) -> bool:
        return self.config_path is not None and self.config_path.name.startswith("example_")

    def _changed_rows(self) -> list[_Row]:
        """Return the lines whose value is not the example's (the name and results never count)."""
        example, model = self.example, self._require()
        if example is None or example.kind.name != model.kind.name:
            return []
        return [
            r for r in self.rows
            if r.path[0] == "parameters" and r.reset is not None
            and model.value(r.path) != example.value(r.path)
        ]  # fmt: skip

    def _show_total(self, path: FieldPath, label: QLabel) -> None:
        if path[1:] == ("flows",):
            label.setText(self._flow_text(path))
            return
        total = weight_sum(self._require(), path)
        if total is None:
            label.setText("")
            return
        off = abs(total - 1.0) >= 1e-9
        shown = format_value(total, Unit.PERCENT, self.language)
        if len(path) == 3 and path[1] == "candidates":  # under its column: the number alone
            label.setText(shown)
        else:
            label.setText(tr("guided.sum_off" if off else "guided.sum", self.language, total=shown))
        _mark(label, "state", on="off" if off else "")

    def _flow_text(self, path: FieldPath) -> str:
        """Return the flows' sums: paid in and taken out, with their payments and unit."""
        sums = flow_totals(self._require().value(path))
        if sums is None or not (sums[2] or sums[3]):
            return ""
        paid, taken, payments_in, payments_out = sums
        lang, currency = self.language, self._currency()
        unit = tr(f"form.flow_unit.{self._period() or 'periods'}", lang)

        def money(value: float) -> str:
            return f"{format_value(value, Unit.MONEY, lang)} {currency}".strip()

        parts = []
        if payments_in:
            parts.append(tr("form.flows_in", lang, total=money(paid), count=payments_in,
                            unit=unit))  # fmt: skip
        if payments_out:
            parts.append(tr("form.flows_out", lang, total=money(taken), count=payments_out,
                            unit=unit))  # fmt: skip
        return " \N{MIDDLE DOT} ".join(parts) + " " + tr("form.flows_as_typed", lang)

    def _summary(self, section: str) -> str:
        """Sum a section up in one line: its first settings and their values."""
        parts: list[str] = []
        for row in self.rows:
            inside = row.parent is not None and row.parent.spec.kind not in (
                FieldKind.TABLE, FieldKind.VARIANT,
            )  # fmt: skip
            if row.section != section or inside or len(parts) == _SUMMED:
                continue
            if row.path[0] == "inputs":
                text = "" if row.spec.kind is FieldKind.MAP else self._file_text(row.path)
            else:
                value = self._require().value(row.path)
                text = value_summary(row.keys, row.spec, value, self.language)
            if text:
                parts.append(f"{row.title}: {text}")
        return "  \N{MIDDLE DOT}  ".join(parts)

    def _clear_facts(self) -> None:
        while (item := self.facts.takeAt(0)) is not None:
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()

    def _show_facts(self, model: FormModel) -> None:
        """Say what will run: the library's lines for what is typed."""
        self._clear_facts()
        if not self.whole:
            return
        files = {}
        if model.value(("inputs", "returns")):
            files["returns"] = self._facts_of(("inputs", "returns"))
        told = run_facts(model.kind.name, self._parameters(model), files)
        for line, fact in enumerate(told):
            name = QLabel(fact.label(self.language))
            name.setWordWrap(True)
            name.setProperty("role", "warning_text" if fact.warning else "fact")
            value = QLabel(fact.value(self.language))
            value.setWordWrap(True)
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            value.setProperty("role", "warning_text" if fact.warning else "fact_value")
            for place, (label, width) in enumerate(((name, _FACT_NAME), (value, _FACT_VALUE))):
                self.facts.addWidget(label, line, place)
                label.ensurePolished()
                label.setFixedWidth(width)
                label.setFixedHeight(label.heightForWidth(width))  # a grid cuts wrapped text

    def show_error(self, message: str | None) -> None:
        """Say what is wrong next to its setting and in the panel; ``None`` when all is right."""
        if self.marked is not None:
            self.marked.problem.setVisible(False)
            _mark(self._marked_editor, "formError", on=False)
            self.marked = None
        ready = message is None
        self.state.setText(tr("form.ready" if ready else "form.not_ready", self.language))
        _mark(self.state, "role", on="good" if ready else "error")
        self.go_button.setVisible(False)
        if message is None:
            self.message.setText("")
            return
        model = self._require()
        tops: list[FieldPath] = [(f.key,) for f in model.fields]
        target = error_target(message, [*tops, *(r.path for r in self.rows), *self.editors])
        if target is None:
            self.message.setText(message)
            return
        section = next(f for f in model.fields if f.key == target[0])
        text = problem_text(message, model.kind.name, target, section, self.language)
        row = self._row_at(target)
        if row is not None and "missing keys" not in message:  # that names what is missing
            self.message.setText(f"{row.title}: {text}")
        else:
            self.message.setText(text[:1].upper() + text[1:])
        if row is not None:
            self.marked = row
            row.problem.setText(text)
            row.problem.setVisible(True)
            self._marked_editor = self.editors.get(target, self.editors.get(row.path, row.widget))
            _mark(self._marked_editor, "formError", on=True)
            self.go_button.setVisible(True)

    def _row_at(self, path: FieldPath) -> _Row | None:
        """Return the line of a setting, or of the closest one around it."""
        while path:
            row = next((r for r in self.rows if r.path == path), None)
            if row is not None:
                return row
            path = path[:-1]
        return None

    def _say(self, path: FieldPath, text: str) -> None:
        """Write a message next to a setting, without marking its value as wrong."""
        row = self._row_at(path)
        self.message.setText(text)
        self._fit_panel()
        if row is not None:
            row.problem.setText(text)
            row.problem.setVisible(True)

    def _go(self) -> None:
        """Show the setting that is wrong."""
        if self.marked is not None:
            self.reveal(self.marked)

    def reveal(self, row: _Row) -> None:
        """Open a setting's section and bring it in sight."""
        self.search.clear()
        self.changed_only.setChecked(False)
        self.folds[row.section].set_open(True)
        self._opened[row.section] = True
        self.explain(row)
        self.editors.get(row.path, row.widget).setFocus()
        QTimer.singleShot(0, self, lambda: self._show_row(row))

    def _show_row(self, row: _Row) -> None:
        if row in self.rows:  # not drawn again meanwhile
            self.area.ensureWidgetVisible(row.widget, 0, 60)

    # ------------------------------------------------------------------------ search
    def _open_all(self) -> None:
        """Open every section, or close them all when they are all open."""
        opening = not all(fold.opened for fold in self.folds.values())
        for section, fold in self.folds.items():
            fold.set_open(opening)
            self._opened[section] = opening
        key = "form.close_all" if opening else "form.open_all"
        self.fold_button.setText(tr(key, self.language))

    def _filter(self) -> None:
        """Show only the settings searched for, or only the changed ones; all without either."""
        text, changed_only = self.search.text().strip(), self.changed_only.isChecked()
        self.found.setText("")
        if self.model is None:
            return
        if not text and not changed_only:
            for row in self.rows:
                row.widget.setVisible(True)
            for section, fold in self.folds.items():
                fold.setVisible(True)
                fold.set_open(self._opened.get(section, False))
            return
        wanted = self._changed_rows() if changed_only else list(self.rows)
        if text:
            paths = [fact.path for fact in find_settings(self.settings, text)]
            paths += self._files_named(text)
            self.found.setText(tr("form.found", self.language, count=len(set(paths))))
            found = self._rows_of(paths)
            wanted = [r for r in wanted if r in found]
        groups = (FieldKind.TABLE, FieldKind.VARIANT)
        shown: set[_Row] = set()
        for row in wanted:
            # A changed group is shown through the settings changed inside it, not whole.
            shown |= {row} if changed_only and row.spec.kind in groups else _with_inside(row)
            parent = row.parent
            while parent is not None:
                shown.add(parent)
                parent = parent.parent
        for row in self.rows:
            row.widget.setVisible(row in shown)
        for section, fold in self.folds.items():
            has = any(r in shown for r in self.rows if r.section == section)
            fold.setVisible(has)
            fold.set_open(has)

    def _files_named(self, text: str) -> list[tuple[str, ...]]:
        """Return the data files whose name answers the search."""
        words = text.casefold().split()
        return [
            ("inputs", str(r.path[1])) for r in self.rows
            if r.path[0] == "inputs" and all(w in r.title.casefold() for w in words)
        ]  # fmt: skip

    def _rows_of(self, paths: Iterable[tuple[str, ...]]) -> set[_Row]:
        """Return the lines of some settings; one not drawn yet gives the closest around it."""
        found: set[_Row] = set()
        for path in paths:
            keys = path
            while keys:
                here = [r for r in self.rows if r.keys == keys and r.reset is not None]
                if here:
                    found.update(here)
                    break
                keys = keys[:-1]
        return found


# ---------------------------------------------------------------------------- small helpers
class _Chooser:
    """Buttons or a drop-down list, with one way to hear the user's choice."""

    def __init__(self, widget: Segments | Choice) -> None:
        self.widget = widget

    def told(self, listen: Callable[[str], None]) -> None:
        """Call ``listen`` with the value at every choice."""
        widget = self.widget
        if isinstance(widget, Segments):
            widget.changed.connect(lambda: listen(widget.value()))
        else:
            widget.currentIndexChanged.connect(lambda _i: listen(widget.value()))


def _is_blocks(spec: Field) -> bool:
    """Whether a list holds building blocks from the catalogue."""
    return spec.item is not None and bool(spec.item.choices) and spec.item.choices[0] in _CATALOGUE


def _plain(fields: Sequence[Field]) -> bool:
    """Whether a table's settings fit on one line: a few single values."""
    return len(fields) <= 5 and all(f.kind in SCALARS for f in fields)


def _pairs(spec: Field) -> bool:
    """Whether a variant fits in a cell: whatever is chosen, one single value at most."""
    return spec.kind is FieldKind.VARIANT and all(
        len(fields) <= 1 and all(f.kind in SCALARS for f in fields)
        for fields in spec.variants.values()
    )


def _add_record(model: FormModel, path: FieldPath, spec: Field, *, copied: bool) -> None:
    """Add a line to a table: an empty one, or the last one again to be changed."""
    model.add_item(path, spec)
    records = model.value(path)
    if copied and isinstance(records, list):
        model.put((*path, len(records) - 1), records[-2])


def _whole(value: float | None, *, above: bool = False) -> int | None:
    """Return the first whole number a bound allows (``above``: the bound itself is not)."""
    return None if value is None else int(value) + (1 if above else 0)


def _first_sentence(text: str) -> str:
    """Return a help text up to the end of its first sentence; "e.g." does not end one."""
    return re.split(r"(?<=\.)(?<!e\.g\.) ", text, maxsplit=1)[0]


def _caption(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setProperty("role", "caption")
    return label


def _problem() -> QLabel:
    """Return the hidden label that will say what is wrong with a setting."""
    label = QLabel("")
    label.setWordWrap(True)
    label.setProperty("role", "error")
    label.setVisible(False)
    return label


def _column(*, spacing: int = 6) -> tuple[QWidget, QVBoxLayout]:
    """Return a widget that stacks what it holds, without margins."""
    box = QWidget()
    column = QVBoxLayout(box)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(spacing)
    return box, column


def _record_card(
    label: QLabel, cross: QWidget, heads: Sequence[QLabel], controls: Sequence[QWidget],
    problem: QLabel, under: QWidget,
) -> QFrame:  # fmt: skip
    """Return one line of a wide table as a card: its settings side by side, going to new lines."""
    card = QFrame()
    card.setProperty("role", "record")
    layout = QGridLayout(card)
    layout.setContentsMargins(10, 8, 6, 8)
    layout.setColumnStretch(1, 1)
    top = Qt.AlignmentFlag.AlignTop
    layout.addWidget(label, 0, 0, top)
    holder, flow = flowing(spacing=10)
    for head, control in zip(heads, controls, strict=True):
        cell, inside = _column(spacing=2)
        head.setWordWrap(False)
        inside.addWidget(head)
        inside.addWidget(control)
        flow.addWidget(cell)
    layout.addWidget(holder, 0, 1)
    layout.addWidget(cross, 0, 2, top)
    layout.addWidget(problem, 1, 1)
    layout.addWidget(under, 2, 1)
    return card


def _card(title: str) -> tuple[QFrame, QVBoxLayout]:
    """Return a titled card of the side panel, and where its content goes."""
    card = QFrame()
    card.setProperty("role", "card")
    card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(12, 10, 12, 12)
    head = QLabel(title)
    head.setProperty("role", "card_head")
    layout.addWidget(head)
    return card, layout


def _mark(widget: QWidget, name: str, *, on: object) -> None:
    """Set a property the style sheet reads, and draw the widget again if it changed."""
    if widget.property(name) == on:
        return
    widget.setProperty(name, on)
    for each in (widget, *widget.findChildren(QWidget)):  # the boxes inside follow its colour
        each.style().unpolish(each)
        each.style().polish(each)


def _with_inside(row: _Row) -> set[_Row]:
    """Return a line and every line inside it."""
    return {row}.union(*(_with_inside(child) for child in row.children))


def _set_list(model: FormModel, path: FieldPath, spec: Field, values: Sequence[str]) -> None:
    """Make a list the values chosen; an optional list left empty leaves the config."""
    assert spec.item is not None  # a list has one
    if not values and not spec.required:
        model.remove(path)
        return
    model.put(path, [])
    for index, value in enumerate(values):
        model.add_item(path, spec)
        model.set_text((*path, index), spec.item, value, entry=True)


def _removal(path: FieldPath, spec: Field) -> Callable[[FormModel], None]:
    """Return the change that removes ``path``; made by a function so a loop's values stay."""
    return lambda model: remove_entry(model, path, spec)


def _fit_matrix(model: FormModel, path: FieldPath, size: int) -> None:
    """Give a matrix ``size`` lines, with ones on the new places of the diagonal."""
    model.resize(path, size)
    for place in range(size):
        if model.value((*path, place, place)) == "":
            model.set_cell(path, place, place, "1")
