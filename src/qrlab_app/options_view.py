"""The live panel over an options strategy's settings (design note 22.10c).

Ready shapes to start from, the chart of the result at every price, the figures that matter and
the *what if* table, all of the config being written. Nothing is computed here: the tables come
from :func:`qrlab.experiments.option_builder.preview`, the run's own functions, and the panel
draws them.

A strategy valued by a formula is redrawn :data:`DEBOUNCE_MS` after the last letter typed. One
valued by a tree, a grid or Heston's model waits for *Work it out* and is computed on a worker
thread, so the window never stops; meanwhile a line says that the figures are of before.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

import pandas as pd
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QPalette, QResizeEvent
from PySide6.QtWidgets import (
    QApplication,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.labels import Unit, column_label, format_value
from qrlab.experiments.option_builder import (
    KIND,
    Preview,
    Refusal,
    is_instant,
    preview,
    reason,
    reversed_legs,
    shape_legs,
    shapes_for,
)
from qrlab_app.controls import Choice, IntegerBox, Segments, TextBox, flowing
from qrlab_app.guided import parse_percent
from qrlab_app.strings import tr
from qrlab_app.theme import current_font_family, current_palette

if TYPE_CHECKING:  # Matplotlib is imported with the first chart: it is slow (22.13)
    from matplotlib.backend_bases import MouseEvent
    from matplotlib.lines import Line2D

__all__ = ["DEBOUNCE_MS", "OptionsPanel", "PayoffChart", "break_even_text", "money"]

DEBOUNCE_MS = 200
"""How long the panel waits after a change before it draws a strategy again."""
_POLL_MS = 60
_GAIN, _LOSS, _TODAY = "#009E73", "#D55E00", "#0072B2"  # Okabe-Ito: told apart by everyone
_VIEWS = ("profit", "delta", "gamma", "vega_per_point", "theta_per_day", "volatility", "time")
_TABLES = {"volatility": "what_if_volatility", "time": "what_if_time"}
_GREEKS = ("delta", "gamma", "vega_per_point", "theta_per_day")
_TICKS = 9  # points
_CELL_WIDTH, _CELL_HEIGHT = 100, 27  # pixels of the what-if table
_DEEPEST = 120  # of 255: the colour of the largest result in the what-if table

Submit = Callable[[Callable[[], Preview]], "Future[Preview]"]
"""Start a computation and return its future."""


def money(value: float, language: str, currency: str = "") -> str:
    """Return an amount; a side without a limit says so."""
    if math.isinf(value):
        return tr("options.no_limit", language)
    return f"{format_value(value, Unit.MONEY, language)} {currency}".strip()


def break_even_text(found: Preview, basis: str, language: str) -> str:
    """Return the prices at which the result is zero, with a stretch written as two prices."""
    rows = found.break_evens[found.break_evens["basis"] == basis]
    parts = []
    for spot, until in zip(rows["spot"], rows["until"], strict=True):
        text = money(float(spot), language)
        parts.append(text if math.isnan(until) else f"{text}\N{EN DASH}{money(until, language)}")
    return " · ".join(parts) or tr("options.none", language)


def _label(table: str, column: str, language: str) -> str:
    label = column_label(KIND, table, column)
    assert label is not None  # a test holds every column of the run to a label
    return label.it if language == "it" else label.en


class PayoffChart(QWidget):
    """The result, or a Greek, at every price; the line under it follows the cursor."""

    def __init__(self, language: str) -> None:
        """Build an empty chart."""
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        super().__init__()
        self.language = language
        app = QApplication.instance()
        self.colours = current_palette(app)  # type: ignore[arg-type]
        self.family = current_font_family(app)  # type: ignore[arg-type]
        self.figure = Figure(figsize=(5, 2.6), layout="constrained")
        self.figure.set_facecolor(self.colours.window)
        self.axes = self.figure.add_subplot()
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setPalette(QPalette(QColor(self.colours.window)))
        self.canvas.setMinimumHeight(170)
        self.readout = QLabel("")
        self.readout.setProperty("role", "caption")
        self.lines: dict[str, Line2D] = {}
        self.marker: Line2D | None = None
        self.frame = pd.DataFrame()
        self.canvas.mpl_connect("motion_notify_event", self._moved)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.readout)

    def show_strategy(self, found: Preview, view: str) -> None:
        """Draw the ``view`` of a strategy: ``profit`` or one of its Greeks."""
        axes, p, lang = self.axes, self.colours, self.language
        axes.clear()
        axes.set_facecolor(p.window)
        self.lines = {}
        columns = [view] if view in _GREEKS else [
            c for c in ("profit_at_horizon", "net_profit_at_horizon", "profit_today")
            if c in found.profile.columns
        ]  # fmt: skip
        self.frame = found.profile[columns]
        spots = self.frame.index.to_numpy(dtype=float)
        looks = {
            "profit_at_horizon": (p.text, 2.0, "-"),
            "net_profit_at_horizon": (p.text_secondary, 1.2, ":"),
        }
        for column in columns:
            colour, width, style = looks.get(
                column, (_TODAY, 1.6, "--" if len(columns) > 1 else "-")
            )
            name = (
                _label("profile", column, lang)
                if view in _GREEKS
                else (tr(f"options.line.{column}", lang))
            )
            (line,) = axes.plot(spots, self.frame[column], color=colour, linewidth=width,
                                linestyle=style, label=name)  # fmt: skip
            self.lines[column] = line
        if view == "profit":
            ends = self.frame["profit_at_horizon"].to_numpy(dtype=float)
            for where, colour in ((ends >= 0.0, _GAIN), (ends <= 0.0, _LOSS)):
                axes.fill_between(spots, ends, 0.0, where=where, interpolate=True, color=colour,
                                  alpha=0.22, linewidth=0)  # fmt: skip
            evens = found.break_evens[found.break_evens["basis"] == "before_fees"]["spot"]
            inside = [x for x in evens if spots[0] <= x <= spots[-1]]
            axes.plot(inside, [0.0] * len(inside), linestyle="none", marker="o", markersize=6,
                      markerfacecolor=p.surface, markeredgecolor=p.text, zorder=4)  # fmt: skip
        axes.axhline(0.0, color=p.text_muted, linewidth=0.9)
        axes.axvline(found.spot, color=p.text_muted, linewidth=1.0, linestyle=":")
        price = tr("options.price_today", lang, price=money(found.spot, lang))
        axes.text(found.spot, 0.98, f" {price}",
                  transform=axes.get_xaxis_transform(), va="top", color=p.text_secondary,
                  fontsize=_TICKS, family=self.family)  # fmt: skip
        self.marker = axes.axvline(found.spot, color=p.text_muted, linewidth=0.8, visible=False)
        self._dress(list(self.lines.values()))
        self.readout.setText("")
        self.canvas.draw_idle()

    def _dress(self, shown: list[Line2D]) -> None:
        from matplotlib.ticker import FuncFormatter, MaxNLocator

        axes, p = self.axes, self.colours
        font = {} if self.family is None else {"labelfontfamily": self.family}
        axes.tick_params(colors=p.text_secondary, labelsize=_TICKS, length=0, **font)  # type: ignore[arg-type]
        axes.margins(x=0.0)
        axes.grid(axis="y", alpha=0.15, color=p.text)
        for side in ("top", "right", "left"):
            axes.spines[side].set_visible(False)
        axes.spines["bottom"].set_color(p.border)
        for axis in (axes.xaxis, axes.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=6))
            axis.set_major_formatter(
                FuncFormatter(lambda v, _: format_value(float(v), Unit.NUMBER, self.language))
            )
        prop = {"size": _TICKS} | ({} if self.family is None else {"family": self.family})
        for old in list(self.figure.legends):
            old.remove()
        legend = self.figure.legend(handles=shown, loc="outside upper left", prop=prop,
                                    ncols=len(shown), frameon=False)  # fmt: skip
        for text in legend.get_texts():
            text.set_color(p.text)

    def point_at(self, spot: float) -> None:
        """Show the values at the price drawn nearest ``spot``."""
        if self.marker is None:
            return
        spots = [float(x) for x in self.frame.index]
        place = min(range(len(spots)), key=lambda i: abs(spots[i] - spot))
        at = spots[place]
        self.marker.set_xdata([at, at])
        self.marker.set_visible(True)
        lang = self.language
        parts = [tr("options.at_price", lang, price=money(at, lang))]
        for column in self.frame.columns:
            value = float(self.frame[column].iloc[place])
            text = (
                format_value(value, Unit.NUMBER, lang) if column in _GREEKS else money(value, lang)
            )
            parts.append(f"{self.lines[column].get_label()}: {text}")
        self.readout.setText("  ·  ".join(parts))
        self.canvas.draw_idle()

    def _moved(self, event: MouseEvent) -> None:
        if event.inaxes is self.axes and event.xdata is not None:
            self.point_at(float(event.xdata))


class OptionsPanel(QWidget):
    """Ready shapes, the live chart and the what-if table of a strategy.

    Its :attr:`figures` are a widget of their own: the page puts them in its side panel.
    """

    def __init__(
        self,
        language: str,
        on_legs: Callable[[list[object], object], None],
        *,
        submit: Submit | None = None,
    ) -> None:
        """Build the panel; ``on_legs`` writes new legs and units held in the config."""
        super().__init__()
        self.language = language
        self.on_legs = on_legs
        self._pool: ThreadPoolExecutor | None = None
        self.submit = submit if submit is not None else self._start
        self.future: Future[Preview] | None = None
        self.parameters: dict[str, object] = {}
        self._asked: dict[str, object] = {}  # what the running computation is about
        self.ready = False
        self.found: Preview | None = None
        self.view = "profit"
        self._build_shapes()
        self._build_figures()
        self.views = Segments([(v, tr(f"options.view.{v}", language)) for v in _VIEWS], ["profit"])
        self.views.changed.connect(self._view_changed)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.compute = QPushButton(tr("options.compute", language))
        self.compute.setProperty("role", "primary")
        self.compute.clicked.connect(self.start)
        self.chart = PayoffChart(language)
        self.table = QTableWidget(0, 0)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.horizontalHeader().setMinimumSectionSize(_CELL_WIDTH)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setMinimumSectionSize(_CELL_HEIGHT)
        self.table.verticalHeader().setDefaultSectionSize(_CELL_HEIGHT)
        self.pictures = QStackedWidget()
        self.pictures.addWidget(self.chart)
        self.pictures.addWidget(self.table)
        told = QHBoxLayout()
        told.addWidget(self.status, 1)
        told.addWidget(self.compute)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 6, 4)
        layout.setSpacing(6)
        layout.addWidget(self.shape_row)
        layout.addWidget(self.about)
        layout.addWidget(self.views)
        layout.addLayout(told)
        layout.addWidget(self.pictures, 1)
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(DEBOUNCE_MS)
        self.debounce.timeout.connect(self.draw_now)
        self.poller = QTimer(self)
        self.poller.setInterval(_POLL_MS)
        self.poller.timeout.connect(self.poll)
        self._tell()

    # ------------------------------------------------------------------------ building
    def _build_shapes(self) -> None:
        lang = self.language
        self.shape_row, flow = flowing(spacing=8)
        self.shape = Choice([], "", blank=tr("options.shape", lang))
        self.shape.setAccessibleName(tr("options.shape", lang))
        self.width_box = TextBox("10", "%", width=44)
        self.days_box = IntegerBox("90", "", least=1, most=None, language=lang)
        self.far_box = IntegerBox("180", "", least=2, most=None, language=lang)
        self.many_box = TextBox("1", "", width=44)
        self.fields: dict[str, QWidget] = {}
        flow.addWidget(self.shape)
        for key, box in (("width", self.width_box), ("days", self.days_box),
                         ("far", self.far_box), ("many", self.many_box)):  # fmt: skip
            holder = QWidget()
            line = QHBoxLayout(holder)
            line.setContentsMargins(0, 0, 0, 0)
            line.setSpacing(5)
            name = QLabel(tr(f"options.{key}", lang))
            name.setProperty("role", "unit")
            name.setToolTip(tr(f"options.{key}_tip", lang))
            box.edit.setAccessibleName(tr(f"options.{key}", lang))
            line.addWidget(name)
            line.addWidget(box)
            self.fields[key] = holder
            flow.addWidget(holder)
        self.apply_button = QPushButton(tr("options.apply", lang))
        self.apply_button.clicked.connect(self.apply_shape)
        self.reverse_button = QPushButton(tr("options.reverse", lang))
        self.reverse_button.setToolTip(tr("options.reverse_tip", lang))
        self.reverse_button.clicked.connect(self.reverse)
        flow.addWidget(self.apply_button)
        flow.addWidget(self.reverse_button)
        self.about = QLabel("")
        self.about.setProperty("role", "caption")
        self.about.setWordWrap(True)
        self._shapes: tuple[str, ...] = ()
        self.shape.currentIndexChanged.connect(lambda _i: self._shape_changed())
        self._shape_changed()

    def _build_figures(self) -> None:
        self.figures = QWidget()
        self.grid = QGridLayout(self.figures)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setVerticalSpacing(4)
        self.grid.setColumnStretch(1, 1)

    def _shape_changed(self) -> None:
        shape = next((s for s in shapes_for({}) if s.key == self.shape.value()), None)
        self.fields["width"].setVisible(shape is not None and shape.uses_width)
        self.fields["days"].setVisible(shape is not None)
        self.fields["far"].setVisible(shape is not None and shape.uses_far)
        self.fields["many"].setVisible(shape is not None)
        self.apply_button.setVisible(shape is not None)
        self.about.setText("" if shape is None else shape.about(self.language))
        self.about.setVisible(shape is not None)
        self._room()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Keep room for the lines the buttons take at this width."""
        super().resizeEvent(event)
        self._room()

    def _room(self) -> None:
        layout = self.layout()
        if layout is not None:  # none yet while the panel is being built
            self.setMinimumHeight(layout.minimumHeightForWidth(self.width()))

    def _offer(self, parameters: Mapping[str, object]) -> None:
        """Offer the shapes this config can hold."""
        shapes = shapes_for(parameters)
        if tuple(s.key for s in shapes) == self._shapes:
            return
        chosen = self.shape.value()
        self._shapes = tuple(s.key for s in shapes)
        self.shape.blockSignals(True)
        while self.shape.count() > 1:
            self.shape.removeItem(1)
        for shape in shapes:
            self.shape.addItem(shape.name(self.language), shape.key)
        self.shape.setCurrentIndex(max(self.shape.findData(chosen), 0))
        self.shape.blockSignals(False)
        self.shape.fit()
        self._shape_changed()

    # ------------------------------------------------------------------------ changing the legs
    def apply_shape(self) -> None:
        """Write the chosen shape in the config, in place of the legs there."""
        size = self.parameters.get("contract_size")
        width = parse_percent(self.width_box.edit.text())
        try:
            legs, held = shape_legs(
                self.shape.value(),
                width=width if isinstance(width, float) else math.nan,
                days=int(self.days_box.edit.text()),
                far_days=int(self.far_box.edit.text()),
                options=float(self.many_box.edit.text().replace(",", ".")),
                contract_size=float(size) if type(size) in (int, float) else 1.0,  # type: ignore[arg-type]
            )
        except (Refusal, ValueError):
            self._say(tr("options.bad_shape", self.language), "error")
            return
        self.on_legs(list(legs), int(held) if held.is_integer() else held)

    def reverse(self) -> None:
        """Buy what was sold and sell what was bought."""
        legs = self.parameters.get("legs")
        if isinstance(legs, list):
            self.on_legs(*reversed_legs(legs, self.parameters.get("units_held", 0)))

    # ------------------------------------------------------------------------ following the form
    def show_parameters(self, parameters: Mapping[str, object], *, ready: bool) -> None:
        """Follow the config; ``ready`` says that its settings are complete."""
        changed = ready != self.ready or dict(parameters) != self.parameters
        self.parameters, self.ready = copy.deepcopy(dict(parameters)), ready
        self._offer(parameters)
        if not changed:
            return
        self.debounce.stop()
        if ready and is_instant(parameters):
            self.debounce.start()
        self._tell()

    def draw_now(self) -> None:
        """Value the strategy here and draw it."""
        self.debounce.stop()
        try:
            found = preview(self.parameters)
        except Refusal as exc:
            self._refused(exc)
            return
        self._arrived(found)

    def start(self) -> None:
        """Value the strategy on the worker thread."""
        if self.future is None and self.ready:
            asked = copy.deepcopy(self.parameters)
            self._asked = asked
            self.future = self.submit(lambda: preview(asked))
            self._tell()
            self.poller.start()

    def _start(self, work: Callable[[], Preview]) -> Future[Preview]:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="options")
        return self._pool.submit(work)

    def poll(self) -> None:
        """Draw a computation that has finished, unless the config has moved on."""
        if self.future is None or not self.future.done():
            return
        future, self.future = self.future, None
        self.poller.stop()
        if self._asked != self.parameters:
            self._tell()
            return
        error = future.exception()
        if error is None:
            self._arrived(future.result())
        elif isinstance(error, Refusal):
            self._refused(error)
        else:
            raise error

    def _arrived(self, found: Preview) -> None:
        self.found = found
        self._draw()
        self._say("", "")
        self.compute.setVisible(False)
        self._fade(old=False)

    def _refused(self, error: Refusal) -> None:
        self._say(reason(str(error), self.language), "error")
        self.compute.setVisible(False)
        self._fade(old=True)

    def _tell(self) -> None:
        """Say why the figures are not (yet) of the config as it is."""
        lang = self.language
        slow = self.ready and not is_instant(self.parameters)
        self.compute.setVisible(slow)
        self.compute.setEnabled(self.future is None)
        self.reverse_button.setEnabled(bool(self.parameters.get("legs")))
        if not self.ready:
            self._say(tr("options.incomplete", lang), "caption")
        elif self.future is not None:
            self._say(tr("options.working", lang), "caption")
        elif slow:
            self._say(tr("options.press", lang), "caption")
        self._fade(old=not self.ready or slow)
        self._room()

    def _say(self, text: str, role: str) -> None:
        self.status.setText(text)
        self.status.setVisible(bool(text))
        self.status.setProperty("role", role)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def _fade(self, *, old: bool) -> None:
        """Grey the figures of a strategy that is no longer the one written."""
        self.pictures.setEnabled(not old)
        self.figures.setEnabled(not old)

    # ------------------------------------------------------------------------ drawing
    def _view_changed(self) -> None:
        self.view = self.views.value() or self.view
        self.views.buttons[self.view].setChecked(True)  # a click on the open view keeps it
        self._draw()

    def _draw(self) -> None:
        found = self.found
        if found is None:
            return
        if self.view in _TABLES:
            self._heat(getattr(found, _TABLES[self.view]), _TABLES[self.view])
            self.pictures.setCurrentWidget(self.table)
        else:
            self.chart.show_strategy(found, self.view)
            self.pictures.setCurrentWidget(self.chart)
        self._write_figures(found)

    def _write_figures(self, found: Preview) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            widget = None if item is None else item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        lang = self.language
        names = ["cost", "fees", "max_gain", "max_loss"]
        numbers = found.summary[names].astype(float).to_dict("index")
        gross, net = numbers["before_fees"], numbers["after_fees"]
        fees = net["fees"] > 0.0

        def amount(number: float, *, unsigned: bool = False) -> str:
            return money(abs(number) if unsigned else number, lang, found.currency)

        pays = gross["cost"] >= 0.0
        rows = [
            ("options.pay" if pays else "options.receive",
             amount(gross["cost"], unsigned=True),
             amount(net["cost"], unsigned=pays == (net["cost"] >= 0.0))),
            ("options.best", amount(gross["max_gain"]), amount(net["max_gain"])),
            ("options.worst", amount(gross["max_loss"]), amount(net["max_loss"])),
            ("options.break_even", break_even_text(found, "before_fees", lang),
             break_even_text(found, "after_fees", lang)),
        ]  # fmt: skip
        line = 0
        for name, before, after in rows:
            self._put(line, tr(name, lang), before)
            line += 1
            if fees and after != before:
                note = QLabel(tr("options.after_fees", lang, value=after))
                note.setProperty("role", "caption")
                note.setAlignment(Qt.AlignmentFlag.AlignRight)
                self.grid.addWidget(note, line, 0, 1, 2)
                line += 1
        total = found.legs.loc["total", list(_GREEKS)].to_dict()
        for greek in _GREEKS:
            value = format_value(float(total[greek]), Unit.NUMBER, lang)
            self._put(line, _label("legs", greek, lang), value)
            line += 1

    def _put(self, line: int, name: str, value: str) -> None:
        left, right = QLabel(name), QLabel(value)
        left.setProperty("role", "fact")
        right.setProperty("role", "fact_value")
        right.setAlignment(Qt.AlignmentFlag.AlignRight)
        right.setWordWrap(True)
        self.grid.addWidget(left, line, 0)
        self.grid.addWidget(right, line, 1)

    def _heat(self, frame: pd.DataFrame, name: str) -> None:
        """Write the what-if table: gains and losses coloured, deeper where they are larger."""
        lang = self.language
        columns = [c for c in frame.columns if c != "spot"]
        largest = float(frame[columns].abs().to_numpy().max()) or 1.0
        self.table.clear()
        self.table.setRowCount(len(frame))
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels([_label(name, c, lang) for c in columns])
        self.table.setVerticalHeaderLabels([
            f"{format_value(float(move), Unit.PERCENT, lang)}  ({money(float(spot), lang)})"
            for move, spot in zip(frame.index, frame["spot"], strict=True)
        ])  # fmt: skip
        values = frame[columns].to_numpy(dtype=float)
        for row in range(len(frame)):
            for place in range(len(columns)):
                value = values[row, place]
                item = QTableWidgetItem(money(value, lang))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                colour = QColor(_GAIN if value >= 0.0 else _LOSS)
                colour.setAlpha(round(_DEEPEST * abs(value) / largest))
                item.setBackground(QBrush(colour))
                self.table.setItem(row, place, item)
