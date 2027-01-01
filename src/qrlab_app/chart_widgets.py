"""Interactive charts of dated tables, on Matplotlib's Qt canvas (design note 12.3b).

Since 17.1c the x axis may also be numbers (an option's value across the spot): the same
toolbar, cursor and readout work on it.

The chart draws each numeric column of a dated table as it is written: nothing is computed.
A small toolbar (design 14.6b, R8; icons with their words as tooltips since 22.13) zooms, pans,
shows the whole chart again, saves an image and copies the data; a vertical line follows the
cursor and the readout below gives the nearest date's values in their unit and the app's
language. Tick boxes show or hide the lines (at most eight are shown at first). A main chart
also draws its bands, its reference lines and
its marked rows. The colours are the Okabe-Ito set, told apart with every common colour
blindness.

The chart is drawn the first time it is shown, so a result with many tables opens quickly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette, QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.labels import italian_date
from qrlab_app import preferences
from qrlab_app.charts import ChartModel
from qrlab_app.controls import show_when, small_button
from qrlab_app.preferences import CHART_HEIGHTS, COLOUR_SETS
from qrlab_app.strings import tr
from qrlab_app.theme import Palette, current_font_family, current_palette

if TYPE_CHECKING:  # Matplotlib is imported with the first chart: it is slow (22.13)
    from matplotlib.backend_bases import MouseEvent
    from matplotlib.collections import PolyCollection
    from matplotlib.dates import AutoDateLocator
    from matplotlib.legend import Legend
    from matplotlib.lines import Line2D
    from matplotlib.text import Annotation
    from matplotlib.ticker import Formatter

__all__ = [
    "CHART_HEIGHTS",
    "COLOURS",
    "COLOUR_SETS",
    "ChartView",
    "chart_height",
    "series_colours",
    "spread",
    "text_points",
]

_LIST_HEIGHT = 90  # pixels: the tick boxes stay a short strip under the chart
COLOURS = COLOUR_SETS["safe"]
"""The default colours of the lines (Okabe and Ito); the app's settings may choose others."""


def series_colours() -> tuple[str, ...]:
    """Return the colours of the lines chosen in the app's settings."""
    return COLOUR_SETS[preferences.current().chart_colours]


def chart_height() -> int:
    """Return the least height of a chart, in pixels, chosen in the app's settings."""
    return CHART_HEIGHTS[preferences.current().chart_height]


def text_points() -> int:
    """Return the size of a chart's words, in points: the window's own (design note 22.22)."""
    return max(_PLAIN_TICKS, preferences.current().text_points)


"""The Okabe-Ito colours (without black, which a dark theme hides), in drawing order."""
_NAME_LENGTH = 22  # letters of a line's name next to the line; the readout has it whole
_PLAIN_TICKS = 10  # points: the numbers on a plain chart's axes and legend
_BAND_ALPHA = (0.24, 0.12)  # the inner band darker than the outer one
_MARK = "#D55E00"
_LEGEND_WIDTH = 100  # characters: how much a row of the legend holds


def _date_axis(locator: AutoDateLocator, language: str) -> Formatter:
    """Return the dates' axis, its months in the language (``lug`` for ``Jul``, 22.17).

    Matplotlib writes the months of the process's locale, English here. Setting another locale
    would change the numbers of the whole program; the months are put in words afterwards.
    """
    import matplotlib.dates as mdates

    class ItalianDates(mdates.ConciseDateFormatter):
        def format_ticks(self, values: list[float]) -> list[str]:
            labels = super().format_ticks(values)
            return [italian_date(label) for label in labels]

        def get_offset(self) -> str:
            return italian_date(super().get_offset())

    return ItalianDates(locator) if language == "it" else mdates.ConciseDateFormatter(locator)


class ChartView(QWidget):
    """One dated table as an interactive line chart."""

    def __init__(self, chart: ChartModel, language: str, *, plain: bool = False) -> None:
        """Prepare the chart of ``chart``; it is drawn when first shown (or by :meth:`draw`).

        A ``plain`` chart (the quick pages, design note 22.9) has no toolbar and no list of
        lines: only the drawing, with larger numbers, and the readout under the cursor.
        """
        from matplotlib.backends.backend_qt import NavigationToolbar2QT
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        super().__init__()
        self.chart = chart
        self.language = language
        self.drawn = False
        self.setAccessibleName(tr("chart.accessible", language, lines=", ".join(chart.columns)))
        self.lines: dict[str, Line2D] = {}
        self.fills: dict[str, list[PolyCollection]] = {}
        self.names: list[Annotation] = []  # of a plain chart's lines, next to them
        self.extras: list[Line2D] = []  # reference lines and markers, kept in the legend
        self.marker: Line2D | None = None
        self.legend: Legend | None = None
        self.figure = Figure(figsize=(8, 4), layout="constrained")
        self.axes = self.figure.add_subplot()
        self._colour(current_palette(QApplication.instance()))  # type: ignore[arg-type]
        self.canvas = FigureCanvasQTAgg(self.figure)
        # A plain chart, among other things of a page, may be a little lower.
        self.canvas.setMinimumHeight(chart_height() * 9 // 10 if plain else chart_height())
        # Matplotlib's own background is white: at a fractional scale it shows at the edges.
        self.canvas.setPalette(QPalette(QColor(self.colours.surface)))
        self.toolbar = NavigationToolbar2QT(self.canvas, self)  # its actions, under our words
        self.toolbar.hide()
        self.buttons: dict[str, QToolButton] = {}
        bar = QHBoxLayout()
        bar.setSpacing(2)
        for key, name, action, checkable in (
            ("chart.zoom", "zoom-in", self.toolbar.zoom, True),
            ("chart.pan", "arrows-move", self.toolbar.pan, True),
            ("chart.home", "arrows-maximize", self.toolbar.home, False),
            ("chart.save", "device-floppy", self.toolbar.save_figure, False),
            ("chart.copy", "copy", self.copy_data, False),
        ):
            button = small_button(name, tr(key, language))
            button.setCheckable(checkable)
            button.clicked.connect(lambda _=False, a=action, k=key: self._act(k, a))
            show_when(button, not plain)
            bar.addWidget(button)
            self.buttons[key] = button
        bar.addStretch()
        self.readout = QLabel("")
        self.readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.choices = QListWidget()
        self.choices.setMaximumHeight(_LIST_HEIGHT)
        # A plain chart has no list to tick, so a line left out could never be seen.
        shown = set(chart.columns if plain else chart.shown_at_first)
        for name in chart.columns:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if name in shown else Qt.CheckState.Unchecked)
            self.choices.addItem(item)
        self.choices.itemChanged.connect(self._toggled)
        self.plain = plain
        show_when(self.choices, len(chart.columns) > 1 and not plain)
        layout = QVBoxLayout(self)
        if plain:
            layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(self.readout)
        self.choices_label = QLabel(tr("results.lines", language))
        show_when(self.choices_label, len(chart.columns) > 1 and not plain)
        layout.addWidget(self.choices_label)
        layout.addWidget(self.choices)

    # ------------------------------------------------------------------------ drawing
    def _colour(self, palette: Palette) -> None:
        """Give the figure the app's palette (design note 14.6b, R3), not Matplotlib's white."""
        self.figure.set_facecolor(palette.surface)
        self.axes.set_facecolor(palette.surface)
        for spine in self.axes.spines.values():
            spine.set_color(palette.border)
        self.axes.tick_params(colors=palette.text_secondary)
        self.colours = palette
        # The app's typeface on the chart too; Matplotlib's own settings are left alone, so the
        # library's report figures never change (design note 14.6b, the owner's request).
        self.family = current_font_family(QApplication.instance())  # type: ignore[arg-type]
        if self.family is not None:
            self.axes.tick_params(labelfontfamily=self.family)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        """Draw the chart the first time it is shown."""
        super().showEvent(event)
        self.draw()

    def draw(self) -> None:
        """Draw the lines once; later calls do nothing."""
        if self.drawn:
            return
        from matplotlib import dates as mdates
        from matplotlib.ticker import FuncFormatter

        chart, axes = self.chart, self.axes
        # Matplotlib's day numbers for a date axis, the values themselves for a numeric one
        days = list(chart.numbers) if chart.numeric else mdates.date2num(chart.dates)
        for row, name in enumerate(chart.columns):
            group = chart.groups[row] if chart.groups else row  # one colour per group (17.1c)
            colours = series_colours()
            colour = colours[group % len(colours)]
            style = "--" if name in chart.dashed else "-"
            width = 2.2 if self.plain else 1.4
            xs, ys = list(days), list(chart.series[name])
            if chart.own_x:  # through the line's own points, over the others' x values (21.5)
                kept = [i for i, y in enumerate(ys) if not math.isnan(y)]
                xs, ys = [xs[i] for i in kept], [ys[i] for i in kept]
            (line,) = axes.plot(xs, ys, label=name, linewidth=width, color=colour, linestyle=style,
                                marker="o" if chart.own_x else "", markersize=5)  # fmt: skip
            self.fills[name] = [
                axes.fill_between(days, low, high, color=colour, alpha=alpha, linewidth=0)
                for (low, high), alpha in zip(chart.bands.get(name, ()), _BAND_ALPHA, strict=False)
            ]
            item = self.choices.item(row)
            self._show_line(name, line, item.checkState() == Qt.CheckState.Checked)
        self._references(days)
        if chart.numeric:
            if chart.log_x:
                axes.set_xscale("log", base=2)
            axes.xaxis.set_major_formatter(
                FuncFormatter(lambda value, _: chart.x_text(float(value), self.language))
            )
            if chart.x_name:
                axes.set_xlabel(chart.x_name, color=self.colours.text_secondary)
        else:
            locator = mdates.AutoDateLocator()
            axes.xaxis.set_major_locator(locator)
            axes.xaxis.set_major_formatter(_date_axis(locator, self.language))
        axes.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: chart.axis_text(float(value), self.language))
        )
        if self.plain:  # light rules across, no frame: the line is what to look at
            axes.grid(axis="y", alpha=0.18, color=self.colours.text)
            axes.tick_params(labelsize=_PLAIN_TICKS, length=0)
            for side in ("top", "right", "left"):
                axes.spines[side].set_visible(False)
            axes.margins(x=0.01)
        else:
            axes.grid(alpha=0.13, color=self.colours.text)
            axes.tick_params(labelsize=text_points())
            for side in ("top", "right"):
                axes.spines[side].set_visible(False)
        first = chart.numbers[0] if chart.numeric else float(mdates.date2num(chart.dates[0]))
        self.marker = axes.axvline(first, color="0.4", linewidth=0.8, visible=False)
        self._legend()
        self.canvas.mpl_connect("motion_notify_event", self._moved)
        self.canvas.mpl_connect("resize_event", lambda _event: self._name_lines())
        self.canvas.draw_idle()
        self.drawn = True

    def _show_line(self, name: str, line: Line2D, on: bool) -> None:
        line.set_visible(on)
        for fill in self.fills.get(name, []):
            fill.set_visible(on)
        self.lines[name] = line

    def _references(self, days: object) -> None:
        """Draw the run's reference lines and the marked rows, as the plan declares them."""
        from matplotlib import dates as mdates

        chart, axes, muted = self.chart, self.axes, self.colours.text_secondary
        named: set[str] = set()  # several lines of one name are one entry of the legend (22.22)
        for axis, label, value in () if chart.numeric else chart.references:
            if axis == "y" and isinstance(value, int | float) and not isinstance(value, bool):
                ref = axes.axhline(float(value), color=muted, linestyle="--", linewidth=1.0)
            else:
                when = chart.reference_date(value)
                if when is None:
                    continue  # the run's value is not a date of this chart
                ref = axes.axvline(float(mdates.date2num(when)), color=muted, linestyle=":",
                                   linewidth=1.2)  # fmt: skip
            ref.set_label(label)
            if label not in named:
                self.extras.append(ref)
            named.add(label)
        if chart.markers and chart.columns:
            first = chart.series[chart.columns[0]]
            marked = [i for i, on in enumerate(chart.markers) if on]
            (points,) = axes.plot(
                [days[i] for i in marked],  # type: ignore[index]
                [first[i] for i in marked],
                linestyle="none", marker="o", markersize=4, color=_MARK,
                label=chart.markers_label,
            )  # fmt: skip
            self.extras.append(points)

    def copy_data(self) -> None:
        """Put the dates and the shown lines, as drawn, on the clipboard."""
        clipboard = QApplication.clipboard()
        clipboard.setText(self.chart.table_text(self.shown() or list(self.chart.columns)))

    def _act(self, key: str, action: object) -> None:
        """Run a toolbar action; zoom and pan exclude each other, as in Matplotlib."""
        assert callable(action)
        action()
        if key in ("chart.zoom", "chart.pan"):
            other = "chart.pan" if key == "chart.zoom" else "chart.zoom"
            self.buttons[other].setChecked(False)

    def point_at(self, when: date) -> None:
        """Move the cursor line to the date nearest ``when`` and show its values."""
        from matplotlib import dates as mdates

        self.draw()
        assert self.marker is not None  # set by draw
        position = self.chart.nearest(when)
        day = self.chart.dates[position]
        where = float(mdates.date2num(day))
        self.marker.set_xdata([where, where])
        self.marker.set_visible(True)
        self.readout.setText(self.chart.readout(position, self.shown(), self.language))
        self.canvas.draw_idle()

    def point_at_x(self, x: float) -> None:
        """Move the cursor line to the x value nearest ``x`` on a numeric axis."""
        self.draw()
        assert self.marker is not None  # set by draw
        position = self.chart.nearest_x(x)
        where = self.chart.numbers[position]
        self.marker.set_xdata([where, where])
        self.marker.set_visible(True)
        self.readout.setText(self.chart.readout(position, self.shown(), self.language))
        self.canvas.draw_idle()

    def shown(self) -> list[str]:
        """Return the columns whose lines are shown, in the table's order."""
        return [name for name in self.chart.columns if self.lines[name].get_visible()]

    # ------------------------------------------------------------------------ events
    def _moved(self, event: MouseEvent) -> None:
        from matplotlib import dates as mdates

        if event.inaxes is not self.axes or event.xdata is None:
            return
        if self.chart.numeric:
            self.point_at_x(float(event.xdata))
        else:
            self.point_at(mdates.num2date(event.xdata).date())

    def _toggled(self, item: QListWidgetItem) -> None:
        self.draw()
        name = item.text()
        self._show_line(name, self.lines[name], item.checkState() == Qt.CheckState.Checked)
        self._legend()
        self.canvas.draw_idle()

    @property
    def _named(self) -> bool:
        """Whether the lines carry their names: a plain chart of lines alone (22.15, G)."""
        bands = any(self.fills.values())
        return self.plain and len(self.chart.columns) > 1 and not self.extras and not bands

    def _name_lines(self) -> None:
        """Write each line's name at its right end, moved up or down so that none overlap.

        A dot in the line's colour ties the two when the name had to move.
        """
        for old in self.names:
            old.remove()
        self.names = []
        if not self._named:
            return
        low, high = self.axes.get_ylim()
        ends = []
        for name in self.shown():
            values = [v for v in self.chart.series[name] if math.isfinite(v)]
            if values:
                ends.append(((float(values[-1]) - low) / (high - low), name))
        ends.sort()
        # One name's height, as a share of the drawing's: about four fifths of the figure.
        line = 1.5 * _PLAIN_TICKS * self.figure.dpi / 72.0
        gap = min(line / (0.8 * float(self.figure.bbox.height)), 1.0 / max(len(ends), 1))
        places = spread([y for y, _ in ends], gap)
        for place, (_, name) in zip(places, ends, strict=True):
            cut = f"{name[: _NAME_LENGTH - 1]}\N{HORIZONTAL ELLIPSIS}"
            short = name if len(name) <= _NAME_LENGTH else cut
            for text, colour, offset in (
                ("\N{BLACK CIRCLE}", self.lines[name].get_color(), 6),
                (short, self.colours.text, 19),
            ):
                self.names.append(
                    self.axes.annotate(
                        text,
                        (1.0, place),
                        xycoords="axes fraction",
                        xytext=(offset, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=_PLAIN_TICKS,
                        color=colour,
                        family=self.family,
                        annotation_clip=False,
                    )
                )

    def _legend(self) -> None:
        visible = [self.lines[name] for name in self.shown()] + self.extras
        if self.legend is not None:
            self.legend.remove()
            self.legend = None
        if self.plain and len(visible) == 1:
            return  # one line needs no legend: the page says whose it is
        if self._named:
            self._name_lines()
            return
        if visible:
            prop = {"size": _PLAIN_TICKS if self.plain else text_points()} | (
                {} if self.family is None else {"family": self.family}
            )
            # Over the drawing, never on the lines (design note 22.13, C5): as many names in a
            # row as their length allows.
            longest = max(len(str(line.get_label())) for line in visible)
            columns = max(1, min(len(visible), _LEGEND_WIDTH // (longest + 6)))
            self.legend = legend = self.figure.legend(
                handles=visible, loc="outside upper left", ncols=columns, prop=prop, frameon=False
            )
            for text in legend.get_texts():
                text.set_color(self.colours.text)


def spread(places: Sequence[float], gap: float) -> list[float]:
    """Return heights at least ``gap`` apart, as near as may be to ``places`` (in rising order).

    Names too close are put one above the other around their own middle, as one group; the whole
    stays between 0 and 1 when there is room for it.
    """
    groups: list[tuple[float, int]] = []  # the middle of a group, how many it holds
    for place in places:
        groups.append((place, 1))
        while len(groups) > 1:
            (below, n), (above, m) = groups[-2:]
            if above - below >= gap * (n + m) / 2 - 1e-12:
                break
            groups[-2:] = [((below * n + above * m) / (n + m), n + m)]
    found = [middle + gap * (i - (count - 1) / 2) for middle, count in groups for i in range(count)]
    for i in range(len(found)):  # up from the bottom, then down from the top
        found[i] = max(found[i], 0.0 if i == 0 else found[i - 1] + gap)
    for i in reversed(range(len(found))):
        found[i] = min(found[i], 1.0 if i == len(found) - 1 else found[i + 1] - gap)
    return found
