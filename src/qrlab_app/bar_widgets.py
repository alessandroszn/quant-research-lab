"""Bars for the results without a line over time, on Matplotlib's Qt canvas (note 22.22).

Lines of bars, one per name, read from the top: they start at zero and carry their value, so the
chart needs no readout. With pages (a portfolio, a band) a list above chooses the one shown.
Nothing is computed: :class:`~qrlab_app.charts.BarModel` copies the cells of a saved table.
"""

from __future__ import annotations

import math
import textwrap
from typing import Any

from PySide6.QtGui import QColor, QPalette, QShowEvent
from PySide6.QtWidgets import QApplication, QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from qrlab.experiments.headlines import BarPlan
from qrlab_app.chart_widgets import chart_height, series_colours, text_points
from qrlab_app.charts import BarModel
from qrlab_app.controls import show_when, small_button
from qrlab_app.strings import tr
from qrlab_app.theme import current_font_family, current_palette

__all__ = ["BarView"]

_BAR, _GAP = 24, 16  # pixels: a bar's least share of the height, and the room between two names
_BAR_MOST, _GAP_MOST = 36, 28  # and the most: a few bars do not fill a tall window
_AROUND = 90  # pixels: the axis and the legend
_NAME_WIDTH = 30  # letters of a name before it goes on a second line
_ROOM = 0.14  # of the width, beyond the longest bar: its value is written there


class BarView(QWidget):
    """The bars of one table, a page at a time."""

    def __init__(self, kind: str, plan: BarPlan, language: str) -> None:
        """Prepare the bars; they are drawn when first shown (or by :meth:`draw`)."""
        from matplotlib.backends.backend_qt import NavigationToolbar2QT
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        super().__init__()
        self.kind, self.plan, self.language = kind, plan, language
        self.page = plan.opening
        self.bars = BarModel.for_plan(kind, plan, self.page, language)
        self.drawn = False
        self.colours = current_palette(QApplication.instance())  # type: ignore[arg-type]
        self.family = current_font_family(QApplication.instance())  # type: ignore[arg-type]
        self.figure = Figure(figsize=(8, 4), layout="constrained")
        self.figure.set_facecolor(self.colours.surface)
        self.axes = self.figure.add_subplot()
        self.canvas = FigureCanvasQTAgg(self.figure)  # type: ignore[no-untyped-call]
        self.canvas.setPalette(QPalette(QColor(self.colours.surface)))
        # Matplotlib's own way to save an image.
        self.toolbar = NavigationToolbar2QT(self.canvas, self)  # type: ignore[no-untyped-call]
        self.toolbar.hide()
        self.pages = QComboBox()
        self.pages.addItems(list(BarModel.pages(kind, plan, language)))
        self.pages.setCurrentIndex(self.page)
        self.pages.setAccessibleName(tr("chart.page", language))
        self.pages.currentIndexChanged.connect(self.show_page)
        self.save_button = small_button("device-floppy", tr("chart.save", language))
        self.save_button.clicked.connect(self.toolbar.save_figure)
        self.copy_button = small_button("copy", tr("chart.copy", language))
        self.copy_button.clicked.connect(self.copy_data)
        bar = QHBoxLayout()
        self.pages_label = QLabel(tr("chart.page", language))
        bar.addWidget(self.pages_label)
        bar.addWidget(self.pages)
        bar.addStretch(1)
        bar.addWidget(self.save_button)
        bar.addWidget(self.copy_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)
        layout.addStretch(0)
        for part in (self.pages_label, self.pages):
            show_when(part, len(plan.pages) > 1)
        self._name()

    def _name(self) -> None:
        """Give the canvas the height its bars need, and its words for a screen reader."""
        bars = len(self.bars.rows) * (_BAR * len(self.bars.series) + _GAP)
        least = max(chart_height(), bars + _AROUND)
        most = len(self.bars.rows) * (_BAR_MOST * len(self.bars.series) + _GAP_MOST) + _AROUND
        self.canvas.setMinimumHeight(least)
        self.canvas.setMaximumHeight(max(least, most))
        lines = ", ".join(self.bars.series)
        self.setAccessibleName(tr("chart.accessible", self.language, lines=lines))
        self.canvas.setAccessibleDescription(self.bars.table_text())

    def show_page(self, page: int) -> None:
        """Show another page of the plan."""
        self.page = page
        self.bars = BarModel.for_plan(self.kind, self.plan, page, self.language)
        self._name()
        if self.drawn:
            self.drawn = False
            self.draw()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        """Draw the bars the first time they are shown."""
        super().showEvent(event)
        self.draw()

    def draw(self) -> None:
        """Draw the page once; later calls do nothing."""
        if self.drawn:
            return
        from matplotlib.ticker import FuncFormatter

        chart, axes, colours, size = self.bars, self.axes, self.colours, text_points()
        axes.clear()
        for old in list(self.figure.legends):
            old.remove()
        axes.set_facecolor(colours.surface)
        font: dict[str, Any] = {} if self.family is None else {"family": self.family}
        count, palette = len(chart.series), series_colours()
        thick = 0.8 / count
        behind = {"facecolor": colours.surface, "edgecolor": "none", "pad": 1.0}  # over a line
        for number, (name, values) in enumerate(chart.series.items()):
            places = [row - 0.4 + thick * (number + 0.5) for row in range(len(chart.rows))]
            widths = [0.0 if math.isnan(v) else v for v in values]
            axes.barh(places, widths, height=thick * 0.86, color=palette[number % len(palette)],
                      label=name)  # fmt: skip
            for place, value in zip(places, values, strict=True):
                if math.isnan(value):
                    continue
                left = value < 0
                axes.annotate(
                    chart.value_text(value, self.language), (value, place),
                    xytext=(-5 if left else 5, 0), textcoords="offset points", va="center",
                    ha="right" if left else "left", fontsize=size, color=colours.text,
                    bbox=behind, zorder=4, **font,
                )  # fmt: skip
        if chart.reference is not None:
            name, value = chart.reference
            axes.axvline(value, color=colours.text, linestyle="--", linewidth=1.2,
                         label=f"{name}: {chart.value_text(value, self.language)}")  # fmt: skip
        self._limits()
        axes.axvline(0.0, color=colours.text_secondary, linewidth=1.0)
        axes.set_yticks(range(len(chart.rows)))
        axes.set_yticklabels([textwrap.fill(r, _NAME_WIDTH) for r in chart.rows], **font)
        axes.set_ylim(len(chart.rows) - 0.5, -0.5)  # the first name on top
        axes.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: chart.value_text(float(value), self.language))
        )
        axes.tick_params(axis="x", colors=colours.text_secondary, labelsize=size, length=0)
        axes.tick_params(axis="y", colors=colours.text, labelsize=size, length=0)
        if self.family is not None:
            axes.tick_params(labelfontfamily=self.family)
        for spine in axes.spines.values():
            spine.set_visible(False)
        axes.grid(axis="x", alpha=0.13, color=colours.text)
        axes.set_axisbelow(True)
        if count > 1 or chart.reference is not None:
            lines, words = axes.get_legend_handles_labels()
            order = sorted(range(len(words)), key=lambda i: words[i] not in chart.series)
            legend = self.figure.legend(
                [lines[i] for i in order], [words[i] for i in order],
                loc="outside upper left", ncols=min(count + 1, 3), frameon=False,
                prop={"size": size, **font},
            )  # fmt: skip
            for text in legend.get_texts():
                text.set_color(colours.text)
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]
        self.drawn = True

    def _limits(self) -> None:
        """Start at zero, and leave room beyond the longest bars for their values."""
        values = [v for row in self.bars.series.values() for v in row if not math.isnan(v)]
        if self.bars.reference is not None:
            values.append(self.bars.reference[1])
        low, high = min([0.0, *values]), max([0.0, *values])
        room = _ROOM * ((high - low) or 1.0)
        if low == high:  # every bar is zero: a width to draw them on
            high, room = 1.0, 0.0
        self.axes.set_xlim(low - room if low < 0 else 0.0, high + room if high > 0 else 0.0)

    def copy_data(self) -> None:
        """Put the page's bars on the clipboard."""
        QApplication.clipboard().setText(self.bars.table_text())
