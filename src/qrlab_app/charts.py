"""Which output tables can be drawn as a chart, and what the chart's readout says (12.3b).

Qt-free. A table is chartable when it is a dated time series as written by the runner: its
index is all ISO dates (``YYYY-MM-DD``), strictly increasing, it has at least two rows and at
least one numeric column. The check is on the index's text, so row numbers are never taken
for dates.

Nothing is computed: the chart draws each numeric column's values as they are in the file.
A kind's main chart (design 14.6b, R8) is built with :meth:`ChartModel.from_plan` from the
library's :class:`~qrlab.experiments.headlines.ChartPlan`: its lines, the bands around them, the
run's reference lines, marked rows and lines drawn with their sign changed, all declared there.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from qrlab.experiments.headlines import ChartPlan
from qrlab.experiments.labels import Unit, format_value
from qrlab_app.display import cell_text, date_text

__all__ = ["MAX_LINES", "ChartModel"]

MAX_LINES = 8
"""Lines shown when a chart first opens; the others are one tick box away."""

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_MINUS = "\N{MINUS SIGN}"  # before a line drawn with its sign changed
_DASH = "\N{EN DASH}"  # between a band's edges

Edges = tuple[tuple[float, ...], tuple[float, ...]]
"""A band's lower and upper edge, one value per date."""


@dataclass(frozen=True)
class ChartModel:
    """A dated table's numeric columns, ready to draw.

    Build it with :meth:`from_frame`, which returns ``None`` for a table that is not a dated
    time series.
    """

    dates: tuple[date, ...]
    columns: tuple[str, ...]
    series: dict[str, tuple[float, ...]]
    bands: Mapping[str, tuple[Edges, ...]] = field(default_factory=dict)  # line -> bands
    references: tuple[tuple[str, str, object], ...] = ()  # (axis, label, the run's value)
    markers: tuple[bool, ...] = ()  # one per date: marked on the first line
    markers_label: str = ""
    unit: Unit | None = None  # how the values are written (money, percent, …)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> ChartModel | None:
        """Return the chart of ``frame``, or ``None`` when it cannot be drawn as one."""
        if len(frame) < 2:
            return None
        texts = [str(value) for value in frame.index]
        if not all(_ISO_DATE.fullmatch(text) for text in texts):
            return None
        try:
            dates = tuple(date.fromisoformat(text) for text in texts)
        except ValueError:  # 2026-02-30 looks like a date but is not one
            return None
        if any(later <= earlier for earlier, later in itertools.pairwise(dates)):
            return None
        columns = tuple(
            str(name)
            for name in frame.columns
            if pd.api.types.is_numeric_dtype(frame[name])
            and not pd.api.types.is_bool_dtype(frame[name])
        )
        if not columns:
            return None
        series = {
            str(name): tuple(float(v) for v in frame[name])
            for name in frame.columns
            if str(name) in columns
        }
        return cls(dates, columns, series)

    @classmethod
    def from_plan(
        cls,
        frame: pd.DataFrame,
        plan: ChartPlan,
        names: Mapping[str, str],
        *,
        unit: Unit | None,
        markers_label: str,
        references: Sequence[tuple[str, str, object]],
    ) -> ChartModel | None:
        """Return a kind's main chart as its plan declares it; ``names`` labels the lines.

        A line in the plan's ``flip`` is drawn with its sign changed and its label starts with
        a minus sign, so what is drawn is what is said.
        """
        base = cls.from_frame(frame[list(plan.lines)])
        if base is None:
            return None
        label = {
            line: f"{_MINUS}{names.get(line, line)}" if line in plan.flip else names.get(line, line)
            for line in plan.lines
        }
        series = {
            label[line]: tuple(-float(v) if line in plan.flip else float(v) for v in frame[line])
            for line in plan.lines
        }
        bands = {
            label[line]: tuple(
                (tuple(float(v) for v in frame[low]), tuple(float(v) for v in frame[high]))
                for low, high in edges
            )
            for line, edges in plan.bands.items()
            if edges
        }
        marks = tuple(str(v) == "True" for v in frame[plan.markers]) if plan.markers else ()
        return cls(base.dates, tuple(label[line] for line in plan.lines), series, bands,
                   tuple(references), marks, markers_label, unit)  # fmt: skip

    def value_text(self, value: float, language: str) -> str:
        """Return a value as the chart writes it: in its unit when the chart has one."""
        if self.unit is None:
            return cell_text(value, language)
        return format_value(value, self.unit, language)

    def reference_date(self, value: object) -> date | None:
        """Return the first date written as ``value`` or starting with it (a year), or None."""
        text = str(value)
        return next((d for d in self.dates if d.isoformat().startswith(text)), None)

    @property
    def shown_at_first(self) -> tuple[str, ...]:
        """Return the columns drawn when the chart opens (at most :data:`MAX_LINES`)."""
        return self.columns[:MAX_LINES]

    def nearest(self, when: date) -> int:
        """Return the position of the date nearest ``when`` (the earlier one on a tie)."""
        gaps = [abs((day - when).days) for day in self.dates]
        return gaps.index(min(gaps))

    def readout(self, position: int, columns: Sequence[str], language: str) -> str:
        """Return the date at ``position`` and each of ``columns``' values, in ``language``."""
        parts = [date_text(self.dates[position], language)]
        for name in columns:
            value = self.series[name][position]
            text = self.value_text(value, language)  # NaN shows as the app's missing mark
            bands = self.bands.get(name, ())
            if bands:  # the widest band, as written
                low, high = bands[-1][0][position], bands[-1][1][position]
                edges = (
                    f"{self.value_text(low, language)} {_DASH} {self.value_text(high, language)}"
                )
                text += f" [{edges}]"
            parts.append(f"{name}: {text}")
        return "  ·  ".join(parts)

    def table_text(self, columns: Sequence[str]) -> str:
        """Return the dates and ``columns`` as drawn, tab-separated, for the clipboard."""
        lines = ["\t".join(["date", *columns])]
        for position, day in enumerate(self.dates):
            values = [repr(self.series[name][position]) for name in columns]
            lines.append("\t".join([day.isoformat(), *values]))
        return "\n".join(lines) + "\n"
