"""Which output tables can be drawn as a chart, and what the chart's readout says (12.3b).

Qt-free. A table is chartable when it is a dated time series as written by the runner: its
index is all ISO dates (``YYYY-MM-DD``), strictly increasing, it has at least two rows and at
least one numeric column. The check is on the index's text, so row numbers are never taken
for dates.

Nothing is computed: the chart draws each numeric column's values as they are in the file.

Since 17.1c a chart may run over a **numeric axis** instead of dates: a long table, one row per
x value and per group (``profiles`` of ``option_pricing``: a row per spot and contract), is
drawn with :meth:`ChartModel.from_long` as one line per group and column. Every group must have
the same x values, strictly increasing; the cells are only regrouped, never computed.
A kind's main chart (design 14.6b, R8) is built with :meth:`ChartModel.from_plan` from the
library's :class:`~qrlab.experiments.headlines.ChartPlan`: its lines, the bands around them, the
run's reference lines, marked rows and lines drawn with their sign changed, all declared there.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date

import pandas as pd

from qrlab.experiments.headlines import (
    CURVE_CHARTS,
    DATED_LONG_CHARTS,
    LOG_AXES,
    LONG_CHARTS,
    WIDE_CHARTS,
    BarPlan,
    ChartPlan,
)
from qrlab.experiments.labels import (
    Label,
    Unit,
    column_label,
    format_value,
    is_known_cell,
    shown_value,
)
from qrlab_app.display import cell_text, date_text, readable_name, readable_names

__all__ = ["MAX_LINES", "BarModel", "ChartModel", "column_names"]

MAX_LINES = 8
"""Lines shown when a chart first opens; the others are one tick box away."""

_MAX_BANDS = 2  # lines with an interval shown at first: more would cover each other
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_MINUS = "\N{MINUS SIGN}"  # before a line drawn with its sign changed
_JOIN = " \N{MIDDLE DOT} "  # between a group and a column in a long table's line names
_DASH = "\N{EN DASH}"  # between a band's edges

Edges = tuple[tuple[float, ...], tuple[float, ...]]
"""A band's lower and upper edge, one value per date."""


def column_names(
    kind: str, table: str, frame: pd.DataFrame, language: str
) -> tuple[dict[str, str], dict[str, Unit]]:
    """Return the words and the unit of a table's columns and index, as its headers have them.

    A column without a label has no unit. A name from a config (``least_risk``) reads as words,
    as elsewhere in the app. Two columns with the same words are told apart by their own names:
    a chart's lines are found by their words.
    """

    def words(column: str, label: Label | None) -> str:
        said = column if label is None else label.text(language)
        return readable_name(column) if said == column == column.lower() else said

    index = [] if frame.index.name is None else [str(frame.index.name)]
    columns = [str(c) for c in frame.columns]
    labels = {c: column_label(kind, table, c) for c in [*index, *columns]}
    names = {c: words(c, label) for c, label in labels.items()}
    seen = Counter(names[c] for c in columns)
    names |= {c: f"{names[c]} ({c})" for c in columns if seen[names[c]] > 1}
    return names, {c: label.unit for c, label in labels.items() if label is not None}


def _group_names(
    kind: str, table: str, values: pd.Series, name: str, unit: Unit | None, language: str
) -> dict[str, str]:
    """Return the words of a long table's groups, by their text, as its cells have them.

    A number is written in its unit after the column's words (``Years 0.04``). Two groups that
    would then read the same keep their text.
    """
    groups = list(dict.fromkeys(values))
    raw = [str(g) for g in groups]
    if unit is not None and pd.api.types.is_numeric_dtype(values):
        written = [f"{name} {format_value(g, unit, language)}" for g in groups]
        if len(set(written)) == len(raw):
            return dict(zip(raw, written, strict=True))
    column = str(values.name)
    shown = readable_names(raw)
    said = {
        g: shown_value(kind, table, column, g, unit or Unit.TEXT, language)
        if unit is Unit.BLOCK or is_known_cell(kind, table, column, g)
        else shown[g]
        for g in raw
    }
    return said if len(set(said.values())) == len(raw) else shown


def _shared_unit(columns: Sequence[str], units: Mapping[str, Unit]) -> Unit | None:
    """Return the unit of every one of ``columns``, or ``None`` when they differ."""
    found = {units.get(c) for c in columns}
    return next(iter(found)) if len(found) == 1 else None


def _intervals(frame: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """Return the columns with an interval of their own: ``x`` -> ``x_lower`` and ``x_upper``."""
    pairs = {str(c): (f"{c}_lower", f"{c}_upper") for c in frame.columns}
    return {c: pair for c, pair in pairs.items() if set(pair) <= set(frame.columns)}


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
    numbers: tuple[float, ...] = ()  # the x values of a numeric axis (dates is then empty)
    x_name: str = ""  # the numeric axis's name, for the readout and the copied data
    x_unit: Unit | None = None  # how the x values are written
    groups: tuple[int, ...] = ()  # a long table's group of each line: one colour per group
    dashed: tuple[str, ...] = ()  # lines drawn dashed (a group's second column and after)
    opening: tuple[str, ...] = ()  # the lines drawn at first, when not simply the first ones
    own_x: bool = False  # each line has its own x values: joined through them, points marked
    log_x: bool = False  # a logarithmic numeric axis (17.3b: steps and paths that double)

    @property
    def numeric(self) -> bool:
        """Return whether the chart runs over numbers rather than dates."""
        return bool(self.numbers)

    @classmethod
    def from_long(
        cls,
        frame: pd.DataFrame,
        by: str,
        columns: Sequence[str],
        names: Mapping[str, str],
        *,
        x_name: str,
        x_unit: Unit | None = None,
        unit: Unit | None = None,
        group_names: Mapping[str, str] | None = None,
    ) -> ChartModel | None:
        """Return one line per value of ``by`` and per column, over the numeric index.

        ``names`` labels the columns (a column without a label keeps its name), and
        ``group_names`` the groups (by default their text as words). ``None`` when
        the index is not numbers, a group has fewer than two rows, its x values are not
        strictly increasing, or the groups do not share them.
        """
        if by not in frame.columns or not pd.api.types.is_numeric_dtype(frame.index):
            return None
        groups = list(dict.fromkeys(str(g) for g in frame[by]))
        grid: tuple[float, ...] | None = None
        series: dict[str, tuple[float, ...]] = {}
        order: list[str] = []
        colours: list[int] = []
        dashed: list[str] = []
        shown = readable_names(groups) if group_names is None else group_names
        for number, group in enumerate(groups):
            rows = frame[frame[by].astype(str) == group]
            xs = tuple(float(x) for x in rows.index)
            if len(xs) < 2 or any(b <= a for a, b in itertools.pairwise(xs)):
                return None
            if grid is None:
                grid = xs
            elif xs != grid:
                return None
            for position, column in enumerate(columns):
                name = f"{shown[group]}{_JOIN}{names.get(column, column)}"
                series[name] = tuple(float(v) for v in rows[column])
                order.append(name)
                colours.append(number)
                if position:
                    dashed.append(name)
        if grid is None or not order:
            return None
        return cls((), tuple(order), series, unit=unit, numbers=grid, x_name=x_name,
                   x_unit=x_unit, groups=tuple(colours), dashed=tuple(dashed))  # fmt: skip

    @classmethod
    def for_table(
        cls, kind: str, table: str, frame: pd.DataFrame, language: str
    ) -> ChartModel | None:
        """Return a results table's own chart: dated, or a long table its kind declares.

        A long table (:data:`~qrlab.experiments.headlines.LONG_CHARTS`) draws its declared
        columns that it has and that are not all missing, one line per group. The lines and
        the axis have the words of the table's headers in ``language``; the values are in
        their unit when every line has the same one.
        """
        names, units = column_names(kind, table, frame, language)
        index = str(frame.index.name)
        x_name, x_unit = names.get(index, ""), units.get(index)
        # A table with intervals is drawn with its bands, even with one group (22.19)
        long = (kind, table) in DATED_LONG_CHARTS and bool(_intervals(frame))
        chart = None if long else cls.from_frame(frame, names)
        if chart is not None:
            drawn = [c for c in map(str, frame.columns) if names[c] in chart.columns]
            return replace(chart, unit=_shared_unit(drawn, units))
        if (kind, table) in DATED_LONG_CHARTS:
            by = DATED_LONG_CHARTS[(kind, table)]
            if by not in frame.columns:
                return None
            groups = _group_names(kind, table, frame[by], names[by], units.get(by), language)
            chart = cls.from_dated_long(frame, by, names, groups)
            held = [c for c in map(str, frame.columns) if c != by]
            return None if chart is None else replace(chart, unit=_shared_unit(held, units))
        if (kind, table) in CURVE_CHARTS:
            by, column = CURVE_CHARTS[(kind, table)]
            if by not in frame.columns:
                return None
            groups = _group_names(kind, table, frame[by], names[by], units.get(by), language)
            chart = cls.from_curves(frame, by, column, x_name=x_name, group_names=groups)
            unit = units.get(column)
            return None if chart is None else replace(chart, unit=unit, x_unit=x_unit)
        if (kind, table) in WIDE_CHARTS:
            wanted = [c for c in WIDE_CHARTS[(kind, table)] if c in frame.columns]
            chart = cls.from_wide(frame, wanted, names, x_name=x_name)
            unit = _shared_unit(wanted, units)
            return None if chart is None else replace(chart, unit=unit, x_unit=x_unit)
        if (kind, table) not in LONG_CHARTS:
            return None
        by, declared = LONG_CHARTS[(kind, table)]
        columns = [c for c in declared if c in frame.columns and frame[c].notna().any()]
        if by not in frame.columns or not columns:
            return None
        chart = cls.from_long(frame, by, columns, names, x_name=x_name, x_unit=x_unit,
                              unit=_shared_unit(columns, units),
                              group_names=_group_names(kind, table, frame[by], names[by],
                                                       units.get(by), language))  # fmt: skip
        if chart is None or (kind, table) not in LOG_AXES:
            return chart
        return replace(chart, log_x=True)

    @classmethod
    def from_curves(
        cls,
        frame: pd.DataFrame,
        by: str,
        column: str,
        *,
        x_name: str,
        group_names: Mapping[str, str] | None = None,
    ) -> ChartModel | None:
        """Return one line per value of ``by`` through its own points (width against cost, 21.5).

        The index is the x value, and the groups need not share theirs: the grid is every x of
        the table, and a line is not a number at the others' values. ``group_names`` labels the
        groups (by default their text as words). ``None`` when a column is
        missing, the index is not numbers, a group has one x twice, or there are fewer than two
        x values.
        """
        if by not in frame.columns or column not in frame.columns:
            return None
        if not pd.api.types.is_numeric_dtype(frame.index):
            return None
        grid = tuple(sorted({float(x) for x in frame.index}))
        if len(grid) < 2:
            return None
        series: dict[str, tuple[float, ...]] = {}
        groups = list(dict.fromkeys(str(g) for g in frame[by]))
        shown = readable_names(groups) if group_names is None else group_names
        for group in groups:
            rows = frame[frame[by].astype(str) == group]
            points = dict(zip((float(x) for x in rows.index), rows[column], strict=True))
            if len(points) != len(rows):
                return None
            series[shown[group]] = tuple(float(points.get(x, float("nan"))) for x in grid)
        return cls((), tuple(series), series, numbers=grid, x_name=x_name, own_x=True)

    @classmethod
    def from_dated_long(
        cls,
        frame: pd.DataFrame,
        by: str,
        names: Mapping[str, str],
        group_names: Mapping[str, str] | None = None,
    ) -> ChartModel | None:
        """Return one line per value of ``by`` and numeric column, over the dates of the index.

        ``names`` labels the columns (a column without a label keeps its name) and
        ``group_names`` the groups (by default their text as words). A line that is
        zero at every date is left out, and the chart opens on the first group. The columns
        ``x_lower`` and ``x_upper`` are the band around the line ``x``. ``None`` when a
        group is not a dated series of its own or the groups do not share their dates.
        """
        if by not in frame.columns:
            return None
        dates: tuple[date, ...] = ()
        series: dict[str, tuple[float, ...]] = {}
        bands: dict[str, tuple[Edges, ...]] = {}
        around = _intervals(frame)
        groups = list(dict.fromkeys(str(g) for g in frame[by]))
        shown = readable_names(groups) if group_names is None else group_names
        for group in groups:
            own = frame[frame[by].astype(str) == group].drop(columns=by)
            edges = {names.get(c, c): own[list(pair)] for c, pair in around.items()}
            rows = cls.from_frame(own.drop(columns=[e for p in around.values() for e in p]), names)
            if rows is None or (dates and rows.dates != dates):
                return None
            dates = rows.dates
            for column in rows.columns:
                if any(rows.series[column]):
                    line = column if len(groups) == 1 else f"{shown[group]}{_JOIN}{column}"
                    series[line] = rows.series[column]
                    if column in edges:
                        low, high = (tuple(map(float, edges[column][c])) for c in edges[column])
                        bands[line] = ((low, high),)
        if not series:
            return None
        first = next(iter(series)).rpartition(_JOIN)[0]
        opening = tuple(name for name in series if name.rpartition(_JOIN)[0] == first)
        most = _MAX_BANDS if bands else MAX_LINES
        return cls(dates, tuple(series), series, bands, opening=opening[:most])

    @classmethod
    def from_wide(
        cls,
        frame: pd.DataFrame,
        columns: Sequence[str],
        names: Mapping[str, str] | None = None,
        *,
        x_name: str | None = None,
    ) -> ChartModel | None:
        """Return one line per column over a numeric index (a position across the spot, 17.7c).

        ``names`` labels the columns and ``x_name`` the axis (by default the column and index
        names). ``None`` when the index is not numbers strictly increasing, there are fewer
        than two rows, or none of ``columns`` is in the table.
        """
        labels = {} if names is None else names
        drawn = [c for c in columns if c in frame.columns]
        if not drawn or len(frame) < 2 or not pd.api.types.is_numeric_dtype(frame.index):
            return None
        xs = tuple(float(x) for x in frame.index)
        if any(b <= a for a, b in itertools.pairwise(xs)):
            return None
        order = tuple(labels.get(c, c) for c in drawn)
        series = {
            name: tuple(float(v) for v in frame[column])
            for name, column in zip(order, drawn, strict=True)
        }
        axis = (
            (str(frame.index.name) if frame.index.name is not None else "")
            if x_name is None
            else x_name
        )
        return cls((), order, series, numbers=xs, x_name=axis)

    @classmethod
    def from_long_frame(cls, frame: pd.DataFrame) -> ChartModel | None:
        """Return a long table's chart: its one text column groups, its numbers are lines.

        For the results' details: any table with a numeric index, exactly one column of text
        and at least one numeric column. ``None`` otherwise.
        """
        text = [str(c) for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
        numeric = [
            str(c)
            for c in frame.columns
            if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
        ]
        if len(text) != 1 or not numeric:
            return None
        return cls.from_long(
            frame,
            text[0],
            numeric,
            {},
            x_name="" if frame.index.name is None else str(frame.index.name),
        )

    @classmethod
    def from_frame(
        cls, frame: pd.DataFrame, names: Mapping[str, str] | None = None
    ) -> ChartModel | None:
        """Return the chart of ``frame``, or ``None`` when it cannot be drawn as one.

        ``names`` labels the columns (by default, and without a label, a column's own name).
        """
        words = {} if names is None else names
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
            words.get(str(name), str(name)): tuple(float(v) for v in frame[name])
            for name in frame.columns
            if str(name) in columns
        }
        return cls(dates, tuple(series), series)

    @classmethod
    def for_main(
        cls, kind: str, plan: ChartPlan, frame: pd.DataFrame, language: str
    ) -> ChartModel | None:
        """Return a run's main chart from its table, its lines named by the labels and words."""
        names, units = column_names(kind, plan.table, frame, language)
        marks = None if plan.markers is None else column_label(kind, plan.table, plan.markers)
        x_unit = None
        if plan.by is not None or pd.api.types.is_numeric_dtype(frame.index):
            # a numeric axis: the index's own label and unit (17.1c)
            x_unit = units.get(str(frame.index.name))
        words = None
        if plan.by is not None:
            by = plan.by
            words = _group_names(kind, plan.table, frame[by], names[by], units.get(by), language)
        return cls.from_plan(
            frame,
            plan,
            names,
            unit=units.get(plan.lines[0]),
            markers_label="" if marks is None else marks.text(language),
            references=[(r.axis, r.text(language), value) for r, value in plan.references],
            x_unit=x_unit,
            group_names=words,
        )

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
        x_unit: Unit | None = None,
        group_names: Mapping[str, str] | None = None,
    ) -> ChartModel | None:
        """Return a kind's main chart as its plan declares it; ``names`` labels the lines.

        ``group_names`` labels a long table's groups (by default their text as words).
        A line in the plan's ``flip`` is drawn with its sign changed and its label starts with
        a minus sign, so what is drawn is what is said.
        """
        if plan.by is not None:  # a long table over a numeric axis (17.1c)
            x_label = names.get(str(frame.index.name), str(frame.index.name))
            return cls.from_long(frame, plan.by, plan.lines, names, x_name=x_label,
                                 x_unit=x_unit, unit=unit, group_names=group_names)  # fmt: skip
        base = cls.from_frame(frame[list(plan.lines)])
        if base is None:  # a line per column over a numeric axis (22.10c), if it is one
            x_label = names.get(str(frame.index.name), str(frame.index.name))
            wide = cls.from_wide(frame, plan.lines, names, x_name=x_label)
            return None if wide is None else replace(wide, unit=unit, x_unit=x_unit)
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

    def axis_text(self, value: float, language: str) -> str:
        """Return a tick label of the value axis.

        A growth index is written as a multiple with at most two decimals (times 2,5): with the
        three decimals of a table, 2.5 read as ``2,500`` looks like two thousand five hundred
        (design note 22.12, B4). Every other unit is written as :meth:`value_text` writes it.
        """
        if self.unit is not Unit.INDEX:
            return self.value_text(value, language)
        separator = "," if "," in format_value(0.5, Unit.RATIO, language) else "."
        rounded = round(value, 2)
        whole, _, decimals = f"{abs(rounded):.2f}".partition(".")
        decimals = decimals.rstrip("0")
        sign = "-" if rounded < 0 else ""
        return f"\N{MULTIPLICATION SIGN}{sign}{whole}{separator + decimals if decimals else ''}"

    def reference_date(self, value: object) -> date | None:
        """Return the first date written as ``value`` or starting with it (a year), or None."""
        text = str(value)
        return next((d for d in self.dates if d.isoformat().startswith(text)), None)

    @property
    def shown_at_first(self) -> tuple[str, ...]:
        """Return the columns drawn when the chart opens (at most :data:`MAX_LINES`).

        A long table's chart opens on its first two groups, so it stays readable.
        """
        if self.opening:
            return self.opening
        if self.groups:
            first = tuple(c for c, g in zip(self.columns, self.groups, strict=True) if g < 2)
            return first[:MAX_LINES]
        return self.columns[:MAX_LINES]

    def nearest(self, when: date) -> int:
        """Return the position of the date nearest ``when`` (the earlier one on a tie)."""
        gaps = [abs((day - when).days) for day in self.dates]
        return gaps.index(min(gaps))

    def nearest_x(self, x: float) -> int:
        """Return the position of the x value nearest ``x`` (the earlier one on a tie)."""
        gaps = [abs(value - x) for value in self.numbers]
        return gaps.index(min(gaps))

    def x_text(self, x: float, language: str) -> str:
        """Return an x value of a numeric axis as the chart writes it."""
        if self.x_unit is None:
            return cell_text(x, language)
        return format_value(x, self.x_unit, language)

    def readout(self, position: int, columns: Sequence[str], language: str) -> str:
        """Return the date at ``position`` and each of ``columns``' values, in ``language``."""
        if self.numeric:
            where = self.x_text(self.numbers[position], language)
            parts = [f"{self.x_name} {where}".strip()]
        else:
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
        lines = ["\t".join([self.x_name if self.numeric else "date", *columns])]
        xs = (
            [repr(x) for x in self.numbers] if self.numeric else [d.isoformat() for d in self.dates]
        )
        for position, x in enumerate(xs):
            values = [repr(self.series[name][position]) for name in columns]
            lines.append("\t".join([x, *values]))
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class BarModel:
    """One page of a bar chart (design note 22.22): named lines, one bar per series on each.

    The values are the table's cells as they are; only their order may change.
    """

    rows: tuple[str, ...]
    series: dict[str, tuple[float, ...]]
    unit: Unit | None
    reference: tuple[str, float] | None = None

    @classmethod
    def for_plan(cls, kind: str, plan: BarPlan, page: int, language: str) -> BarModel:
        """Return the bars of a plan's ``page``, named by the labels in ``language``."""
        chart, frame = plan.chart, plan.rows
        names, units = column_names(kind, chart.table, frame, language)

        def words(column: str) -> dict[str, str]:
            values = frame[column]
            return _group_names(
                kind, chart.table, values, names[column], units.get(column), language
            )

        if chart.pick:
            frame = frame[frame[chart.pick] == plan.pages[page]]
        lines = list(dict.fromkeys(str(v) for v in frame[chart.category]))
        said = words(chart.category)
        cells: dict[str, dict[str, float]] = {}
        if chart.by:
            groups = words(chart.by)
            (column,) = chart.cells
            for group, line, value in zip(
                frame[chart.by], frame[chart.category], frame[column], strict=True
            ):
                cells.setdefault(groups[str(group)], {})[str(line)] = float(value)
        else:
            for column in chart.cells:
                pairs = zip(frame[chart.category], frame[column], strict=True)
                cells[names[column]] = {str(line): float(value) for line, value in pairs}
        missing = float("nan")
        if chart.worst_first:

            def lowest(line: str) -> float:
                found = [v for c in cells.values() if not math.isnan(v := c.get(line, missing))]
                return min(found, default=math.inf)

            lines.sort(key=lowest)
        reference = None
        if chart.reference:
            reference = (names[chart.reference], float(frame[chart.reference].iloc[0]))
        return cls(
            tuple(said[line] for line in lines),
            {name: tuple(c.get(line, missing) for line in lines) for name, c in cells.items()},
            _shared_unit(chart.cells, units),
            reference,
        )

    @staticmethod
    def pages(kind: str, plan: BarPlan, language: str) -> tuple[str, ...]:
        """Return the names of a plan's pages, for the list to choose from."""
        pick = plan.chart.pick
        if not pick:
            return ()
        names, units = column_names(kind, plan.chart.table, plan.rows, language)
        said = _group_names(
            kind, plan.chart.table, plan.rows[pick], names[pick], units.get(pick), language
        )
        return tuple(said[str(p)] for p in plan.pages)

    def value_text(self, value: float, language: str) -> str:
        """Return a value as the chart writes it: in its unit when the chart has one."""
        if self.unit is None:
            return cell_text(value, language)
        return format_value(value, self.unit, language)

    def table_text(self) -> str:
        """Return the bars as drawn, tab-separated, for the clipboard."""
        lines = ["\t".join(["", *self.series])]
        for position, row in enumerate(self.rows):
            lines.append("\t".join([row, *(repr(v[position]) for v in self.series.values())]))
        return "\n".join(lines) + "\n"
