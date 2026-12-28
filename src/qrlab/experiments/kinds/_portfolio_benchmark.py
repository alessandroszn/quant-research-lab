"""The portfolio against a benchmark, in the ``portfolio_report`` kind (design note 11.2).

The benchmark is a total-return series in its own currency. On each valuation date its value in
the base currency is its last level, no older than ``max_price_age_days``, times the last ECB
rate, no older than ``fx_max_age_days``. Its period returns are compared with the TWR on the
periods between two valuation dates (a return on the first date, from a deposit to that day's
close, has no benchmark return and is left out, as for the Sharpe ratio of 8.5). The measures
come from :mod:`qrlab.metrics.relative`.

Since design note 20.3 it may be a **composite** (:mod:`qrlab.portfolio.composite`): stated
weights, a rebalancing rule and dated changes, of the columns of the owner's files or of monthly
building blocks. Blocks run from month end to month end, so with them the comparison is made month
by month: the TWR is compounded between the last valuation dates of two months, each at most
:data:`MONTH_END_DAYS` days before its month's end.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import TypeVar

import numpy as np
import pandas as pd

from qrlab.blocks import block
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency
from qrlab.data.provenance import Dataset
from qrlab.data.user_csv import PriceData, PriceType
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds._params import choice, text
from qrlab.experiments.kinds._params import day as local_date
from qrlab.experiments.kinds._portfolio_risk import unit_values
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.metrics.relative import (
    CapmEstimate,
    capm_regression,
    down_capture,
    information_ratio,
    tracking_error,
    up_capture,
)
from qrlab.portfolio.composite import (
    CompositePath,
    Rebalancing,
    WeightChange,
    check_component_weights,
    composite_level,
    weights_in_force,
)
from qrlab.reporting.portfolio_report import BenchmarkSummary, CompositeSummary

__all__ = [
    "BLOCKS",
    "FILES",
    "MONTH_END_DAYS",
    "BenchmarkOutputs",
    "BenchmarkSpec",
    "BlockPath",
    "Composite",
    "benchmark_columns",
    "benchmark_series",
    "block_path",
    "compare",
    "compare_blocks",
    "compare_files",
    "ends_after_holes",
    "month_ends",
    "months_without_an_end",
    "parse_benchmark",
    "parse_composite",
]

MONTHLY = 12.0
FILES, BLOCKS = "files", "blocks"
MONTH_END_DAYS = 3
"""How far before a month's end its last valuation date may fall (20.3): from 2002 to 2040 the
last weekday that is neither a TARGET holiday nor 24 or 31 December is never further."""
_COMPOSITE_KEYS = ("source", "weights", "rebalancing")
_T = TypeVar("_T")


@dataclass(frozen=True)
class Composite:
    """The components of a benchmark: where they come from, their weights and their dates."""

    source: str  # FILES or BLOCKS
    weights: Mapping[str, float]
    rebalancing: Rebalancing
    changes: tuple[WeightChange, ...] = ()

    @property
    def components(self) -> tuple[str, ...]:
        """Every component ever held, in the order given."""
        return tuple(dict.fromkeys([*self.weights, *(n for c in self.changes for n in c.weights)]))


@dataclass(frozen=True)
class BenchmarkSpec:
    """``[parameters.benchmark]``: the name shown in the report, and the components if any."""

    name: str
    composite: Composite | None = None


@dataclass(frozen=True)
class BenchmarkOutputs:
    """What the kind adds to its outputs, passes to the report and gives the checks."""

    summary: BenchmarkSummary
    table: pd.DataFrame
    scalars: Mapping[str, float]
    portfolio_returns: pd.Series
    benchmark_returns: pd.Series
    rebalancings: pd.DataFrame | None = None


def parse_benchmark(parameters: Mapping[str, object]) -> BenchmarkSpec | None:
    """Read ``[parameters.benchmark]``, or ``None`` when it is absent."""
    if "benchmark" not in parameters:
        return None
    spec = parameters["benchmark"]
    if not isinstance(spec, dict):
        raise ValidationError("[parameters.benchmark] must be a table with name")
    composite = any(key in spec for key in (*_COMPOSITE_KEYS, "changes"))
    require_keys(
        spec,
        required={"name", *(_COMPOSITE_KEYS if composite else ())},
        optional={"changes"} if composite else set(),
        where="[parameters.benchmark]",
    )
    name = text(spec, "name")
    if not composite:
        return BenchmarkSpec(name)
    source = choice(spec, "source", {FILES, BLOCKS})
    return BenchmarkSpec(name, parse_composite(spec, source, "[parameters.benchmark]"))


def parse_composite(spec: Mapping[str, object], source: str, where: str) -> Composite:
    """Read the weights, the rebalancing rule and the changes of a composite."""
    found = Composite(
        source=source,
        weights=_weights(spec["weights"], f"{where} weights"),
        rebalancing=Rebalancing(choice(spec, "rebalancing", {r.value for r in Rebalancing})),
        changes=_changes(spec.get("changes", []), f"{where} changes"),
    )
    if found.source == BLOCKS:
        for component in found.components:
            if block(component).frequency is not Frequency.MONTHLY:
                raise ValidationError(
                    f"{where}: {component} is annual; a benchmark needs monthly building blocks"
                )
    return found


def _weights(value: object, where: str) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ValidationError(f"{where} must be a table of numbers, component = weight")
    check_component_weights(value, where)
    return {str(name): float(weight) for name, weight in value.items()}


def _changes(value: object, where: str) -> tuple[WeightChange, ...]:
    if not isinstance(value, list):
        raise ValidationError(f"{where} must be a list of tables with from and weights")
    out = []
    for entry in value:
        if not isinstance(entry, dict):
            raise ValidationError(f"{where} must be a list of tables with from and weights")
        require_keys(entry, required={"from", "weights"}, optional=set(), where=where)
        start = local_date(entry, "from")
        out.append(WeightChange(start, _weights(entry["weights"], f"{where} from {start}")))
    starts = [change.start for change in out]
    if starts != sorted(set(starts)):
        raise ValidationError(f"{where} must be in date order, one per date")
    return tuple(out)


def benchmark_series(data: PriceData) -> tuple[pd.Series, Currency]:
    """Return the one total-return column of the benchmark file and its currency."""
    columns = [str(c) for c in data.dataset.data.columns]
    if len(columns) != 1:
        raise ValidationError(
            f"the benchmark file needs exactly one column, got {columns}; several components "
            "need their weights in [parameters.benchmark]"
        )
    return benchmark_columns(data)[columns[0]]


def benchmark_columns(data: PriceData) -> dict[str, tuple[pd.Series, Currency]]:
    """Return each column of a benchmark file with its currency; all must be total return."""
    currency = data.dataset.currency
    assert currency is not None  # a price mapping always has a currency
    out = {}
    for column in data.dataset.data.columns:
        kind = data.price_types[str(column)]
        if kind is not PriceType.TOTAL_RETURN:
            raise ValidationError(
                f'the benchmark column {column} must declare price_type = "total_return", not '
                f'"{kind.value}": the portfolio\'s TWR includes the income received. An '
                "accumulating fund's price is a total-return series"
            )
        out[str(column)] = (data.dataset.data[column].dropna().astype("float64"), currency)
    return out


def compare(
    spec: BenchmarkSpec,
    *,
    level: pd.Series,
    currency: Currency,
    base: Currency,
    fx: Dataset | None,
    fx_max_age_days: int | None,
    max_price_age_days: int,
    dates: Sequence[date],
    twr_returns: pd.Series,
    risk_free: pd.Series | None,
    monthly: bool,
) -> BenchmarkOutputs:
    """Compare the TWR with the benchmark over the periods between two valuation dates."""
    carried: list[tuple[str, date, date]] = []
    value = _levels_in_base(
        level, currency, base, fx, fx_max_age_days, max_price_age_days, dates, carried
    )
    portfolio, bench = _periods(value, dates, twr_returns)
    return _outputs(
        spec, portfolio, bench, _over(risk_free, portfolio), monthly=monthly, currency=currency,
        carried=carried,
    )  # fmt: skip


def compare_files(
    spec: BenchmarkSpec,
    *,
    levels: Mapping[str, tuple[pd.Series, Currency]],
    base: Currency,
    fx: Dataset | None,
    fx_max_age_days: int | None,
    max_price_age_days: int,
    dates: Sequence[date],
    twr_returns: pd.Series,
    risk_free: pd.Series | None,
    monthly: bool,
) -> BenchmarkOutputs:
    """Compare the TWR with a composite of the owner's series, on every valuation period.

    A component needs a level only on the dates on which it is held.
    """
    composite = spec.composite
    assert composite is not None  # the caller chose this comparison
    if unknown := sorted(set(composite.components) - set(levels)):
        raise ValidationError(
            f"[parameters.benchmark] weights name {unknown}, which the benchmark files do not "
            f"hold: they hold {sorted(levels)}"
        )
    if spare := sorted(set(levels) - set(composite.components)):
        raise ValidationError(f"the benchmark files hold {spare}, which have no weight")
    index = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    force = weights_in_force(index, composite.weights, composite.changes) > 0
    needed = force | force.shift(1, fill_value=False)
    carried: list[tuple[str, date, date]] = []
    values = pd.DataFrame(np.nan, index=index, columns=list(force.columns))
    for name in force.columns:
        level, currency = levels[name]
        on = [d for d, wanted in zip(dates, needed[name], strict=True) if wanted]
        found = _levels_in_base(
            level, currency, base, fx, fx_max_age_days, max_price_age_days, on, carried, name
        )
        values[name] = [found.get(d, np.nan) for d in dates]
    path = composite_level(
        values, composite.weights, rebalancing=composite.rebalancing, changes=composite.changes
    )
    value = dict(zip(dates, path.level.tolist(), strict=True))
    portfolio, bench = _periods(value, dates, twr_returns)
    return _outputs(
        spec, portfolio, bench, _over(risk_free, portfolio), monthly=monthly, currency=base,
        carried=carried, composite=_summary(composite, dates[0], {}, ()), path=path,
    )  # fmt: skip


def compare_blocks(
    spec: BenchmarkSpec,
    *,
    returns: pd.DataFrame,
    names: Mapping[str, str],
    base: Currency,
    dates: Sequence[date],
    twr_returns: pd.Series,
    risk_free: pd.Series | None,
) -> BenchmarkOutputs:
    """Compare the TWR with a composite of monthly blocks, month by month.

    ``returns`` holds each block's monthly returns in ``base`` (missing where it has none) and
    ``names`` what the report calls them. A month is compared when both ends have a valuation date
    within :data:`MONTH_END_DAYS` days of the month's end and every block held has its return.
    """
    composite = spec.composite
    assert composite is not None  # the caller chose this comparison
    ends = month_ends(dates)
    left: dict[pd.Period, str] = {}
    found: BlockPath | None = None
    portfolio, bench = _empty("portfolio"), _empty("benchmark")
    rf = None if risk_free is None else _empty("risk_free")
    if len(ends) > 1:
        found, left = block_path(composite, returns, ends)
    path = None if found is None else found.path
    if path is not None:
        closes = pd.DatetimeIndex(path.level.index)
        every = _compound(twr_returns, closes, dates)
        portfolio = every.dropna()
        left |= {_month(day): "portfolio" for day in every.index[every.isna()]}
        bench = path.level.pct_change().reindex(portfolio.index)
        if risk_free is not None:
            rf = _compound(risk_free, closes, dates).reindex(portfolio.index)
    compared = {_month(day) for day in portfolio.index}
    span = pd.period_range(pd.Timestamp(dates[0]), pd.Timestamp(dates[-1]), freq="M")
    opened = ends.get(span[0]) == dates[0]  # the first date closes its month: nothing is lost
    for month in span:
        if month not in compared and month not in left and not (month == span[0] and opened):
            left[month] = "part"
    return _outputs(
        spec, portfolio.rename_axis("period_end").rename("portfolio"),
        bench.rename_axis("period_end").rename("benchmark"), rf, monthly=True, currency=base,
        carried=[], path=path,
        composite=_summary(
            composite, dates[0], names, tuple((str(m), left[m]) for m in sorted(left))
        ),
    )  # fmt: skip


def _month(day: object) -> pd.Period:
    return pd.Period(pd.Timestamp(day), freq="M")  # type: ignore[arg-type]


@dataclass(frozen=True)
class BlockPath:
    """A composite of blocks on the month ends its blocks cover, with the blocks' values."""

    values: pd.DataFrame
    path: CompositePath


def block_path(
    composite: Composite, returns: pd.DataFrame, ends: Mapping[pd.Period, date]
) -> tuple[BlockPath | None, dict[pd.Period, str]]:
    """Return the composite on the month ends its blocks cover, and the months they do not.

    The months left out can only be the first or the last ones: a gap between them raises.
    """
    months = pd.PeriodIndex(list(ends), freq="M")
    index = pd.DatetimeIndex([pd.Timestamp(d) for d in ends.values()])
    force = weights_in_force(index, composite.weights, composite.changes)
    names = list(force.columns)
    monthly = returns.set_axis(pd.DatetimeIndex(returns.index).to_period("M")).reindex(months)
    # A month's return belongs to the weights in force at the end of the month before.
    held = force.to_numpy()[:-1] > 0
    known = np.asarray((monthly[names].notna().to_numpy()[1:] | ~held).all(axis=1))
    covered = np.flatnonzero(known)
    if len(covered) == 0:
        return None, dict.fromkeys(months[1:], "block")
    first, last = int(covered[0]), int(covered[-1])  # the months first + 1 ... last + 1
    if not known[first : last + 1].all():
        gap = months[1:][first + int(np.argmin(known[first : last + 1]))]
        raise ValidationError(f"the benchmark's blocks have no return in {gap}")
    growth = 1.0 + monthly[names].iloc[first : last + 2].fillna(0.0)
    growth.iloc[0] = 1.0  # the opening month end
    opening = index[first]
    values = growth.cumprod().set_axis(index[first : last + 2])
    path = composite_level(
        values,
        {name: w for name, w in zip(names, force.to_numpy()[first].tolist(), strict=True) if w > 0},
        rebalancing=composite.rebalancing,
        changes=[c for c in composite.changes if c.start > opening.date()],
    )
    return BlockPath(values, path), dict.fromkeys(
        [*months[1 : first + 1], *months[last + 2 :]], "block"
    )


def month_ends(
    dates: Sequence[date], what: str = "a benchmark of building blocks"
) -> dict[pd.Period, date]:
    """Return each month's last valuation date, from the first month closed to the last.

    The first and the last month may be incomplete, and are then left out; a gap between them
    raises, saying ``what`` needs it.
    """
    last, closed = _closings(dates)
    for month in closed:
        if month not in last:
            raise ValidationError(
                f"no valuation date in {month}: {what} is compared month "
                "by month and needs one near every month's end"
            )
        if not closed[month]:
            raise ValidationError(
                f"the last valuation date of {month} is {last[month]}, more than "
                f"{MONTH_END_DAYS} days before the month's end: {what} "
                "is compared from month end to month end"
            )
    return {month: last[month] for month in closed}


def months_without_an_end(dates: Sequence[date]) -> list[pd.Period]:
    """Return the months whose last valuation date is too far from their end (note 22.21).

    The first and the last month, which may be incomplete, are never among them.
    """
    return [month for month, near in _closings(dates)[1].items() if not near]


def ends_after_holes(dates: Sequence[date]) -> tuple[dict[pd.Period, date], pd.Period | None]:
    """Return the months' last valuation dates after the last month without one, and that month.

    Without such a month they are those of :func:`month_ends`, and ``None``.
    """
    last, closed = _closings(dates)
    holes = [month for month, near in closed.items() if not near]
    hole = holes[-1] if holes else None
    return {m: last[m] for m in closed if hole is None or m > hole}, hole


def _closings(dates: Sequence[date]) -> tuple[dict[pd.Period, date], dict[pd.Period, bool]]:
    """Return each month's last date, and whether it is near the month's end.

    The first and the last month are among the second only when it is.
    """
    last = {_month(d): d for d in dates}
    span = pd.period_range(min(last), max(last), freq="M")
    near = {
        month: month in last and (month.end_time.date() - last[month]).days <= MONTH_END_DAYS
        for month in span
    }
    return last, {m: near[m] for m in span if near[m] or m not in (span[0], span[-1])}


def _compound(returns: pd.Series, ends: pd.Index, dates: Sequence[date]) -> pd.Series:
    """Compound period returns between consecutive ``ends``; missing when one is missing."""
    index = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    growth = 1.0 + returns.reindex(index)
    values = [
        float(np.prod(growth[(index > before) & (index <= after)].to_numpy())) - 1.0
        for before, after in itertools.pairwise(ends)
    ]
    return pd.Series(values, index=ends[1:], dtype="float64")


def _empty(name: str) -> pd.Series:
    return pd.Series([], index=pd.DatetimeIndex([], name="period_end"), name=name, dtype="float64")


def _periods(
    value: Mapping[date, float], dates: Sequence[date], twr_returns: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """Return the portfolio's and the benchmark's returns between two valuation dates."""
    twr = dict(
        zip(
            (stamp.date() for stamp in pd.DatetimeIndex(twr_returns.index)),
            twr_returns.to_numpy(dtype="float64"),
            strict=True,
        )
    )
    ends = [d for d in dates[1:] if d in twr]
    index = pd.DatetimeIndex([pd.Timestamp(d) for d in ends], name="period_end")
    portfolio = pd.Series(
        [float(twr[d]) for d in ends], index=index, name="portfolio", dtype="float64"
    )
    previous_of = dict(zip(dates[1:], dates, strict=False))
    bench = pd.Series(
        [value[d] / value[previous_of[d]] - 1.0 for d in ends],
        index=index,
        name="benchmark",
        dtype="float64",
    )
    return portfolio, bench


def _over(risk_free: pd.Series | None, portfolio: pd.Series) -> pd.Series | None:
    return None if risk_free is None else risk_free.reindex(portfolio.index)


def _summary(
    composite: Composite,
    start: date,
    names: Mapping[str, str],
    left_out: tuple[tuple[str, str], ...],
) -> CompositeSummary:
    def named(weights: Mapping[str, float]) -> dict[str, float]:
        return {names.get(name, name): weight for name, weight in weights.items()}

    return CompositeSummary(
        source=composite.source,
        rebalancing=composite.rebalancing,
        weights=((start, named(composite.weights)),
                 *((c.start, named(c.weights)) for c in composite.changes)),
        left_out=left_out,
    )  # fmt: skip


def _outputs(
    spec: BenchmarkSpec,
    portfolio: pd.Series,
    bench: pd.Series,
    rf: pd.Series | None,
    *,
    monthly: bool,
    currency: Currency,
    carried: Sequence[tuple[str, date, date]],
    composite: CompositeSummary | None = None,
    path: CompositePath | None = None,
) -> BenchmarkOutputs:
    """Measure the portfolio against the benchmark over the same periods."""
    ends = [stamp.date() for stamp in pd.DatetimeIndex(portfolio.index)]
    table = pd.DataFrame({"portfolio": portfolio, "benchmark": bench, "active": portfolio - bench})
    reasons: dict[str, str] = {}
    scalars: dict[str, float] = {}
    te = ir = up = down = None
    fit: CapmEstimate | None = None
    p_total: float | None = None
    b_total: float | None = None
    if ends:
        p_total = float(np.prod(1.0 + portfolio.to_numpy()) - 1.0)
        b_total = float(np.prod(1.0 + bench.to_numpy()) - 1.0)
        scalars |= {
            "compared_total": p_total,
            "benchmark_total": b_total,
            "active_total": p_total - b_total,
        }
    x, y = bench, portfolio
    if rf is not None:
        if rf.isna().any():
            raise ValidationError("the risk-free series does not cover every benchmark period")
        table["risk_free"] = rf.to_numpy()
        x = (bench - rf).rename("excess_benchmark")
        y = (portfolio - rf).rename("excess_portfolio")
        table["excess_portfolio"] = y.to_numpy()
        table["excess_benchmark"] = x.to_numpy()
    if not monthly:
        reason = 'annualised measures need return_frequency = "monthly"'
        measures = ("tracking_error", "information_ratio", "capm", "up_capture", "down_capture")
        reasons = dict.fromkeys(measures, reason)
    else:
        te = _measure(reasons, "tracking_error", lambda: tracking_error(
            portfolio, bench, periods_per_year=MONTHLY))  # fmt: skip
        ir = _measure(reasons, "information_ratio", lambda: information_ratio(
            portfolio, bench, periods_per_year=MONTHLY))  # fmt: skip
        fit = _measure(reasons, "capm", lambda: capm_regression(
            y, x, periods_per_year=MONTHLY))  # fmt: skip
        up = _measure(reasons, "up_capture", lambda: up_capture(
            portfolio, bench, periods_per_year=MONTHLY))  # fmt: skip
        down = _measure(reasons, "down_capture", lambda: down_capture(
            portfolio, bench, periods_per_year=MONTHLY))  # fmt: skip
    if te is not None:
        scalars["tracking_error"] = te
    if ir is not None:
        scalars["information_ratio"] = ir
    if fit is not None:
        scalars |= {
            "beta": fit.beta,
            "beta_se": fit.se_beta,
            "alpha_annual": fit.alpha_annualised,
            "alpha_annual_se": fit.se_alpha_annualised,
            "r_squared": fit.r_squared,
        }
    up_months, down_months = int((bench > 0).sum()), int((bench < 0).sum())
    if monthly and ends:
        scalars |= {"up_months": float(up_months), "down_months": float(down_months)}
        scalars |= {} if up is None else {"up_capture": up}
        scalars |= {} if down is None else {"down_capture": down}
    summary = BenchmarkSummary(
        name=spec.name,
        currency=currency,
        window_start=ends[0] if ends else None,
        window_end=ends[-1] if ends else None,
        n_periods=len(ends),
        portfolio_total=p_total,
        benchmark_total=b_total,
        tracking_error=te,
        information_ratio=ir,
        capm=fit,
        on_excess=rf is not None,
        reasons=reasons,
        carried=tuple(carried),
        up_capture=up,
        down_capture=down,
        up_periods=up_months,
        down_periods=down_months,
        composite=composite,
    )
    return BenchmarkOutputs(
        summary, table, scalars, portfolio, bench, None if path is None else path.rebalancings
    )


def _measure(reasons: dict[str, str], name: str, compute: Callable[[], _T]) -> _T | None:
    try:
        return compute()
    except UndefinedMetricError as error:
        reasons[name] = str(error)
        return None


def _levels_in_base(
    level: pd.Series,
    currency: Currency,
    base: Currency,
    fx: Dataset | None,
    fx_max_age_days: int | None,
    max_price_age_days: int,
    dates: Sequence[date],
    carried: list[tuple[str, date, date]],
    component: str = "",
) -> dict[date, float]:
    if currency != base and fx is None:
        raise ValidationError(
            f"the benchmark{' ' + component if component else ''} is in {currency.code}: a "
            f"{base.code} report needs an fx input to convert it"
        )
    own = f"{component} " if component else ""
    rates = None
    if currency != base:
        rates = unit_values(fx, base, {currency})[currency.code].dropna()
    out = {}
    for day in dates:
        amount, used = _last(level, day, max_price_age_days, f"benchmark {own}level".strip())
        if used != day:
            carried.append((f"{own}level", day, used))
        if rates is not None:
            assert fx_max_age_days is not None  # required with an fx input
            rate, on = _last(rates, day, fx_max_age_days, f"{currency.code} rate")
            if on != day:
                carried.append((f"{own}{currency.code} rate", day, on))
            amount *= rate
        out[day] = amount
    return out


def _last(series: pd.Series, day: date, max_age_days: int, what: str) -> tuple[float, date]:
    before = series.loc[: pd.Timestamp(day)]
    if before.empty:
        raise ValidationError(f"no {what} on or before {day}")
    used = pd.Timestamp(before.index[-1]).date()
    if (day - used).days > max_age_days:
        raise ValidationError(
            f"the {what} on {day} would come from {used}, older than {max_age_days} days"
        )
    return float(before.iloc[-1]), used
