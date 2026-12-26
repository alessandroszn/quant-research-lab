r"""A benchmark of several components: stated weights, rebalancing and dates (design note 20.3).

With :math:`V_k(d)` the total-return value of component :math:`k` in the base currency, and
weights :math:`w_k` set at the close of date :math:`s`, the composite is worth

.. math:: C(d) = C(s) \sum_k w_k \frac{V_k(d)}{V_k(s)}

until the next rebalancing. It pays no costs and no taxes. A rebalancing falls on the last date
given in a month, a calendar quarter or a calendar year; new weights apply at the close of the
first date on or after theirs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError

__all__ = [
    "CompositePath",
    "Rebalancing",
    "WeightChange",
    "check_component_weights",
    "composite_level",
    "weights_held",
    "weights_in_force",
]

_TOLERANCE = 1e-9


class Rebalancing(Enum):
    """When a composite goes back to its weights."""

    NEVER = "never"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"


_PERIOD = {Rebalancing.MONTHLY: "M", Rebalancing.QUARTERLY: "Q", Rebalancing.YEARLY: "Y"}


@dataclass(frozen=True)
class WeightChange:
    """New ``weights`` from the first date on or after ``start``."""

    start: date
    weights: Mapping[str, float]


@dataclass(frozen=True)
class CompositePath:
    """A composite's path.

    Parameters
    ----------
    level
        Its value on each date, 1 on the first.
    rebalancings
        One row per date and component traded: the weight ``before`` and ``after`` (on the
        first date both are the starting weight). Nothing on the last date, where no period
        follows.
    """

    level: pd.Series
    rebalancings: pd.DataFrame


def check_component_weights(weights: Mapping[str, float], where: str = "weights") -> None:
    """Refuse weights that are not positive or do not add up to 1; they are never rescaled."""
    if not weights:
        raise ValidationError(f"{where}: a composite needs at least one component")
    for name, value in weights.items():
        if type(value) not in (int, float) or not (math.isfinite(value) and value > 0):
            raise ValidationError(f"{where}: {name}: a weight must be a positive number")
    total = math.fsum(weights.values())
    if abs(total - 1.0) > _TOLERANCE:
        raise ValidationError(f"{where} add up to {total:.10g}, not 1; they are not rescaled")


def weights_in_force(
    dates: pd.DatetimeIndex, weights: Mapping[str, float], changes: Sequence[WeightChange] = ()
) -> pd.DataFrame:
    """Return, for each date, the target weights after its close (0 for a component not held).

    Raises
    ------
    ValidationError
        For bad weights, changes out of date order, one that is not after the first date, or
        two that would apply on the same date.
    """
    if len(dates) == 0:
        raise ValidationError("a composite needs at least one date")
    if not (dates.is_monotonic_increasing and dates.is_unique):
        raise ValidationError("the dates of a composite must be sorted and unique")
    check_component_weights(weights)
    starts = [c.start for c in changes]
    if starts != sorted(set(starts)):
        raise ValidationError("the changes of weights must be in date order, one per date")
    names = list(dict.fromkeys([*weights, *(n for c in changes for n in c.weights)]))
    table = np.tile([float(weights.get(n, 0.0)) for n in names], (len(dates), 1))
    used: set[int] = set()
    for change in changes:
        check_component_weights(change.weights, f"weights from {change.start}")
        if change.start <= dates[0].date():
            raise ValidationError(
                f"the change of weights from {change.start} must come after the first date "
                f"compared, {dates[0].date()}: before it, state the weights themselves"
            )
        at = int(dates.searchsorted(pd.Timestamp(change.start)))
        if at == len(dates):
            break  # still to come
        if at in used:
            raise ValidationError(f"two changes of weights both apply on {dates[at].date()}")
        used.add(at)
        table[at:] = [float(change.weights.get(n, 0.0)) for n in names]
    return pd.DataFrame(table, index=dates, columns=names)


def composite_level(
    values: pd.DataFrame,
    weights: Mapping[str, float],
    *,
    rebalancing: Rebalancing,
    changes: Sequence[WeightChange] = (),
) -> CompositePath:
    """Return the composite's level on the dates of ``values``, without costs or taxes.

    Parameters
    ----------
    values
        Total-return value of each component (columns) in one currency, by date. A component
        needs values only while it is held.
    weights
        The starting weights: positive, adding up to 1.
    rebalancing
        When the composite goes back to its weights.
    changes
        New weights from later dates, in order.
    """
    dates = pd.DatetimeIndex(values.index)
    targets = weights_in_force(dates, weights, changes)
    if missing := [name for name in targets.columns if name not in values.columns]:
        raise ValidationError(f"the composite has no values for {missing}")
    prices = values[list(targets.columns)].to_numpy(dtype="float64")
    target = targets.to_numpy()
    last = len(dates) - 1
    due = np.zeros(len(dates), dtype=bool)
    if rebalancing in _PERIOD:
        period = dates.to_period(_PERIOD[rebalancing])
        due[:-1] = np.asarray(period[:-1] != period[1:])
    level = np.ones(len(dates))
    amounts = target[0].copy()
    rows = [(dates[0], amounts, amounts)]
    _require(prices[0], amounts > 0, targets.columns, dates[0])
    for i in range(1, len(dates)):
        held = amounts > 0
        _require(prices[i], held, targets.columns, dates[i])
        amounts = np.where(held, amounts, 0.0)
        amounts[held] = amounts[held] * (prices[i][held] / prices[i - 1][held])
        level[i] = amounts.sum()
        if i < last and (due[i] or (target[i] != target[i - 1]).any()):
            rows.append((dates[i], amounts / level[i], target[i]))
            amounts = level[i] * target[i]
            _require(prices[i], amounts > 0, targets.columns, dates[i])
    return CompositePath(
        pd.Series(level, index=dates, name="composite"), _table(rows, list(targets.columns))
    )


def weights_held(values: pd.DataFrame, path: CompositePath) -> pd.DataFrame:
    """Return the weights the composite holds after the close of each date, trades included.

    ``values`` are those the ``path`` was computed on (:func:`composite_level`). The row of a
    date is what the next period starts with.
    """
    after = path.rebalancings.pivot_table(
        index="date", columns="component", values="after", fill_value=0.0
    )
    dates = pd.DatetimeIndex(path.level.index)
    names = [name for name in values.columns if name in after.columns]
    prices = values[names].to_numpy(dtype="float64")
    out = np.zeros((len(dates), len(names)))
    traded = {day: i for i, day in enumerate(pd.DatetimeIndex(after.index))}
    since, target = 0, np.zeros(len(names))
    for i, day in enumerate(dates):
        if day in traded:
            since, target = i, after[names].to_numpy()[traded[day]]
        held = target > 0
        grown = np.where(held, target * np.divide(
            prices[i], prices[since], out=np.ones(len(names)), where=held
        ), 0.0)  # fmt: skip
        out[i] = grown * (path.level.iloc[since] / path.level.iloc[i])
    return pd.DataFrame(out, index=dates, columns=names)


def _require(row: np.ndarray, held: np.ndarray, names: pd.Index, day: pd.Timestamp) -> None:
    bad = held & ~(np.isfinite(row) & (row > 0))
    if bad.any():
        raise ValidationError(f"{names[int(np.argmax(bad))]} has no value on {day.date()}")


def _table(
    rows: Sequence[tuple[pd.Timestamp, np.ndarray, np.ndarray]], names: Sequence[str]
) -> pd.DataFrame:
    records = [
        (day, name, float(b), float(a))
        for day, before, after in rows
        for name, b, a in zip(names, before, after, strict=True)
        if b > 0 or a > 0
    ]
    frame = pd.DataFrame(records, columns=["date", "component", "before", "after"])
    return frame.set_index(["date", "component"])
