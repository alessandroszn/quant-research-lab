"""The monthly history of chosen building blocks, in one currency, nominal or real (14.1).

:func:`block_returns` builds each block from parsed source data, converts it to the requested
currency with the ECB's month-end reference rates, deflates it with the euro-area HICP when
real terms are asked, and returns the months all blocks share. Nothing is filled: a block
that lacks a month inside the window raises, naming the block and the month.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import pandas as pd

from qrlab.blocks.catalogue import BuildingBlock, block
from qrlab.blocks.series import convert_returns, deflate, inflation_returns
from qrlab.core.errors import ValidationError
from qrlab.data.provenance import Dataset

__all__ = [
    "FX_DATASET",
    "HICP_DATASET",
    "NATIVE",
    "BlockHistory",
    "block_returns",
    "needed_datasets",
]

NATIVE = "native"
"""Keep each block in the currency it is published in."""
FX_DATASET = "eurofxref-hist"
HICP_DATASET = "hicp_euro_area"


@dataclass(frozen=True)
class BlockHistory:
    """Monthly simple returns of the chosen blocks over their common window.

    ``first`` and ``last`` are each block's own first and last month, in the requested
    currency and terms, before the common window is taken.
    """

    returns: pd.DataFrame
    blocks: tuple[BuildingBlock, ...]
    currency: str
    real: bool
    first: Mapping[str, pd.Timestamp]
    last: Mapping[str, pd.Timestamp]


def needed_datasets(
    block_ids: Sequence[str],
    *,
    currency: str,
    real: bool,
    own: Sequence[BuildingBlock] = (),
) -> list[str]:
    """Return the source datasets a request needs: the blocks', the FX rates', the HICP's."""
    chosen = [*(block(b) for b in block_ids), *own]
    names = [name for b in chosen for name in b.datasets]
    if currency != NATIVE and any(b.currency != currency for b in chosen):
        names.append(FX_DATASET)
    if real:
        names.append(HICP_DATASET)
    return sorted(set(names))


def block_returns(
    block_ids: Sequence[str],
    datasets: Mapping[str, Dataset],
    *,
    currency: str,
    real: bool,
    start: date | None = None,
    end: date | None = None,
    own: Sequence[BuildingBlock] = (),
) -> BlockHistory:
    """Return the monthly history of ``block_ids`` over their common window.

    Parameters
    ----------
    block_ids
        Catalogue identifiers, without repeats.
    datasets
        Parsed source data by dataset name (see :func:`needed_datasets`).
    currency
        An ISO code with ECB reference rates (``"EUR"`` included), or :data:`NATIVE`.
    real
        Deflate with the euro-area HICP. Only for returns in euros.
    start, end
        Optional limits; their months must lie inside the window the data allow.
    own
        The owner's own series (:func:`qrlab.blocks.own_block`), after the catalogue blocks.

    Raises
    ------
    ValidationError
        For an unknown or repeated block, missing source data, real terms not in euros, a
        limit outside the data, or a month missing inside the window.
    """
    if not block_ids and not own:
        raise ValidationError("choose at least one building block")
    chosen = (*(block(b) for b in block_ids), *own)
    if len({b.id for b in chosen}) != len(chosen):
        raise ValidationError("a building block is chosen twice")
    if real and not _all_in_euros(chosen, currency):
        raise ValidationError(
            "real terms use the euro-area HICP, so they need returns in euros (currency EUR)"
        )
    missing = [
        n
        for n in needed_datasets(block_ids, currency=currency, real=real, own=own)
        if n not in datasets
    ]
    if missing:
        raise ValidationError(f"missing source data {missing}")
    inflation = inflation_returns(datasets[HICP_DATASET].data["HICP"]) if real else None
    series: dict[str, pd.Series] = {}
    for item in chosen:
        values = item.returns(datasets)
        if currency not in (NATIVE, item.currency):
            values = convert_returns(
                values, datasets[FX_DATASET].data, source=item.currency, target=currency
            )
        if inflation is not None:
            values = deflate(values, inflation)
        series[item.id] = values
    first = {k: pd.Timestamp(v.index[0]) for k, v in series.items()}
    last = {k: pd.Timestamp(v.index[-1]) for k, v in series.items()}
    window_start, window_end = _window(first, last, start, end)
    columns = {}
    for name, values in series.items():
        part = values.loc[window_start:window_end]
        expected = pd.date_range(window_start, window_end, freq="ME")
        gaps = expected.difference(pd.DatetimeIndex(part.dropna().index))
        if len(gaps):
            raise ValidationError(f"{name}: no value for {gaps[0]:%Y-%m}")
        columns[name] = part
    frame = pd.DataFrame(columns)
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    return BlockHistory(frame, chosen, currency, real, first, last)


def _all_in_euros(chosen: tuple[BuildingBlock, ...], currency: str) -> bool:
    if currency == NATIVE:
        return all(b.currency == "EUR" for b in chosen)
    return currency == "EUR"


def _window(
    first: Mapping[str, pd.Timestamp],
    last: Mapping[str, pd.Timestamp],
    start: date | None,
    end: date | None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the months every block has, narrowed to ``start`` and ``end``."""
    lo, hi = max(first.values()), min(last.values())
    if start is not None:
        wanted = pd.Timestamp(start) + pd.offsets.MonthEnd(0)
        if wanted < lo:
            late = sorted(k for k, v in first.items() if v > wanted)
            raise ValidationError(f"start {wanted:%Y-%m} is before the data of {late}")
        lo = wanted
    if end is not None:
        wanted = pd.Timestamp(end) + pd.offsets.MonthEnd(0)
        if wanted > hi:
            early = sorted(k for k, v in last.items() if v < wanted)
            raise ValidationError(f"end {wanted:%Y-%m} is after the data of {early}")
        hi = wanted
    if lo > hi:
        raise ValidationError(f"the window is empty: {lo:%Y-%m} is after {hi:%Y-%m}")
    return lo, hi
