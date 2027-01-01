"""The monthly history of chosen building blocks, in one currency, nominal or real (14.1).

:func:`block_returns` builds each block from parsed source data, converts it to the requested
currency with the ECB's month-end reference rates, deflates it with the price index of that
currency when real terms are asked (the euro-area HICP, the US CPI-U or the UK CPI, design note
22.2), and returns the months all blocks share. Nothing is filled: a block
that lacks a month inside the window raises, naming the block and the month.

Annual blocks (JST, 14.1c) work the same way over years: they are deflated with their own
country's CPI, stay in their own currency and are never mixed with monthly blocks.

A block in another currency may be **hedged** into the requested one (design note 22.8): one-month
forwards priced from the two currencies' cash blocks (:data:`CASH_BLOCKS`), with a stated ratio and
cost (:class:`Hedge`, :func:`~qrlab.blocks.series.hedge_parts`), before real terms are taken.

What stands for the euro before 1999 is a choice, ``euro_before_1999``, off by default (design note
22.16, :mod:`qrlab.blocks.before_euro`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from qrlab.blocks.before_euro import (
    NO_EURO_HISTORY,
    euro_history_datasets,
    with_euro_history,
)
from qrlab.blocks.catalogue import BuildingBlock, block, uk_inflation, us_inflation
from qrlab.blocks.series import convert_returns, deflate, hedge_parts, inflation_returns
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.bls import CPI_DATASETS
from qrlab.data.ons import UK_CPI_DATASET
from qrlab.data.provenance import Dataset

__all__ = [
    "CASH_BLOCKS",
    "FX_DATASET",
    "HICP_DATASET",
    "NATIVE",
    "PRICE_INDICES",
    "BlockHistory",
    "Hedge",
    "PriceIndex",
    "block_returns",
    "needed_datasets",
    "real_currency",
    "request_inflation",
]

NATIVE = "native"
"""Keep each block in the currency it is published in."""
FX_DATASET = "eurofxref-hist"
HICP_DATASET = "hicp_euro_area"
CASH_BLOCKS: Mapping[str, str] = {
    "EUR": "euro_cash",
    "USD": "us_cash",
    "GBP": "uk_cash",
    "CHF": "swiss_cash",
    "JPY": "japan_cash",
}
"""Currency -> the cash block whose returns price a forward in it (design note 22.8)."""


@dataclass(frozen=True)
class Hedge:
    """A block's currency hedge: the share of its value hedged and the cost a year."""

    ratio: float
    cost: float


@dataclass(frozen=True)
class PriceIndex:
    """The price index that deflates real terms in one currency."""

    name: str
    datasets: tuple[str, ...]
    inflation: Callable[[Mapping[str, Dataset]], pd.Series]


def _hicp(data: Mapping[str, Dataset]) -> pd.Series:
    return inflation_returns(data[HICP_DATASET].data["HICP"])


PRICE_INDICES: Mapping[str, PriceIndex] = {
    "EUR": PriceIndex("the euro-area HICP", (HICP_DATASET,), _hicp),
    "USD": PriceIndex("the US CPI-U", CPI_DATASETS, us_inflation),
    "GBP": PriceIndex("the UK CPI", (UK_CPI_DATASET,), uk_inflation),
}
"""Currency -> the price index of real terms in it."""


@dataclass(frozen=True)
class BlockHistory:
    """Simple returns of the chosen blocks over their common window, monthly or annual.

    ``first`` and ``last`` are each block's own first and last period, in the requested
    currency and terms, before the common window is taken.
    """

    returns: pd.DataFrame
    blocks: tuple[BuildingBlock, ...]
    currency: str
    real: bool
    first: Mapping[str, pd.Timestamp]
    last: Mapping[str, pd.Timestamp]
    frequency: Frequency = Frequency.MONTHLY
    hedges: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    """Per hedged block, :func:`~qrlab.blocks.series.hedge_parts` over the window, nominal."""
    euro_before_1999: str = NO_EURO_HISTORY
    """What stands for the euro before 1999 (:mod:`qrlab.blocks.before_euro`)."""


def _cash_blocks(hedged: Mapping[str, Hedge], currency: str) -> list[BuildingBlock]:
    """Return the cash blocks the hedges need, refusing a hedge that cannot be priced."""
    if not hedged:
        return []
    if currency == NATIVE:
        raise ValidationError('a hedge needs a currency to hedge into, not "native"')
    needed = {currency}
    for name in hedged:
        item = block(name)
        if item.frequency is not Frequency.MONTHLY:
            raise ValidationError(f"{name}: an annual block cannot be hedged with monthly forwards")
        if item.currency == currency:
            raise ValidationError(f"{name} is published in {currency}: it needs no hedge")
        needed.add(item.currency)
    for code in sorted(needed):
        if code not in CASH_BLOCKS:
            raise ValidationError(
                f"no cash block in {code} to price a forward: hedging works in "
                f"{', '.join(CASH_BLOCKS)}"
            )
    return [block(CASH_BLOCKS[code]) for code in sorted(needed)]


def needed_datasets(
    block_ids: Sequence[str],
    *,
    currency: str,
    real: bool,
    own: Sequence[BuildingBlock] = (),
    hedged: Mapping[str, Hedge] | None = None,
    euro_before_1999: str = NO_EURO_HISTORY,
) -> list[str]:
    """Return the source datasets a request needs: the blocks', the FX rates', the HICP's.

    ``hedged`` adds the cash blocks of both currencies of each hedge, and ``euro_before_1999``
    the BIS's files when they lengthen this request.
    """
    chosen = [*(block(b) for b in block_ids), *own]
    names = [name for b in chosen for name in b.datasets]
    names.extend(n for b in _cash_blocks(hedged or {}, currency) for n in b.datasets)
    if currency != NATIVE and any(b.currency != currency for b in chosen):
        names.append(FX_DATASET)
    general = [b for b in chosen if b.deflator is None]
    if real and general:
        names.extend(PRICE_INDICES[real_currency(general, currency)].datasets)
    names.extend(
        euro_history_datasets(names, chosen, euro=euro_before_1999, converted=currency != NATIVE)
    )
    return sorted(set(names))


def real_currency(blocks: Sequence[BuildingBlock], currency: str) -> str:
    """Return the currency whose price index deflates ``blocks`` in real terms.

    The run's currency, or with :data:`NATIVE` the one currency the blocks share. It must have a
    price index (:data:`PRICE_INDICES`).

    Raises
    ------
    ValidationError
        For native blocks in several currencies, or a currency without a price index.
    """
    if currency == NATIVE:
        found = sorted({b.currency for b in blocks})
        if len(found) != 1:
            raise ValidationError(
                f'real terms with currency = "native" need blocks in one currency; got {found}'
            )
        currency = found[0]
    if currency not in PRICE_INDICES:
        known = ", ".join(f"{code} ({index.name})" for code, index in PRICE_INDICES.items())
        raise ValidationError(f"real terms need a price index; there is one for {known}")
    return currency


class MissingPeriodError(ValidationError):
    """A block has no value for a period inside the window.

    ``whole_from`` is the first period after its last hole, ``None`` when the window has none.
    """

    def __init__(self, message: str, *, whole_from: date | None = None) -> None:
        """Keep the period the block is whole from."""
        super().__init__(message)
        self.whole_from = whole_from


def block_returns(
    block_ids: Sequence[str],
    datasets: Mapping[str, Dataset],
    *,
    currency: str,
    real: bool,
    start: date | None = None,
    end: date | None = None,
    own: Sequence[BuildingBlock] = (),
    hedged: Mapping[str, Hedge] | None = None,
    euro_before_1999: str = NO_EURO_HISTORY,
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
        Deflate with the price index of the currency (:data:`PRICE_INDICES`): returns in
        euros, dollars or pounds.
    start, end
        Optional limits; their months must lie inside the window the data allow.
    own
        The owner's own series (:func:`qrlab.blocks.own_block`), after the catalogue blocks.
    hedged
        Catalogue blocks among ``block_ids`` hedged into ``currency``, with their hedges
        (design note 22.8).
    euro_before_1999
        What stands for the euro before 1999: ``"none"`` (the ECB's rates only), ``"ecu"``,
        ``"mark"`` or ``"lira"`` (:mod:`qrlab.blocks.before_euro`).

    Raises
    ------
    ValidationError
        For an unknown or repeated block, missing source data, real terms in a currency
        without a price index, a
        limit outside the data, or a month missing inside the window.
    """
    if not block_ids and not own:
        raise ValidationError("choose at least one building block")
    chosen = (*(block(b) for b in block_ids), *own)
    if len({b.id for b in chosen}) != len(chosen):
        raise ValidationError("a building block is chosen twice")
    frequencies = {b.frequency for b in chosen}
    if len(frequencies) > 1:
        raise ValidationError("annual and monthly blocks cannot share a table")
    frequency = frequencies.pop()
    if frequency is Frequency.ANNUAL and currency != NATIVE:
        raise ValidationError(
            'annual JST blocks stay in their own currency: set currency = "native" '
            "(JST's exchange rate is not documented as a year-end rate)"
        )
    general = [b for b in chosen if b.deflator is None]
    index = PRICE_INDICES[real_currency(general, currency)] if real and general else None
    hedged = dict(hedged or {})
    if unknown := sorted(set(hedged) - set(block_ids)):
        raise ValidationError(f"hedged blocks must be among the chosen blocks: {unknown}")
    missing = [
        n
        for n in needed_datasets(
            block_ids,
            currency=currency,
            real=real,
            own=own,
            hedged=hedged,
            euro_before_1999=euro_before_1999,
        )
        if n not in datasets
    ]
    if missing:
        raise ValidationError(f"missing source data {missing}")
    datasets = with_euro_history(datasets, euro=euro_before_1999)
    prices = index.inflation(datasets) if index is not None else None
    cash = {b.currency: b.returns(datasets) for b in _cash_blocks(hedged, currency)}
    series: dict[str, pd.Series] = {}
    parts: dict[str, pd.DataFrame] = {}
    for item in chosen:
        values = item.returns(datasets)
        if item.id in hedged:
            hedge = hedged[item.id]
            parts[item.id] = hedge_parts(
                values, datasets[FX_DATASET].data, source=item.currency, target=currency,
                home_cash=cash[currency], foreign_cash=cash[item.currency], ratio=hedge.ratio,
                cost=hedge.cost, periods_per_year=12,
            )  # fmt: skip
            values = parts[item.id]["hedged"].rename(item.id)
        elif currency not in (NATIVE, source := _published_in(item, datasets)):
            values = convert_returns(
                values, datasets[FX_DATASET].data, source=source, target=currency
            )
        if real:
            inflation = item.deflator(datasets) if item.deflator is not None else prices
            assert inflation is not None
            values = deflate(values, inflation)
        if values.dropna().empty:
            raise ValidationError(f"{item.id}: no period has a value in the requested terms")
        series[item.id] = values
    first = {k: pd.Timestamp(v.dropna().index[0]) for k, v in series.items()}
    last = {k: pd.Timestamp(v.dropna().index[-1]) for k, v in series.items()}
    window_start, window_end = _window(first, last, start, end, frequency)
    columns = {}
    for name, values in series.items():
        part = values.loc[window_start:window_end]
        expected = pd.date_range(window_start, window_end, freq=_ALIAS[frequency])
        gaps = expected.difference(pd.DatetimeIndex(part.dropna().index))
        if len(gaps):
            label = _LABEL[frequency]
            whole = gaps[-1] + pd.offsets.Day(1) + _OFFSET[frequency]
            since = f"; whole from {whole:{label}} on" if whole <= window_end else ""
            raise MissingPeriodError(
                f"{name}: no value for {gaps[0]:{label}}{since}",
                whole_from=whole.date() if whole <= window_end else None,
            )
        columns[name] = part
    frame = pd.DataFrame(columns)
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    hedges = {k: v.loc[window_start:window_end] for k, v in parts.items()}
    return BlockHistory(frame, chosen, currency, real, first, last, frequency, hedges,
                        euro_before_1999)  # fmt: skip


def first_whole_period(
    block_ids: Sequence[str],
    datasets: Mapping[str, Dataset],
    *,
    currency: str,
    real: bool,
) -> date:
    """Return the first period from which every block has a value up to the last they share.

    Italy's bill rate since 1870 has no value from 1872 to 1884 and from 1915 to 1921: a history
    with it is whole from 1922 (design note 22.22). Nothing is filled.

    Raises
    ------
    ValidationError
        When no such period exists, or for the reasons of :func:`block_returns`.
    """
    start: date | None = None
    while True:
        try:
            history = block_returns(block_ids, datasets, currency=currency, real=real, start=start)
        except MissingPeriodError as gap:
            if gap.whole_from is None:
                raise
            start = gap.whole_from
        else:
            return pd.Timestamp(history.returns.index[0]).date()


def _published_in(item: BuildingBlock, datasets: Mapping[str, Dataset]) -> str:
    """Return the currency of a block's returns: its old one when the rates know it before 1999."""
    old = item.legacy_currency
    if old is not None and FX_DATASET in datasets and old in datasets[FX_DATASET].data.columns:
        return old
    return item.currency


_ALIAS = {Frequency.MONTHLY: "ME", Frequency.ANNUAL: "YE"}
_LABEL = {Frequency.MONTHLY: "%Y-%m", Frequency.ANNUAL: "%Y"}
_OFFSET = {Frequency.MONTHLY: pd.offsets.MonthEnd(0), Frequency.ANNUAL: pd.offsets.YearEnd(0)}


def request_inflation(
    blocks: Sequence[BuildingBlock],
    datasets: Mapping[str, Dataset],
    *,
    currency: str,
    euro_before_1999: str = NO_EURO_HISTORY,
) -> pd.Series:
    """Return the period inflation that real terms use for ``blocks`` in ``currency``.

    The blocks' own deflator when every block has one (JST blocks of one country), else the
    month-on-month change of the currency's price index (:func:`real_currency`).
    """
    if blocks and all(b.deflator is not None for b in blocks):
        deflator = blocks[0].deflator
        assert deflator is not None
        return deflator(datasets)
    general = [b for b in blocks if b.deflator is None]
    index = PRICE_INDICES[real_currency(general, currency)]
    if missing := [name for name in index.datasets if name not in datasets]:
        raise ValidationError(f"missing source data {missing}")
    return index.inflation(with_euro_history(datasets, euro=euro_before_1999))


def _window(
    first: Mapping[str, pd.Timestamp],
    last: Mapping[str, pd.Timestamp],
    start: date | None,
    end: date | None,
    frequency: Frequency,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the periods every block has, narrowed to ``start`` and ``end``."""
    lo, hi = max(first.values()), min(last.values())
    label, offset = _LABEL[frequency], _OFFSET[frequency]
    if start is not None:
        wanted = pd.Timestamp(start) + offset
        if wanted < lo:
            late = sorted(k for k, v in first.items() if v > wanted)
            raise ValidationError(f"start {wanted:{label}} is before the data of {late}")
        lo = wanted
    if end is not None:
        wanted = pd.Timestamp(end) + offset
        if wanted > hi:
            early = sorted(k for k, v in last.items() if v < wanted)
            raise ValidationError(f"end {wanted:{label}} is after the data of {early}")
        hi = wanted
    if lo > hi:
        raise ValidationError(f"the window is empty: {lo:{label}} is after {hi:{label}}")
    return lo, hi
