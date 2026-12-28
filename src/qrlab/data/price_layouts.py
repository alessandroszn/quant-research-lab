"""Recognise the price file of an issuer or an exchange, and join two of the same fund (22.20).

The mappings of the price files qrlab knows are shipped inside the package, in the folder
``price_files`` next to this module: the same files as in ``configs/csv_mappings/``. A file is
recognised only when its header matches and every row is read; the closest layout is never picked.
A layout may say where the file states its fund's ISIN, its currency and its name
(:class:`~qrlab.data.user_csv.StatedCell`).

:func:`join_prices` continues an older file with a newer one. They must share a day and agree on
every day they share: nothing is adjusted, and nothing is averaged.
"""

from __future__ import annotations

import hashlib
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache
from importlib.resources import files

import pandas as pd
import tomli_w

from qrlab.core.errors import QrlabError, ValidationError
from qrlab.core.money import Currency
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Provenance
from qrlab.data.user_csv import (
    ColumnSpec,
    CsvMapping,
    csv_mapping_of,
    parse_price_csv,
    read_stated,
)

__all__ = [
    "PriceLayout",
    "RecognisedPrices",
    "first_difference",
    "join_prices",
    "price_layouts",
    "price_mapping_text",
    "recognise_prices",
]


_SAME = 1e-9


@dataclass(frozen=True)
class PriceLayout:
    """A shipped price mapping: its file name without the ending, the mapping and the text."""

    key: str
    mapping: CsvMapping
    text: str

    @property
    def source(self) -> str:
        """The source's name, as in the data-sources guide."""
        return self.key if self.mapping.source is None else self.mapping.source.name


@dataclass(frozen=True)
class RecognisedPrices:
    """A file read by one layout, and what it states of itself.

    ``currency`` is the one the file states, or the layout's when it states none. ``isin`` and
    ``name`` are empty when the file does not state them. ``prices`` holds the days with a price.
    """

    layout: PriceLayout
    currency: Currency
    isin: str
    name: str
    prices: pd.Series


@lru_cache(maxsize=1)
def price_layouts() -> tuple[PriceLayout, ...]:
    """Return the shipped layouts, sorted by key."""
    folder = files("qrlab.data") / "price_files"
    texts = {
        entry.name.removesuffix(".toml"): entry.read_text(encoding="utf-8")
        for entry in folder.iterdir()
        if entry.name.endswith(".toml")
    }
    return tuple(
        PriceLayout(key, csv_mapping_of(tomllib.loads(text), f"{key}.toml"), text)
        for key, text in sorted(texts.items())
    )


def recognise_prices(
    content: bytes, *, layouts: Sequence[PriceLayout] | None = None
) -> tuple[RecognisedPrices, ...]:
    """Return every layout that reads the whole file, each with its currency and its prices.

    One file may hold the same fund's prices in two currencies (Vanguard's does): the caller
    chooses. Two layouts that read it in the same currency are a mistake in the layouts.

    Parameters
    ----------
    content
        The file as downloaded.
    layouts
        The layouts to try; ``None`` for the shipped ones (:func:`price_layouts`).

    Raises
    ------
    ParseError
        When no layout reads the file, with the reason for each, or when two do in the same
        currency.
    """
    found: list[RecognisedPrices] = []
    refused: list[str] = []
    for layout in price_layouts() if layouts is None else layouts:
        try:
            found.append(_read(content, layout))
        except QrlabError as exc:
            refused.append(f"{layout.key}: {exc}")
    if not found:
        raise ParseError("the file fits no known layout. " + "; ".join(refused))
    if len({f.currency for f in found}) < len(found):
        names = ", ".join(f.layout.key for f in found)
        raise ParseError(f"the file fits more than one layout: {names}")
    return tuple(found)


def _read(content: bytes, layout: PriceLayout) -> RecognisedPrices:
    stated = read_stated(content, layout.mapping)
    currency = Currency(stated["currency"]) if "currency" in stated else layout.mapping.currency
    mapping = replace(layout.mapping, currency=currency)
    data = parse_price_csv(content, _in_memory(content), mapping).dataset.data
    prices = data.iloc[:, 0].dropna()
    if prices.empty:
        raise ParseError("the file has no price")
    return RecognisedPrices(
        layout, currency, stated.get("isin", ""), stated.get("name", ""), prices
    )


def _in_memory(content: bytes) -> Provenance:
    """Return a provenance for a file that is only looked at: the runs record their own."""
    return Provenance(
        source="user",
        dataset="prices",
        url="file:prices",
        retrieved_at=datetime(1970, 1, 1, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms="user-supplied file",
    )


def price_mapping_text(layout: PriceLayout, *, isin: str, currency: Currency) -> str:
    """Return the TOML mapping that reads a file of this layout as ``isin``'s prices."""
    raw = tomllib.loads(layout.text)
    raw["currency"] = currency.code
    (column,) = raw["columns"]
    raw["columns"][column]["instrument"] = ColumnSpec(
        isin, next(iter(layout.mapping.columns.values())).price_type
    ).instrument
    head = (
        f"# Written by qrlab from its {layout.key} layout: how to read the price file of {isin}.\n"
    )
    return head + tomli_w.dumps(raw)


def first_difference(one: pd.Series, other: pd.Series) -> pd.Timestamp | None:
    """Return the first shared day on which two price series differ, ``None`` when they agree."""
    shared = one.index.intersection(other.index)
    gap = (one.loc[shared] - other.loc[shared]).abs()
    differs = gap > _SAME * one.loc[shared]  # the same number, however it was written
    return shared[differs.to_numpy()][0] if differs.any() else None


def join_prices(parts: Sequence[pd.Series]) -> pd.Series:
    """Join the price series of one fund, from files that overlap, into one.

    The series are taken from the one that starts first. Each next one must share at least one
    day with those before it and have the same price on every shared day. Days without a price
    are left out. The order of ``parts`` does not matter.

    Raises
    ------
    ValidationError
        When two parts share no day, or differ on one: the first such day is named.
    """
    known = [p for p in (part.dropna() for part in parts) if not p.empty]
    if not known:
        raise ValidationError("no prices to join")
    ordered = sorted(known, key=lambda p: (p.index[0], p.index[-1]))
    out = ordered[0]
    for part in ordered[1:]:
        shared = out.index.intersection(part.index)
        if shared.empty:
            raise ValidationError(
                f"the price files share no day: one ends on {out.index[-1].date()}, the next "
                f"starts on {part.index[0].date()}"
            )
        day = first_difference(out, part)
        if day is not None:
            raise ValidationError(
                f"the price files differ on {day.date()}: {out[day]:g} and {part[day]:g}"
            )
        out = pd.concat([out, part.loc[part.index.difference(out.index)]]).sort_index()
    return out
