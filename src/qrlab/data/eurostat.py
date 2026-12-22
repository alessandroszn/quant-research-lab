"""Eurostat: the harmonised consumer prices of single countries (design note 22.16).

Terms (read 2026-12-17): Eurostat's data may be reused (CC BY 4.0) if the source is acknowledged.

Source: the dissemination API, table ``prc_hicp_minr``, all items (``TOTAL``), index 2025 = 100
(``I25``), monthly from January 1996, tab-separated: a first cell with the dimensions, then one
column per month. A letter after a value is its flag; ``:`` is a missing value.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile, download

__all__ = [
    "COUNTRY_HICP_DATASET",
    "COUNTRY_HICP_URL",
    "HICP_COUNTRIES",
    "SOURCE",
    "TERMS",
    "download_country_hicp",
    "parse_country_hicp",
]

SOURCE = "eurostat"
TERMS = "Eurostat: reuse authorised (CC BY 4.0) if the source is acknowledged"
COUNTRY_HICP_DATASET = "prc_hicp_minr"
COUNTRY_HICP_URL = (
    "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/prc_hicp_minr/"
    "M.I25.TOTAL.?format=TSV"
)
HICP_COUNTRIES: Mapping[str, str] = MappingProxyType(
    {"IT": "italy", "DE": "germany", "FR": "france", "ES": "spain"}
)
"""Eurostat's country code -> the column of the parsed frame."""
_DIMENSIONS = r"freq,unit,coicop18,geo\TIME_PERIOD"
_MONTH = re.compile(r"\d{4}-(0[1-9]|1[0-2])")
_CELL = re.compile(r"(\d+(?:\.\d+)?|:)(?: ([a-z]+))?")


def download_country_hicp(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download the all-items HICP of every country into the raw store."""
    return download(
        fetcher, store, url=COUNTRY_HICP_URL, source=SOURCE, dataset=COUNTRY_HICP_DATASET,
        terms=TERMS, now=now,
    )  # fmt: skip


def parse_country_hicp(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the HICP of :data:`HICP_COUNTRIES`, one column each, by month end.

    A missing month inside a country's series raises; months it lacks at either end stay missing.
    """
    if (provenance.source, provenance.dataset) != (SOURCE, COUNTRY_HICP_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{COUNTRY_HICP_DATASET}, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    try:
        lines = content.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    header = [cell.strip() for cell in lines[0].split("\t")] if lines else []
    months = header[1:]
    if not months or header[0] != _DIMENSIONS or not all(map(_MONTH.fullmatch, months)):
        raise ParseError(f"unexpected header {header[:3]}")
    index = pd.DatetimeIndex([pd.Timestamp(f"{m}-01") + pd.offsets.MonthEnd(0) for m in months])
    if not index.equals(pd.date_range(index[0], index[-1], freq="ME")):
        raise ParseError("the months do not follow each other")
    found: dict[str, pd.Series] = {}
    for line in lines[1:]:
        key, *cells = line.split("\t")
        parts = key.split(",")
        if parts[:3] != ["M", "I25", "TOTAL"] or len(parts) != 4:
            raise ParseError(f"not the all-items index, 2025 = 100: {key!r}")
        if parts[3] not in HICP_COUNTRIES:
            continue
        name = HICP_COUNTRIES[parts[3]]
        if name in found or len(cells) != len(months):
            raise ParseError(f"{key}: a repeated line, or not one value a month")
        found[name] = pd.Series([_index(cell, key) for cell in cells], index=index)
    if lacking := sorted(set(HICP_COUNTRIES.values()) - set(found)):
        raise ParseError(f"the file lacks {lacking}")
    frame = pd.DataFrame({name: found[name] for name in HICP_COUNTRIES.values()})
    for name in frame.columns:
        values = frame[name]
        first, last = values.first_valid_index(), values.last_valid_index()
        if values.isna().all() or values.loc[first:last].isna().any():
            raise ParseError(f"{name}: a month is missing inside the series")
    return Dataset(
        data=frame,
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.INDEX_LEVEL,
        return_kind=None,
        currency=None,
        availability="Published in the middle of the next month; the last can be an estimate.",
        notes=(
            "HICP, all items, index 2025 = 100, not seasonally adjusted; months labelled by "
            "month end.",
            "Source: Eurostat (CC BY 4.0).",
        ),
    )


def _index(cell: str, key: str) -> float:
    match = _CELL.fullmatch(cell.strip())
    if match is None:
        raise ParseError(f"{key}: {cell!r} is not an index")
    if match.group(1) == ":":
        return math.nan
    value = float(match.group(1))
    if value <= 0.0:
        raise ParseError(f"{key}: {cell!r} is not a positive index")
    return value
