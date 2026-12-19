"""Office for National Statistics: the UK consumer price index, CPI (design note 22.2).

Terms (read 2026-12-16): the Open Government Licence v3.0, which allows copying, adapting and
publishing with the attribution "Contains public sector information licensed under the Open
Government Licence v3.0" and the source named; that line travels with every run.

Source: one CSV file per series from the ONS time-series page, a few lines of metadata (title, CDID,
unit, release dates), then the yearly, the quarterly and the monthly values. Only series ``D7BT`` is
read: CPI index 00, all items, 2015 = 100, monthly from January 1988, one decimal.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Callable
from datetime import datetime

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile, download

__all__ = [
    "SOURCE",
    "TERMS",
    "UK_CPI_DATASET",
    "UK_CPI_URL",
    "download_uk_cpi",
    "parse_uk_cpi",
]

SOURCE = "ons"
TERMS = (
    "Contains public sector information licensed under the Open Government Licence v3.0. "
    "Source: Office for National Statistics"
)
UK_CPI_DATASET = "D7BT"
"""CPI index 00: all items, 2015 = 100."""
UK_CPI_URL = (
    "https://www.ons.gov.uk/generator?format=csv"
    "&uri=/economy/inflationandpriceindices/timeseries/d7bt/mm23"
)
_HEADER = {
    "Title": "CPI INDEX 00: ALL ITEMS 2015=100",
    "CDID": "D7BT",
    "Unit": "Index, base year = 100",
}
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_MONTHLY = re.compile(r"(\d{4}) ([A-Z]{3})")
_OTHER_PERIOD = re.compile(r"\d{4}( Q[1-4])?")


def download_uk_cpi(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download the UK CPI file into the raw store."""
    return download(
        fetcher,
        store,
        url=UK_CPI_URL,
        source=SOURCE,
        dataset=UK_CPI_DATASET,
        terms=TERMS,
        now=now,
    )


def parse_uk_cpi(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the monthly values of the UK CPI: a column ``CPI``, labelled by month end.

    The title, the series code and the unit must be the ones read on 2026-12-16; the months must
    follow each other without a gap. Yearly and quarterly lines are skipped.
    """
    if (provenance.source, provenance.dataset) != (SOURCE, UK_CPI_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{UK_CPI_DATASET}, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    try:
        rows = list(csv.reader(io.StringIO(content.decode("utf-8-sig"))))
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    except csv.Error as exc:
        raise ParseError(f"content is not CSV: {exc}") from exc
    meta = {row[0]: row[1] for row in rows if len(row) == 2 and not _is_period(row[0])}
    for key, wanted in _HEADER.items():
        if meta.get(key) != wanted:
            raise ParseError(f"{key} is {meta.get(key)!r}, expected {wanted!r}")
    values: dict[pd.Timestamp, float] = {}
    for number, row in enumerate(rows, start=1):
        match = _MONTHLY.fullmatch(row[0]) if row else None
        if match is None:
            continue
        year, name = match.groups()
        if name not in _MONTHS or len(row) != 2:
            raise ParseError(f"line {number}: {row!r} is not a month and a value")
        month = pd.Timestamp(int(year), _MONTHS.index(name) + 1, 1) + pd.offsets.MonthEnd(0)
        try:
            value = float(row[1])
        except ValueError:
            raise ParseError(f"line {number}: {row[1]!r} is not a number") from None
        if not (math.isfinite(value) and value > 0):
            raise ParseError(f"line {number}: {row[1]!r} is not a positive index")
        if month in values:
            raise ParseError(f"line {number}: {month:%Y-%m} appears twice")
        values[month] = value
    if not values:
        raise ParseError("the file has no monthly value")
    index = pd.DatetimeIndex(list(values))
    if not index.is_monotonic_increasing:
        raise ParseError("months must be in order")
    expected = pd.date_range(index[0], index[-1], freq="ME")
    if missing := expected.difference(index).tolist():
        raise ParseError(f"no value for {missing[0]:%Y-%m}")
    return Dataset(
        data=pd.DataFrame({"CPI": list(values.values())}, index=index),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.INDEX_LEVEL,
        return_kind=None,
        currency=None,
        availability="Published in the middle of the next month; past values are not revised.",
        notes=(
            "Index 2015 = 100, one decimal; months labelled by month end.",
            f"{TERMS}.",
        ),
    )


def _is_period(cell: str) -> bool:
    return bool(_MONTHLY.fullmatch(cell) or _OTHER_PERIOD.fullmatch(cell))
