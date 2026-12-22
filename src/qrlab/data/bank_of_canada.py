"""Bank of Canada: CORRA, the Canadian overnight repo rate average (design note 22.16).

Terms (read 2026-12-22): the Bank's content may be used, copied and distributed free of charge
with the Bank named as the source.

Source: the Valet API in CSV, series ``AVG.INTWO``. The Bank publishes CORRA since 15 June 2020, for
the business day before: qrlab uses the rates from 12 June 2020. Earlier values were computed by
another administrator or are the Bank's illustration, and are not used.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Callable
from datetime import datetime

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.money import Currency
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile, download

__all__ = [
    "CORRA_DATASET",
    "CORRA_FROM",
    "CORRA_URL",
    "SOURCE",
    "TERMS",
    "download_corra",
    "parse_corra",
]

SOURCE = "bank_of_canada"
TERMS = "Bank of Canada: may be used, copied and distributed free of charge, naming the source"
CORRA_DATASET = "corra"
_SERIES = "AVG.INTWO"
CORRA_URL = f"https://www.bankofcanada.ca/valet/observations/{_SERIES}/csv?start_date=2020-06-01"
CORRA_FROM = pd.Timestamp("2020-06-12")
"""The first day whose rate the Bank published as CORRA's administrator."""
_LABEL = "Canadian Overnight Repo Rate Average (CORRA)"


def download_corra(fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]) -> StoredFile:
    """Download CORRA into the raw store."""
    return download(
        fetcher, store, url=CORRA_URL, source=SOURCE, dataset=CORRA_DATASET, terms=TERMS, now=now
    )


def parse_corra(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the daily rates from :data:`CORRA_FROM`: one column ``CORRA`` in decimals."""
    if (provenance.source, provenance.dataset) != (SOURCE, CORRA_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{CORRA_DATASET}, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    try:
        rows = list(csv.reader(io.StringIO(content.decode("utf-8-sig"))))
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    if not any(row[:2] == [_SERIES, _LABEL] for row in rows):
        raise ParseError(f"the file does not describe {_SERIES} as {_LABEL!r}")
    header = ["date", _SERIES]
    if ["OBSERVATIONS"] not in rows or header not in rows:
        raise ParseError(f"no observations with the columns {header}")
    start = rows.index(header)
    days: list[pd.Timestamp] = []
    rates: list[float] = []
    for number, row in enumerate(rows[start + 1 :], start=start + 2):
        if not row:
            continue
        try:
            day, text = row
            days.append(pd.Timestamp(datetime.strptime(day, "%Y-%m-%d")))
            rates.append(float(text) / 100.0)
            if not math.isfinite(rates[-1]):
                raise ValueError
        except ValueError:
            raise ParseError(f"line {number}: expected a day and a rate, got {row}") from None
    series = pd.Series(rates, index=pd.DatetimeIndex(days), dtype=float)
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ParseError("days must be strictly increasing")
    series = series.loc[CORRA_FROM:]
    if series.empty:
        raise ParseError(f"the file has no rate from {CORRA_FROM:%Y-%m-%d}")
    return Dataset(
        data=pd.DataFrame({"CORRA": series}),
        provenance=provenance,
        frequency=Frequency.DAILY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("CAD"),
        availability="Published by 9:00 Eastern time on the next business day.",
        notes=(
            "Converted from percent per year to decimal (divided by 100).",
            "Simple annual rate, ACT/365, from 12 June 2020. Source: Bank of Canada.",
        ),
    )
