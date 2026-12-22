"""Bank of Japan: the uncollateralized overnight call rate (design note 22.16).

Terms (read 2026-12-22): the content of the Bank's site may be copied for non-commercial purposes
with the source credited; the data service asks not to make excessive requests (qrlab makes one)
and, of those who release a service built on it, a notice, which a private use is not.

Source: the API of the BOJ Time-Series Data Search, code ``STRDCLUCON``, "Call Rate,
Uncollateralized Overnight, Average (Daily)", percent per annum, every calendar day
from January 1998; closing days are ``null``. The answer starts with its own status lines, among
them the time of the request: two downloads of the same data are two different files.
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
    "CALL_RATE_DATASET",
    "CALL_RATE_URL",
    "SOURCE",
    "TERMS",
    "download_call_rate",
    "parse_call_rate",
]

SOURCE = "boj"
TERMS = "Bank of Japan: may be copied for non-commercial purposes, with the source credited"
CALL_RATE_DATASET = "boj_call_rate"
_CODE = "STRDCLUCON"
CALL_RATE_URL = (
    f"https://www.stat-search.boj.or.jp/api/v1/getDataCode?format=csv&lang=en&db=FM01&code={_CODE}"
)
_HEADER = [
    "SERIES_CODE", "NAME_OF_TIME_SERIES", "UNIT", "FREQUENCY", "CATEGORY", "LAST_UPDATE",
    "SURVEY_DATES", "VALUES",
]  # fmt: skip
_SERIES = [
    _CODE, "Call Rate, Uncollateralized Overnight, Average (Daily)", "percent per annum", "DAILY",
]  # fmt: skip


def download_call_rate(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download the call rate, every day since 1998, into the raw store."""
    return download(
        fetcher, store, url=CALL_RATE_URL, source=SOURCE, dataset=CALL_RATE_DATASET, terms=TERMS,
        now=now,
    )  # fmt: skip


def parse_call_rate(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the daily call rate: one column ``CALL`` in decimals, on the days with a rate."""
    if (provenance.source, provenance.dataset) != (SOURCE, CALL_RATE_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{CALL_RATE_DATASET}, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    try:
        rows = list(csv.reader(io.StringIO(content.decode("utf-8-sig"))))
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    if not rows or rows[0] != ["STATUS", "200"]:
        raise ParseError(f"the Bank's answer is not a success: {rows[:3]}")
    if _HEADER not in rows:
        raise ParseError(f"no line with the columns {_HEADER}")
    start = rows.index(_HEADER)
    if (more := dict(r for r in rows[:start] if len(r) == 2).get("NEXTPOSITION")) != "":
        raise ParseError(f"the answer is not whole: the next part starts at {more!r}")
    values: dict[pd.Timestamp, float] = {}
    last = None
    for number, row in enumerate(rows[start + 1 :], start=start + 2):
        if not row:
            continue
        if len(row) != len(_HEADER) or row[:4] != _SERIES:
            raise ParseError(f"line {number}: not the daily call rate: {row}")
        try:
            day = pd.Timestamp(datetime.strptime(row[6], "%Y%m%d"))
            rate = None if row[7] == "null" else float(row[7]) / 100.0
            if rate is not None and not math.isfinite(rate):
                raise ValueError
        except ValueError:
            raise ParseError(f"line {number}: expected a day and a rate: {row[6:]}") from None
        if last is not None and day <= last:
            raise ParseError(f"line {number}: the days must be strictly increasing")
        last = day
        if rate is not None:
            values[day] = rate
    if not values:
        raise ParseError("the file has no rate")
    return Dataset(
        data=pd.DataFrame({"CALL": list(values.values())}, index=pd.DatetimeIndex(list(values))),
        provenance=provenance,
        frequency=Frequency.DAILY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("JPY"),
        availability="Provisional on the evening of the day, final on the next business day.",
        notes=(
            "Converted from percent per year to decimal (divided by 100); closing days left out.",
            "Uncollateralized overnight call rate, average weighted by volume. "
            "Source: Bank of Japan.",
        ),
    )
