"""Bureau of Labor Statistics: the US consumer price index, CPI-U (design note 22.2).

Terms (read 2026-12-16): BLS data are in the public domain. The Bureau asks to be cited with the
date of access and states that "BLS.gov cannot vouch for the data or analyses derived from these
data after the data have been retrieved from BLS.gov"; that sentence and the date travel with every
run.

Source: the Bureau's public API, version 1 (no key). It gives **at most ten years per request, and
only by POST**: the series is stored as one raw file per decade, ``CUUR0000SA0_1921_1930`` to
``CUUR0000SA0_2021_2030``, each the Bureau's JSON answer unchanged. A decade still running answers
with what exists and says "No Data Available" for the years to come; a refresh needs only the last
decade, since the index is not seasonally adjusted and is not revised.

Series ``CUUR0000SA0``: all items, US city average, all urban consumers, not seasonally adjusted,
1982-84 = 100, published to three decimals (one before 1935, as typed in its time). A month the
Bureau did not publish is ``-`` with a footnote: **October 2025** ("Data unavailable due to the
2025 lapse in appropriations"). The parser keeps it missing; the blocks decide what to do with it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from datetime import datetime

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.data.errors import FetchError, ParseError
from qrlab.data.fetch import Poster
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile

__all__ = [
    "CPI_DATASETS",
    "CPI_DECADES",
    "CPI_SERIES",
    "CPI_URL",
    "SOURCE",
    "TERMS",
    "cpi_dataset",
    "cpi_index",
    "download_cpi",
    "parse_cpi",
]

SOURCE = "bls"
DISCLAIMER = (
    "BLS.gov cannot vouch for the data or analyses derived from these data after the data have "
    "been retrieved from BLS.gov."
)
"""The sentence the Bureau asks users of its data to show."""
_CITE = "U.S. Bureau of Labor Statistics: public domain; cite BLS with the date of access."
TERMS = f"{_CITE} {DISCLAIMER}"
CPI_SERIES = "CUUR0000SA0"
"""All items, US city average, all urban consumers, not seasonally adjusted."""
CPI_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
CPI_DECADES: tuple[tuple[int, int], ...] = tuple((y, y + 9) for y in range(1921, 2022, 10))
"""The years of each request: ten at most, from 1921 to 2030."""


def cpi_dataset(first: int, last: int) -> str:
    """Return the raw store's name of the decade ``first`` to ``last``."""
    return f"{CPI_SERIES}_{first}_{last}"


CPI_DATASETS = tuple(cpi_dataset(first, last) for first, last in CPI_DECADES)
"""One raw file per decade, oldest first."""
_YEARS = {cpi_dataset(first, last): (first, last) for first, last in CPI_DECADES}
_SUCCEEDED = "REQUEST_SUCCEEDED"
_NOT_YET = re.compile(rf"No Data Available for Series {CPI_SERIES} Year: (\d{{4}})")
_MONTH = re.compile(r"M(0[1-9]|1[0-2])")
_UNPUBLISHED = "-"


def download_cpi(
    poster: Poster, store: RawStore, dataset: str, *, now: Callable[[], datetime]
) -> StoredFile:
    """Ask the Bureau for one decade of CPI-U and store its answer unchanged.

    An answer that does not say ``REQUEST_SUCCEEDED`` (the daily limit, say) raises and stores
    nothing.
    """
    if dataset not in _YEARS:
        raise ParseError(f"unknown CPI decade {dataset!r}; known: {list(CPI_DATASETS)}")
    first, last = _YEARS[dataset]
    fields = {"seriesid": [CPI_SERIES], "startyear": str(first), "endyear": str(last)}
    content = poster.post(CPI_URL, json.dumps(fields).encode(), content_type="application/json")
    try:
        status = json.loads(content.decode("utf-8")).get("status")
    except (UnicodeDecodeError, ValueError, AttributeError):
        status = None
    if status != _SUCCEEDED:
        raise FetchError(f"the Bureau did not answer {dataset} (status {status!r}); nothing stored")
    provenance = Provenance(
        source=SOURCE,
        dataset=dataset,
        url=f"{CPI_URL}?POST&seriesid={CPI_SERIES}&startyear={first}&endyear={last}",
        retrieved_at=now(),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )
    return store.put(content, provenance)


def parse_cpi(content: bytes, provenance: Provenance) -> Dataset:
    """Parse one decade of CPI-U: a column ``CPI``, labelled by month end.

    Every month of the decade up to the last published must be there; a month the Bureau did
    not publish (``-``) stays missing. Years the answer says have no data yet must come after
    the last one it gives.
    """
    if provenance.source != SOURCE or provenance.dataset not in _YEARS:
        raise ParseError(
            f"expected provenance {SOURCE}/{CPI_SERIES}_<first>_<last>, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    first, last = _YEARS[provenance.dataset]
    try:
        answer = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ParseError("content is not the Bureau's JSON answer") from exc
    if not isinstance(answer, dict) or answer.get("status") != _SUCCEEDED:
        status = answer.get("status") if isinstance(answer, dict) else None
        raise ParseError(f"the answer's status is {status!r}, not {_SUCCEEDED!r}")
    later = _years_not_yet(answer.get("message", []))
    series = answer.get("Results", {}).get("series", [])
    if not (isinstance(series, list) and len(series) == 1 and isinstance(series[0], dict)):
        raise ParseError("the answer must hold exactly one series")
    if series[0].get("seriesID") != CPI_SERIES:
        raise ParseError(f"the answer is for {series[0].get('seriesID')!r}, not {CPI_SERIES}")
    values: dict[pd.Timestamp, float] = {}
    for row in series[0].get("data", []):
        month, value = _observation(row, first, last)
        if month in values:
            raise ParseError(f"{month:%Y-%m} appears twice")
        values[month] = value
    if not values:
        raise ParseError(f"no month between {first} and {last}")
    index = pd.DatetimeIndex(sorted(values))
    expected = pd.date_range(pd.Timestamp(first, 1, 31), index[-1], freq="ME")
    if missing := expected.difference(index).tolist():
        raise ParseError(f"no row for {missing[0]:%Y-%m}")
    if later and min(later) <= index[-1].year:
        raise ParseError(f"the answer says {min(later)} has no data, yet gives months of it")
    frame = pd.DataFrame({"CPI": [values[m] for m in index]}, index=index)
    unpublished = [f"{m:%Y-%m}" for m in index if math.isnan(values[m])]
    return Dataset(
        data=frame,
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.INDEX_LEVEL,
        return_kind=None,
        currency=None,
        availability=(
            "Published about two weeks after the month; not seasonally adjusted, so not revised."
        ),
        notes=(
            "Index 1982-84 = 100, months labelled by month end.",
            f"Months the Bureau did not publish, kept missing: {', '.join(unpublished) or 'none'}.",
            "Source: U.S. Bureau of Labor Statistics, retrieved "
            f"{provenance.retrieved_at:%Y-%m-%d}.",
        ),
    )


def cpi_index(parts: Sequence[Dataset]) -> pd.Series:
    """Return the decades' CPI as one monthly series, oldest first; months may not overlap."""
    if not parts:
        raise ParseError("no CPI decade given")
    ordered = sorted(parts, key=lambda d: _YEARS[d.provenance.dataset])
    series = pd.concat([part.data["CPI"] for part in ordered])
    if series.index.has_duplicates:
        raise ParseError("two CPI decades share a month")
    out: pd.Series = series.rename("CPI")
    return out


def _observation(row: object, first: int, last: int) -> tuple[pd.Timestamp, float]:
    if not isinstance(row, dict):
        raise ParseError("an observation is not a JSON object")
    year, period, value = row.get("year"), row.get("period"), row.get("value")
    if not (isinstance(year, str) and year.isdigit() and first <= int(year) <= last):
        raise ParseError(f"year {year!r} is outside {first}-{last}")
    match = _MONTH.fullmatch(str(period))
    if match is None:
        raise ParseError(f"{year}: period {period!r} is not a month M01 to M12")
    month = pd.Timestamp(int(year), int(match.group(1)), 1) + pd.offsets.MonthEnd(0)
    if value == _UNPUBLISHED:
        return month, math.nan
    try:
        number = float(str(value))
    except ValueError:
        raise ParseError(f"{month:%Y-%m}: {value!r} is not a number") from None
    if not (math.isfinite(number) and number > 0):
        raise ParseError(f"{month:%Y-%m}: {value!r} is not a positive index")
    return month, number


def _years_not_yet(messages: object) -> list[int]:
    """Return the years the answer says have no data; any other message raises."""
    if not isinstance(messages, list):
        raise ParseError("the answer's message is not a list")
    years = []
    for text in messages:
        match = _NOT_YET.fullmatch(str(text))
        if match is None:
            raise ParseError(f"the answer carries a message: {text!r}")
        years.append(int(match.group(1)))
    return years
