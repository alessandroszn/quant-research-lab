"""National Bank of Belgium: the constant-maturity OLO curve (design note 22.4).

Terms (read 2026-12-19): the NBB.Stat FAQ says that, unless otherwise stated, its data "may be
freely reused for non-commercial purposes", citing "National Bank of Belgium (NBB.Stat)", and
points to its API to automate retrieval; the copyright notice asks that integrity and accuracy
be kept. The raw file is stored unchanged; the blocks built from it are our own calculation.

Source: the NBB's SDMX REST service, dataflow ``BE2:DF_IROLOBE2`` version 1.0, "Yield of Belgian
loans on the secondary market", type ``F``: "reference rate of OLOs (yields based on a fixed
residual term)", daily, 1 to 30 years, from 1 December 1993 (21 to 30 years from 23 February
1998). The NBB calls the yields theoretical, extrapolated from the yield curve; the Belgian Debt
Agency publishes the same values as its "constant-maturity yield curve". Neither says whether they
are par or zero-coupon yields: the blocks take them as par yields of annual-coupon OLOs.

Only status ``A`` (normal) is a value. Status ``N`` (26 to 30 years, January 2003 to May 2004,
published as 0.0) and ``L`` (every maturity on 17 August 1998, empty) are missing values.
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
from qrlab.core.money import Currency
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile, download

__all__ = [
    "OLO_CURVE_DATASET",
    "OLO_CURVE_URL",
    "OLO_MATURITIES",
    "SOURCE",
    "TERMS",
    "download_olo_curve",
    "parse_olo_curve",
]

SOURCE = "nbb"
TERMS = (
    "National Bank of Belgium (NBB.Stat): may be freely reused for non-commercial purposes, "
    "citing the source"
)
OLO_CURVE_DATASET = "nbb_olo_curve"
OLO_MATURITIES = tuple(range(1, 31))
"""The curve's maturities, in years."""
_FLOW = "BE2,DF_IROLOBE2,1.0"
OLO_CURVE_URL = (
    f"https://nsidisseminate-stat.nbb.be/rest/data/{_FLOW}/"
    f"D.{'+'.join(f'{m}Y' for m in OLO_MATURITIES)}.F?startPeriod=1993-01-01&format=csvfile"
)
_HEADER = [
    "DATAFLOW", "FREQ", "IROLOBE2_MATUR", "IROLOBE2_TYPE", "TIME_PERIOD", "OBS_VALUE",
    "OBS_STATUS", "DECIMALS",
]  # fmt: skip
_FLOW_ID = "BE2:DF_IROLOBE2(1.0)"
_MATURITY = re.compile(r"^([1-9]|[12][0-9]|30)Y$")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MISSING = {"N", "L"}


def download_olo_curve(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download the OLO curve, every maturity and day, into the raw store."""
    return download(
        fetcher, store, url=OLO_CURVE_URL, source=SOURCE, dataset=OLO_CURVE_DATASET,
        terms=TERMS, now=now,
    )  # fmt: skip


def parse_olo_curve(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the daily OLO curve: one column ``Y<nn>`` per maturity, yields in decimals.

    A day lacks a maturity when the file has no normal value for it. A row of another dataflow,
    frequency or type, an unknown status, a repeated day and maturity, or a value that is not a
    number raise.
    """
    if (provenance.source, provenance.dataset) != (SOURCE, OLO_CURVE_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{OLO_CURVE_DATASET}, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or rows[0] != _HEADER:
        raise ParseError(f"the columns are not {_HEADER}: {rows[:1]}")
    values: dict[str, dict[str, float]] = {}
    seen: set[tuple[str, int]] = set()
    for number, row in enumerate(rows[1:], start=2):
        if not row:
            continue
        if len(row) != len(_HEADER):
            raise ParseError(f"line {number}: expected {len(_HEADER)} fields: {row}")
        flow, freq, maturity, kind, day, value, status, _ = row
        if (flow, freq, kind) != (_FLOW_ID, "D", "F"):
            raise ParseError(f"line {number}: not a daily reference rate of OLOs: {row}")
        match = _MATURITY.match(maturity)
        if not match or not _DAY.match(day):
            raise ParseError(f"line {number}: unexpected maturity or day: {row}")
        key = (day, int(match.group(1)))
        if key in seen:
            raise ParseError(f"line {number}: {day} {maturity} is there twice")
        seen.add(key)
        if status in _MISSING:
            continue
        if status != "A":
            raise ParseError(f"line {number}: unknown status {status!r}")
        try:
            rate = float(value) / 100.0
        except ValueError:
            raise ParseError(f"line {number}: {value!r} is not a number") from None
        if not math.isfinite(rate):
            raise ParseError(f"line {number}: {value!r} is not a number")
        values.setdefault(day, {})[f"Y{key[1]:02d}"] = rate
    if not values:
        raise ParseError("the file has no observations")
    frame = pd.DataFrame.from_dict(values, orient="index", dtype=float)
    frame = frame.reindex(columns=[f"Y{m:02d}" for m in OLO_MATURITIES])
    frame.index = pd.DatetimeIndex(frame.index)
    frame = frame.sort_index()
    return Dataset(
        data=frame,
        provenance=provenance,
        frequency=Frequency.DAILY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("EUR"),
        availability="Published on Belgian business days, about 3 p.m. Brussels time.",
        notes=(
            "Converted from percent per year to decimal (divided by 100).",
            "Reference rate of OLOs at a fixed residual term (type F), 1 to 30 years; taken as "
            "par yields of annual-coupon bonds (the source does not say).",
            "Status N and L are missing values. Source: National Bank of Belgium (NBB.Stat).",
        ),
    )
