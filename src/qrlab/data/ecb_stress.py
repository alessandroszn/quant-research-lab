"""European Central Bank: the indicators of financial stress (CISS), daily (design note 22.22, D).

Two indicators, by country: the Composite Indicator of Systemic Stress (Holló, Kremer and Lo Duca,
2012, in its new daily version) of the whole financial system, and its sibling for government
bonds. Both run from 0 (calm) to 1. They are **computed again** as data and method change: a past
value is not what one read that day, so they describe the past and signal nothing.

Terms and source as :mod:`qrlab.data.ecb`. One request asks for both indicators of every area.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.data.ecb import SOURCE, TERMS
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile, download

__all__ = ["STRESS_DATASET", "STRESS_INDICATORS", "STRESS_URL", "download_stress", "parse_stress"]

STRESS_DATASET = "ciss"
STRESS_URL = (
    "https://data-api.ecb.europa.eu/service/data/CISS/D..Z0Z.4F.EC.SS_CIN+SOV_CIN+SOV_GDPWN.IDX"
    "?format=csvdata&detail=dataonly"
)
STRESS_INDICATORS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "financial_stress": ("SS_CIN",),
        # The euro area's is the countries' average weighted by GDP: it has no series of its own.
        "government_stress": ("SOV_CIN", "SOV_GDPWN"),
    }
)
"""Indicator -> the codes of its series in the file."""
_NOTES = {
    "financial_stress": "Stress of the whole financial system: 0 calm, 1 the highest.",
    "government_stress": "Stress of government bonds: 0 calm, 1 the highest.",
}


def download_stress(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download both indicators of every area into the raw store."""
    return download(
        fetcher, store, url=STRESS_URL, source=SOURCE, dataset=STRESS_DATASET, terms=TERMS, now=now
    )


def parse_stress(content: bytes, provenance: Provenance, name: str) -> Dataset:
    """Parse one indicator (a key of :data:`STRESS_INDICATORS`), a column for each area.

    The columns are the ECB's two-letter codes, with ``XM`` for the euro area (``U2`` in the
    file), as the BIS writes it. Days without a value stay missing.
    """
    if name not in STRESS_INDICATORS:
        raise ParseError(f"unknown indicator {name!r}: one of {sorted(STRESS_INDICATORS)}")
    if (provenance.source, provenance.dataset) != (SOURCE, STRESS_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{STRESS_DATASET}, got "
            f"{provenance.source}/{provenance.dataset}"
        )
    codes = STRESS_INDICATORS[name]
    marks = [f".{code}.IDX," for code in codes]
    found: dict[str, dict[str, float]] = {}
    try:
        text = io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", newline="")
        header = next(csv.reader([text.readline()]), [])
        if lacking := [c for c in ("KEY", "TIME_PERIOD", "OBS_VALUE") if c not in header]:
            raise ParseError(f"the file lacks the columns {lacking}")
        at = [header.index(c) for c in ("KEY", "TIME_PERIOD", "OBS_VALUE")]
        for row in csv.reader(line for line in text if any(mark in line for mark in marks)):
            key, day, value = (row[i] for i in at)
            parts = key.split(".")
            if len(parts) != 8 or parts[:2] != ["CISS", "D"] or parts[6] not in codes:
                raise ParseError(f"unexpected series {key!r}")
            days = found.setdefault("XM" if parts[2] == "U2" else parts[2], {})
            if day in days:
                raise ParseError(f"{key}: {day} is there twice")
            if value not in ("", "NaN"):
                days[day] = _level(value, key, day)
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    except (IndexError, ValueError) as exc:
        if isinstance(exc, ParseError):
            raise
        raise ParseError(f"unexpected line in the file: {exc}") from exc
    if not found:
        raise ParseError(f"{name}: the file has none of its series")
    columns = {}
    for area, days in sorted(found.items()):
        keys = sorted(days)
        try:
            index = pd.to_datetime(pd.Index(keys), format="%Y-%m-%d")
        except ValueError as exc:
            raise ParseError(f"{name}, {area}: not a date: {exc}") from exc
        columns[area] = pd.Series([days[k] for k in keys], index=index)
    return Dataset(
        data=pd.DataFrame(columns).sort_index(),
        provenance=provenance,
        frequency=Frequency.DAILY,
        unit=Unit.RATIO,
        return_kind=None,
        currency=None,
        availability="Published every day, about a week late; the whole past is computed again.",
        notes=(_NOTES[name], "Source: European Central Bank."),
    )


def _level(text: str, key: str, day: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise ParseError(f"{key}, {day}: {text} is not between 0 and 1")
    return value
