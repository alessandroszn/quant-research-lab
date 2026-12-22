"""Eurostat's consumer prices by country (design note 22.16)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import numpy as np
import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.errors import ParseError
from qrlab.data.eurostat import COUNTRY_HICP_DATASET, SOURCE, TERMS, parse_country_hicp
from qrlab.data.provenance import Provenance, Unit

HEADER = "freq,unit,coicop18,geo\\TIME_PERIOD\t1996-01 \t1996-02 \t1996-03 "


def _tsv(header: str = HEADER, **changed: str) -> bytes:
    """Four countries and the euro area; ``changed`` replaces a country's cells."""
    cells = dict.fromkeys(("DE", "ES", "FR", "EA", "IT"), "60.1 \t60.2 e\t60.3 ") | changed
    rows = [f"M,I25,TOTAL,{geo}\t{values}" for geo, values in cells.items()]
    return "\n".join([header, *rows, ""]).encode()


def _provenance(content: bytes, dataset: str = COUNTRY_HICP_DATASET) -> Provenance:
    return Provenance(
        source=SOURCE,
        dataset=dataset,
        url="https://example.org/x",
        retrieved_at=datetime(2026, 12, 22, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def test_the_four_countries_by_month_end() -> None:
    content = _tsv(IT=": \t58.0 \t58.3 p")
    dataset = parse_country_hicp(content, _provenance(content))
    assert dataset.frequency is Frequency.MONTHLY
    assert dataset.unit is Unit.INDEX_LEVEL
    assert list(dataset.data.columns) == ["italy", "germany", "france", "spain"]
    assert [f"{d:%Y-%m-%d}" for d in dataset.data.index] == [
        "1996-01-31", "1996-02-29", "1996-03-31",
    ]  # fmt: skip
    assert dataset.data["germany"].tolist() == [60.1, 60.2, 60.3]  # the flags are left out
    assert np.isnan(dataset.data["italy"].iloc[0])  # a country may start later
    assert dataset.data["italy"].iloc[1:].tolist() == [58.0, 58.3]


def test_a_changed_file_is_refused() -> None:
    def refused(content: bytes, message: str) -> None:
        with pytest.raises(ParseError, match=message):
            parse_country_hicp(content, _provenance(content))

    refused(b"", "unexpected header")
    refused(_tsv(HEADER.replace("coicop18", "coicop")), "unexpected header")
    refused(_tsv(HEADER.replace("1996-02", "1996-04")), "do not follow each other")
    refused(_tsv(IT="58.0 \t: \t58.3 "), "italy: a month is missing")
    refused(_tsv(IT=": \t: \t: "), "italy: a month is missing")
    refused(_tsv(IT="58.0 \t58.1 "), "not one value a month")
    refused(_tsv(IT="58.0 \tx \t58.3 "), "is not an index")
    refused(_tsv(IT="58.0 \t0 \t58.3 "), "is not a positive index")
    refused(_tsv().replace(b"I25,TOTAL,IT", b"I15,TOTAL,IT"), "not the all-items index")
    refused(_tsv().replace(b"TOTAL,IT", b"TOTAL,PT"), r"lacks \['italy'\]")
    refused(b"\xff\xfe", "not UTF-8")
    content = _tsv()
    with pytest.raises(ParseError, match="expected provenance eurostat/prc_hicp_minr"):
        parse_country_hicp(content, _provenance(content, "other"))
