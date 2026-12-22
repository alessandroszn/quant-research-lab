"""The Office for National Statistics' UK CPI (design note 22.2b).

A synthetic file in the layout of the one read on 2026-12-16.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.errors import ParseError
from qrlab.data.ons import (
    SOURCE,
    TERMS,
    UK_CPI_DATASET,
    UK_CPI_URL,
    UK_RPI_DATASET,
    download_uk_cpi,
    parse_uk_cpi,
    parse_uk_rpi,
)
from qrlab.data.provenance import Provenance, Unit
from qrlab.data.store import RawStore

HEADER = [
    '"Title","CPI INDEX 00: ALL ITEMS 2015=100"',
    '"CDID","D7BT"',
    '"Source dataset ID","MM23"',
    '"PreUnit",""',
    '"Unit","Index, base year = 100"',
    '"Release date","16-12-2026"',
    '"Next release","20 January 2027"',
    '"Important notes",',
]
YEARS = ['"1988","49.6"', '"1989","52.2"']
QUARTERS = ['"1988 Q1","48.6"', '"1988 Q2","49.4"']
MONTHS = ['"1988 JAN","48.4"', '"1988 FEB","48.6"', '"1988 MAR","48.7"']


def _csv(*parts: list[str]) -> bytes:
    return "\n".join(
        line for part in (parts or (HEADER, YEARS, QUARTERS, MONTHS)) for line in part
    ).encode()


def _provenance(content: bytes, dataset: str = UK_CPI_DATASET) -> Provenance:
    return Provenance(
        source=SOURCE,
        dataset=dataset,
        url=UK_CPI_URL,
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def _parse(content: bytes) -> pd.DataFrame:
    return parse_uk_cpi(content, _provenance(content)).data


def test_only_the_months_are_read() -> None:
    content = _csv()
    dataset = parse_uk_cpi(content, _provenance(content))
    assert dataset.frequency is Frequency.MONTHLY
    assert dataset.unit is Unit.INDEX_LEVEL
    assert dataset.data.index.tolist() == [
        pd.Timestamp("1988-01-31"), pd.Timestamp("1988-02-29"), pd.Timestamp("1988-03-31")
    ]  # fmt: skip
    assert dataset.data["CPI"].tolist() == [48.4, 48.6, 48.7]
    assert "Open Government Licence v3.0" in " ".join(dataset.notes)


def test_a_changed_file_is_refused() -> None:
    other = [line.replace("2015=100", "2005=100") for line in HEADER]
    with pytest.raises(ParseError, match="Title"):
        _parse(_csv(other, MONTHS))
    with pytest.raises(ParseError, match="CDID"):
        _parse(_csv([line.replace('"D7BT"', '"D7G7"') for line in HEADER], MONTHS))
    with pytest.raises(ParseError, match="Unit"):
        _parse(_csv([line.replace("Index, base year = 100", "%") for line in HEADER], MONTHS))
    with pytest.raises(ParseError, match="no value for 1988-02"):
        _parse(_csv(HEADER, [MONTHS[0], MONTHS[2]]))
    with pytest.raises(ParseError, match="twice"):
        _parse(_csv(HEADER, [*MONTHS, MONTHS[2]]))
    with pytest.raises(ParseError, match="in order"):
        _parse(_csv(HEADER, [MONTHS[1], MONTHS[0]]))
    with pytest.raises(ParseError, match="not a number"):
        _parse(_csv(HEADER, ['"1988 JAN",".."']))
    with pytest.raises(ParseError, match="not a month"):
        _parse(_csv(HEADER, ['"1988 JAX","48.4"']))
    with pytest.raises(ParseError, match="no monthly value"):
        _parse(_csv(HEADER, YEARS))
    with pytest.raises(ParseError, match="UTF-8"):
        _parse(b"\xff\xfe")


def test_the_provenance_must_name_the_file() -> None:
    content = _csv()
    with pytest.raises(ParseError, match="expected provenance"):
        parse_uk_cpi(content, _provenance(content, "CHAW"))


def test_the_download_is_recorded_with_its_terms(tmp_path: Path) -> None:
    class Fake:
        def fetch(self, url: str) -> bytes:
            assert url == UK_CPI_URL
            return _csv()

    stored = download_uk_cpi(
        Fake(), RawStore(tmp_path), now=lambda: datetime(2026, 12, 16, tzinfo=UTC)
    )
    assert stored.path.parent == tmp_path / "raw" / SOURCE / UK_CPI_DATASET
    assert stored.provenance.terms == TERMS


def test_the_retail_prices_have_their_own_title() -> None:
    """Design note 22.16: the index the UK inflation-linked bonds follow."""
    head = [
        '"Title","RPI All Items Index: Jan 1987=100"',
        '"CDID","CHAW"',
        '"Unit","Index, base year = 100"',
    ]
    content = _csv(head, ['"1987","101.9"'], ['"1987 JAN","100"', '"1987 FEB","100.4"'])
    dataset = parse_uk_rpi(content, _provenance(content, UK_RPI_DATASET))
    assert dataset.data["RPI"].tolist() == [100.0, 100.4]
    assert f"{dataset.data.index[0]:%Y-%m-%d}" == "1987-01-31"
    consumer = _csv()
    with pytest.raises(ParseError, match="Title is 'CPI INDEX"):
        parse_uk_rpi(consumer, _provenance(consumer, UK_RPI_DATASET))
    with pytest.raises(ParseError, match="expected provenance ons/CHAW"):
        parse_uk_rpi(content, _provenance(content))
