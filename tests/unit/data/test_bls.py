"""The Bureau of Labor Statistics' CPI-U (design note 22.2b).

Synthetic answers in the layout of the API's answers read on 2026-12-16. No network: the POST is
made to a fake.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.bls import (
    CPI_DATASETS,
    CPI_DECADES,
    CPI_SERIES,
    CPI_URL,
    SOURCE,
    TERMS,
    cpi_dataset,
    cpi_index,
    download_cpi,
    parse_cpi,
)
from qrlab.data.errors import FetchError, ParseError
from qrlab.data.provenance import Provenance, Unit
from qrlab.data.store import RawStore

UNPUBLISHED = [{"code": "X", "text": "Data unavailable due to the 2025 lapse in appropriations"}]


def _row(
    year: int, month: int, value: str, footnotes: list[dict[str, str]] | None = None
) -> dict[str, object]:
    return {
        "year": str(year),
        "period": f"M{month:02d}",
        "periodName": "",
        "value": value,
        "footnotes": footnotes or [{}],
    }


def _answer(
    rows: list[dict[str, object]], *, message: list[str] | None = None, status: str = ""
) -> bytes:
    body = {
        "status": status or "REQUEST_SUCCEEDED",
        "responseTime": 23,
        "message": message or [],
        "Results": {"series": [{"seriesID": CPI_SERIES, "data": rows}]},
    }
    return json.dumps(body).encode()


def _decade(
    first: int, last: int, *, until: tuple[int, int] | None = None
) -> list[dict[str, object]]:
    """Every month of the years, newest first as the Bureau gives them, 100 + a tenth a month."""
    rows = []
    for year in range(first, last + 1):
        for month in range(1, 13):
            if until is not None and (year, month) > until:
                continue
            rows.append(_row(year, month, f"{100 + ((year - first) * 12 + month) / 10:.3f}"))
    return rows[::-1]


def _provenance(content: bytes, dataset: str) -> Provenance:
    return Provenance(
        source=SOURCE,
        dataset=dataset,
        url=CPI_URL,
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def _parse(content: bytes, dataset: str = "CUUR0000SA0_1921_1930") -> pd.DataFrame:
    return parse_cpi(content, _provenance(content, dataset)).data


def test_eleven_decades_from_1921_to_2030() -> None:
    assert CPI_DECADES[0] == (1921, 1930)
    assert CPI_DECADES[-1] == (2021, 2030)
    assert len(CPI_DATASETS) == 11
    assert CPI_DATASETS[0] == cpi_dataset(1921, 1930) == "CUUR0000SA0_1921_1930"


def test_a_decade_is_read_in_order_and_labelled_by_month_end() -> None:
    content = _answer(_decade(1921, 1930))
    dataset = parse_cpi(content, _provenance(content, "CUUR0000SA0_1921_1930"))
    assert dataset.frequency is Frequency.MONTHLY
    assert dataset.unit is Unit.INDEX_LEVEL
    frame = dataset.data
    assert list(frame.columns) == ["CPI"]
    assert len(frame) == 120
    assert frame.index[0] == pd.Timestamp("1921-01-31")
    assert frame.index[-1] == pd.Timestamp("1930-12-31")
    assert frame["CPI"].iloc[0] == pytest.approx(100.1)
    assert "retrieved 2026-12-16" in " ".join(dataset.notes)


def test_a_running_decade_ends_at_its_last_month_and_keeps_october_2025_missing() -> None:
    rows = _decade(2021, 2030, until=(2026, 11))
    rows = [_row(2025, 10, "-", UNPUBLISHED) if (r["year"], r["period"]) == ("2025", "M10") else r
            for r in rows]  # fmt: skip
    later = [f"No Data Available for Series {CPI_SERIES} Year: {y}" for y in range(2027, 2031)]
    content = _answer(rows, message=later)
    dataset = parse_cpi(content, _provenance(content, "CUUR0000SA0_2021_2030"))
    frame = dataset.data
    assert frame.index[-1] == pd.Timestamp("2026-11-30")
    assert math.isnan(frame["CPI"].to_numpy()[frame.index == "2025-10-31"][0])
    assert "2025-10" in " ".join(dataset.notes)


def test_a_changed_or_failed_answer_is_refused() -> None:
    good = _decade(1921, 1930)
    with pytest.raises(ParseError, match="status"):
        _parse(_answer(good, status="REQUEST_NOT_PROCESSED"))
    with pytest.raises(ParseError, match="carries a message"):
        _parse(_answer(good, message=["daily threshold reached"]))
    with pytest.raises(ParseError, match="yet gives months"):
        _parse(_answer(good, message=[f"No Data Available for Series {CPI_SERIES} Year: 1930"]))
    with pytest.raises(ParseError, match="no row for 1921-03"):
        _parse(_answer([r for r in good if (r["year"], r["period"]) != ("1921", "M03")]))
    with pytest.raises(ParseError, match="outside 1921-1930"):
        _parse(_answer([*good, _row(1931, 1, "120.0")]))
    with pytest.raises(ParseError, match="M13"):
        _parse(_answer([*good, {**good[0], "period": "M13"}]))
    with pytest.raises(ParseError, match="twice"):
        _parse(_answer([*good, good[0]]))
    with pytest.raises(ParseError, match="not a number"):
        _parse(_answer([{**good[0], "value": "n.a."}, *good[1:]]))
    with pytest.raises(ParseError, match="positive"):
        _parse(_answer([{**good[0], "value": "0"}, *good[1:]]))
    other = json.loads(_answer(good))
    other["Results"]["series"][0]["seriesID"] = "CUSR0000SA0"
    with pytest.raises(ParseError, match="CUSR0000SA0"):
        _parse(json.dumps(other).encode())
    with pytest.raises(ParseError, match="JSON"):
        _parse(b"<html>")


def test_the_provenance_must_name_a_decade() -> None:
    content = _answer(_decade(1921, 1930))
    with pytest.raises(ParseError, match="expected provenance"):
        parse_cpi(content, _provenance(content, "CUUR0000SA0_2021_2026"))


def test_the_decades_join_into_one_series() -> None:
    first = _answer(_decade(1921, 1930))
    second = _answer(_decade(1931, 1940))
    parts = [
        parse_cpi(second, _provenance(second, "CUUR0000SA0_1931_1940")),
        parse_cpi(first, _provenance(first, "CUUR0000SA0_1921_1930")),
    ]
    series = cpi_index(parts)
    assert len(series) == 240
    assert series.index.is_monotonic_increasing
    with pytest.raises(ParseError, match="share a month"):
        cpi_index([parts[1], parts[1]])


class FakePoster:
    """Records the request and answers it."""

    def __init__(self, answer: bytes) -> None:
        self.answer = answer
        self.requests: list[tuple[str, dict[str, str], str]] = []

    def post(self, url: str, body: bytes, *, content_type: str) -> bytes:
        self.requests.append((url, json.loads(body), content_type))
        return self.answer


def test_the_download_asks_for_one_decade_and_stores_the_answer(tmp_path: Path) -> None:
    answer = _answer(_decade(1921, 1930))
    poster = FakePoster(answer)
    stored = download_cpi(
        poster,
        RawStore(tmp_path),
        "CUUR0000SA0_1921_1930",
        now=lambda: datetime(2026, 12, 16, tzinfo=UTC),
    )
    assert poster.requests == [
        (CPI_URL, {"seriesid": [CPI_SERIES], "startyear": "1921", "endyear": "1930"},
         "application/json")
    ]  # fmt: skip
    assert stored.path.read_bytes() == answer
    assert stored.path.parent == tmp_path / "raw" / SOURCE / "CUUR0000SA0_1921_1930"
    assert stored.provenance.terms == TERMS


def test_a_refused_request_stores_nothing(tmp_path: Path) -> None:
    poster = FakePoster(json.dumps({"status": "REQUEST_NOT_PROCESSED", "message": []}).encode())
    with pytest.raises(FetchError, match="nothing stored"):
        download_cpi(poster, RawStore(tmp_path), CPI_DATASETS[0], now=lambda: datetime.now(UTC))
    assert not (tmp_path / "raw").exists()
    with pytest.raises(ParseError, match="unknown CPI decade"):
        download_cpi(poster, RawStore(tmp_path), "CPI", now=lambda: datetime.now(UTC))
