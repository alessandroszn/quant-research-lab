"""The Swiss National Bank's Confederation curve (design note 22.2)."""

from __future__ import annotations

import hashlib
import math
from datetime import UTC, datetime
from pathlib import Path

import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Provenance, Unit
from qrlab.data.snb import (
    SARON_DATASET,
    SOURCE,
    SWISS_CURVE_DATASET,
    SWISS_CURVE_MATURITIES,
    SWISS_CURVE_URL,
    TERMS,
    download_swiss_curve,
    parse_saron,
    parse_swiss_curve,
)
from qrlab.data.store import RawStore

HEAD = [
    '"CubeId";"SNB1A@SNB.NSS.KZS.EID"',
    '"PublishingDate";"2026-12-16 08:31"',
    "",
    '"Date";"LAUFZEIT";"ZEITPUNKT";"frequency";"AGGREGATIONSMETHODE";"Value"',
]


def _month(month: str, **changed: str) -> list[str]:
    """One month: 1.00 % at every maturity unless ``changed`` (``J10="0.505"``)."""
    return [
        f'"{month}";"J{m:02d}M0";"A1100";"P1M";"ZH";"{changed.get(f"J{m:02d}", "1")}"'
        for m in SWISS_CURVE_MATURITIES
    ]


ROWS = [*_month("2026-10", J10="0.505"), *_month("2026-11", J09="0.568", J10="0.583")]


def _csv(rows: list[str] = ROWS, head: list[str] = HEAD) -> bytes:
    return ("\N{BYTE ORDER MARK}" + "\r\n".join([*head, *rows, ""])).encode()


def _provenance(
    content: bytes, source: str = SOURCE, dataset: str = SWISS_CURVE_DATASET
) -> Provenance:
    return Provenance(
        source=source,
        dataset=dataset,
        url="https://example.org/x.csv",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def _parse(content: bytes) -> object:
    return parse_swiss_curve(content, _provenance(content))


def test_the_annual_rates_become_continuous() -> None:
    """By hand: ln(1.00505) = 0.50373 %, ln(1.00568) = 0.56639 %, ln(1.00583) = 0.58131 %."""
    content = _csv()
    dataset = parse_swiss_curve(content, _provenance(content))
    assert dataset.frequency is Frequency.MONTHLY
    assert dataset.unit is Unit.RATE_PER_YEAR
    assert dataset.currency is not None
    assert dataset.currency.code == "CHF"
    assert list(dataset.data.columns) == ["R01", "R02", "R04", "R05", "R09", "R10"]
    assert [f"{d:%Y-%m-%d}" for d in dataset.data.index] == ["2026-10-31", "2026-11-30"]
    assert dataset.data["R10"].tolist() == pytest.approx([0.00503729, 0.00581307], abs=1e-8)
    assert dataset.data.loc["2026-11-30", "R09"] == pytest.approx(0.00566393, abs=1e-8)
    assert any("annually compounded" in note for note in dataset.notes)


def test_the_published_rates_are_annually_compounded() -> None:
    """The check of 2026-12-16, kept as a test (Source: Swiss National Bank).

    Svensson's formula with the parameters published for 28 September 1990 gives continuous
    rates 0.2 to 0.3 points below the published 1-, 2-, 5-, 10- and 20-year rates. As annual
    rates, ``exp(z) - 1``, they agree to 0.001 points: the published rates are annual.
    """
    b0, b1, b2, b3, t1, t2 = 6.272, 0.727, -4.498, 7.744, 0.793, 0.430

    def continuous(m: float) -> float:
        first = (1 - math.exp(-m / t1)) / (m / t1)
        second = (1 - math.exp(-m / t2)) / (m / t2)
        return (
            b0 + b1 * first + b2 * (first - math.exp(-m / t1)) + b3 * (second - math.exp(-m / t2))
        )

    for years, published in ((1, 7.952), (2, 7.071), (5, 6.555), (10, 6.509), (20, 6.491)):
        z = continuous(years)
        assert 100 * math.expm1(z / 100) == pytest.approx(published, abs=1.01e-3)
        assert published - z > 0.19


def test_a_changed_file_is_refused() -> None:
    with pytest.raises(ParseError, match="not UTF-8"):
        _parse(b"\xff\xfe")
    with pytest.raises(ParseError, match="cube"):
        _parse(_csv(head=[HEAD[0].replace("EID", "PB"), *HEAD[1:]]))
    with pytest.raises(ParseError, match="columns"):
        _parse(_csv(head=[*HEAD[:3], HEAD[3].replace("LAUFZEIT", "TERM")]))
    with pytest.raises(ParseError, match="month-end"):
        _parse(_csv([ROWS[0].replace("P1M", "P1D_L"), *ROWS[1:]]))
    with pytest.raises(ParseError, match="maturity"):
        _parse(_csv([ROWS[0].replace("J01M0", "J01M6"), *ROWS[1:]]))
    with pytest.raises(ParseError, match="not a number"):
        _parse(_csv([ROWS[0].replace('"1"', '""'), *ROWS[1:]]))
    with pytest.raises(ParseError, match="not a month"):
        _parse(_csv([ROWS[0].replace("2026-10", "2026-10-30"), *ROWS[1:]]))
    with pytest.raises(ParseError, match="twice"):
        _parse(_csv([ROWS[0], *ROWS]))
    with pytest.raises(ParseError, match="no rate for 10 years in 2026-11"):
        _parse(_csv(ROWS[:-1]))
    with pytest.raises(ParseError, match="no monthly rows"):
        _parse(_csv([]))
    content = _csv()
    with pytest.raises(ParseError, match="expected provenance"):
        parse_swiss_curve(content, _provenance(content, "ecb"))


def test_the_download_is_recorded_with_its_terms(tmp_path: Path) -> None:
    class Fake:
        def fetch(self, url: str) -> bytes:
            assert url == SWISS_CURVE_URL
            return _csv()

    stored = download_swiss_curve(
        Fake(), RawStore(tmp_path), now=lambda: datetime(2026, 12, 16, tzinfo=UTC)
    )
    assert stored.path.parent == tmp_path / "raw" / SOURCE / SWISS_CURVE_DATASET
    assert stored.provenance.terms == TERMS


SARON_HEAD = ['"CubeId";"zirepo"', '"PublishingDate";"2026-12-21 09:00"', "", '"Date";"D0";"Value"']
SARON_ROWS = ['"1999-06-30";"H0";"0.9"', '"1999-07-01";"H0";', '"1999-07-05";"H0";"-0.75"']


def _saron(rows: list[str] = SARON_ROWS, head: list[str] = SARON_HEAD) -> bytes:
    return "\r\n".join([*head, *rows, ""]).encode()


def test_saron_on_the_days_with_a_rate() -> None:
    """Design note 22.16: closing days come without a value and are left out."""
    content = _saron()
    dataset = parse_saron(content, _provenance(content, dataset=SARON_DATASET))
    assert dataset.frequency is Frequency.DAILY
    assert dataset.currency is not None
    assert dataset.currency.code == "CHF"
    assert [f"{d:%Y-%m-%d}" for d in dataset.data.index] == ["1999-06-30", "1999-07-05"]
    assert dataset.data["SARON"].tolist() == pytest.approx([0.009, -0.0075])


def test_a_changed_saron_file_is_refused() -> None:
    for content, message in (
        (_saron(head=['"CubeId";"zimoma"', *SARON_HEAD[1:]]), "not the cube zirepo"),
        (_saron(head=SARON_HEAD[:3]), "the columns are not"),
        (_saron(['"1999-07-01";"H1";"0.9"']), "not a SARON value"),
        (_saron(['"1999-07-41";"H0";"0.9"']), "expected a day and a rate"),
        (_saron(['"1999-07-01";"H0";"inf"']), "expected a day and a rate"),
        (_saron([SARON_ROWS[2], SARON_ROWS[0]]), "strictly increasing"),
        (_saron(SARON_ROWS[1:2]), "the file has no rate"),
        (b"\xff\xfe", "not UTF-8"),
    ):
        with pytest.raises(ParseError, match=message):
            parse_saron(content, _provenance(content, dataset=SARON_DATASET))
    with pytest.raises(ParseError, match="expected provenance snb/saron"):
        parse_saron(_saron(), _provenance(_saron()))
