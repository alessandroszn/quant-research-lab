"""The Bundesbank's term structure of listed Federal securities (design note 14.1b)."""

from __future__ import annotations

import hashlib
import math
from datetime import UTC, datetime
from pathlib import Path

import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.bundesbank import (
    BUNDESBANK_SERIES,
    SOURCE,
    TERMS,
    bundesbank_series_url,
    download_bundesbank_series,
    parse_bundesbank_curve,
)
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Provenance, Unit
from qrlab.data.store import RawStore

KEY = "BBSIS.M.I.ZST.ZI.EUR.S1311.B.A604.R10XX.R.A.A._Z._Z.A"
TITLE = (
    "Term structure of interest rates on listed Federal securities (method by Svensson) / "
    "residual maturity of 10.0 years / monthly data"
)
HEAD = [
    f'"",{KEY},{KEY}_FLAGS',
    f'"",{TITLE},',
    "BBK_UNIT_ENG,percent,",
    "Decimals,2,",
    "Time format code,P1M,",
    "category,ZRZS,",
    "unit multiplier,One,",
    "last update,2026-11-17 00:00:00,",
]
ROWS = ["1972-09,8.08,", "1972-10,8.36,", "1972-11,8.55,"]  # made-up values in the layout


def _csv(head: list[str] = HEAD, rows: list[str] = ROWS, *, bom: bool = True) -> bytes:
    text = "\n".join([*head, *rows, ""])
    return (("﻿" if bom else "") + text).encode()


def _provenance(content: bytes, dataset: str = "bund_spot_10y", source: str = SOURCE) -> Provenance:
    return Provenance(
        source=source,
        dataset=dataset,
        url="https://example.org/x.csv",
        retrieved_at=datetime(2026, 11, 17, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def test_a_monthly_curve_series() -> None:
    content = _csv()
    dataset = parse_bundesbank_curve(content, _provenance(content))
    assert dataset.frequency is Frequency.MONTHLY
    assert dataset.unit is Unit.RATE_PER_YEAR
    assert list(dataset.data.columns) == ["R10"]
    assert [f"{d:%Y-%m-%d}" for d in dataset.data.index] == [
        "1972-09-30", "1972-10-31", "1972-11-30",
    ]  # fmt: skip
    assert dataset.data["R10"].tolist() == pytest.approx([0.0808, 0.0836, 0.0855])
    assert dataset.status is not None
    assert set(dataset.status) == {""}
    assert any("Continuously compounded" in note for note in dataset.notes)
    # The German metadata spelling and an extra comment line, as in other downloads.
    other = [*HEAD[:2], "Comment (in english),,", "unit,Prozent,", *HEAD[3:]]
    assert "BBK_UNIT_ENG,percent," not in other
    content = _csv(other, bom=False)
    assert len(parse_bundesbank_curve(content, _provenance(content)).data) == 3
    trailing = _csv(HEAD, [*ROWS, ""])  # a blank line at the end is skipped
    assert len(parse_bundesbank_curve(trailing, _provenance(trailing)).data) == 3


def test_the_one_year_series_says_year() -> None:
    """The Bundesbank writes "1.0 year", found with the real file on 2026-12-16."""
    key = KEY.replace("R10XX", "R01XX")
    title = TITLE.replace("10.0 years", "1.0 year")
    content = _csv([f'"",{key},{key}_FLAGS', f'"",{title},', *HEAD[2:]])
    dataset = parse_bundesbank_curve(content, _provenance(content, "bund_spot_1y"))
    assert list(dataset.data.columns) == ["R01"]
    assert len(dataset.data) == 3
    wrong = _csv([f'"",{key},{key}_FLAGS', f'"",{title}s,', *HEAD[2:]])
    with pytest.raises(ParseError, match="download with lang=en"):
        parse_bundesbank_curve(wrong, _provenance(wrong, "bund_spot_1y"))


def test_the_published_rates_are_continuously_compounded() -> None:
    """The check of 2026-11-17, kept as a test (Source: Deutsche Bundesbank).

    Svensson's parameters published for 30 October 2026 give, with Svensson's formula, the
    published 1-, 2-, 5- and 10-year rates (2.93, 3.06, 3.14, 3.40 %) to two decimals, as
    continuously compounded rates; read as annual rates they would be 0.04 to 0.06 points
    higher.
    """
    b0, b1, b2, b3, t1, t2 = 3.97906, -1.54899, 25.70580, -26.35599, 1.48317, 1.58613

    def svensson(years: float) -> float:
        x1, x2 = years / t1, years / t2
        f1, f2 = (1 - math.exp(-x1)) / x1, (1 - math.exp(-x2)) / x2
        return b0 + b1 * f1 + b2 * (f1 - math.exp(-x1)) + b3 * (f2 - math.exp(-x2))

    for years, published in ((1, 2.93), (2, 3.06), (5, 3.14), (10, 3.40)):
        assert round(svensson(years), 2) == published
        annual = 100 * (math.exp(svensson(years) / 100) - 1)
        assert round(annual, 2) != published


def test_series_names_urls_and_downloads(tmp_path: Path) -> None:
    assert sorted(BUNDESBANK_SERIES) == sorted(f"bund_spot_{n}y" for n in range(1, 31))
    assert bundesbank_series_url("bund_spot_2y") == (
        "https://api.statistiken.bundesbank.de/rest/data/BBSIS/"
        "M.I.ZST.ZI.EUR.S1311.B.A604.R02XX.R.A.A._Z._Z.A?format=csv&lang=en"
    )
    with pytest.raises(ParseError, match="unknown Bundesbank series 'bund_spot_31y'"):
        bundesbank_series_url("bund_spot_31y")

    class Fake:
        def fetch(self, url: str) -> bytes:
            return _csv()

    stored = download_bundesbank_series(
        Fake(), RawStore(tmp_path), "bund_spot_10y", now=lambda: datetime(2026, 11, 17, tzinfo=UTC)
    )
    assert stored.provenance.source == SOURCE
    assert stored.provenance.terms == TERMS
    assert parse_bundesbank_curve(stored.path.read_bytes(), stored.provenance).data.shape == (3, 1)


@pytest.mark.parametrize(
    ("head", "rows", "message"),
    [
        ([f'"",{KEY.replace("R10", "R09")},x', *HEAD[1:]], ROWS, "not the single series"),
        ([f'"",{KEY},{KEY}_FLAGS,{KEY}', *HEAD[1:]], ROWS, "not the single series"),
        ([HEAD[0], '"",Zinsstruktur,', *HEAD[2:]], ROWS, "download with lang=en"),
        ([*HEAD[:2], "BBK_UNIT_ENG,Euro,", *HEAD[3:]], ROWS, "unit 'Euro' is not percent"),
        ([*HEAD[:6], "unit multiplier,Thousands,", HEAD[7]], ROWS, "unit multiplier"),
        ([*HEAD[:4], "Time format code,P1D,", *HEAD[5:]], ROWS, "Time format code"),
        (HEAD, [], "no monthly rows"),
        (HEAD, ["1972-09,8.08,", "1972-10,.,"], r"line 10: '\.' is not a number"),
        (HEAD, ["1972-09,8.08,", "1972-10,8.1"], "line 10: expected 'YYYY-MM,value,flag'"),
        (HEAD, ["1972-10,8.08,", "1972-09,8.1,"], "strictly increasing"),
        (HEAD[:1], [], "not the single series"),
    ],
)
def test_what_is_refused(head: list[str], rows: list[str], message: str) -> None:
    content = _csv(head, rows)
    with pytest.raises(ParseError, match=message):
        parse_bundesbank_curve(content, _provenance(content))


def test_the_provenance_must_match() -> None:
    content = _csv()
    with pytest.raises(ParseError, match="expected provenance bundesbank"):
        parse_bundesbank_curve(content, _provenance(content, source="ecb"))
    with pytest.raises(ParseError, match="unknown Bundesbank series"):
        parse_bundesbank_curve(content, _provenance(content, dataset="eonia"))
