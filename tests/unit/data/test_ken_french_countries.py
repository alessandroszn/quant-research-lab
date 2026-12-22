"""The country file of the Ken French Data Library (design note 22.1).

The fixtures are synthetic numbers in the layout of the real file, read on 2026-12-16: one
fixed-width text file per country, no commas, with four monthly and four annual sections under
the same titles, then tables of ratios.

Hand calculation: the row ``197501   1.50 ...`` of the dollar section without the four-ratio
condition gives 0.0150 for January 1975; the other sections hold other numbers (2, 3 and 4
percent), so reading the wrong one cannot pass.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from qrlab.core.calendar import Frequency
from qrlab.core.money import Currency
from qrlab.core.returns import ReturnKind
from qrlab.data.errors import ParseError
from qrlab.data.ken_french import TERMS
from qrlab.data.ken_french_countries import (
    COUNTRIES_DATASET,
    COUNTRIES_URL,
    COUNTRY_FILES,
    download_ken_french_countries,
    parse_ken_french_countries,
)
from qrlab.data.provenance import Provenance, Unit
from qrlab.data.store import RawStore

DOLLARS = "     Value-Weight Dollar Returns      All 4 Data Items Not Reqd"
LOCAL = "     Value-Weight Local  Returns      All 4 Data Items Not Reqd"
DOLLARS_REQUIRED = "     Value-Weight Dollar Returns      All 4 Data Items Required"
LOCAL_REQUIRED = "     Value-Weight Local  Returns      All 4 Data Items Required"
GROUPS = "                -- BE/ME --   --- E/P ---   --- CE/P --   ------  Yld  -----"
COLUMNS = "          Mkt   High    Low   High    Low   High    Low   High    Low   Zero"


def _section(title: str, rows: Mapping[str, float]) -> str:
    lines = [f"{d}{v:7.2f}" + f"{9.99:7.2f}" * 9 for d, v in rows.items()]
    return "\n".join(["", title, GROUPS, COLUMNS, *lines]) + "\n"


def _country(rows: Mapping[str, float]) -> str:
    def others(value: float) -> dict[str, float]:
        return dict.fromkeys(rows, value)

    monthly = [
        _section(DOLLARS, rows),
        _section(LOCAL, others(2.0)),
        _section(DOLLARS_REQUIRED, others(3.0)),
        _section(LOCAL_REQUIRED, others(4.0)),
    ]
    annual = [
        _section(t, {"1975": 8.0}) for t in (DOLLARS, LOCAL, DOLLARS_REQUIRED, LOCAL_REQUIRED)
    ]
    ratios = (
        "\nAverage of Annual Value-Weight Averages\nAll 4 Data Items Not Reqd\n\n"
        "     Firms    B/M    E/P   CE/P    Yld\n1975     92   9.99   9.99   9.99   9.99\n"
    )
    return "".join([*monthly, *annual, ratios, "\nCopyright 2026 Kenneth R. French\n"])


ROWS = {"197501": 1.50, "197502": -2.25, "197503": 0.40}
CANADA = {"197502": -0.80, "197503": 0.10}  # a country that starts later


def _texts() -> dict[str, str]:
    texts = {name: _country(ROWS) for name in COUNTRY_FILES.values()}
    texts["Canada.Dat"] = _country(CANADA)
    texts["Malaysia.Dat"] = "a country that qrlab does not read"
    return texts


def _zip(texts: Mapping[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in texts.items():
            archive.writestr(name, text.replace("\n", "\r\n").encode("latin-1"))
    return buffer.getvalue()


def _prov(
    content: bytes, *, source: str = "ken_french", dataset: str = COUNTRIES_DATASET
) -> Provenance:
    return Provenance(
        source=source,
        dataset=dataset,
        url=COUNTRIES_URL,
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def _parse(texts: Mapping[str, str]) -> pd.DataFrame:
    content = _zip(texts)
    return parse_ken_french_countries(content, _prov(content)).data


def _italy(old: str, new: str) -> dict[str, str]:
    texts = _texts()
    assert old in texts["Italy.Dat"]
    return texts | {"Italy.Dat": texts["Italy.Dat"].replace(old, new, 1)}


def test_the_dollar_market_by_hand() -> None:
    data = _parse(_texts())
    assert list(data.columns) == [
        "italy", "germany", "france", "spain", "switzerland", "uk", "canada", "australia",
        "netherlands", "sweden", "belgium", "denmark", "norway", "finland", "austria", "ireland",
        "hong_kong", "singapore", "new_zealand", "japan",
    ]  # fmt: skip
    assert (
        data.index.tolist() == pd.to_datetime(["1975-01-31", "1975-02-28", "1975-03-31"]).tolist()
    )
    assert data["italy"].tolist() == pytest.approx([0.0150, -0.0225, 0.0040])
    assert pd.isna(data["canada"].iloc[0])  # not filled
    assert data["canada"].iloc[1:].tolist() == pytest.approx([-0.0080, 0.0010])


def test_what_the_dataset_says_of_itself() -> None:
    content = _zip(_texts())
    dataset = parse_ken_french_countries(content, _prov(content))
    assert dataset.frequency is Frequency.MONTHLY
    assert dataset.unit is Unit.RETURN
    assert dataset.return_kind is ReturnKind.SIMPLE
    assert dataset.currency == Currency("USD")
    assert any("book-to-market" in note for note in dataset.notes)


def test_the_missing_code_becomes_nan() -> None:
    data = _parse(_italy("197502  -2.25", "197502 -99.99"))
    assert data["italy"].isna().tolist() == [False, True, False]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (DOLLARS, "     Value-Weight Euro Returns", "expected one monthly section.*found 0"),
        (LOCAL, DOLLARS, "expected one monthly section.*found 2"),
        (f"{GROUPS}\n{COLUMNS}", f"{GROUPS}\n          All   High", "columns"),
        (f"{GROUPS}\n{COLUMNS}", f"          other\n{COLUMNS}", "columns"),
        ("197502  -2.25", "197502  -2.25   1.00", "expected 10 values, got 11"),
        ("197502  -2.25", "197502  n.a..", "not a number"),
        ("197502  -2.25", "197513  -2.25", "invalid MONTHLY date '197513'"),
        ("197502  -2.25", "197501  -2.25", "not increasing"),
    ],
)  # fmt: skip
def test_a_changed_layout_raises(old: str, new: str, message: str) -> None:
    with pytest.raises(ParseError, match=message) as raised:
        _parse(_italy(old, new))
    assert "Italy.Dat" in str(raised.value)


def test_a_section_without_rows_or_cut_at_its_title_raises() -> None:
    texts = _texts()
    with pytest.raises(ParseError, match="found 0"):
        _parse(texts | {"Italy.Dat": f"\n{DOLLARS}\n{GROUPS}\n{COLUMNS}\n"})
    with pytest.raises(ParseError, match="found 0"):
        _parse(texts | {"Italy.Dat": f"\n{DOLLARS}"})


def test_a_missing_country_file_and_a_broken_zip_raise() -> None:
    texts = _texts()
    del texts["Swtzrlnd.Dat"]
    with pytest.raises(ParseError, match=r"Swtzrlnd\.Dat"):
        _parse(texts)
    content = b"not a zip"
    with pytest.raises(ParseError, match="not a valid zip"):
        parse_ken_french_countries(content, _prov(content))


def test_the_provenance_must_be_the_country_file() -> None:
    content = _zip(_texts())
    for prov in (_prov(content, source="ecb"), _prov(content, dataset="Europe_3_Factors")):
        with pytest.raises(ParseError, match="provenance"):
            parse_ken_french_countries(content, prov)


def test_the_download_is_stored_with_its_provenance(tmp_path: Path) -> None:
    content = _zip(_texts())

    class Fake:
        def fetch(self, url: str) -> bytes:
            assert url == (
                "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
                "F-F_International_Countries.zip"
            )
            return content

    now = datetime(2026, 12, 16, tzinfo=UTC)
    stored = download_ken_french_countries(Fake(), RawStore(tmp_path), now=lambda: now)
    assert stored.path.read_bytes() == content
    assert stored.path.parent == tmp_path / "raw" / "ken_french" / COUNTRIES_DATASET
    assert stored.provenance.terms == TERMS


def test_a_section_may_end_with_the_file() -> None:
    cut = _section(DOLLARS, ROWS).rstrip("\n")
    assert _parse(_texts() | {"Italy.Dat": cut})["italy"].tolist() == pytest.approx(
        [0.0150, -0.0225, 0.0040]
    )
