"""The issuer of a holdings file, recognised by its layout, and the date it states (note 20.6).

All content is synthetic, in the layouts of the two issuers' files (see ``test_vanguard_files``
and ``test_ishares_files``). By hand:

- **Vanguard:** "As at 31 Oct 2026"; two holdings, 70 % and 29.5 %, sum 99.5 %.
- **iShares:** ``Al,"13/11/2026"``; two holdings, 60,00 and 39,90 %, sum 99.9 %.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from qrlab.core.errors import ValidationError
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Provenance
from qrlab.instruments import (
    HoldingsDateCell,
    HoldingsFileFormat,
    Isin,
    holdings_layouts,
    recognise_holdings,
)
from qrlab.instruments.io import (
    load_holdings_mapping,
    parse_holdings_file,
    read_holdings_date,
)
from support.issuer_files import ishares_file, vanguard_file

MAPPINGS = Path(__file__).parents[3] / "configs" / "csv_mappings"
PACKAGED = Path(__file__).parents[3] / "src" / "qrlab" / "instruments" / "issuer_files"


def _parse(content: bytes, mapping: str, as_of: date):  # type: ignore[no-untyped-def]
    provenance = Provenance(
        source="test", dataset="x", url="file:x", retrieved_at=datetime(2026, 12, 23, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content), terms="synthetic",
    )  # fmt: skip
    return parse_holdings_file(
        content, provenance, load_holdings_mapping(MAPPINGS / mapping), fund=Isin("IE0000000012"),
        as_of=as_of, weight_basis="market value", sector_taxonomy="as reported",
    )  # fmt: skip


# ----------------------------------------------------------------------------- recognition
def test_the_packaged_layouts_are_the_repositorys_mappings() -> None:
    names = sorted(p.name for p in PACKAGED.glob("*.toml"))
    assert names == ["ishares_holdings_it.toml", "vanguard_holdings.toml"]
    for name in names:
        assert (PACKAGED / name).read_bytes() == (MAPPINGS / name).read_bytes(), name
    assert [(x.key, x.issuer) for x in holdings_layouts()] == [
        ("ishares_holdings_it", "iShares (BlackRock)"),
        ("vanguard_holdings", "Vanguard (Europe)"),
    ]


def test_every_issuer_mapping_of_the_repository_is_packaged() -> None:
    """A new issuer's holdings mapping must be shipped too, or the app would not know it."""
    ours = {p.name for p in MAPPINGS.glob("*holdings*.toml")} - {"example_holdings.toml"}
    assert ours == {p.name for p in PACKAGED.glob("*.toml")}


def test_each_file_is_recognised_by_hand() -> None:
    found = recognise_holdings(vanguard_file())
    assert (found.layout.key, found.as_of) == ("vanguard_holdings", date(2026, 10, 31))
    assert found.holdings["name"].tolist() == ["Alpha Corp", "Beta KK"]
    assert found.holdings["weight"].sum() == pytest.approx(0.995)
    found = recognise_holdings(ishares_file())
    assert (found.layout.key, found.as_of) == ("ishares_holdings_it", date(2026, 11, 13))
    assert found.holdings["country"].tolist() == ["FR", "US"]
    assert found.holdings["weight"].sum() == pytest.approx(0.999)


@pytest.mark.parametrize(
    ("content", "match"),
    [
        (b"", "fits no known layout"),
        (b"Date,Price\n2026-01-01,5\n", "iShares.*; Vanguard"),
        (vanguard_file(header="Name of the holding"), "Holding name"),  # a new layout
        (vanguard_file(weight="n/a"), "Vanguard"),  # the right header, a broken row
        (vanguard_file(weight="-"), "Vanguard"),
        (ishares_file(country="Atlantide"), "line 4: unknown Italian country name 'Atlantide'"),
        (vanguard_file(stated="31 Oct 2026"), "expected the holdings' date after 'As at '"),
        (vanguard_file(stated=None), "expected the holdings' date"),
        (ishares_file(stated='Al,"2026-11-13"'), "invalid date '2026-11-13'"),
        (ishares_file(stated="Al"), "invalid date ''"),
    ],
)
def test_nothing_close_is_accepted(content: bytes, match: str) -> None:
    with pytest.raises(ParseError, match=match):
        recognise_holdings(content)


def test_two_layouts_that_fit_are_refused() -> None:
    layouts = holdings_layouts()
    twin = replace(layouts[0], key="twin")
    with pytest.raises(ParseError, match="more than one layout: ishares_holdings_it, twin"):
        recognise_holdings(ishares_file(), layouts=(*layouts, twin))


def test_a_layout_without_a_date_recognises_nothing() -> None:
    layout = holdings_layouts()[0]
    undated = replace(layout, mapping=replace(layout.mapping, date_cell=None, source=None))
    assert undated.issuer == "ishares_holdings_it"  # no source: its key
    with pytest.raises(ParseError, match="does not say where the date is"):
        recognise_holdings(ishares_file(), layouts=(undated,))


# -------------------------------------------------------------------------- the file's date
def test_a_typed_date_must_be_the_files() -> None:
    """The note's example: 30 November typed for a file of 13 November is 17 days too fresh."""
    snapshot = _parse(ishares_file(), "ishares_holdings_it.toml", date(2026, 11, 13))
    assert snapshot.as_of == date(2026, 11, 13)
    with pytest.raises(ValidationError, match="is dated 2026-11-13, not 2026-11-30"):
        _parse(ishares_file(), "ishares_holdings_it.toml", date(2026, 11, 30))
    with pytest.raises(ValidationError, match="is dated 2026-10-31, not 2026-11-01"):
        _parse(vanguard_file(), "vanguard_holdings.toml", date(2026, 11, 1))


def test_dates_in_a_real_date_cell() -> None:
    """A spreadsheet may hold a date rather than its text; the prefix then does not apply."""
    mapping = load_holdings_mapping(MAPPINGS / "vanguard_holdings.toml")
    content = vanguard_file(stated=datetime(2026, 10, 31))
    assert read_holdings_date(content, mapping) == date(2026, 10, 31)


def test_the_date_in_an_xml_spreadsheet() -> None:
    rows = ("<Row/>", '<Row><Cell/><Cell><Data ss:Type="String">31/10/2026</Data></Cell></Row>')
    content = (
        '<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet" '
        'xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet"><Worksheet ss:Name="H"><Table>'
        + "".join(rows) + "</Table></Worksheet></Workbook>"
    ).encode()  # fmt: skip
    mapping = replace(
        load_holdings_mapping(MAPPINGS / "vanguard_holdings.toml"),
        file_format=HoldingsFileFormat.SPREADSHEETML, sheet="H",
        date_cell=HoldingsDateCell(2, 2, "", "%d/%m/%Y"),
    )  # fmt: skip
    assert read_holdings_date(content, mapping) == date(2026, 10, 31)


def test_a_mapping_without_a_date_works_as_before() -> None:
    mapping = load_holdings_mapping(MAPPINGS / "example_holdings.toml")
    assert mapping.date_cell is None
    assert read_holdings_date(b"", mapping) is None


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ("date_column = 1\n", "", "go together"),
        ("date_row = 5 ", "date_row = 0 ", "date_row must be a whole number from 1"),
        ("date_row = 5 ", 'date_row = "5" ', "date_row must be a whole number from 1"),
        ("date_row = 5 ", "date_row = 7 ", "before the header"),
        ('date_prefix = "As at "', "date_prefix = 3", "date_prefix must be text"),
        ('"%d %b %Y"', '"%b %Y"', "date_format"),
        ('"%d %b %Y"', "3", "date_format"),
    ],
)
def test_wrong_date_keys_are_refused(tmp_path: Path, old: str, new: str, match: str) -> None:
    text = (MAPPINGS / "vanguard_holdings.toml").read_text(encoding="utf-8")
    assert text.count(old) == 1
    path = tmp_path / "m.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValidationError, match=match):
        load_holdings_mapping(path)
