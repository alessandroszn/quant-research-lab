"""The issuers' holdings files of a portfolio's folder (design note 20.6, E).

The files are made up (``support.issuer_files``): Vanguard's holds 70 % and 29.5 % on 31 October
2026, iShares' 60 % and 39.9 % on 13 November 2026.
"""

from __future__ import annotations

import hashlib
import tomllib
from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from qrlab.core.errors import ValidationError
from qrlab.data.errors import ParseError
from qrlab.experiments.holdings_files import (
    HOLDINGS_FILE,
    HoldingsChoice,
    HoldingsProblem,
    check_holdings_choices,
    choose_holdings,
    fund_holdings,
    holdings_inputs,
    known_issuers,
    read_holdings_choices,
    write_holdings_choices,
)
from qrlab.instruments import HoldingsOf
from qrlab.instruments.io import load_holdings_mapping
from support.issuer_files import ishares_file, vanguard_file

X, Y, SHARE = "IE0000000012", "IE0000000020", "US0000000119"


def _fund(isin: str = X, replication: str = "physical_full", kind: str = "etf") -> dict[str, str]:
    return {"isin": isin, "name": f"Fund {isin[-2:]}", "instrument_type": kind,
            "replication": replication}  # fmt: skip


def _file(tmp: Path, content: bytes, name: str = "Holdings details.XLSX") -> Path:
    path = tmp / name
    path.write_bytes(content)
    return path


def _saved(tmp: Path, funds: Mapping[str, str]) -> tuple[Path, dict[str, HoldingsChoice]]:
    folder = tmp / "mine"
    choice = choose_holdings(_file(tmp, vanguard_file()), funds)
    write_holdings_choices(folder, {funds["isin"]: choice})
    return folder, read_holdings_choices(folder)


def test_the_issuers_by_name() -> None:
    assert known_issuers() == ("iShares (BlackRock)", "Vanguard (Europe)")


def test_what_a_file_says_of_itself(tmp_path: Path) -> None:
    content = vanguard_file()
    choice = choose_holdings(_file(tmp_path, content), _fund())
    assert (choice.issuer, choice.as_of) == ("Vanguard (Europe)", date(2026, 10, 31))
    assert choice.holdings == 2
    assert choice.total_weight == pytest.approx(0.995)
    assert [name for name, _ in choice.largest] == ["Alpha Corp", "Beta KK"]
    assert [weight for _, weight in choice.largest] == pytest.approx([0.7, 0.295])
    assert choice.describes is HoldingsOf.FUND
    assert choice.file == f"holdings/{X}-2026-10-31.xlsx"
    assert choice.sha256 == hashlib.sha256(content).hexdigest()
    assert not (tmp_path / "mine").exists()  # nothing is written yet


def test_written_unchanged_and_read_back(tmp_path: Path) -> None:
    folder, read = _saved(tmp_path, _fund())
    assert (folder / read[X].file).read_bytes() == (tmp_path / "Holdings details.XLSX").read_bytes()
    assert read[X].content is None
    assert read == {X: choose_holdings(tmp_path / "Holdings details.XLSX", _fund())}
    assert check_holdings_choices(folder, [_fund()], read) is None
    before = (folder / HOLDINGS_FILE).read_bytes()
    write_holdings_choices(folder, read)  # saving again changes nothing
    assert (folder / HOLDINGS_FILE).read_bytes() == before
    write_holdings_choices(folder, {})
    assert read_holdings_choices(folder) == {}
    assert (folder / read[X].file).is_file()  # the file stays
    write_holdings_choices(tmp_path / "other", {})  # nothing to remove
    assert not (tmp_path / "other").exists()


def test_a_second_file_of_the_same_date_does_not_overwrite_the_first(tmp_path: Path) -> None:
    folder, first = _saved(tmp_path, _fund())
    corrected = vanguard_file(weight="29%")
    write_holdings_choices(folder, {X: choose_holdings(_file(tmp_path, corrected), _fund())})
    second = read_holdings_choices(folder)
    digest = hashlib.sha256(corrected).hexdigest()[:8]
    assert second[X].file == f"holdings/{X}-2026-10-31-{digest}.xlsx"
    assert (folder / second[X].file).read_bytes() == corrected
    assert (folder / first[X].file).read_bytes() != corrected


def test_a_swap_fund_takes_its_indexs_file(tmp_path: Path) -> None:
    swap = _fund(replication="synthetic")
    choice = choose_holdings(_file(tmp_path, ishares_file(), "world.csv"), swap)
    assert choice.describes is HoldingsOf.INDEX
    assert choice.file == f"holdings/{X}-2026-11-13-index.csv"
    assert check_holdings_choices(tmp_path, [swap], {X: choice}) is None
    own = replace(choice, describes=HoldingsOf.FUND)  # chosen before it was marked synthetic
    assert check_holdings_choices(tmp_path, [swap], {X: own}) == HoldingsProblem(X, "swap")


def test_an_unknown_file_and_a_bad_isin(tmp_path: Path) -> None:
    with pytest.raises(ParseError, match="no known layout"):
        choose_holdings(_file(tmp_path, b"a,b\n1,2\n"), _fund())
    with pytest.raises(ValidationError, match="ISIN"):
        choose_holdings(_file(tmp_path, vanguard_file()), _fund("IE0000000013"))
    odd = choose_holdings(_file(tmp_path, vanguard_file(), "holdings.x y"), _fund())
    assert odd.file == f"holdings/{X}-2026-10-31"  # not an extension worth keeping


def test_the_rows_are_the_funds_then_the_orphans(tmp_path: Path) -> None:
    choice = choose_holdings(_file(tmp_path, vanguard_file()), _fund())
    funds = [_fund(Y, "synthetic"), _fund(SHARE, "unknown", "stock"), _fund("")]
    rows = fund_holdings(funds, {X: choice})
    assert [(r.isin, r.swap, r.listed, r.choice is None) for r in rows] == [
        (Y, True, True, True),
        (X, False, False, False),
    ]
    assert check_holdings_choices(tmp_path, funds, {X: choice}) == HoldingsProblem(X, "no_fund")


def test_a_file_gone_changed_or_no_longer_read(tmp_path: Path) -> None:
    folder, read = _saved(tmp_path, _fund())
    path = folder / read[X].file
    path.write_bytes(b"edited")
    assert check_holdings_choices(folder, [_fund()], read) == HoldingsProblem(X, "changed")
    path.unlink()
    assert check_holdings_choices(folder, [_fund()], read) == HoldingsProblem(X, "missing")
    other = {X: replace(read[X], layout="gone")}
    assert other[X].issuer == "gone"
    assert check_holdings_choices(folder, [_fund()], other) == HoldingsProblem(X, "layout")


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ('layout = "vanguard_holdings"\n', "", "needs exactly"),
        ('file = "holdings/', 'file = "../', "file must be in holdings/"),
        ('file = "holdings/', 'file = "holdings/a/', "file must be in holdings/"),
        ('file = "holdings/', "file = 'holdings/..\\\\", "file must be in holdings/"),
        ("as_of = 2026-10-31", 'as_of = "2026-10-31"', "as_of must be a date"),
        ('describes = "fund"', 'describes = "basket"', "basket"),
        ("holdings = 2", 'holdings = "many"', "many"),
        (f"[{X}]", "[IE0000000013]", "ISIN"),
    ],
)
def test_a_file_written_by_hand_is_checked(tmp_path: Path, old: str, new: str, match: str) -> None:
    folder, _ = _saved(tmp_path, _fund())
    path = folder / HOLDINGS_FILE
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, text
    text = text.replace(old, new)
    if new.startswith("file = '"):
        text = text.replace('.xlsx"', ".xlsx'")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValidationError, match=match):
        read_holdings_choices(folder)


def test_what_a_report_needs(tmp_path: Path) -> None:
    folder, read = _saved(tmp_path, _fund())
    found = holdings_inputs(folder, read)
    assert found.files == {X: folder / read[X].file}
    mapping = folder / "holdings" / "vanguard_holdings.toml"
    assert found.mappings == {X: mapping}
    assert load_holdings_mapping(mapping).source is not None
    assert tomllib.loads(f"holdings = {found.parameter}")["holdings"] == {
        X: {
            "as_of": date(2026, 10, 31), "weight_basis": "% of market value",
            "sector_taxonomy": "as reported by Vanguard (Europe)", "describes": "fund",
        }
    }  # fmt: skip
    mapping.write_text("an older version", encoding="utf-8")  # an existing report reads it
    again = holdings_inputs(folder, read)
    assert mapping.read_text(encoding="utf-8") == "an older version"
    assert again.mappings[X] != mapping
    assert load_holdings_mapping(again.mappings[X]).skip_rows == 6
