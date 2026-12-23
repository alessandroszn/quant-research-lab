"""The sources whose hand-downloaded files qrlab reads (design note 15.3).

The list is the one the note records: two issuers read on 2026-11-15 (8.2b, 8.2c) and two
issuers and two exchanges read on 2026-11-22; the issuers' terms were read again on 2026-12-23
(20.6; Vanguard's website refuses automated reading, so its reading of November stands).
Excluded sources are recorded in the guide only.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest

from qrlab.core.errors import ValidationError
from qrlab.data import HAND_SOURCES, Decision, HandSource, hand_source

GUIDE = Path(__file__).parents[3] / "docs/guides/data-sources.md"
READ_15 = date(2026, 11, 15)
READ_22 = date(2026, 11, 22)
READ_23 = date(2026, 12, 23)  # design note 20.6


def test_the_list_is_the_one_recorded_in_the_note() -> None:
    assert sorted(HAND_SOURCES) == [
        "amundi",
        "deutsche_boerse",
        "euronext",
        "invesco",
        "ishares",
        "vanguard",
    ]
    assert {key: s.terms_read for key, s in HAND_SOURCES.items()} == {
        "vanguard": READ_15,
        "ishares": READ_23,
        "amundi": READ_23,
        "invesco": READ_23,
        "euronext": date(2026, 12, 19),  # read again for design note 22.5
        "deutsche_boerse": READ_22,
    }
    owner = {key for key, s in HAND_SOURCES.items() if s.decision is Decision.OWNER_DECISION}
    assert owner == {"ishares"}


def test_the_line_of_terms_is_the_recorded_one() -> None:
    assert HAND_SOURCES["amundi"].terms == (
        "Amundi ETF website, terms of 2025-12-01 read 2026-12-23: strictly personal use; "
        "downloaded by hand; never redistributed"
    )
    assert HAND_SOURCES["ishares"].terms == (
        "iShares Italian website, terms read 2026-12-23: the private investors' page allows "
        "private, non-commercial downloads, the entrance text wants BlackRock's prior approval "
        "for copies; used by the owner's decision of 2026-11-16; downloaded by hand; never "
        "redistributed"
    )


@pytest.mark.parametrize("key", sorted(HAND_SOURCES))
def test_each_record_is_well_formed(key: str) -> None:
    source = HAND_SOURCES[key]
    assert source.key == key
    assert re.fullmatch(r"[a-z][a-z0-9_]*", key)
    assert source.website.startswith("https://")
    assert "\n" not in source.terms
    assert source.terms.endswith("downloaded by hand; never redistributed")
    assert source.terms_read.isoformat() in source.terms


def test_no_excluded_source_is_listed() -> None:
    words = " ".join(f"{s.key} {s.name} {s.website}".lower() for s in HAND_SOURCES.values())
    for excluded in ("justetf", "morningstar", "yahoo", "investing", "spdr", "ssga", "xtrackers"):
        assert excluded not in words


def test_a_source_is_found_by_its_key() -> None:
    assert hand_source("amundi") is HAND_SOURCES["amundi"]


def test_an_unknown_source_names_the_known_ones() -> None:
    known = "amundi, deutsche_boerse, euronext, invesco, ishares, vanguard"
    with pytest.raises(ValidationError, match=rf"unknown source 'morningstar'.*{known}"):
        hand_source("morningstar")


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"key": "Bad Key"}, "key"),
        ({"name": " "}, "empty name"),
        ({"website": "http://example.com"}, "website"),
        ({"terms": "two\nlines"}, "terms"),
        ({"terms": ""}, "terms"),
        ({"decision": "allowed"}, "decision"),
        ({"terms_read": "2026-11-22"}, "terms_read"),
    ],
)
def test_a_record_refuses_a_bad_field(changes: dict[str, object], match: str) -> None:
    fields: dict[str, object] = {
        "key": "example",
        "name": "Example",
        "website": "https://example.com",
        "terms_read": READ_22,
        "decision": Decision.ALLOWED,
        "terms": "Example website: personal use; downloaded by hand; never redistributed",
    }
    fields.update(changes)
    with pytest.raises(ValidationError, match=match):
        HandSource(**fields)  # type: ignore[arg-type]


@pytest.mark.parametrize("key", sorted(HAND_SOURCES))
def test_the_guide_records_every_source(key: str) -> None:
    source = HAND_SOURCES[key]
    rows = [
        line
        for line in GUIDE.read_text(encoding="utf-8").splitlines()
        if line.startswith(f"| {source.name} | `{key}` |")
    ]
    assert len(rows) == 1, source.name
    assert f"| {source.terms_read.isoformat()} |" in rows[0]
    word = "**Allowed.**" if source.decision is Decision.ALLOWED else "**Your decision"
    assert word in rows[0]
