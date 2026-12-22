"""The Bank of Canada's CORRA (design note 22.16)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.bank_of_canada import CORRA_DATASET, SOURCE, TERMS, parse_corra
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Provenance, Unit

HEAD = [
    '"TERMS AND CONDITIONS"',
    "https://www.bankofcanada.ca/terms/",
    "",
    '"SERIES"',
    '"id","label","description"',
    '"AVG.INTWO","Canadian Overnight Repo Rate Average (CORRA)","A measure"',
    "",
    '"OBSERVATIONS"',
    '"date","AVG.INTWO"',
]
ROWS = ['"2020-06-11","0.9"', '"2020-06-12","0.21"', '"2020-06-15","0.20"']


def _csv(rows: list[str] = ROWS, head: list[str] = HEAD) -> bytes:
    return "\n".join([*head, *rows, ""]).encode()


def _provenance(content: bytes, dataset: str = CORRA_DATASET) -> Provenance:
    return Provenance(
        source=SOURCE,
        dataset=dataset,
        url="https://example.org/x",
        retrieved_at=datetime(2026, 12, 22, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def test_only_the_banks_own_rates_are_read() -> None:
    """The rate of 11 June 2020 is another administrator's."""
    content = _csv()
    dataset = parse_corra(content, _provenance(content))
    assert dataset.frequency is Frequency.DAILY
    assert dataset.unit is Unit.RATE_PER_YEAR
    assert dataset.currency is not None
    assert dataset.currency.code == "CAD"
    assert [f"{d:%Y-%m-%d}" for d in dataset.data.index] == ["2020-06-12", "2020-06-15"]
    assert dataset.data["CORRA"].tolist() == pytest.approx([0.0021, 0.0020])


def test_a_changed_file_is_refused() -> None:
    def refused(content: bytes, message: str) -> None:
        with pytest.raises(ParseError, match=message):
            parse_corra(content, _provenance(content))

    refused(_csv().replace(b"(CORRA)", b"(other)"), "does not describe AVG.INTWO")
    refused(_csv(head=HEAD[:-1]), "no observations")
    refused(_csv(ROWS[:1]), "no rate from 2020-06-12")
    refused(_csv([ROWS[1], ROWS[1]]), "strictly increasing")
    refused(_csv([*ROWS, '"2020-06-16",""']), "expected a day and a rate")
    refused(_csv([*ROWS, '"2020-06-16","0.2","A"']), "expected a day and a rate")
    refused(b"\xff\xfe", "not UTF-8")
    content = _csv()
    with pytest.raises(ParseError, match="expected provenance bank_of_canada/corra"):
        parse_corra(content, _provenance(content, "other"))
