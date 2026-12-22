"""The Bank of Japan's overnight call rate (design note 22.16)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.boj import CALL_RATE_DATASET, SOURCE, TERMS, parse_call_rate
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Provenance, Unit

NAME = 'STRDCLUCON,"Call Rate, Uncollateralized Overnight, Average (Daily)",percent per annum,DAILY'
HEAD = [
    "STATUS,200",
    "MESSAGE,Successfully completed",
    "NEXTPOSITION,",
    "SERIES_CODE,NAME_OF_TIME_SERIES,UNIT,FREQUENCY,CATEGORY,LAST_UPDATE,SURVEY_DATES,VALUES",
]


def _csv(*days: tuple[str, str], head: list[str] = HEAD) -> bytes:
    rows = [f"{NAME},Call Rate,20261222,{day},{value}" for day, value in days]
    return "\r\n".join([*head, *rows, ""]).encode()


DAYS = (("20190426", "-0.067"), ("20190427", "null"), ("20190507", "-0.05"))


def _provenance(content: bytes, dataset: str = CALL_RATE_DATASET) -> Provenance:
    return Provenance(
        source=SOURCE,
        dataset=dataset,
        url="https://example.org/x",
        retrieved_at=datetime(2026, 12, 22, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def test_the_days_with_a_rate_in_decimals() -> None:
    content = _csv(*DAYS)
    dataset = parse_call_rate(content, _provenance(content))
    assert dataset.frequency is Frequency.DAILY
    assert dataset.unit is Unit.RATE_PER_YEAR
    assert dataset.currency is not None
    assert dataset.currency.code == "JPY"
    assert [f"{d:%Y-%m-%d}" for d in dataset.data.index] == ["2019-04-26", "2019-05-07"]
    assert dataset.data["CALL"].tolist() == pytest.approx([-0.00067, -0.0005])


def test_a_changed_answer_is_refused() -> None:
    def refused(content: bytes, message: str) -> None:
        with pytest.raises(ParseError, match=message):
            parse_call_rate(content, _provenance(content))

    refused(_csv(*DAYS, head=["STATUS,400", *HEAD[1:]]), "not a success")
    refused(_csv(*DAYS, head=[*HEAD[:2], "NEXTPOSITION,255", HEAD[3]]), "the next part starts")
    refused(_csv(*DAYS, head=HEAD[:3]), "no line with the columns")
    refused(_csv(*DAYS).replace(b"percent per annum", b"yen"), "not the daily call rate")
    refused(_csv(DAYS[0], DAYS[0]), "strictly increasing")
    refused(_csv(("20190426", "n/a")), "expected a day and a rate")
    refused(_csv(("20190431", "1")), "expected a day and a rate")
    refused(_csv(("20190426", "null")), "the file has no rate")
    refused(b"\xff\xfe", "not UTF-8")
    content = _csv(*DAYS)
    with pytest.raises(ParseError, match="expected provenance boj/boj_call_rate"):
        parse_call_rate(content, _provenance(content, "other"))
