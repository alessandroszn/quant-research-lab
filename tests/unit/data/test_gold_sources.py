"""The gold reserves of the Swiss National Bank and of the Eurosystem (design note 22.3).

Fixtures are synthetic and reproduce only the layout of the files of 2026-12-18. The values of
the hand examples are those files' (Source: Swiss National Bank; ECB):

- SNB, September and October 2026: USD 139,770.57407779 and 130,927.16296074 million, both
  times 33,435 thousand ounces, that is 33.435 million.
- Eurosystem, December 2010: EUR 366,190.16728408926 million and 346.9621 million ounces.
"""

from __future__ import annotations

import hashlib
import math
from datetime import UTC, datetime
from pathlib import Path

import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.ecb import (
    ECB_SERIES,
    download_ecb_series,
    ecb_series_url,
    parse_eurosystem_gold,
)
from qrlab.data.ecb import SOURCE as ECB_SOURCE
from qrlab.data.ecb import TERMS as ECB_TERMS
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.snb import (
    GOLD_DATASET,
    GOLD_URL,
    SOURCE,
    TERMS,
    download_gold_reserves,
    parse_gold_reserves,
)
from qrlab.data.store import RawStore

HEAD = [
    '"CubeId";"snbimfra"',
    '"PublishingDate";"2026-11-30 09:00"',
    "",
    '"Date";"D0";"D1";"Value"',
]


def _month(month: str, chf: str, usd: str, ounces: str) -> list[str]:
    """One month as the SNB writes it: an empty count has no quotes."""
    count = f'"{ounces}"' if ounces else ""
    return [
        f'"{month}";"T7";"T0";"{chf}"',
        f'"{month}";"T7";"T1";"{usd}"',
        f'"{month}";"GF";"T0";{count}',
        f'"{month}";"GF";"T1";{count}',
    ]


ROWS = [
    *_month("2026-08", "110000", "137000", ""),
    *_month("2026-09", "116598.01060143", "139770.57407779", "33435"),
    *_month("2026-10", "107948.1365895", "130927.16296074", "33435"),
]


def _csv(rows: list[str] = ROWS, head: list[str] = HEAD) -> bytes:
    return ("\N{BYTE ORDER MARK}" + "\r\n".join([*head, *rows, ""])).encode()


def _provenance(content: bytes, source: str, dataset: str, terms: str) -> Provenance:
    return Provenance(
        source=source,
        dataset=dataset,
        url="https://example.org/x.csv",
        retrieved_at=datetime(2026, 12, 18, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=terms,
    )


def _snb(content: bytes) -> Dataset:
    return parse_gold_reserves(content, _provenance(content, SOURCE, GOLD_DATASET, TERMS))


def test_the_snb_file_gives_dollars_and_million_ounces() -> None:
    content = _csv()
    dataset = parse_gold_reserves(content, _provenance(content, SOURCE, GOLD_DATASET, TERMS))
    assert dataset.frequency is Frequency.MONTHLY
    assert dataset.unit is Unit.AMOUNT
    assert dataset.currency is not None
    assert dataset.currency.code == "USD"
    data = dataset.data
    assert list(data.columns) == ["VALUE_USD", "OUNCES"]
    assert [f"{d:%Y-%m-%d}" for d in data.index] == ["2026-08-31", "2026-09-30", "2026-10-31"]
    assert data["VALUE_USD"].tolist() == [137000.0, 139770.57407779, 130927.16296074]
    assert math.isnan(data["OUNCES"].iloc[0])  # before the first count
    assert data["OUNCES"].iloc[1:].tolist() == [33.435, 33.435]
    # By hand: 139,770.57407779 / 33.435 = 4,180.37 dollars an ounce.
    assert data["VALUE_USD"].iloc[1] / data["OUNCES"].iloc[1] == pytest.approx(4180.3671, abs=1e-4)


def test_a_changed_snb_file_is_refused() -> None:
    with pytest.raises(ParseError, match="not UTF-8"):
        _snb(b"\xff\xfe")
    with pytest.raises(ParseError, match="cube"):
        _snb(_csv(head=[HEAD[0].replace("snbimfra", "snbimfrb"), *HEAD[1:]]))
    with pytest.raises(ParseError, match="columns"):
        _snb(_csv(head=[*HEAD[:3], HEAD[3].replace("D1", "D2")]))
    with pytest.raises(ParseError, match="unexpected item T8;T1"):
        _snb(_csv([ROWS[0], ROWS[1].replace('"T7"', '"T8"'), *ROWS[2:]]))
    with pytest.raises(ParseError, match="twice"):
        _snb(_csv([ROWS[0], *ROWS]))
    with pytest.raises(ParseError, match="not a month"):
        _snb(_csv([ROWS[0].replace("2026-08", "2026-08-31"), *ROWS[1:]]))
    with pytest.raises(ParseError, match="fields"):
        _snb(_csv([ROWS[0] + ';"x"', *ROWS[1:]]))


def test_missing_and_impossible_snb_values_are_refused() -> None:
    with pytest.raises(ParseError, match="no gold reserves for 2026-09"):
        _snb(_csv([*ROWS[:4], *ROWS[8:]]))
    with pytest.raises(ParseError, match="2026-10: no GF;T1"):
        _snb(_csv(ROWS[:-1]))
    with pytest.raises(ParseError, match="value of gold is missing"):
        _snb(_csv([*ROWS[:5], ROWS[5].replace('"139770.57407779"', ""), *ROWS[6:]]))
    with pytest.raises(ParseError, match="fine ounces are missing"):
        _snb(_csv([*ROWS[:10], ROWS[10].replace('"33435"', ""), ROWS[11].replace('"33435"', "")]))
    with pytest.raises(ParseError, match="differ between the two currencies"):
        _snb(_csv([*ROWS[:11], ROWS[11].replace("33435", "33436")]))
    with pytest.raises(ParseError, match="not a positive number"):
        _snb(_csv([*ROWS[:10], ROWS[10].replace("33435", "0"), ROWS[11].replace("33435", "0")]))
    with pytest.raises(ParseError, match="not a number"):
        _snb(_csv([ROWS[0].replace("110000", "n/a"), *ROWS[1:]]))
    with pytest.raises(ParseError, match="no fine ounces"):
        _snb(_csv(ROWS[:4]))
    with pytest.raises(ParseError, match="no monthly rows"):
        _snb(_csv([]))
    content = _csv()
    with pytest.raises(ParseError, match="expected provenance"):
        parse_gold_reserves(content, _provenance(content, "ecb", GOLD_DATASET, TERMS))


def test_the_snb_download_is_recorded_with_its_terms(tmp_path: Path) -> None:
    class Fake:
        def fetch(self, url: str) -> bytes:
            assert url == GOLD_URL
            return _csv()

    stored = download_gold_reserves(
        Fake(), RawStore(tmp_path), now=lambda: datetime(2026, 12, 18, tzinfo=UTC)
    )
    assert stored.path.parent == tmp_path / "raw" / SOURCE / GOLD_DATASET
    assert stored.provenance.terms == TERMS
    assert "dimSel=D0(T7,GF)" in GOLD_URL


_RA6 = (
    "KEY,FREQ,TIME_PERIOD,OBS_VALUE,OBS_STATUS,UNIT_MEASURE,UNIT_MULT,TITLE\n"
    "RA6.{key},M,2010-11,{nov},A,{unit},{mult},Monetary gold\n"
    "RA6.{key},M,2010-12,{dec},A,{unit},{mult},Monetary gold\n"
)
_VALUE_KEY = ECB_SERIES["eurosystem_gold_value"].key
_OUNCES_KEY = ECB_SERIES["eurosystem_gold_ounces"].key


def _ra6(name: str, key: str, unit: str, nov: str, dec: str, mult: str = "6") -> Dataset:
    content = _RA6.format(key=key, unit=unit, nov=nov, dec=dec, mult=mult).encode()
    return parse_eurosystem_gold(content, _provenance(content, ECB_SOURCE, name, ECB_TERMS))


def test_the_eurosystem_value_and_ounces() -> None:
    value = _ra6("eurosystem_gold_value", _VALUE_KEY, "EUR", "369335.426104", "366190.16728408926")
    ounces = _ra6("eurosystem_gold_ounces", _OUNCES_KEY, "XGO", "346.9911", "346.9621")
    assert value.unit is Unit.AMOUNT
    assert ounces.unit is Unit.AMOUNT
    assert value.currency is not None
    assert value.currency.code == "EUR"
    assert ounces.currency is None
    assert list(value.data.columns) == ["GOLD_EUR"]
    assert list(ounces.data.columns) == ["OUNCES"]
    assert [f"{d:%Y-%m-%d}" for d in value.data.index] == ["2010-11-30", "2010-12-31"]
    # By hand: 366,190.16728 / 346.9621 = 1,055.4184 euros an ounce.
    price = value.data["GOLD_EUR"].iloc[1] / ounces.data["OUNCES"].iloc[1]
    assert price == pytest.approx(1055.4184, abs=1e-4)


def test_a_changed_eurosystem_file_is_refused() -> None:
    with pytest.raises(ParseError, match="UNIT_MULT '0' is not '6'"):
        _ra6("eurosystem_gold_value", _VALUE_KEY, "EUR", "1", "2", mult="0")
    with pytest.raises(ParseError, match="unit 'USD'"):
        _ra6("eurosystem_gold_value", _VALUE_KEY, "USD", "1", "2")
    with pytest.raises(ParseError, match="series key"):
        _ra6("eurosystem_gold_ounces", _VALUE_KEY, "XGO", "1", "2")
    with pytest.raises(ParseError, match="not a Eurosystem gold series"):
        _ra6("estr", _VALUE_KEY, "EUR", "1", "2")


def test_the_eurosystem_series_download_from_the_data_portal(tmp_path: Path) -> None:
    urls = []

    class Fake:
        def fetch(self, url: str) -> bytes:
            urls.append(url)
            return b"KEY\n"

    for name in ("eurosystem_gold_value", "eurosystem_gold_ounces"):
        stored = download_ecb_series(
            Fake(), RawStore(tmp_path), name, now=lambda: datetime(2026, 12, 18, tzinfo=UTC)
        )
        assert stored.path.parent == tmp_path / "raw" / ECB_SOURCE / name
    assert urls == [
        "https://data-api.ecb.europa.eu/service/data/RA6/"
        "M.N.U2.W1.S121.S1.LE.A.FA.R.F11._Z.EUR.XAU.M.N?format=csvdata",
        "https://data-api.ecb.europa.eu/service/data/RA6/"
        "M.N.U2.W1.S121.S1.LE.A.FA.R.F11._Z.XGO.XAU._Z.N?format=csvdata",
    ]
    assert urls[0] == ecb_series_url("eurosystem_gold_value")
