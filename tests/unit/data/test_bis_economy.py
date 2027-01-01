"""The BIS series that describe an economy (design note 22.22, D): synthetic files, by hand."""

from __future__ import annotations

import hashlib
import io
import math
import zipfile
from datetime import UTC, datetime

import pandas as pd
import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.bis import SOURCE, TERMS
from qrlab.data.bis_economy import BIS_INDICATORS, COMMERCIAL_SERIES, parse_bis_indicator
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Dataset, Provenance, Unit

HOUSES = (
    "FREQ:Frequency,REF_AREA:Reference area,VALUE:Value,UNIT_MEASURE:Unit of measure,"
    "TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value"
)
INDEX = '"628: Index, 2010 = 100"'
CREDIT = (
    "FREQ:Frequency,BORROWERS_CTY:Borrowers' country,TC_BORROWERS:Borrowing sector,"
    "TC_LENDERS:Lending sector,VALUATION:Valuation method,UNIT_TYPE:Unit type,"
    "TC_ADJUST:Adjustment,TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value"
)
CURRENCY = (
    "FREQ:Frequency,EER_TYPE:Type,EER_BASKET:Basket,REF_AREA:Reference area,"
    "TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value,"
    "COLLECTION:Collection Indicator"
)
SERVICE = (
    "FREQ:Frequency,BORROWERS_CTY:Borrowers' country,DSR_BORROWERS:Borrowers,"
    "UNIT_MEASURE:Unit of measure,TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value"
)
OFFICES = (
    "FREQ:Frequency,REF_AREA:Reference area,COVERED_AREA:Covered area,"
    "RE_TYPE:Real estate type,PRICED_UNIT:Priced unit,"
    "TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value"
)


def _zip(dataset: str, header: str, lines: list[str], *, name: str | None = None) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr(name or f"{dataset}_csv_flat.csv", "\r\n".join([header, *lines, ""]))
    return out.getvalue()


def _provenance(content: bytes, dataset: str) -> Provenance:
    return Provenance(
        source=SOURCE,
        dataset=dataset,
        url="https://data.bis.org/static/bulk/x.zip",
        retrieved_at=datetime(2026, 12, 31, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def _parse(name: str, header: str, lines: list[str]) -> Dataset:
    dataset = BIS_INDICATORS[name].dataset
    content = _zip(dataset, header, lines)
    return parse_bis_indicator(content, _provenance(content, dataset), name)


def _house(area: str, when: str, value: str, kind: str = "N: Nominal", unit: str = INDEX) -> str:
    return f"Q: Quarterly,{area},{kind},{unit},{when},{value}"


def test_house_prices_have_a_column_for_each_area_and_no_other_series() -> None:
    lines = [
        _house("IT: Italy", "2008-Q4", "101.5"),
        _house("IT: Italy", "2009-Q1", "100.25"),
        _house("IT: Italy", "2009-Q1", "88", kind="R: Real"),
        _house("IT: Italy", "2009-Q1", "-3.1", unit="771: Year-on-year changes"),
        _house("XM: Euro area", "2009-Q1", "99"),
        _house("IT: Italy", "", ""),  # a series' own row, without a date
    ]
    found = _parse("house_prices", HOUSES, lines)
    assert list(found.data.columns) == ["IT", "XM"]
    assert found.data["IT"].tolist() == [101.5, 100.25]
    assert math.isnan(found.data["XM"].iloc[0])
    assert found.data.index.tolist() == [pd.Timestamp("2008-12-31"), pd.Timestamp("2009-03-31")]
    assert (found.frequency, found.unit) == (Frequency.QUARTERLY, Unit.INDEX_LEVEL)
    assert _parse("house_prices_real", HOUSES, lines).data["IT"].tolist() == [88.0]


def _loan(
    borrower: str,
    when: str,
    value: str,
    *,
    lender: str = "A: All sectors",
    unit: str = "770: Percentage of GDP",
    adjust: str = "A: Adjusted for breaks",
) -> str:
    return (
        f"Q: Quarterly,IT: Italy,{borrower},{lender},M: Market value,{unit},{adjust},{when},{value}"
    )


def test_credit_is_a_share_of_gdp_from_every_lender() -> None:
    private = "P: Private non-financial sector"
    lines = [
        _loan(private, "2020-Q1", "110.4"),
        _loan(private, "2020-Q1", "70", lender='"B: Banks, domestic"'),
        _loan(private, "2020-Q1", "1800", unit="XDC: Domestic currency"),
        _loan(private, "2020-Q1", "109", adjust="U: Unadjusted for breaks"),
        _loan("H: Households & NPISHs", "2020-Q1", "42"),
        _loan("N: Non-financial corporations", "2020-Q1", "68.4"),
        _loan("G: General government", "2020-Q1", "150"),
    ]
    found = _parse("credit_private", CREDIT, lines)
    assert found.data["IT"].tolist() == pytest.approx([1.104])  # 110.4 % of GDP
    assert found.unit is Unit.RATIO
    for name, wanted in (
        ("credit_households", 0.42), ("credit_companies", 0.684), ("credit_government", 1.5),
    ):  # fmt: skip
        assert _parse(name, CREDIT, lines).data["IT"].tolist() == pytest.approx([wanted])


def test_debt_service_and_currency_strength() -> None:
    lines = [
        "Q: Quarterly,IT: Italy,P: Private non-financial sector,367: Per cent,2020-Q1,9.5",
        "Q: Quarterly,IT: Italy,H: Households & NPISHs,367: Per cent,2020-Q1,4.3",
    ]
    assert _parse("debt_service", SERVICE, lines).data["IT"].tolist() == pytest.approx([0.095])
    found = _parse("debt_service_households", SERVICE, lines)
    assert found.data["IT"].tolist() == pytest.approx([0.043])
    end = "A: Average of observations through period"
    broad, narrow = "B: Broad (64 economies)", "N: Narrow (27 economies)"
    rates = [
        f"M: Monthly,N: Nominal,{broad},IT: Italy,2020-01,100.5,{end}",
        f"M: Monthly,N: Nominal,{broad},IT: Italy,2020-02,,{end}",
        f"M: Monthly,N: Nominal,{broad},IT: Italy,2020-03,101,{end}",
        f"M: Monthly,N: Nominal,{narrow},IT: Italy,2020-01,7,{end}",
        f"D: Daily,N: Nominal,{broad},IT: Italy,2020-01-02,8,{end}",
        f"M: Monthly,R: Real,{broad},IT: Italy,2020-01,95,{end}",
    ]
    nominal = _parse("currency_strength", CURRENCY, rates).data["IT"]
    assert nominal.dropna().tolist() == [100.5, 101.0]  # the month without a value stays missing
    assert len(nominal) == 3
    assert _parse("currency_strength_real", CURRENCY, rates).data["IT"].tolist() == [95.0]


def test_offices_and_shops_take_one_declared_series_and_quarters_from_months() -> None:
    whole, cities = "0: Whole country", "4: Big cities"
    every, both = "A: Commercial property", "D: Office & Retail"
    assert COMMERCIAL_SERIES["FR"] == (whole, every, "Q: Quarterly")
    lines = [
        f"Q: Quarterly,FR: France,{whole},{every},1: Per dwelling,2020-Q1,100",
        f"Q: Quarterly,FR: France,{cities},{every},1: Per dwelling,2020-Q1,7",
        f"Q: Quarterly,FR: France,{whole},{both},1: Per dwelling,2020-Q1,8",
        f"M: Monthly,BR: Brazil,{cities},{both},1: Per dwelling,2020-02,50",
        f"M: Monthly,BR: Brazil,{cities},{both},1: Per dwelling,2020-03,51",
        f"A: Annual,PL: Poland,{whole},{every},1: Per dwelling,2020,9",
        f"Q: Quarterly,CH: Switzerland,{whole},{every},1: Per dwelling,2020-Q1,9",  # rented homes
    ]
    found = _parse("commercial_prices", OFFICES, lines).data
    assert found.iloc[0].to_dict() == {"BR": 51.0, "FR": 100.0}  # March, the quarter's last month
    assert len(found) == 1


def test_a_file_that_does_not_say_what_it_should_is_refused() -> None:
    row = _house("IT: Italy", "2009-Q1", "100")
    with pytest.raises(ParseError, match="2009-Q1 is there twice"):
        _parse("house_prices", HOUSES, [row, row])
    with pytest.raises(ParseError, match="no value for 2009Q2"):
        _parse("house_prices", HOUSES, [row, _house("IT: Italy", "2009-Q3", "101")])
    for wrong in ("abc", "0", "-1", "inf"):
        with pytest.raises(ParseError, match="IT, 2009-Q1"):
            _parse("house_prices", HOUSES, [_house("IT: Italy", "2009-Q1", wrong)])
    with pytest.raises(ParseError, match="not a date"):
        _parse("house_prices", HOUSES, [_house("IT: Italy", "2009-Q9", "100")])
    with pytest.raises(ParseError, match="none of its series"):
        _parse("house_prices_real", HOUSES, [row])
    with pytest.raises(ParseError, match="none of its series"):
        _parse("house_prices", HOUSES, [_house("IT: Italy", "2009-Q1", "NaN")])
    with pytest.raises(ParseError, match="lacks the columns"):
        _parse("house_prices", HOUSES.replace("VALUE:Value", "Other"), [row])
    with pytest.raises(ParseError, match="a row of 7 fields"):
        _parse("house_prices", HOUSES, [f"{row},8"])


def test_the_file_and_the_name_are_checked() -> None:
    content = _zip("WS_SPP", HOUSES, [_house("IT: Italy", "2009-Q1", "100")])
    with pytest.raises(ParseError, match="unknown BIS indicator 'homes'"):
        parse_bis_indicator(content, _provenance(content, "WS_SPP"), "homes")
    with pytest.raises(ParseError, match="expected provenance bis/WS_SPP"):
        parse_bis_indicator(content, _provenance(content, "WS_TC"), "house_prices")
    other = _zip("WS_SPP", HOUSES, [], name="other.csv")
    with pytest.raises(ParseError, match=r"must hold WS_SPP_csv_flat\.csv only"):
        parse_bis_indicator(other, _provenance(other, "WS_SPP"), "house_prices")
    with pytest.raises(ParseError, match="not a valid zip"):
        parse_bis_indicator(b"no", _provenance(b"no", "WS_SPP"), "house_prices")
