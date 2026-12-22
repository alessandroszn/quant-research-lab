"""The BIS bulk files (design note 22.16): exchange rates, policy rates and consumer prices.

Synthetic files with the columns of the ones read on 2026-12-22, in another order on purpose.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime

import pandas as pd
import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.bis import (
    BIS_CPI_DATASET,
    BIS_FX_DATASET,
    POLICY_RATES_DATASET,
    SOURCE,
    TERMS,
    parse_bis_cpi,
    parse_bis_fx,
    parse_policy_rates,
)
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Provenance, Unit

FX_HEADER = (
    "STRUCTURE,FREQ:Frequency,REF_AREA:Reference area,CURRENCY:Currency,COLLECTION:Collection,"
    "TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value"
)
FX_AREAS = {
    "XM: Euro area": "EUR: Euro", "DE: Germany": "EUR: Euro", "IT: Italy": "EUR: Euro",
    "BE: Belgium": "EUR: Euro", "GB: United Kingdom": "GBP: Pound", "CH: Switzerland": "CHF: Fr",
    "JP: Japan": "JPY: Yen", "CA: Canada": "CAD: Dollar", "AU: Australia": "AUD: Dollar",
    "SE: Sweden": "SEK: Krona", "NO: Norway": "NOK: Krone", "DK: Denmark": "DKK: Krone",
    "NZ: New Zealand": "NZD: Dollar",
}  # fmt: skip
POLICY_HEADER = (
    "FREQ:Frequency,REF_AREA:Reference area,TIME_PERIOD:Time period or range,"
    "OBS_VALUE:Observation Value,UNIT_MEASURE:Unit of measure"
)
CPI_HEADER = (
    "FREQ:Frequency,REF_AREA:Reference area,UNIT_MEASURE:Unit of measure,"
    "TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value"
)


def _zip(dataset: str, header: str, lines: list[str], *, name: str | None = None) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr(name or f"{dataset}_csv_flat.csv", "\r\n".join([header, *lines, ""]))
    return out.getvalue()


def _provenance(content: bytes, dataset: str = BIS_FX_DATASET) -> Provenance:
    return Provenance(
        source=SOURCE,
        dataset=dataset,
        url="https://example.org/x",
        retrieved_at=datetime(2026, 12, 22, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def _fx_line(area: str, month: str, value: str, *, kind: str = "E: End of period") -> str:
    return f"dataflow,M: Monthly,{area},{FX_AREAS[area]},{kind},{month},{value}"


def _fx_lines() -> list[str]:
    lines = [_fx_line(a, m, "2.5") for a in FX_AREAS for m in ("1998-11", "1998-12")]
    return [
        *lines,
        "dataflow,D: Daily,JP: Japan,JPY: Yen,E: End of period,1998-12-31,9",
        _fx_line("JP: Japan", "1998-12", "8", kind="A: Average of observations"),
        "dataflow,M: Monthly,US: United States,USD: Dollar,E: End of period,1998-12,1",
    ]


def _fx(lines: list[str], header: str = FX_HEADER) -> bytes:
    return _zip(BIS_FX_DATASET, header, lines)


def test_the_month_end_rates_of_the_chosen_areas() -> None:
    content = _fx(_fx_lines())
    dataset = parse_bis_fx(content, _provenance(content))
    assert dataset.frequency is Frequency.MONTHLY
    assert dataset.unit is Unit.FX_RATE
    assert list(dataset.data.columns) == [
        "XM", "DE", "IT", "BE", "GBP", "CHF", "JPY", "CAD", "AUD", "SEK", "NOK", "DKK", "NZD",
    ]  # fmt: skip
    assert [f"{d:%Y-%m-%d}" for d in dataset.data.index] == ["1998-11-30", "1998-12-31"]
    assert (dataset.data == 2.5).all(axis=None)  # neither the averages nor the daily rates


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda x: [line.replace("JPY: Yen", "USD: Dollar") for line in x], "not JPY"),
        (lambda x: [*x, _fx_line("JP: Japan", "1998-12", "3")], "1998-12 is there twice"),
        (lambda x: [*x, _fx_line("JP: Japan", "1999-02", "3")], "JPY: no value for 1999-01"),
        (lambda x: [*x, _fx_line("JP: Japan", "1999-01", "0")], "unexpected value '0'"),
        (lambda x: [*x, _fx_line("JP: Japan", "1999-01", "n/a")], "is not a number"),
        (lambda x: [*x, _fx_line("JP: Japan", "1999-01", "3") + ",more"], "a row of 8 fields"),
        (lambda x: [line for line in x if "Sweden" not in line], "no monthly value for SEK"),
        (lambda x: [*x, _fx_line("JP: Japan", "1999-13", "3")], "not a month"),
    ],
)
def test_a_changed_rates_file_is_refused(
    change: Callable[[list[str]], list[str]], message: str
) -> None:
    content = _fx(change(_fx_lines()))
    with pytest.raises(ParseError, match=message):
        parse_bis_fx(content, _provenance(content))


def test_the_archive_and_the_columns_are_checked() -> None:
    def refused(content: bytes, message: str) -> None:
        with pytest.raises(ParseError, match=message):
            parse_bis_fx(content, _provenance(content))

    refused(b"not a zip", "not a valid zip file")
    refused(_zip(BIS_FX_DATASET, FX_HEADER, [], name="other.csv"), "csv only, found")
    refused(_fx(_fx_lines(), FX_HEADER.replace("COLLECTION", "KIND")), "lacks the columns")
    content = _fx(_fx_lines())
    with pytest.raises(ParseError, match="expected provenance bis/WS_XRU"):
        parse_bis_fx(content, _provenance(content, POLICY_RATES_DATASET))


def _policy(lines: list[str]) -> bytes:
    return _zip(POLICY_RATES_DATASET, POLICY_HEADER, lines)


def _policy_lines(unit: str = "368: Per cent per year") -> list[str]:
    areas = ("CA: Canada", "AU: Australia", "SE: Sweden", "NO: Norway")
    lines = [f"D: Daily,{a},2020-01-02,4.25,{unit}" for a in areas]
    return [
        *lines,
        f"D: Daily,SE: Sweden,2020-01-03,NaN,{unit}",
        f"D: Daily,NO: Norway,2020-01-03,-0.5,{unit}",
        f"M: Monthly,NO: Norway,2020-01,9,{unit}",
        f"D: Daily,US: United States,2020-01-02,9,{unit}",
    ]


def test_the_policy_rates_are_daily_decimals() -> None:
    content = _policy(_policy_lines())
    dataset = parse_policy_rates(content, _provenance(content, POLICY_RATES_DATASET))
    assert dataset.unit is Unit.RATE_PER_YEAR
    assert dataset.data.to_numpy()[0] == pytest.approx([0.0425] * 4)
    second = dict(zip(dataset.data.columns, dataset.data.to_numpy()[1], strict=True))
    assert second["NOK"] == pytest.approx(-0.005)  # a policy rate may be negative
    assert [pd.isna(second[c]) for c in ("CAD", "AUD", "SEK")] == [True] * 3


def test_a_changed_policy_file_is_refused() -> None:
    for lines, message in (
        (_policy_lines("370: Index"), "the policy rate is in '370: Index'"),
        (_policy_lines()[1:], "no daily policy rate for CAD"),
        ([*_policy_lines(), "D: Daily,CA: Canada,2020-02-30,1,368: Per cent per year"],
         "not a day"),
    ):  # fmt: skip
        content = _policy(lines)
        with pytest.raises(ParseError, match=message):
            parse_policy_rates(content, _provenance(content, POLICY_RATES_DATASET))


def test_the_consumer_prices_are_the_index_not_the_change() -> None:
    index = '"628: Index, 2010 = 100"'
    areas = ("DE: Germany", "IT: Italy", "XM: Euro area")
    lines = [f"M: Monthly,{a},{index},{m},{v}" for a in areas for m, v in
             (("1995-12", "80"), ("1996-01", "80.4"))]  # fmt: skip
    lines += [
        'M: Monthly,DE: Germany,"771: Year-on-year changes, in per cent",1996-01,1.5',
        f"A: Annual,DE: Germany,{index},1996,81",
    ]
    content = _zip(BIS_CPI_DATASET, CPI_HEADER, lines)
    dataset = parse_bis_cpi(content, _provenance(content, BIS_CPI_DATASET))
    assert list(dataset.data.columns) == ["DE", "IT", "XM"]
    assert dataset.data["DE"].tolist() == [80.0, 80.4]
    other = _zip(BIS_CPI_DATASET, CPI_HEADER, [x.replace("2010 =", "2015 =") for x in lines])
    with pytest.raises(ParseError, match="the index is '628: Index, 2015 = 100'"):
        parse_bis_cpi(other, _provenance(other, BIS_CPI_DATASET))
