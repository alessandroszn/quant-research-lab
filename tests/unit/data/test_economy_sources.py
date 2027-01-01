"""Stress, commodities, the bond premium and the global factors (note 22.22, D): made-up files."""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import UTC, datetime

import openpyxl
import pandas as pd
import pytest

from qrlab.core.calendar import Frequency
from qrlab.data import ecb, ecb_stress, federal_reserve, jkp, world_bank
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Provenance, Unit


def _provenance(content: bytes, source: str, dataset: str) -> Provenance:
    return Provenance(
        source=source,
        dataset=dataset,
        url="https://example.org/file",
        retrieved_at=datetime(2026, 12, 31, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms="example",
    )


# ------------------------------------------------------------------------------ stress
STRESS = [
    "KEY,FREQ,TIME_PERIOD,OBS_VALUE",
    "CISS.D.IT.Z0Z.4F.EC.SS_CIN.IDX,D,2020-03-02,0.25",
    "CISS.D.IT.Z0Z.4F.EC.SS_CIN.IDX,D,2020-03-03,",
    "CISS.D.IT.Z0Z.4F.EC.SS_CIN.IDX,D,2020-03-04,0.75",
    "CISS.D.U2.Z0Z.4F.EC.SS_CIN.IDX,D,2020-03-02,0.5",
    "CISS.D.IT.Z0Z.4F.EC.SOV_CIN.IDX,D,2020-03-02,0.125",
    "CISS.D.U2.Z0Z.4F.EC.SOV_GDPWN.IDX,D,2020-03-02,0.0625",
    "CISS.D.U2.Z0Z.4F.EC.SS_BMN.CON,D,2020-03-02,9",  # another series of the full file
]


def _stress(lines: list[str], name: str = "financial_stress") -> pd.DataFrame:
    content = "\n".join(lines).encode()
    found = ecb_stress.parse_stress(content, _provenance(content, ecb.SOURCE, "ciss"), name)
    assert (found.frequency, found.unit) == (Frequency.DAILY, Unit.RATIO)
    return found.data


def test_stress_has_a_column_for_each_area_and_the_euro_area_is_xm() -> None:
    system = _stress(STRESS)
    assert list(system.columns) == ["IT", "XM"]
    assert system["IT"].dropna().tolist() == [0.25, 0.75]
    assert system["XM"].dropna().tolist() == [0.5]
    bonds = _stress(STRESS, "government_stress")
    assert bonds.iloc[0].to_dict() == {"IT": 0.125, "XM": 0.0625}


def test_stress_refuses_what_it_does_not_know() -> None:
    first = STRESS[1]
    for lines, words in (
        (["KEY,TIME_PERIOD", first], "lacks the columns"),
        ([STRESS[0], first, first], "is there twice"),
        ([STRESS[0], first.replace("0.25", "1.5")], "not between 0 and 1"),
        ([STRESS[0], first.replace("0.25", "x")], "unexpected line"),
        ([STRESS[0], "CISS.D.SS_CIN.IDX,D,2020-03-02,0.5"], "unexpected series"),
        ([STRESS[0], first.replace("2020-03-02", "2020-13-02")], "not a date"),
        ([STRESS[0]], "none of its series"),
    ):
        with pytest.raises(ParseError, match=words):
            _stress(lines)
    with pytest.raises(ParseError, match="unknown indicator"):
        _stress(STRESS, "calm")
    with pytest.raises(ParseError, match="expected provenance"):
        ecb_stress.parse_stress(b"", _provenance(b"", ecb.SOURCE, "eonia"), "financial_stress")


# ------------------------------------------------------------------------------- bonds
PREMIUM = "date,gz_spread,ebp,est_prob\n1973-01-01,1.25,-0.5,0.02\n1973-02-01,1.5,0.25,0.03\n"


def _premium(text: str) -> pd.DataFrame:
    content = text.encode()
    dataset = federal_reserve.BOND_PREMIUM_DATASET
    found = federal_reserve.parse_bond_premium(
        content, _provenance(content, federal_reserve.SOURCE, dataset)
    )
    assert found.unit is Unit.RATE_PER_YEAR
    return found.data


def test_the_bond_premium_is_in_decimals_at_the_month_end() -> None:
    found = _premium(PREMIUM)
    assert found["credit_spread"].tolist() == pytest.approx([0.0125, 0.015])
    assert found["excess_premium"].tolist() == pytest.approx([-0.005, 0.0025])
    assert found.index.tolist() == [pd.Timestamp("1973-01-31"), pd.Timestamp("1973-02-28")]


def test_the_bond_premium_refuses_holes_and_other_files() -> None:
    for text, words in (
        ("day,ebp\n", "lacks the columns"),
        (PREMIUM.replace("1973-02", "1973-03"), "1973-03 comes after 1973-01"),
        (PREMIUM.replace("1973-02-01", "x"), "is not a date"),
        (PREMIUM.replace("1.5,0.25", "1.5,"), "is not a number"),
        (PREMIUM.replace("1.5,0.25", "1.5,NA"), "has no value"),
        (PREMIUM + "1973-03-01,1\n", "2 fields, expected 4"),
        ("date,gz_spread,ebp\n", "has no month"),
    ):
        with pytest.raises(ParseError, match=words):
            _premium(text)
    with pytest.raises(ParseError, match="expected provenance"):
        federal_reserve.parse_bond_premium(b"", _provenance(b"", "federal_reserve", "feds200628"))
    with pytest.raises(ParseError, match="not UTF-8"):
        _ = federal_reserve.parse_bond_premium(
            b"\xff", _provenance(b"\xff", "federal_reserve", "ebp")
        )


# -------------------------------------------------------------------------- commodities
def _workbook(
    months: list[str], *, base: str = "monthly indices based on nominal US dollars, 2010=100, "
    "1960 to present", drop: str = "", value: object = 50.0, tail: list[object] | None = None,
) -> bytes:  # fmt: skip
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = "Monthly Indices"
    sheet.append(["World Bank Commodity Price Data (The Pink Sheet)"])
    sheet.append([base])
    titles = [t for t in world_bank.COMMODITY_INDICES.values() if t != drop]
    # The titles stand on two rows, some with a footnote's mark, as in the real file.
    sheet.append([None, f"{titles[0]} **", *[None] * (len(titles) - 1)])
    sheet.append([None, None, *titles[1:]])
    for number, month in enumerate(months):
        sheet.append([month, *[value if i else 10.0 + number for i in range(len(titles))]])
    if tail is not None:
        sheet.append(tail)
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def _commodities(content: bytes) -> pd.DataFrame:
    dataset = world_bank.COMMODITY_DATASET
    found = world_bank.parse_commodities(content, _provenance(content, "world_bank", dataset))
    assert (found.frequency, found.unit) == (Frequency.MONTHLY, Unit.INDEX_LEVEL)
    return found.data


def test_only_the_world_banks_own_indices_are_read() -> None:
    found = _commodities(_workbook(["1960M01", "1960M02"]))
    assert list(found.columns) == list(world_bank.COMMODITY_INDICES)
    assert found["commodities"].tolist() == [10.0, 11.0]
    assert found["energy"].tolist() == [50.0, 50.0]
    assert found.index.tolist() == [pd.Timestamp("1960-01-31"), pd.Timestamp("1960-02-29")]


def test_a_changed_workbook_is_refused() -> None:
    months = ["1960M01", "1960M02"]
    for content, words in (
        (_workbook(months, base="2020=100"), "no longer says"),
        (_workbook(months, drop="Energy"), "no index called"),
        (_workbook(["1960M01", "1960M03"]), "1960-03 comes after 1960-01"),
        (_workbook(["1960M13"]), "is not a month"),
        (_workbook([]), "no row starts with a month"),
        (_workbook(months, value="..."), "is not an index"),
        (_workbook(months, tail=["a note"]), "unexpected row after 1960-02"),
    ):
        with pytest.raises(ParseError, match=words):
            _commodities(content)
    with pytest.raises(ParseError, match="expected provenance"):
        world_bank.parse_commodities(b"", _provenance(b"", "world_bank", "other"))


# ------------------------------------------------------------------------------ factors
FACTORS = "location,name,freq,weighting,n_factors,date,ret"


def _factors(
    rows: list[str], *, dataset: str = "jkp_ita_themes", header: str = FACTORS, name: str = ""
) -> pd.DataFrame:
    area, what = jkp.JKP_DATASETS[dataset]
    said = "mkt" if what == "market" else "all_themes"
    inside = name or f"[{jkp.JKP_AREAS[area]}]_[{said}]_[monthly]_[vw_cap].csv"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr(inside, "\n".join([header, *rows, ""]))
    content = out.getvalue()
    found = jkp.parse_jkp(content, _provenance(content, jkp.SOURCE, dataset))
    assert (found.unit, found.currency and found.currency.code) == (Unit.RETURN, "USD")
    return found.data


def _themes(when: str, value: float) -> list[str]:
    return [f"ita,{theme},monthly,vw_cap,3,{when},{value}" for theme in jkp.JKP_THEMES]


def test_the_themes_are_sorted_columns_and_a_skipped_month_is_missing() -> None:
    late = [row for row in _themes("1986-02-28", 0.02) if ",value," not in row]
    rows = [*_themes("1986-03-31", 0.03), *_themes("1986-01-31", 0.01), *late]  # not sorted
    found = _factors(rows)
    assert list(found.columns) == list(jkp.JKP_THEMES)
    assert found["momentum"].tolist() == [0.01, 0.02, 0.03]
    assert found["value"].isna().tolist() == [False, True, False]
    market = _factors(["ita,mkt,monthly,vw_cap,1,1986-01-31,-0.05"], dataset="jkp_ita_market")
    assert market.to_dict("list") == {"mkt": [-0.05]}


def test_the_factor_files_are_checked() -> None:
    rows = _themes("1986-01-31", 0.01)
    first = rows[0]
    for changed, words in (
        ([*rows, first], "is there twice"),
        ([*rows, first.replace("ita,", "usa,")], "a row with"),
        ([*rows, first.replace("vw_cap", "ew")], "a row with"),
        ([*rows, first.replace("accruals", "luck")], "unknown factor 'luck'"),
        ([*rows, first.replace("1986-01-31", "1986-02-28").replace("0.01", "x")], "not a number"),
        ([*rows, first.replace("1986-01-31", "1986-02-28").replace("0.01", "-1")], "not a monthly"),
        ([*rows, first.replace("1986-01-31", "1986-13-01")], "not a date"),
        ([*rows, first.replace("1986-01-31", "1986-01-30")], "a month is there twice"),
        ([*rows, f"{first},9"], "another number of fields"),
        (rows[1:], "no value for"),
    ):
        with pytest.raises(ParseError, match=words):
            _factors(changed)
    with pytest.raises(ParseError, match="lacks the columns"):
        _factors(rows, header=FACTORS.replace("ret", "other"))
    with pytest.raises(ParseError, match="the zip must hold"):
        _factors(rows, name="other.csv")
    with pytest.raises(ParseError, match="not a valid zip"):
        jkp.parse_jkp(b"no", _provenance(b"no", jkp.SOURCE, "jkp_ita_themes"))
    with pytest.raises(ParseError, match="no Global Factor Data file"):
        jkp.parse_jkp(b"no", _provenance(b"no", jkp.SOURCE, "jkp_xxx_themes"))
