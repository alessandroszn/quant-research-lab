"""Ken French Data Library parser.

Fixtures are synthetic files that reproduce the *format* of the library (header text, monthly
and annual sections, CRLF or LF line endings, missing-value codes). They contain no real data.

Hand calculations (from the approved design note):

- ``202601,    1.23,   -0.45,    0.10,    0.33`` -> 2026-01-31: 0.0123, -0.0045, 0.0010, 0.0033
- ``-99.99`` and ``-999`` -> NaN
- annual ``2026,   10.00, ...`` -> 2026-12-31: 0.10
- daily international (design note 13.3): ``19900702    ,0.52   ,-0.10    ,0.21    ,0.03``
  -> 1990-07-02: 0.0052, -0.0010, 0.0021, 0.0003
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qrlab.core.calendar import Frequency
from qrlab.core.money import Currency
from qrlab.core.returns import ReturnKind
from qrlab.data.errors import ParseError
from qrlab.data.ken_french import (
    AVERAGE_FIRM_SIZE,
    AVERAGE_MARKET_CAP,
    EQUAL_WEIGHTED_MONTHLY,
    KEN_FRENCH_DATASETS,
    NUMBER_OF_FIRMS,
    SIZE_VALUE_WEIGHTED_MONTHLY,
    VALUE_WEIGHTED_DAILY,
    VALUE_WEIGHTED_MONTHLY,
    VARIANCE_VALUE_WEIGHTED_MONTHLY,
    download_ken_french,
    ken_french_url,
    parse_ken_french,
    parse_ken_french_small,
    parse_ken_french_table,
)
from qrlab.data.provenance import Provenance, Unit
from qrlab.data.store import RawStore

MONTHLY_FF3 = """This file was created using the 202609 CRSP database.
The 1-month TBill rate data until 202405 are from Ibbotson Associates.

,Mkt-RF,SMB,HML,RF
202601,    1.23,   -0.45,    0.10,    0.33
202602,  -99.99,    0.20,   -0.30,    0.30
202603,    0.50,     -999,    0.00,    0.31

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
2025,   10.00,   -1.00,    2.50,    4.00
2026,    5.00,    1.00,   -2.50,    3.50

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""

DAILY_FF3 = """This file was created by using the 202609 CRSP database.

,Mkt-RF,SMB,HML,RF
20260102,    0.09,   -0.23,   -0.28,    0.01
20260105,    0.45,   -0.34,   -0.03,    0.01

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""

MOMENTUM = """This file was created using the 202609 CRSP database.  It
contains a momentum factor.
Missing data are indicated by -99.99 or -999.

,Mom
202601,    2.00
202602,   -1.50

Annual Factors:
January-December
,Mom
2026,    3.00

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""


def _zip(text: str, *, crlf: bool = True, name: str = "file.csv") -> bytes:
    body = text.replace("\n", "\r\n") if crlf else text
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, body.encode("latin-1"))
    return buffer.getvalue()


def _prov(content: bytes, dataset: str = "F-F_Research_Data_Factors") -> Provenance:
    return Provenance(
        source="ken_french",
        dataset=dataset,
        url=ken_french_url(dataset),
        retrieved_at=datetime(2026, 11, 10, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms="test",
    )


def _parse(
    text: str,
    *,
    frequency: Frequency,
    dataset: str = "F-F_Research_Data_Factors",
    crlf: bool = True,
) -> pd.DataFrame:
    content = _zip(text, crlf=crlf)
    return parse_ken_french(content, _prov(content, dataset), frequency=frequency).data


# --------------------------------------------------------------------------- hand examples
def test_monthly_hand_example() -> None:
    data = _parse(MONTHLY_FF3, frequency=Frequency.MONTHLY)
    assert list(data.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert list(data.index) == list(pd.DatetimeIndex(["2026-01-31", "2026-02-28", "2026-03-31"]))
    np.testing.assert_allclose(data.iloc[0].to_numpy(), [0.0123, -0.0045, 0.0010, 0.0033])


def test_missing_value_codes_become_nan() -> None:
    data = _parse(MONTHLY_FF3, frequency=Frequency.MONTHLY)
    assert data.isna().loc["2026-02-28", "Mkt-RF"]
    assert data.isna().loc["2026-03-31", "SMB"]
    assert data.loc["2026-02-28", "SMB"] == pytest.approx(0.0020)


def test_annual_section_is_a_separate_dataset() -> None:
    data = _parse(MONTHLY_FF3, frequency=Frequency.ANNUAL)
    assert list(data.index) == list(pd.DatetimeIndex(["2025-12-31", "2026-12-31"]))
    assert data.loc["2025-12-31", "Mkt-RF"] == pytest.approx(0.10)


def test_daily_dates() -> None:
    data = _parse(DAILY_FF3, frequency=Frequency.DAILY, dataset="F-F_Research_Data_Factors_daily")
    assert list(data.index) == list(pd.DatetimeIndex(["2026-01-02", "2026-01-05"]))
    assert data.iloc[1, 0] == pytest.approx(0.0045)


@pytest.mark.parametrize("crlf", [True, False])
def test_momentum_with_two_line_title_and_either_line_ending(crlf: bool) -> None:
    monthly = _parse(
        MOMENTUM, frequency=Frequency.MONTHLY, dataset="F-F_Momentum_Factor", crlf=crlf
    )
    annual = _parse(MOMENTUM, frequency=Frequency.ANNUAL, dataset="F-F_Momentum_Factor", crlf=crlf)
    assert monthly["Mom"].tolist() == pytest.approx([0.02, -0.015])
    assert annual["Mom"].tolist() == pytest.approx([0.03])


def test_dataset_metadata() -> None:
    content = _zip(MONTHLY_FF3)
    ds = parse_ken_french(content, _prov(content), frequency=Frequency.MONTHLY)
    assert ds.unit is Unit.RETURN
    assert ds.return_kind is ReturnKind.SIMPLE
    assert ds.currency == Currency("USD")
    assert ds.frequency is Frequency.MONTHLY
    assert any("percent" in note for note in ds.notes)
    assert any("excess" in note for note in ds.notes)
    assert "revised" in ds.availability


# --------------------------------------------------------------------------- strictness
def test_unexpected_columns_raise() -> None:
    text = MONTHLY_FF3.replace(",Mkt-RF,SMB,HML,RF", ",Mkt-RF,SMB,HML,XYZ", 1)
    with pytest.raises(ParseError, match="columns"):
        _parse(text, frequency=Frequency.MONTHLY)


def test_wrong_number_of_values_raises() -> None:
    text = MONTHLY_FF3.replace("202601,    1.23,   -0.45,    0.10,    0.33", "202601,    1.23")
    with pytest.raises(ParseError, match="values"):
        _parse(text, frequency=Frequency.MONTHLY)


def test_non_numeric_value_raises() -> None:
    text = MONTHLY_FF3.replace("1.23", "1.2x")
    with pytest.raises(ParseError, match="number"):
        _parse(text, frequency=Frequency.MONTHLY)


def test_unsorted_dates_raise() -> None:
    text = MONTHLY_FF3.replace("202601,", "202612,", 1)
    with pytest.raises(ParseError, match="increasing"):
        _parse(text, frequency=Frequency.MONTHLY)


def test_invalid_month_raises() -> None:
    text = MONTHLY_FF3.replace("202601,", "202613,", 1)
    with pytest.raises(ParseError, match="date"):
        _parse(text, frequency=Frequency.MONTHLY)


def test_mixed_date_lengths_in_a_section_raise() -> None:
    text = MONTHLY_FF3.replace("202602,", "20260215,", 1)
    with pytest.raises(ParseError, match="date"):
        _parse(text, frequency=Frequency.MONTHLY)


def test_missing_requested_section_raises() -> None:
    with pytest.raises(ParseError, match="DAILY"):
        _parse(MONTHLY_FF3, frequency=Frequency.DAILY)


def test_data_row_outside_a_section_raises() -> None:
    text = MONTHLY_FF3.replace("Copyright", "202701,    1.00,    1.00,    1.00,    1.00\nCopyright")
    with pytest.raises(ParseError, match="outside"):
        _parse(text, frequency=Frequency.MONTHLY)


def test_empty_section_raises() -> None:
    text = "header\n\n,Mkt-RF,SMB,HML,RF\n\nCopyright\n"
    with pytest.raises(ParseError, match="no rows"):
        _parse(text, frequency=Frequency.MONTHLY)


def test_zip_must_contain_exactly_one_file() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.csv", "x")
        archive.writestr("b.csv", "y")
    content = buffer.getvalue()
    with pytest.raises(ParseError, match="exactly one"):
        parse_ken_french(content, _prov(content), frequency=Frequency.MONTHLY)


def test_not_a_zip_raises() -> None:
    content = b"not a zip"
    with pytest.raises(ParseError, match="zip"):
        parse_ken_french(content, _prov(content), frequency=Frequency.MONTHLY)


def test_unknown_dataset_raises() -> None:
    with pytest.raises(ParseError, match="unknown"):
        ken_french_url("Not_A_Dataset")


def test_provenance_must_be_ken_french() -> None:
    content = _zip(MONTHLY_FF3)
    other = Provenance(**(_prov(content).__dict__ | {"source": "ecb_exr"}))
    with pytest.raises(ParseError, match="ken_french"):
        parse_ken_french(content, other, frequency=Frequency.MONTHLY)


def test_frequency_must_match_dataset() -> None:
    content = _zip(DAILY_FF3)
    prov = _prov(content, "F-F_Research_Data_Factors_daily")
    with pytest.raises(ParseError, match="daily"):
        parse_ken_french(content, prov, frequency=Frequency.MONTHLY)


# --------------------------------------------------------------------------- catalogue and download
def test_catalogue_and_urls() -> None:
    assert set(KEN_FRENCH_DATASETS) == {
        "F-F_Research_Data_Factors",
        "F-F_Research_Data_Factors_daily",
        "F-F_Research_Data_5_Factors_2x3",
        "F-F_Research_Data_5_Factors_2x3_daily",
        "F-F_Momentum_Factor",
        "F-F_Momentum_Factor_daily",
        "Developed_3_Factors",
        "Developed_5_Factors",
        "Developed_Mom_Factor",
        "Europe_3_Factors",
        "Europe_5_Factors",
        "Europe_Mom_Factor",
        "Emerging_5_Factors",
        "Developed_3_Factors_Daily",
        "Developed_5_Factors_Daily",
        "Developed_Mom_Factor_Daily",
        "Europe_3_Factors_Daily",
        "Europe_5_Factors_Daily",
        "Europe_Mom_Factor_Daily",
        "10_Industry_Portfolios",
        "10_Industry_Portfolios_daily",
        "49_Industry_Portfolios",
        "25_Portfolios_5x5",
        "25_Portfolios_5x5_Daily",
        "Japan_3_Factors",
        "Asia_Pacific_ex_Japan_3_Factors",
        "North_America_3_Factors",
        "Developed_ex_US_3_Factors",
        "6_Portfolios_2x3",
        "Portfolios_Formed_on_ME",
        "6_Portfolios_ME_OP_2x3",
        "6_Portfolios_ME_Prior_12_2",
        "Portfolios_Formed_on_VAR",
        "Portfolios_Formed_on_D-P",
        *(
            f"{region}_6_Portfolios_{sort}"
            for region in ("Developed", "Europe", "Emerging_Markets")
            for sort in ("ME_BE-ME", "ME_OP", "ME_Prior_12_2")
        ),
    }
    assert ken_french_url("F-F_Momentum_Factor") == (
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip"
    )


def test_download_stores_raw_zip_with_provenance(tmp_path: Path) -> None:
    content = _zip(MONTHLY_FF3)

    class Fake:
        def fetch(self, url: str) -> bytes:
            assert url == ken_french_url("F-F_Research_Data_Factors")
            return content

    stored = download_ken_french(
        Fake(),
        RawStore(tmp_path),
        "F-F_Research_Data_Factors",
        now=lambda: datetime(2026, 11, 10, tzinfo=UTC),
    )
    assert stored.path.read_bytes() == content
    assert stored.provenance.source == "ken_french"
    assert "Kenneth R. French" in stored.provenance.terms


def test_two_sections_of_the_same_frequency_raise() -> None:
    text = MONTHLY_FF3.replace(
        "Copyright", ",Mkt-RF,SMB,HML,RF\n202701,    1.00,    1.00,    1.00,    1.00\n\nCopyright"
    )
    with pytest.raises(ParseError, match="found 2"):
        _parse(text, frequency=Frequency.MONTHLY)


def test_international_momentum_file_uses_wml() -> None:
    text = MOMENTUM.replace(",Mom", ",WML")
    data = _parse(text, frequency=Frequency.MONTHLY, dataset="Europe_Mom_Factor")
    assert list(data.columns) == ["WML"]
    assert data["WML"].tolist() == pytest.approx([0.02, -0.015])
    with pytest.raises(ParseError, match="columns"):
        _parse(MOMENTUM, frequency=Frequency.MONTHLY, dataset="Europe_Mom_Factor")


def test_international_daily_frequency_is_not_offered() -> None:
    content = _zip(MONTHLY_FF3)
    with pytest.raises(ParseError, match="not DAILY"):
        parse_ken_french(content, _prov(content, "Developed_3_Factors"), frequency=Frequency.DAILY)


# --------------------------------------------------------------------------- portfolio files
_IND = ",NoDur,Durbl,Manuf,Enrgy,HiTec,Telcm,Shops,Hlth ,Utils,Other"
INDUSTRY_MONTHLY = f"""  This file was created by CMPT_IND_RETS using the 202609 CRSP database.
  It contains value- and equal-weighted returns for 10 industry portfolios.
  Missing data are indicated by -99.99 or -999.

  Average Value Weighted Returns -- Monthly
{_IND}
202601,   1.00,   2.00,   3.00,   4.00,   5.00,   6.00,   7.00,   8.00,   9.00,  10.00
202602,  -1.00,  -99.99,  0.50,   0.50,   0.50,   0.50,   0.50,   0.50,   0.50,   0.50

  Average Equal Weighted Returns -- Monthly
{_IND}
202601,   0.10,   0.20,   0.30,   0.40,   0.50,   0.60,   0.70,   0.80,   0.90,   1.00
202602,   0.10,   0.20,   0.30,   0.40,   0.50,   0.60,   0.70,   0.80,   0.90,   1.00

  Average Value Weighted Returns -- Annual
{_IND}
2026,   1.00,   2.00,   3.00,   4.00,   5.00,   6.00,   7.00,   8.00,   9.00,  10.00

  Number of Firms in Portfolios
{_IND}
202601,    10,     20,     30,     40,     50,     60,     70,     80,     90,    100
202602,    11,     20,     30,     40,     50,     60,     70,     80,     90,    100

  Average Firm Size
{_IND}
202601,   5.00,   1.00,   1.00,   1.00,   1.00,   1.00,   1.00,   1.00,   1.00,   1.00
202602,   6.00,  -99.99,  1.00,   1.00,   1.00,   1.00,   1.00,   1.00,   1.00,   1.00
"""

INDUSTRY_DAILY = f"""  This file was created by CMPT_IND_RETS using the 202609 CRSP database.

  Average Value Weighted Returns -- Daily
{_IND}
20260102,   0.10,   0.20,   0.30,   0.40,   0.50,   0.60,   0.70,   0.80,   0.90,   1.00

  Average Equal Weighted Returns -- Daily
{_IND}
20260102,   0.01,   0.02,   0.03,   0.04,   0.05,   0.06,   0.07,   0.08,   0.09,   0.10
"""


def _portfolio(text: str, dataset: str) -> tuple[bytes, Provenance]:
    content = _zip(text)
    return content, _prov(content, dataset)


def test_portfolio_sections_are_selected_by_title() -> None:
    content, prov = _portfolio(INDUSTRY_MONTHLY, "10_Industry_Portfolios")
    vw = parse_ken_french(
        content, prov, frequency=Frequency.MONTHLY, section=VALUE_WEIGHTED_MONTHLY
    )
    ew = parse_ken_french(
        content, prov, frequency=Frequency.MONTHLY, section=EQUAL_WEIGHTED_MONTHLY
    )
    assert list(vw.data.columns)[7] == "Hlth"
    assert vw.data.iloc[0].tolist() == pytest.approx([0.01 * k for k in range(1, 11)])
    assert vw.data.isna().loc["2026-02-28", "Durbl"]
    assert ew.data.iloc[0, 0] == pytest.approx(0.001)
    assert any("Average Value Weighted" in note for note in vw.notes)


def test_firm_tables_keep_published_units() -> None:
    content, prov = _portfolio(INDUSTRY_MONTHLY, "10_Industry_Portfolios")
    firms = parse_ken_french_table(
        content, prov, frequency=Frequency.MONTHLY, section=NUMBER_OF_FIRMS
    )
    size = parse_ken_french_table(
        content, prov, frequency=Frequency.MONTHLY, section=AVERAGE_FIRM_SIZE
    )
    assert firms.loc["2026-02-28", "NoDur"] == 11.0
    assert size.loc["2026-01-31", "NoDur"] == 5.0
    assert size.isna().loc["2026-02-28", "Durbl"]


def test_daily_portfolio_file() -> None:
    content, prov = _portfolio(INDUSTRY_DAILY, "10_Industry_Portfolios_daily")
    data = parse_ken_french(
        content, prov, frequency=Frequency.DAILY, section=VALUE_WEIGHTED_DAILY
    ).data
    assert data.index[0] == pd.Timestamp("2026-01-02")
    assert data.iloc[0, -1] == pytest.approx(0.01)


def test_size_bm_columns() -> None:
    names = KEN_FRENCH_DATASETS["25_Portfolios_5x5"].columns
    assert names[:6] == ("SMALL LoBM", "ME1 BM2", "ME1 BM3", "ME1 BM4", "SMALL HiBM", "ME2 BM1")
    assert names[-5:] == ("BIG LoBM", "ME5 BM2", "ME5 BM3", "ME5 BM4", "BIG HiBM")
    assert len(set(names)) == 25


def test_titled_section_errors() -> None:
    content, prov = _portfolio(INDUSTRY_MONTHLY, "10_Industry_Portfolios")
    with pytest.raises(ParseError, match="section must be one of"):
        parse_ken_french(content, prov, frequency=Frequency.MONTHLY)
    with pytest.raises(ParseError, match="section must be one of"):
        parse_ken_french(content, prov, frequency=Frequency.MONTHLY, section=NUMBER_OF_FIRMS)
    with pytest.raises(ParseError, match="table section must be one of"):
        parse_ken_french_table(
            content, prov, frequency=Frequency.MONTHLY, section=VALUE_WEIGHTED_MONTHLY
        )
    missing = INDUSTRY_MONTHLY.replace("Average Equal Weighted Returns -- Monthly", "Other title")
    content, prov = _portfolio(missing, "10_Industry_Portfolios")
    with pytest.raises(ParseError, match="titled 'Average Equal Weighted Returns -- Monthly'"):
        parse_ken_french(content, prov, frequency=Frequency.MONTHLY, section=EQUAL_WEIGHTED_MONTHLY)
    ff3 = _zip(MONTHLY_FF3)
    with pytest.raises(ParseError, match="no titled sections"):
        parse_ken_french(
            ff3, _prov(ff3), frequency=Frequency.MONTHLY, section=VALUE_WEIGHTED_MONTHLY
        )


def test_duplicate_titles_raise() -> None:
    doubled = INDUSTRY_MONTHLY.replace(
        "Average Equal Weighted Returns -- Monthly", "Average Value Weighted Returns -- Monthly"
    )
    content, prov = _portfolio(doubled, "10_Industry_Portfolios")
    with pytest.raises(ParseError, match="found 2"):
        parse_ken_french(content, prov, frequency=Frequency.MONTHLY, section=VALUE_WEIGHTED_MONTHLY)


def test_size_bm_file_names_its_size_section_average_market_cap() -> None:
    # Regression (real 2026-11 files): the 25 size/BM monthly file calls the size section
    # "Average Market Cap", not "Average Firm Size" as in the industry files.
    columns = ",".join(KEN_FRENCH_DATASETS["25_Portfolios_5x5"].columns)
    row = ",".join(["   1.00"] * 25)
    titles = [
        "Average Value Weighted Returns -- Monthly",
        "Average Market Cap",
        "Where Mth is a month from June of t to June of t+1",
        "Where Mth is a month from June of t to June of t+1",
    ]
    blocks = ["This file was created using the 202609 CRSP database."]
    blocks += [f"  {title}\n,{columns}\n202601,{row}" for title in titles]
    text = "\n\n".join(blocks) + "\n"
    content, prov = _portfolio(text, "25_Portfolios_5x5")
    caps = parse_ken_french_table(
        content, prov, frequency=Frequency.MONTHLY, section=AVERAGE_MARKET_CAP
    )
    assert caps.iloc[0, 0] == 1.0
    with pytest.raises(ParseError, match="table section must be one of"):
        parse_ken_french_table(
            content, prov, frequency=Frequency.MONTHLY, section=AVERAGE_FIRM_SIZE
        )


EMERGING = """This file was created using the 202609 Bloomberg database.

Missing data are indicated by -99.99.



,Mkt-RF,SMB,HML,RMW,CMA,RF
198907    ,0.60   ,-0.39   ,15.53  ,-99.99  ,-99.99    ,0.70
198908    ,1.63    ,8.78   ,-3.73  ,-99.99  ,-99.99    ,0.74

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RMW,CMA,RF
1990    ,-10.00 ,1.00 ,2.00 ,-99.99 ,-99.99 ,7.00
"""


def test_emerging_markets_parse_with_missing_early_columns() -> None:
    """The real file's layout (design note 14.1): RMW and CMA start later than Mkt-RF."""
    content = _zip(EMERGING)
    ds = parse_ken_french(
        content, _prov(content, "Emerging_5_Factors"), frequency=Frequency.MONTHLY
    )
    data = ds.data
    assert list(data.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    assert list(data.index) == list(pd.DatetimeIndex(["1989-07-31", "1989-08-31"]))
    assert data["Mkt-RF"].tolist() == pytest.approx([0.0060, 0.0163])
    assert data["RF"].tolist() == pytest.approx([0.0070, 0.0074])
    assert data["RMW"].isna().all()  # -99.99 is missing, never a return


# --------------------------------------------------------------------- daily international (13.3)
DAILY_DEVELOPED = """This file was created using the 202610 Bloomberg database.

Missing data are indicated by -99.99.



,Mkt-RF,SMB,HML,RF
19900702    ,0.52   ,-0.10    ,0.21    ,0.03
19900703   ,-1.25    ,0.40  ,-99.99    ,0.03
19900704    ,0.00    ,0.05    ,0.10    ,0.03
"""

DAILY_WML = """This file was created using the 202610 Bloomberg database.

Missing data are indicated by -99.99.



,WML
19901101    ,0.83
19901102   ,-0.41
"""

DAILY_INTERNATIONAL = (
    "Developed_3_Factors_Daily",
    "Developed_5_Factors_Daily",
    "Developed_Mom_Factor_Daily",
    "Europe_3_Factors_Daily",
    "Europe_5_Factors_Daily",
    "Europe_Mom_Factor_Daily",
)


def test_daily_international_hand_example() -> None:
    """Design note 13.3, step 13.3a: the hand-calculated table."""
    content = _zip(DAILY_DEVELOPED, name="Developed_3_Factors_Daily.csv")
    ds = parse_ken_french(
        content, _prov(content, "Developed_3_Factors_Daily"), frequency=Frequency.DAILY
    )
    data = ds.data
    assert list(data.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert list(data.index) == list(pd.DatetimeIndex(["1990-07-02", "1990-07-03", "1990-07-04"]))
    np.testing.assert_allclose(data.iloc[0].to_numpy(), [0.0052, -0.0010, 0.0021, 0.0003])
    np.testing.assert_allclose(data.iloc[2].to_numpy(), [0.0, 0.0005, 0.0010, 0.0003])
    assert data.loc["1990-07-03", "Mkt-RF"] == pytest.approx(-0.0125)
    assert data["HML"].isna().tolist() == [False, True, False]  # -99.99 is missing, not filled
    assert ds.frequency is Frequency.DAILY
    assert ds.currency == Currency("USD")
    assert ds.return_kind is ReturnKind.SIMPLE


def test_daily_international_notes_name_the_weekday_calendar() -> None:
    """13.3a's check on the real files: a row for every weekday, holidays included."""
    content = _zip(DAILY_DEVELOPED)
    notes = parse_ken_french(
        content, _prov(content, "Europe_3_Factors_Daily"), frequency=Frequency.DAILY
    ).notes
    assert any("every weekday" in note for note in notes)
    us = _zip(DAILY_FF3)
    us_notes = parse_ken_french(
        us, _prov(us, "F-F_Research_Data_Factors_daily"), frequency=Frequency.DAILY
    ).notes
    assert not any("every weekday" in note for note in us_notes)


def test_daily_international_momentum_keeps_wml() -> None:
    content = _zip(DAILY_WML, name="Europe_MOM_Factor_Daily.csv")
    ds = parse_ken_french(
        content, _prov(content, "Europe_Mom_Factor_Daily"), frequency=Frequency.DAILY
    )
    assert list(ds.data.columns) == ["WML"]
    assert ds.data["WML"].tolist() == pytest.approx([0.0083, -0.0041])
    assert any("long-short" in note for note in ds.notes)
    with pytest.raises(ParseError, match="columns"):
        _parse(
            DAILY_WML.replace(",WML", ",Mom"),
            frequency=Frequency.DAILY,
            dataset="Developed_Mom_Factor_Daily",
        )


def test_daily_international_five_factors() -> None:
    text = DAILY_DEVELOPED.replace(",Mkt-RF,SMB,HML,RF", ",Mkt-RF,SMB,HML,RMW,CMA,RF").replace(
        "    ,0.03\n", "    ,0.11   ,-0.07    ,0.03\n"
    )
    data = _parse(text, frequency=Frequency.DAILY, dataset="Europe_5_Factors_Daily")
    assert list(data.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    np.testing.assert_allclose(data["RMW"].to_numpy(), [0.0011] * 3)
    np.testing.assert_allclose(data["CMA"].to_numpy(), [-0.0007] * 3)
    with pytest.raises(ParseError, match="columns"):
        _parse(DAILY_DEVELOPED, frequency=Frequency.DAILY, dataset="Europe_5_Factors_Daily")


@pytest.mark.parametrize("dataset", DAILY_INTERNATIONAL)
def test_daily_international_offer_daily_only(dataset: str) -> None:
    assert KEN_FRENCH_DATASETS[dataset].frequencies == frozenset({Frequency.DAILY})
    content = _zip(DAILY_DEVELOPED)
    with pytest.raises(ParseError, match="not MONTHLY"):
        parse_ken_french(content, _prov(content, dataset), frequency=Frequency.MONTHLY)
    assert ken_french_url(dataset) == (
        f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{dataset}_CSV.zip"
    )


def test_daily_international_with_monthly_dates_has_no_daily_section() -> None:
    text = DAILY_DEVELOPED.replace("19900702", "199007").replace("19900703", "199008")
    text = text.replace("19900704", "199009")
    with pytest.raises(ParseError, match="found 0"):
        _parse(text, frequency=Frequency.DAILY, dataset="Developed_3_Factors_Daily")


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ("19900703", "19900230", "invalid DAILY date"),  # 30 February
        ("19900704", "19900701", "not increasing"),
        ("19900703", "19900702", "not increasing"),  # duplicated day
    ],
)
def test_daily_international_bad_dates_raise(old: str, new: str, match: str) -> None:
    with pytest.raises(ParseError, match=match):
        _parse(
            DAILY_DEVELOPED.replace(old, new),
            frequency=Frequency.DAILY,
            dataset="Europe_3_Factors_Daily",
        )


# --------------------------------------------------------------------------- note 22.1
def _titled(titles: list[str], columns: str, rows: list[str]) -> str:
    """Sections with the same columns; the numbers of the k-th section start with k."""
    blocks = ["This file was created using the 202610 CRSP database."]
    for k, title in enumerate(titles, start=1):
        blocks.append("\n".join([f"  {title}", columns, *(r.replace("k", str(k)) for r in rows)]))
    return "\n\n\n".join(blocks) + "\n"


def test_the_six_size_and_value_portfolios_by_hand() -> None:
    # The real file (read 2026-12-16) gives four decimals and repeats titles of other sections.
    text = _titled(
        [
            "Average Value Weighted Returns -- Monthly",
            "Average Equal Weighted Returns -- Monthly",
            "Average Market Cap",
            "Where Mth is a month from June of t to June of t+1",
            "Where Mth is a month from June of t to June of t+1",
        ],
        ",SMALL LoBM,ME1 BM2,SMALL HiBM,BIG LoBM,ME2 BM2,BIG HiBM",
        ["202610,   k.1103,   k.0192,   k.6094,  -k.6848,   k.1933,   k.3727"],
    )
    content, prov = _portfolio(text, "6_Portfolios_2x3")
    data = parse_ken_french(
        content, prov, frequency=Frequency.MONTHLY, section=VALUE_WEIGHTED_MONTHLY
    ).data
    assert data.index.tolist() == [pd.Timestamp("2026-10-31")]
    assert data.iloc[0].tolist() == pytest.approx(
        [0.011103, 0.010192, 0.016094, -0.016848, 0.011933, 0.013727]
    )
    caps = parse_ken_french_table(
        content, prov, frequency=Frequency.MONTHLY, section=AVERAGE_MARKET_CAP
    )
    assert caps.iloc[0, 0] == pytest.approx(3.1103)  # as published, not a percentage


def test_the_size_file_has_its_own_title() -> None:
    # The real file says "Value Weight", not "Value Weighted", and only in this section.
    assert SIZE_VALUE_WEIGHTED_MONTHLY == "Average Value Weight Returns -- Monthly"
    columns = (
        ",<= 0,Lo 30,Med 40,Hi 30,Lo 20,Qnt 2,Qnt 3,Qnt 4,Hi 20,"
        "Lo 10,2-Dec,3-Dec,4-Dec,5-Dec,6-Dec,7-Dec,8-Dec,9-Dec,Hi 10"
    )
    text = _titled(
        [
            "Average Value Weight Returns -- Monthly",
            "Average Equal Weighted Returns -- Monthly",
            "Number of Firms in Portfolios",
            "Average Firm Size",
        ],
        columns,
        [
            "202609,  -99.99,   -k.19" + ",    0.50" * 17,
            "202610,  -99.99,    k.25" + ",    0.50" * 17,
        ],
    )
    content, prov = _portfolio(text, "Portfolios_Formed_on_ME")
    data = parse_ken_french(
        content, prov, frequency=Frequency.MONTHLY, section=SIZE_VALUE_WEIGHTED_MONTHLY
    ).data
    assert data["Lo 30"].tolist() == pytest.approx([-0.0119, 0.0125])
    assert data["<= 0"].isna().all()
    with pytest.raises(ParseError, match="section must be one of"):
        parse_ken_french(content, prov, frequency=Frequency.MONTHLY, section=VALUE_WEIGHTED_MONTHLY)


@pytest.mark.parametrize(
    "dataset",
    [
        "Japan_3_Factors",
        "Asia_Pacific_ex_Japan_3_Factors",
        "North_America_3_Factors",
        "Developed_ex_US_3_Factors",
    ],
)
def test_the_regional_files_by_hand(dataset: str) -> None:
    text = (
        "This file was created using the 202610 Bloomberg database.\n\n"
        "Missing data are indicated by -99.99.\n\n\n\n,Mkt-RF,SMB,HML,RF\n"
        "199007    ,0.10    ,6.00    ,3.63    ,0.68\n199008  ,-11.20    ,1.00    ,0.20    ,0.66\n"
        "\n\n\n"
        " Annual Factors: January-December\n,Mkt-RF,SMB,HML,RF\n"
        "1991    ,0.98    ,0.50    ,3.94    ,5.60\n"
    )
    data = _parse(text, frequency=Frequency.MONTHLY, dataset=dataset)
    assert data["Mkt-RF"].tolist() == pytest.approx([0.0010, -0.1120])
    assert data["RF"].tolist() == pytest.approx([0.0068, 0.0066])


INDUSTRIES_49 = KEN_FRENCH_DATASETS["49_Industry_Portfolios"].columns


def _industries_49() -> str:
    header = "," + ",".join(f"{name:5s}" for name in INDUSTRIES_49)
    early = ", ".join(["-99.99" if i in (2, 10) else "1.00" for i in range(49)])
    later = ", ".join(["2.00"] * 49)
    firms_early = ", ".join(["0" if i in (2, 10) else "5" for i in range(49)])
    size_early = ", ".join(["-99.99" if i in (2, 10) else "10.00" for i in range(49)])
    sections = [
        ("Average Value Weighted Returns -- Monthly", [f"192607, {early}", f"192608, {later}"]),
        ("Average Equal Weighted Returns -- Monthly", [f"192607, {early}", f"192608, {later}"]),
        ("Number of Firms in Portfolios", [f"192607, {firms_early}", f"192608, {firms_early}"]),
        ("Average Firm Size", [f"192607, {size_early}", f"192608, {size_early}"]),
    ]
    parts = ["  Missing data are indicated by -99.99 or -999."]
    for title, rows in sections:
        parts.append("\n".join([f"  {title}", header, *rows]))
    return "\n\n".join(parts) + "\n\n"


def test_the_49_industries_with_their_missing_early_years() -> None:
    """Design note 19.3: an unbalanced panel, -99.99 where an industry has no firms."""
    content, prov = _portfolio(_industries_49(), "49_Industry_Portfolios")
    vw = parse_ken_french(
        content, prov, frequency=Frequency.MONTHLY, section=VALUE_WEIGHTED_MONTHLY
    ).data
    assert len(INDUSTRIES_49) == 49
    assert list(vw.columns) == list(INDUSTRIES_49)
    assert vw.columns[2] == "Soda"
    assert vw.isna().loc["1926-07-31"].sum() == 2
    assert vw.loc["1926-08-31"].to_numpy() == pytest.approx(np.full(49, 0.02))
    size = parse_ken_french_table(
        content, prov, frequency=Frequency.MONTHLY, section=AVERAGE_FIRM_SIZE
    )
    assert size.isna().loc["1926-07-31", "Hlth"]
    assert size.loc["1926-07-31", "Agric"] == 10.0


# --------------------------------------------------------------------------- note 22.16
def test_small_companies_together_by_hand() -> None:
    """100 firms of 50 at 1 %, 200 of 40 at 2 % and 150 of 20 at 3 %.

    (5,000 * 1 + 8,000 * 2 + 3,000 * 3) / 16,000 = 1.875 %. A portfolio without firms counts
    nothing, (5,000 * 1 + 8,000 * 2) / 13,000 = 1.61538 %; one with firms and no return leaves
    the month missing.
    """
    columns = ",SMALL LoBM,ME1 BM2,SMALL HiBM,BIG LoBM,ME2 BM2,BIG HiBM"
    tables = {
        "Average Value Weighted Returns -- Monthly": (
            "1.00,2.00,3.00,9,9,9", "1.00,2.00,-99.99,9,9,9", "1.00,-99.99,3.00,9,9,9",
        ),
        "Average Equal Weighted Returns -- Monthly": ("7,7,7,7,7,7",) * 3,
        "Number of Firms in Portfolios": (
            "100,200,150,9,9,9", "100,200,0,9,9,9", "100,200,150,9,9,9",
        ),
        "Average Firm Size": ("50,40,20,900,900,900",) * 3,
    }  # fmt: skip
    text = "\n\n\n".join(
        "\n".join(
            [f"  {title}", columns]
            + [f"{month},{row}" for month, row in zip((199007, 199008, 199009), rows, strict=True)]
        )
        for title, rows in tables.items()
    )
    content, prov = _portfolio(
        "Bloomberg database.\n\n\n" + text + "\n", "Europe_6_Portfolios_ME_BE-ME"
    )
    dataset = parse_ken_french_small(content, prov)
    small = dataset.data["SMALL"]
    assert small.iloc[0] == pytest.approx(0.01875)
    assert small.iloc[1] == pytest.approx(0.0161538462)
    assert pd.isna(small.iloc[2])
    assert dataset.data["BIG HiBM"].tolist() == pytest.approx([0.09] * 3)  # the rest as published
    assert any("SMALL is computed here" in note for note in dataset.notes)


def test_a_blank_line_under_the_header_of_the_variance_file() -> None:
    """The real file has one under its first header, and only there."""
    columns = "," + ",".join(KEN_FRENCH_DATASETS["Portfolios_Formed_on_VAR"].columns)
    row = "196307,   k.10" + ", 0.50" * 14
    text = _titled(
        [
            "Value Weighted Returns -- Monthly",
            "Equal Weighted Returns -- Monthly",
            "Number of Firms in Portfolios",
            "Average Firm Size",
        ],
        columns,
        [row],
    ).replace(f"{columns}\n", f"{columns}\n\n", 1)
    content, prov = _portfolio(text, "Portfolios_Formed_on_VAR")
    data = parse_ken_french(
        content, prov, frequency=Frequency.MONTHLY, section=VARIANCE_VALUE_WEIGHTED_MONTHLY
    ).data
    assert data["Lo 20"].tolist() == pytest.approx([0.0110])
