"""The three yield sources of design note 22.4, on synthetic files in their real layout.

NBB (Belgium), Ministry of Finance (Japan) and Banco de España (Spain), read 2026-12-19.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from qrlab.data import bde, mof_japan, nbb
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore

NOW = datetime(2026, 12, 19, tzinfo=UTC)


def _provenance(content: bytes, source: str, dataset: str) -> Provenance:
    return Provenance(
        source=source,
        dataset=dataset,
        url="https://example.org/x.csv",
        retrieved_at=NOW,
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms="t",
    )


class _Fake:
    def __init__(self, url: str, content: bytes) -> None:
        self.url, self.content = url, content

    def fetch(self, url: str) -> bytes:
        assert url == self.url
        return self.content


# --- National Bank of Belgium -------------------------------------------------------------------

NBB_HEAD = "DATAFLOW,FREQ,IROLOBE2_MATUR,IROLOBE2_TYPE,TIME_PERIOD,OBS_VALUE,OBS_STATUS,DECIMALS"


def _nbb(*rows: str) -> bytes:
    lines = [NBB_HEAD, *(f"BE2:DF_IROLOBE2(1.0),D,{r},2" for r in rows), ""]
    return "\r\n".join(lines).encode()


def _read_nbb(content: bytes) -> pd.DataFrame:
    return nbb.parse_olo_curve(
        content, _provenance(content, nbb.SOURCE, nbb.OLO_CURVE_DATASET)
    ).data


def _parse_nbb(*rows: str) -> pd.DataFrame:
    return _read_nbb(_nbb(*rows))


def test_nbb_reads_percent_as_decimals_by_maturity() -> None:
    frame = _parse_nbb(
        "10Y,F,2026-12-18,4.21,A", "1Y,F,2026-12-18,3.17,A", "1Y,F,2026-12-17,-0.25,A"
    )
    assert list(frame.columns) == [f"Y{m:02d}" for m in range(1, 31)]
    assert frame.loc["2026-12-18", "Y01"] == pytest.approx(0.0317)
    assert frame.loc["2026-12-18", "Y10"] == pytest.approx(0.0421)
    assert frame.loc["2026-12-17", "Y01"] == pytest.approx(-0.0025)  # negative yields stay
    assert frame.loc[["2026-12-17"], "Y10"].isna().all()
    assert list(frame.index) == [pd.Timestamp("2026-12-17"), pd.Timestamp("2026-12-18")]


def test_nbb_status_n_and_l_are_missing_values() -> None:
    frame = _parse_nbb("28Y,F,2003-01-22,0.0,N", "1Y,F,2003-01-22,4.5,A", "1Y,F,1998-08-17,,L")
    assert frame.loc[["2003-01-22"], "Y28"].isna().all()
    assert pd.Timestamp("1998-08-17") not in frame.index  # a day with no value at all


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("10Y,A,2026-12-18,4.21,A", "reference rate"),
        ("31Y,F,2026-12-18,4.21,A", "maturity"),
        ("10Y,F,2026-12-18,4.21,E", "status"),
        ("10Y,F,2026-12-18,x,A", "not a number"),
    ],
)
def test_nbb_refuses_unexpected_rows(row: str, message: str) -> None:
    with pytest.raises(ParseError, match=message):
        _parse_nbb(row)


def test_nbb_refuses_a_repeated_day_and_maturity_and_another_layout() -> None:
    with pytest.raises(ParseError, match="twice"):
        _parse_nbb("10Y,F,2026-12-18,4.21,A", "10Y,F,2026-12-18,4.22,A")
    with pytest.raises(ParseError, match="columns"):
        _read_nbb(b"DATE,VALUE\r\n2026-12-18,4.2\r\n")


def test_nbb_download_stores_the_file_with_its_terms(tmp_path: Path) -> None:
    content = _nbb("10Y,F,2026-12-18,4.21,A")
    stored = nbb.download_olo_curve(
        _Fake(nbb.OLO_CURVE_URL, content), RawStore(tmp_path), now=lambda: NOW
    )
    assert stored.path.parent == tmp_path / "raw" / nbb.SOURCE / nbb.OLO_CURVE_DATASET
    assert stored.provenance.terms == nbb.TERMS
    assert "D.1Y+2Y+" in nbb.OLO_CURVE_URL
    assert "+30Y.F?" in nbb.OLO_CURVE_URL


# --- Ministry of Finance Japan -------------------------------------------------------------------

JGB_HEADER = "Date,1Y,2Y,3Y,4Y,5Y,6Y,7Y,8Y,9Y,10Y,15Y,20Y,25Y,30Y,40Y"


def _jgb(title: str, *rows: str, note: bool = False) -> bytes:
    lines = [f"{title},,,,,,,,,,,,,,,(Unit : %)", JGB_HEADER, *rows]
    text = "\r\n".join(lines) + "\r\n"
    content = text.encode("ascii")
    if note:  # the current month's file ends with a note in Shift-JIS
        content += '"\u203b If you cannot download the latest csv data.",,,,,,,,,,,,,,,\n'.encode(
            "cp932"
        )
    return content


def _parse_jgb(content: bytes, dataset: str = mof_japan.JGB_HISTORY_DATASET) -> pd.DataFrame:
    return mof_japan.parse_jgb_curve(content, _provenance(content, mof_japan.SOURCE, dataset)).data


def test_jgb_reads_the_history_with_dashes_as_missing() -> None:
    frame = _parse_jgb(
        _jgb(
            "Interest Rate",
            "1974/9/24,10.327,9.362,8.83,8.515,8.348,8.29,8.24,8.121,8.127,-,-,-,-,-,-",
            "2016/7/27,-0.268,-0.297,-0.309,-0.317,-0.32,-0.33,-0.33,-0.315,-0.296,-0.231,"
            "-0.028,0.15,0.236,0.268,0.315",
        )
    )
    assert frame.loc["1974-09-24", "Y01"] == pytest.approx(0.10327)
    assert frame.loc[["1974-09-24"], "Y10"].isna().all()
    assert frame.loc["2016-07-27", "Y02"] == pytest.approx(-0.00297)
    assert frame.loc["2016-07-27", "Y40"] == pytest.approx(0.00315)
    assert list(frame.columns)[-5:] == ["Y15", "Y20", "Y25", "Y30", "Y40"]


def test_jgb_current_month_skips_its_note_and_continues_the_history() -> None:
    row = ",".join(["1.7"] * 15)
    history = _parse_jgb(_jgb("Interest Rate", f"2026/11/30,{row}"))
    current = _parse_jgb(
        _jgb("Interest Rate (December 2026)", f"2026/11/30,{row}", f"2026/12/1,{row}", note=True),
        mof_japan.JGB_CURRENT_DATASET,
    )
    both = mof_japan.combine_jgb_curves(history, current)
    assert list(both.index) == [pd.Timestamp("2026-11-30"), pd.Timestamp("2026-12-01")]
    other = current.copy()
    other.loc["2026-11-30", "Y10"] = 0.02
    with pytest.raises(ParseError, match="2026-11-30"):
        mof_japan.combine_jgb_curves(history, other)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"Rates,,\r\nDate,1Y\r\n", "interest-rate file"),
        (_jgb("Interest Rate").replace(b"40Y", b"50Y"), "columns"),
        (_jgb("Interest Rate", "2026/13/1," + ",".join(["1"] * 15)), "not a day"),
        (
            _jgb(
                "Interest Rate",
                "2026/12/2," + ",".join(["1"] * 15),
                "2026/12/1," + ",".join(["1"] * 15),
            ),
            "after",
        ),
        (_jgb("Interest Rate", "2026/12/1," + ",".join(["x"] * 15)), "not a number"),
    ],
)
def test_jgb_refuses_another_layout(content: bytes, message: str) -> None:
    with pytest.raises(ParseError, match=message):
        _parse_jgb(content)


def test_jgb_download_knows_only_its_two_files(tmp_path: Path) -> None:
    content = _jgb("Interest Rate", "2026/12/1," + ",".join(["1"] * 15))
    url = mof_japan.JGB_DATASETS[mof_japan.JGB_CURRENT_DATASET]
    stored = mof_japan.download_jgb_curve(
        _Fake(url, content), RawStore(tmp_path), mof_japan.JGB_CURRENT_DATASET, now=lambda: NOW
    )
    assert stored.provenance.terms == mof_japan.TERMS
    with pytest.raises(ParseError, match="unknown"):
        mof_japan.download_jgb_curve(_Fake(url, content), RawStore(tmp_path), "x", now=lambda: NOW)


# --- Banco de España ----------------------------------------------------------------------------

_CODES = ["D_DTES00B7", *bde.SPAIN_BOND_SERIES]


def _bde(*rows: str, unit: str = "Porcentaje") -> bytes:
    width = len(_CODES)
    head = [
        '"CÓDIGO DE LA SERIE",' + ",".join(_CODES),
        '"NÚMERO SECUENCIAL",' + ",".join(str(n) for n in range(width)),
        '"ALIAS DE LA SERIE",' + ",".join(f'"TI_1_3.{n}"' for n in range(width)),
        '"DESCRIPCIÓN DE LA SERIE",' + ",".join(['"Tipos de interés. Años"'] * width),
        '"DESCRIPCIÓN DE LAS UNIDADES",' + ",".join([f'"{unit}"'] * width),
        '"FRECUENCIA",' + ",".join(['"DIARIA"'] * width),
    ]
    tail = ['"FUENTE",' + ",".join(['""'] * width), '"NOTAS",' + ",".join(['""'] * width)]
    return ("\r\n".join([*head, *rows, *tail]) + "\r\n").encode("latin-1")


def _read_bde(content: bytes) -> pd.DataFrame:
    dataset = bde.SPAIN_YIELDS_DATASET
    return bde.parse_spain_yields(content, _provenance(content, bde.SOURCE, dataset)).data


def _parse_bde(*rows: str, unit: str = "Porcentaje") -> pd.DataFrame:
    return _read_bde(_bde(*rows, unit=unit))


def test_bde_reads_the_bond_terms_and_drops_empty_days() -> None:
    frame = _parse_bde(
        '"15 DIC 2026",2.7,3.129,3.213,3.641,3.942',
        '"16 DIC 2026",2.7,3.1,"_",3.6,"_"',
        '"19 DIC 2026","_","_","_","_","_"',
    )
    assert list(frame.columns) == ["Y03", "Y05", "Y10", "Y15"]
    assert frame.loc["2026-12-15", "Y10"] == pytest.approx(0.03641)
    assert frame.loc[["2026-12-16"], "Y05"].isna().all()
    assert pd.Timestamp("2026-12-19") not in frame.index


def test_bde_refuses_another_table_or_unit() -> None:
    with pytest.raises(ParseError, match="TI_1_3"):
        _read_bde(b'"CODE",X\r\n')
    with pytest.raises(ParseError, match="daily percentage"):
        _parse_bde('"15 DIC 2026",1,1,1,1,1', unit="Euros")
    with pytest.raises(ParseError, match="not a day"):
        _parse_bde('"15 XYZ 2026",1,1,1,1,1')
    with pytest.raises(ParseError, match="after"):
        _parse_bde('"16 DIC 2026",1,1,1,1,1', '"15 DIC 2026",1,1,1,1,1')


def test_bde_download_stores_the_file_with_its_terms(tmp_path: Path) -> None:
    content = _bde('"15 DIC 2026",1,1,1,1,1')
    stored = bde.download_spain_yields(
        _Fake(bde.SPAIN_YIELDS_URL, content), RawStore(tmp_path), now=lambda: NOW
    )
    assert stored.provenance.terms == bde.TERMS
