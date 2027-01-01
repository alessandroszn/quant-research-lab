"""Write the synthetic source files of the ``asset_history`` example (design note 14.1).

Usage, from the repository root: ``uv run python scripts/make_example_blocks.py``

The files have the exact formats of the real sources (Ken French zips, the ECB's reference-rate
zip and Data Portal CSVs, the Bundesbank's CSVs, JST's workbook), so the example runs the real
parsers, but every number is made up: seeded random returns and rates, no real data. A test
checks that the committed files equal this script's output.

The two synthetic funds of 15.4a (``own_world_fund``, ``own_balanced_fund``) are priced from the
example's own blocks, built by the library from the files above, minus a yearly cost and plus
seeded noise, so the example can compare a fund with its blocks.

The 25 size and book-to-market portfolios of 13.2b (``25_Portfolios_5x5_CSV.zip``) are built
from the synthetic US factors so that the three-factor model holds exactly: each portfolio's
excess return is its fixed betas times the factors plus seeded noise, with no alpha. The
``fama_macbeth`` example should then find premia near the factors' means.

The developed five factors and momentum of 22.19 keep the market, size, value and cash of the
synthetic developed file, as the real files do, and draw the other three.
"""

from __future__ import annotations

import io
import re
import sys
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from qrlab.blocks import block_returns
from qrlab.core.calendar import target2_calendar
from qrlab.data.jkp import JKP_THEMES
from qrlab.data.jst import JST_HEADER
from qrlab.data.ken_french import (
    EQUAL_WEIGHTED_MONTHLY,
    KEN_FRENCH_DATASETS,
    VALUE_WEIGHTED_MONTHLY,
)
from qrlab.data.world_bank import COMMODITY_INDICES
from qrlab.experiments.kinds._blocks import load

__all__ = ["FILES", "OUTPUT", "files", "main"]

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "examples" / "data" / "blocks"
FILES = (
    "F-F_Research_Data_Factors_CSV.zip",
    "Developed_3_Factors_CSV.zip",
    "eurofxref-hist.zip",
    "eonia.csv",
    "estr.csv",
    "hicp_euro_area.csv",
    "yc_aaa_spot_9y.csv",
    "yc_aaa_spot_10y.csv",
    "bund_spot_9y.csv",
    "bund_spot_10y.csv",
    "own_gold.csv",
    "own_gold_mapping.toml",
    "JSTdatasetR6.xlsx",
    "own_world_fund.csv",
    "own_world_fund_mapping.toml",
    "own_balanced_fund.csv",
    "own_balanced_fund_mapping.toml",
    "25_Portfolios_5x5_CSV.zip",
    "Developed_5_Factors_CSV.zip",
    "Developed_Mom_Factor_CSV.zip",
    "WS_SPP.zip",  # from here on, the economy's and the areas' factors (22.22)
    "WS_TC.zip",
    "WS_EER.zip",
    "ciss.csv",
    "pink_sheet.xlsx",
    "ebp.csv",
    "jkp_ita_market.zip",
    "jkp_ita_themes.zip",
    "jkp_deu_market.zip",
    "jkp_deu_themes.zip",
    "jkp_usa_market.zip",
    "jkp_usa_themes.zip",
)
_SEED = 20261117
_FIRST, _LAST = "2014-12-01", "2021-12-31"
_SWITCH = pd.Timestamp("2019-10-01")
_SDMX = "KEY,FREQ,TIME_PERIOD,OBS_VALUE,OBS_STATUS,UNIT_MEASURE,UNIT,UNIT_MULT,UNIT_INDEX_BASE"
_BUND_FIRST = "1972-09"
_JST_YEARS = range(1900, 1951)
_JST_COUNTRIES = ("ITA", "DEU", "USA")
_JST_DEU_BOND_GAP = range(1944, 1949)  # as in the real file: no German bond return then
_JST_ITA_INTERPOLATED = (1945,)  # a made-up flag, so the example shows how flags are reported
_FIXED = (2026, 11, 17, 0, 0, 0)
_BIS_HOUSES = (
    "FREQ:Frequency,REF_AREA:Reference area,VALUE:Value,UNIT_MEASURE:Unit of measure,"
    "TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value"
)
_BIS_CREDIT = (
    "FREQ:Frequency,BORROWERS_CTY:Borrowers' country,TC_BORROWERS:Borrowing sector,"
    "TC_LENDERS:Lending sector,VALUATION:Valuation method,UNIT_TYPE:Unit type,"
    "TC_ADJUST:Adjustment,TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value"
)
_BIS_CURRENCIES = (
    "FREQ:Frequency,EER_TYPE:Type,EER_BASKET:Basket,REF_AREA:Reference area,"
    "TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value,"
    "COLLECTION:Collection Indicator"
)
_GOLD_LAST = "2021-12-15"  # mid-month: the example shows an incomplete last month left out
_GOLD_MAPPING = """# Synthetic own series (design note 14.1b): made-up daily prices, a gold ETC.
file_format = "csv"
skip_rows = 0
value_affixes = []
missing_tokens = []
date_column = "Date"
date_format = "%Y-%m-%d"
delimiter = ","
decimal_separator = "."
thousands_separator = ""
encoding = "utf-8"
currency = "EUR"
frequency = "daily"

[columns."GOLD"]
instrument = "GOLD"
price_type = "price"
"""


def _member(name: str, date_time: tuple[int, int, int, int, int, int]) -> zipfile.ZipInfo:
    """Return a zip member with a fixed timestamp and creating system, on every platform.

    ``zipfile`` records the creating system as 0 (MS-DOS) on Windows and 3 (Unix) elsewhere;
    the files were first made on Windows, so 0 is fixed here.
    """
    member = zipfile.ZipInfo(name, date_time=date_time)
    member.create_system = 0
    return member


def _zip(name: str, text: str) -> bytes:
    """One member with a fixed timestamp, so the bytes never change."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(_member(name, (2026, 11, 17, 0, 0, 0)), text)
    return buffer.getvalue()


def _ken_french(title: str, months: pd.DatetimeIndex, rng: np.random.Generator) -> str:
    lines = [title, "", ",Mkt-RF,SMB,HML,RF"]
    for month in months:
        market, smb, hml = rng.normal([0.6, 0.1, 0.0], [4.0, 2.0, 2.0])
        lines.append(f"{month:%Y%m},{market:8.2f},{smb:8.2f},{hml:8.2f},{0.10:8.2f}")
    return "\r\n".join([*lines, "", "Synthetic data for the qrlab example; not real.", ""])


def _more_factors(factors: str, rng: np.random.Generator) -> tuple[str, str]:
    """Write the five-factor and the momentum file of a three-factor one (22.19)."""
    rows = [line.split(",") for line in factors.split("\r\n")[3:] if line[:1].isdigit()]
    drawn = rng.normal([0.2, 0.1, 0.5], [1.5, 1.5, 3.0], (len(rows), 3))
    five = ["Synthetic developed five factors (qrlab example).", "", ",Mkt-RF,SMB,HML,RMW,CMA,RF"]
    momentum = ["Synthetic developed momentum (qrlab example).", "", ",WML"]
    for (month, market, smb, hml, rf), (rmw, cma, wml) in zip(rows, drawn, strict=True):
        five.append(f"{month},{market},{smb},{hml},{rmw:8.2f},{cma:8.2f},{rf}")
        momentum.append(f"{month},{wml:8.2f}")
    end = ["", "Synthetic data for the qrlab example; not real.", ""]
    return "\r\n".join([*five, *end]), "\r\n".join([*momentum, *end])


def _portfolios(factors: str, rng: np.random.Generator) -> str:
    """Write 25 portfolios on which the three factors of ``factors`` hold exactly (13.2b).

    SMB's betas fall from small to big and HML's rise from growth to value. The market's run
    from 0.6 to 1.5 in a pattern unrelated to either, so the cross-section can tell the three
    apart (betas that barely differ, or that move with size, would not). Each section has
    its own noise, 1 % a month.
    """
    rows = [line.split(",") for line in factors.split("\r\n")[3:] if line[:1].isdigit()]
    months = [row[0] for row in rows]
    values = np.array([[float(v) for v in row[1:]] for row in rows])
    drivers, rf = values[:, :3], values[:, 3]
    size, value = np.divmod(np.arange(25), 5)
    betas = np.column_stack(
        [0.6 + 0.9 * ((3 * size + value) % 5) / 4, 1.0 - 0.4 * size, -0.4 + 0.3 * value]
    )
    columns = KEN_FRENCH_DATASETS["25_Portfolios_5x5"].columns
    lines = [
        "This file was created using synthetic data for the qrlab example; not real.",
        "  Missing data are indicated by -99.99 or -999.",
        "",
    ]
    for title in (VALUE_WEIGHTED_MONTHLY, EQUAL_WEIGHTED_MONTHLY):
        returns = drivers @ betas.T + rng.normal(0.0, 1.0, (len(months), 25)) + rf[:, None]
        lines += ["", f"  {title}", "," + ",".join(f"{c:>9}" for c in columns)]
        lines += [
            m + "," + ",".join(f"{v:9.2f}" for v in row)
            for m, row in zip(months, returns, strict=True)
        ]
    return "\r\n".join([*lines, "", ""])


def _sdmx(key: str, unit: tuple[str, str], rows: list[tuple[str, float]], base: str = "") -> str:
    measure, unit_code = unit
    body = [
        f"{key},X,{period},{value:.6f},A,{measure},{unit_code},0,{base}" for period, value in rows
    ]
    return "\n".join([_SDMX, *body, ""])


def _xlsx(rows: list[list[object]], title: str = "Sheet1") -> bytes:
    """Write one sheet; fixed document times and member times keep the bytes."""
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = title
    for row in rows:
        sheet.append(row)
    saved = io.BytesIO()
    book.save(saved)
    out = io.BytesIO()
    stamp = "2026-11-17T00:00:00Z"
    with zipfile.ZipFile(saved) as source, zipfile.ZipFile(out, "w") as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "docProps/core.xml":
                text = re.sub(
                    r"(<dcterms:(?:created|modified)[^>]*>)[^<]*(<)", rf"\g<1>{stamp}\g<2>",
                    data.decode("utf-8"),
                )  # fmt: skip
                data = text.encode("utf-8")
            member = _member(info.filename, _FIXED)
            member.compress_type = zipfile.ZIP_DEFLATED
            target.writestr(member, data)
    return out.getvalue()


def _jst(rng: np.random.Generator) -> bytes:
    """Write a workbook with release 6's 59 columns; only the columns qrlab reads are filled."""
    position = {name: i for i, name in enumerate(JST_HEADER)}
    names = {"ITA": "Italy", "DEU": "Germany", "USA": "USA"}
    rows: list[list[object]] = [list(JST_HEADER)]
    for iso in _JST_COUNTRIES:
        cpi = 10.0
        for year in _JST_YEARS:
            row: list[object] = [None] * len(JST_HEADER)
            row[position["year"]] = year
            row[position["country"]] = names[iso]
            row[position["iso"]] = iso
            equity, bond, bill, inflation = rng.normal(
                [0.08, 0.04, 0.03, 0.03], [0.2, 0.08, 0.02, 0.05]
            )
            cpi *= 1.0 + inflation
            row[position["cpi"]] = round(cpi, 6)
            row[position["eq_tr"]] = round(float(equity), 6)
            row[position["bill_rate"]] = round(abs(float(bill)), 6)
            if not (iso == "DEU" and year in _JST_DEU_BOND_GAP):
                row[position["bond_tr"]] = round(float(bond), 6)
            if iso == "ITA" and year in _JST_ITA_INTERPOLATED:
                row[position["eq_tr_interp"]] = 1
            rows.append(row)
    return _xlsx(rows)


def _bundesbank(years: int, months: pd.DatetimeIndex, rates: np.ndarray) -> str:
    """Write a monthly series in the Bundesbank API's CSV layout (English labels, BOM, LF)."""
    key = f"BBSIS.M.I.ZST.ZI.EUR.S1311.B.A604.R{years:02d}XX.R.A.A._Z._Z.A"
    title = (
        "Term structure of interest rates on listed Federal securities (method by Svensson) / "
        f"residual maturity of {years}.0 years / monthly data"
    )
    head = [
        f'"",{key},{key}_FLAGS',
        f'"",{title},',
        "BBK_UNIT_ENG,percent,",
        "Decimals,2,",
        "Time format code,P1M,",
        "category,ZRZS,",
        "unit multiplier,One,",
        "last update,2026-11-17 00:00:00,",
    ]
    rows = [f"{m:%Y-%m},{v:.2f}," for m, v in zip(months, rates, strict=True)]
    return "﻿" + "\n".join([*head, *rows, ""])


_FUND_MAPPING = """# Synthetic own series (design note 15.4a): made-up month-end NAVs of {what}.
file_format = "csv"
skip_rows = 0
value_affixes = []
missing_tokens = []
date_column = "Date"
date_format = "%Y-%m-%d"
delimiter = ","
decimal_separator = "."
thousands_separator = ""
encoding = "utf-8"
currency = "EUR"
frequency = "monthly"

[columns."{column}"]
instrument = "{column}"
price_type = "nav"
"""
_FUND_BLOCKS = {  # file name -> (dataset, the kind's input) of the blocks the funds follow
    "Developed_3_Factors_CSV.zip": "Developed_3_Factors",
    "eurofxref-hist.zip": "eurofxref-hist",
    "yc_aaa_spot_9y.csv": "yc_aaa_spot_9y",
    "yc_aaa_spot_10y.csv": "yc_aaa_spot_10y",
}
_WORLD_FROM = "2016-06"  # the world fund's first return month: it starts later than its block


def _funds(base: dict[str, bytes]) -> dict[str, bytes]:
    """Price the two synthetic funds from the example's developed and 10-year bond blocks."""
    with tempfile.TemporaryDirectory() as tmp:
        datasets = {}
        for name, dataset in _FUND_BLOCKS.items():
            path = Path(tmp) / name
            path.write_bytes(base[name])
            datasets[dataset] = load(path, dataset)
    blocks = block_returns(
        ["developed_equity", "euro_gov_10y"], datasets, currency="EUR", real=False
    ).returns
    rng = np.random.default_rng(_SEED + 2)  # its own stream: the files above do not change
    world = blocks["developed_equity"].loc[_WORLD_FROM:]
    world = world - 0.0020 / 12 + rng.normal(0.0, 0.0005, len(world))
    balanced = 0.6 * blocks["developed_equity"] + 0.4 * blocks["euro_gov_10y"]
    balanced = balanced - 0.0025 / 12 + rng.normal(0.0, 0.0004, len(balanced))
    world_what = "a world equity fund that follows developed_equity"
    balanced_what = "a 60/40 fund of developed_equity and euro_gov_10y"
    return {
        "own_world_fund.csv": _navs(world, "WORLD"),
        "own_world_fund_mapping.toml": _FUND_MAPPING.format(
            what=world_what, column="WORLD"
        ).encode(),
        "own_balanced_fund.csv": _navs(balanced, "BALANCED"),
        "own_balanced_fund_mapping.toml": _FUND_MAPPING.format(
            what=balanced_what, column="BALANCED"
        ).encode(),
    }


def _economy(rng: np.random.Generator) -> dict[str, bytes]:
    """Return the economy's files, 2005 to 2021: random walks in the sources' formats."""
    quarters = pd.period_range("2005Q1", "2021Q4", freq="Q")
    months = pd.period_range("2005-01", "2021-12", freq="M")
    houses, debts, currencies = [_BIS_HOUSES], [_BIS_CREDIT], [_BIS_CURRENCIES]
    for area, growth, debt in (
        ("IT: Italy", 0.001, 130.0), ("ES: Spain", 0.006, 80.0), ("DE: Germany", 0.008, 70.0),
        ("XM: Euro area", 0.004, 90.0), ("US: United States", 0.009, 100.0),
    ):  # fmt: skip
        level = 100.0 * np.exp(np.cumsum(rng.normal(growth, 0.012, len(quarters))))
        houses += [
            f'Q: Quarterly,{area},{kind},"628: Index, 2010 = 100",{q.year}-Q{q.quarter},{v:.4f}'
            for kind, shrink in (("N: Nominal", 1.0), ("R: Real", 0.997))
            for q, v in zip(quarters, level * shrink ** np.arange(len(quarters)), strict=True)
        ]
        for borrower, share in (("G: General government", 1.0), ("H: Households & NPISHs", 0.5)):
            path = debt * share + np.cumsum(rng.normal(0.1, 1.2, len(quarters)))
            debts += [
                f"Q: Quarterly,{area},{borrower},A: All sectors,M: Market value,"
                f"770: Percentage of GDP,A: Adjusted for breaks,{q.year}-Q{q.quarter},{v:.1f}"
                for q, v in zip(quarters, path, strict=True)
            ]
    for area in ("XM: Euro area", "US: United States", "JP: Japan", "CH: Switzerland"):
        level = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.012, len(months))))
        currencies += [
            f"M: Monthly,N: Nominal,B: Broad (64 economies),{area},{m},{v:.2f},"
            "A: Average of observations through period"
            for m, v in zip(months, level, strict=True)
        ]
    stress = ["KEY,FREQ,TIME_PERIOD,OBS_VALUE"]
    days = pd.bdate_range("2014-12-01", "2022-01-03")
    for area in ("IT", "U2", "US"):
        walk = np.empty(len(days))
        walk[0] = -2.0
        for i in range(1, len(days)):  # around 12 %, always between 0 and 1
            walk[i] = walk[i - 1] - 0.02 * (walk[i - 1] + 2.0) + rng.normal(0.0, 0.12)
        stress += [
            f"CISS.D.{area}.Z0Z.4F.EC.SS_CIN.IDX,D,{d:%Y-%m-%d},{1.0 / (1.0 + np.exp(-v)):.4f}"
            for d, v in zip(days, walk, strict=True)
        ]
    prices = 100.0 * np.exp(
        np.cumsum(rng.normal(0.001, 0.04, (len(months), len(COMMODITY_INDICES))), axis=0)
    )
    sheet: list[list[object]] = [
        ["Made-up numbers (qrlab example)"],
        ["monthly indices based on nominal US dollars, 2010=100, 1960 to present"],
        [None, *COMMODITY_INDICES.values()],
    ]
    sheet += [
        [f"{m.year}M{m.month:02d}", *(round(float(v), 2) for v in row)]
        for m, row in zip(months, prices, strict=True)
    ]
    premium = rng.normal(0.0, 0.15, len(months))
    spread = 1.8 + np.convolve(rng.normal(0.0, 0.25, len(months) + 11), np.ones(12) / 3, "valid")
    bonds = ["date,gz_spread,ebp,est_prob"] + [
        f"{m}-01,{max(a, 0.4):.4f},{b:.4f},0.0200"
        for m, a, b in zip(months, spread, premium, strict=True)
    ]
    return {
        "WS_SPP.zip": _zip("WS_SPP_csv_flat.csv", "\n".join(houses) + "\n"),
        "WS_TC.zip": _zip("WS_TC_csv_flat.csv", "\n".join(debts) + "\n"),
        "WS_EER.zip": _zip("WS_EER_csv_flat.csv", "\n".join(currencies) + "\n"),
        "ciss.csv": ("\n".join(stress) + "\n").encode(),
        "pink_sheet.xlsx": _xlsx(sheet, "Monthly Indices"),
        "ebp.csv": ("\n".join(bonds) + "\n").encode(),
    }


def _area_factors(rng: np.random.Generator) -> dict[str, bytes]:
    """Return three areas' market and themes, 2005 to 2021, with a common part each month."""
    months = pd.date_range("2005-01-31", "2021-12-31", freq="ME")
    common = rng.normal(0.0, 1.0, (len(months), 1 + len(JKP_THEMES)))
    out = {}
    for area in ("ita", "deu", "usa"):
        drawn = 0.7 * common + rng.normal(0.0, 0.7, common.shape)
        market = 0.005 + 0.045 * drawn[:, 0]
        themes = 0.002 + 0.02 * drawn[:, 1:]
        for what, names, values in (
            ("mkt", ("mkt",), market[:, None]), ("all_themes", tuple(JKP_THEMES), themes)
        ):  # fmt: skip
            lines = ["location,name,freq,weighting,n_factors,date,ret"] + [
                f"{area},{name},monthly,vw_cap,1,{month:%Y-%m-%d},{values[i, j]:.6f}"
                for j, name in enumerate(names)
                for i, month in enumerate(months)
            ]
            file = f"jkp_{area}_{'market' if what == 'mkt' else 'themes'}.zip"
            out[file] = _zip(f"[{area}]_[{what}]_[monthly]_[vw_cap].csv", "\n".join(lines) + "\n")
    return out


def _navs(returns: pd.Series, column: str) -> bytes:
    """NAVs from 100 on the last TARGET2 day of each month, the month before the first return."""
    calendar = target2_calendar(range(2014, 2023))
    months = pd.DatetimeIndex(returns.index)
    ends = [months[0] - pd.offsets.MonthEnd(1), *months]
    days = [
        calendar.business_days((m - pd.offsets.MonthBegin(1)).date(), m.date())[-1] for m in ends
    ]
    levels = 100.0 * np.concatenate(([1.0], np.cumprod(1.0 + returns.to_numpy())))
    lines = [f"Date,{column}"] + [
        f"{d:%Y-%m-%d},{v:.4f}" for d, v in zip(days, levels, strict=True)
    ]
    return ("\n".join(lines) + "\n").encode()


def files() -> dict[str, bytes]:
    """Return every example file's name and bytes."""
    rng = np.random.default_rng(_SEED)
    months = pd.date_range(_FIRST, _LAST, freq="ME")
    calendar = target2_calendar(range(2014, 2023))
    days = calendar.business_days(pd.Timestamp(_FIRST).date(), pd.Timestamp(_LAST).date())
    us = _ken_french("Synthetic US factors (qrlab example).", months, rng)
    developed = _ken_french("Synthetic developed factors (qrlab example).", months, rng)
    usd = 1.10 * np.exp(np.cumsum(rng.normal(0.0, 0.004, len(days))))
    fx_lines = ["Date,USD,JPY,"] + [
        f"{d:%Y-%m-%d},{v:.4f},130.00," for d, v in zip(days[::-1], usd[::-1], strict=True)
    ]
    short = 0.0050 + np.cumsum(rng.normal(0.0, 0.0003, len(days)))
    long = short + 0.0010
    eonia_days = days[days < _SWITCH]
    estr_days = days[days >= _SWITCH]
    hicp = 100.0 * np.cumprod(1.0 + rng.normal(0.0012, 0.002, len(months)))
    # Drawn after the 14.1a series, so their numbers do not change.
    bund_months = pd.date_range(_BUND_FIRST, _LAST, freq="MS")
    level = np.empty(len(bund_months))
    level[0] = 8.0
    for i in range(1, len(level)):  # mean-reverting around 5 %, in percent
        level[i] = level[i - 1] + 0.03 * (5.0 - level[i - 1]) + rng.normal(0.0, 0.25)
    gold_days = calendar.business_days(pd.Timestamp(_FIRST).date(), pd.Timestamp(_GOLD_LAST).date())
    gold = 1000.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(gold_days))))
    gold_lines = ["Date,GOLD"] + [
        f"{d:%Y-%m-%d},{v:.2f}" for d, v in zip(gold_days, gold, strict=True)
    ]
    base = {
        "F-F_Research_Data_Factors_CSV.zip": _zip("F-F_Research_Data_Factors.csv", us),
        "Developed_3_Factors_CSV.zip": _zip("Developed_3_Factors.csv", developed),
        "eurofxref-hist.zip": _zip("eurofxref-hist.csv", "\n".join(fx_lines) + "\n"),
        "eonia.csv": _sdmx(
            "EON.D.EONIA_TO.RATE", ("", "PC"), [(f"{d:%Y-%m-%d}", -0.30) for d in eonia_days]
        ).encode(),
        "estr.csv": _sdmx(
            "EST.B.EU000A2X2A25.WT", ("PC", ""), [(f"{d:%Y-%m-%d}", -0.55) for d in estr_days]
        ).encode(),
        "hicp_euro_area.csv": _sdmx(
            "HICP.M.U2.N.000000.4D0.INX",
            ("", "IX"),
            [(f"{m:%Y-%m}", v) for m, v in zip(months, hicp, strict=True)],
            base="2025 = 100",
        ).encode(),
        "yc_aaa_spot_9y.csv": _sdmx(
            "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_9Y",
            ("", "PCPA"),
            [(f"{d:%Y-%m-%d}", 100 * v) for d, v in zip(days, short, strict=True)],
        ).encode(),
        "yc_aaa_spot_10y.csv": _sdmx(
            "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y",
            ("", "PCPA"),
            [(f"{d:%Y-%m-%d}", 100 * v) for d, v in zip(days, long, strict=True)],
        ).encode(),
        "bund_spot_9y.csv": _bundesbank(9, bund_months, level - 0.05).encode(),
        "bund_spot_10y.csv": _bundesbank(10, bund_months, level).encode(),
        "own_gold.csv": ("\n".join(gold_lines) + "\n").encode(),
        "own_gold_mapping.toml": _GOLD_MAPPING.encode(),
        "JSTdatasetR6.xlsx": _jst(np.random.default_rng(_SEED + 1)),  # its own stream
    }
    portfolios = _portfolios(us, np.random.default_rng(_SEED + 3))  # its own stream
    base["25_Portfolios_5x5_CSV.zip"] = _zip("25_Portfolios_5x5.csv", portfolios)
    five, momentum = _more_factors(developed, np.random.default_rng(_SEED + 4))  # its own stream
    base["Developed_5_Factors_CSV.zip"] = _zip("Developed_5_Factors.csv", five)
    base["Developed_Mom_Factor_CSV.zip"] = _zip("Developed_Mom_Factor.csv", momentum)
    more = _economy(np.random.default_rng(_SEED + 5))  # its own stream, as the next
    more |= _area_factors(np.random.default_rng(_SEED + 6))
    return base | _funds(base) | more


def main(argv: Sequence[str] | None = None) -> int:
    """Write the files; return 0, or 2 when called with arguments."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        print(__doc__)
        return 2
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, content in files().items():
        (OUTPUT / name).write_bytes(content)
    print(f"wrote {len(FILES)} files to {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - the command line
    raise SystemExit(main())
