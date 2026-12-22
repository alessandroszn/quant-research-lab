"""The catalogue of building blocks (design note 14.1).

A building block is an asset class with a monthly history: an index proxy as published, or a
model with the model named. Each block names the source datasets it needs (by their dataset
names in the raw store) and how its monthly returns are built from them, in the currency it is
published in. Adding a block is adding an entry here and its test.

The owner's own series (14.1b) are blocks too, made for one run by :func:`own_block` from a
file the owner downloaded by hand; they are never catalogue entries.

The JST blocks (14.1c) are **annual**: nominal returns in each country's local currency of the
time, from the Jordà-Schularick-Taylor Macrohistory Database, release 6. They are deflated with
their own country's CPI, never converted, and never mixed with monthly blocks.

Design note 22.1 adds more equity markets from the Ken French Data Library (regions, single
countries, US industries, size and value portfolios) and US dollar cash. Several of them hold the
same stocks: Japan is inside the world outside the US, and the ten industries are the US market.

Design note 22.2 adds the government bonds of the United States, the United Kingdom and Switzerland,
on the bond model of the euro and German blocks, and pound cash; its second step (22.2b) adds US and
UK inflation and US inflation-linked bonds (TIPS), a real zero indexed to the Treasury's reference
CPI. The two inflation indices also deflate real terms in dollars and pounds.

Design note 22.3 adds gold: the month-end price of a fine ounce in dollars implied by central banks'
reserves, the Eurosystem's to December 2010 and the Swiss National Bank's from January 2011.

Design note 22.4 adds Belgian and Japanese government bonds from published par curves, bootstrapped
to zero-coupon rates (:mod:`qrlab.blocks.par_yields`): the National Bank of Belgium's OLO curve and
the Ministry of Finance's JGB curve. Japan at 20 years and the single-yield method (Spain, Italy)
missed the error bound measured on the Bundesbank's curve and are not blocks.

Design note 22.16 adds the styles, sectors, corporate bonds, UK inflation-linked bonds, inflation
and cash of :mod:`qrlab.blocks.more_blocks`, eleven more countries and Japan from 1975 here, and
ten more JST countries.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from types import MappingProxyType

import pandas as pd

from qrlab.blocks.building_block import ZERO_DURATION, Build, BuildingBlock, market, published
from qrlab.blocks.more_blocks import more_blocks
from qrlab.blocks.par_yields import curve_bond_returns
from qrlab.blocks.series import (
    GOLD_SWITCH,
    bond_returns,
    cash_returns,
    closed_month_bond_returns,
    complete_us_cpi,
    gold_returns,
    implied_gold_price,
    inflation_returns,
    monthly_curve_bond_returns,
    sonia_returns,
    tips_returns,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.bank_of_england import SONIA_DATASET, UK_CURVE_DATASET
from qrlab.data.bls import CPI_DATASETS, cpi_index
from qrlab.data.ecb import FX_DATASET
from qrlab.data.federal_reserve import US_CURVE_DATASET, US_REAL_CURVE_DATASET
from qrlab.data.jst import DATASET as JST_DATASET
from qrlab.data.ken_french_countries import COUNTRIES_DATASET
from qrlab.data.mof_japan import JGB_CURRENT_DATASET, JGB_HISTORY_DATASET, combine_jgb_curves
from qrlab.data.nbb import OLO_CURVE_DATASET
from qrlab.data.ons import UK_CPI_DATASET
from qrlab.data.provenance import Dataset
from qrlab.data.snb import GOLD_DATASET, SWISS_CURVE_DATASET

__all__ = [
    "BELGIAN_MATURITIES",
    "BOND_MATURITIES",
    "CATALOGUE",
    "JAPANESE_MATURITIES",
    "JST_COUNTRIES",
    "OWN",
    "OWN_ASSET_CLASSES",
    "TIPS_MATURITIES",
    "BuildingBlock",
    "block",
    "check_own_key",
    "own_block",
    "uk_inflation",
    "us_inflation",
]

BOND_MATURITIES = (2, 5, 10, 20)
"""Maturities (years) of the euro and German government bond blocks."""
OWN = "owner's file"
"""The construction of a block built from the owner's own series."""
OWN_ASSET_CLASSES = (
    "equity", "government_bond", "cash", "gold", "commodities", "credit", "inflation_linked",
    "other",
)  # fmt: skip
"""Asset classes an own series may declare."""
_OWN_KEY = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_BUND_FIRST = {2: "1972-10", 5: "1972-10", 10: "1972-10", 20: "1986-07"}  # checked 2026-11-17

_TREASURY_FIRST = {2: "1961-07", 5: "1961-07", 10: "1971-09", 20: "1981-08"}  # checked 2026-12-16
_GILT_RATES_FROM = {2: "1972-12", 5: "1970-01", 10: "1970-01", 20: "1992-02"}
"""First month of the gilt rates used. The file lacks the 1-year rate in October and November 1972
and the 20-year rate in 79 months between June 1979 and January 1992: those blocks start after their
last gap, and a later one raises."""
_GILT_FIRST = {2: "1973-01", 5: "1970-02", 10: "1970-02", 20: "1992-03"}
_SWISS_MATURITIES = (2, 5, 10)  # 20 years needs the 19-year rate, which starts in August 2025
BELGIAN_MATURITIES = (2, 5, 10, 20)
"""Maturities (years) of the Belgian government bond blocks (design note 22.4)."""
JAPANESE_MATURITIES = (2, 5, 10)
"""Maturities (years) of the Japanese blocks: at 20 years the bootstrap must interpolate the par
yields between 15 and 20 years, and on the Bundesbank's curve that missed the bound of design note
22.4 (+0.21 % a year against the zero model)."""
_JGB_FROM = {2: "1980-08-22", 5: "1980-08-22", 10: "1986-07-05"}
"""First day of the JGB rates used, each maturity's first day after its last gap (checked
2026-12-19): the 1- to 3-year rates have gaps until 1980, the 10-year rate starts in July 1986."""
_JGB_FIRST = {2: "1980-09", 5: "1980-09", 10: "1986-08"}
TIPS_MATURITIES = (5, 10, 20)
"""Maturities (years) of the US inflation-linked blocks; the real curve starts at two years."""


def _bond(years: int) -> Callable[[Mapping[str, Dataset]], pd.Series]:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        short = data[f"yc_aaa_spot_{years - 1}y"].data[f"SR_{years - 1}Y"]
        long = data[f"yc_aaa_spot_{years}y"].data[f"SR_{years}Y"]
        return bond_returns(short, long, maturity=years)

    return build


def _bund(years: int) -> Callable[[Mapping[str, Dataset]], pd.Series]:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        short = data[f"bund_spot_{years - 1}y"].data[f"R{years - 1:02d}"]
        long = data[f"bund_spot_{years}y"].data[f"R{years:02d}"]
        return monthly_curve_bond_returns(short, long, maturity=years)

    return build


def _treasury(years: int) -> Callable[[Mapping[str, Dataset]], pd.Series]:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        curve = data[US_CURVE_DATASET].data
        short, long = curve[f"SVENY{years - 1:02d}"], curve[f"SVENY{years:02d}"]
        return closed_month_bond_returns(short, long, maturity=years)

    return build


def _gilt(years: int) -> Callable[[Mapping[str, Dataset]], pd.Series]:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        curve = data[UK_CURVE_DATASET].data.loc[_GILT_RATES_FROM[years] :]
        short, long = curve[f"GLC{years - 1:02d}"], curve[f"GLC{years:02d}"]
        return monthly_curve_bond_returns(short, long, maturity=years)

    return build


def _swiss(years: int) -> Callable[[Mapping[str, Dataset]], pd.Series]:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        curve = data[SWISS_CURVE_DATASET].data
        short, long = curve[f"R{years - 1:02d}"], curve[f"R{years:02d}"]
        return monthly_curve_bond_returns(short, long, maturity=years)

    return build


JST_COUNTRIES: Mapping[str, tuple[str, str, str, dict[str, int]]] = MappingProxyType(
    {
        # ISO: English and Italian names, today's currency, first year of each JST series
        # (release 6, read 2026-11-17).
        "ITA": ("Italy", "Italia", "EUR", {"eq_tr": 1870, "bond_tr": 1870, "bill_rate": 1870}),
        "DEU": ("Germany", "Germania", "EUR", {"eq_tr": 1870, "bond_tr": 1870, "bill_rate": 1870}),
        "FRA": ("France", "Francia", "EUR", {"eq_tr": 1870, "bond_tr": 1870, "bill_rate": 1870}),
        "GBR": ("United Kingdom", "Regno Unito", "GBP",
                {"eq_tr": 1871, "bond_tr": 1870, "bill_rate": 1870}),
        "USA": ("United States", "Stati Uniti", "USD",
                {"eq_tr": 1872, "bond_tr": 1871, "bill_rate": 1870}),
        "JPN": ("Japan", "Giappone", "JPY", {"eq_tr": 1886, "bond_tr": 1881, "bill_rate": 1876}),
        # design note 22.16, read 2026-12-22; some have holes in the two world wars.
        "AUS": ("Australia", "Australia", "AUD",
                {"eq_tr": 1870, "bond_tr": 1900, "bill_rate": 1870}),
        "BEL": ("Belgium", "Belgio", "EUR",
                {"eq_tr": 1870, "bond_tr": 1870, "bill_rate": 1870}),
        "CHE": ("Switzerland", "Svizzera", "CHF",
                {"eq_tr": 1900, "bond_tr": 1900, "bill_rate": 1870}),
        "DNK": ("Denmark", "Danimarca", "DKK",
                {"eq_tr": 1873, "bond_tr": 1870, "bill_rate": 1875}),
        "ESP": ("Spain", "Spagna", "EUR",
                {"eq_tr": 1900, "bond_tr": 1900, "bill_rate": 1870}),
        "FIN": ("Finland", "Finlandia", "EUR",
                {"eq_tr": 1896, "bond_tr": 1870, "bill_rate": 1870}),
        "NLD": ("Netherlands", "Paesi Bassi", "EUR",
                {"eq_tr": 1900, "bond_tr": 1870, "bill_rate": 1870}),
        "NOR": ("Norway", "Norvegia", "NOK",
                {"eq_tr": 1881, "bond_tr": 1870, "bill_rate": 1870}),
        "PRT": ("Portugal", "Portogallo", "EUR",
                {"eq_tr": 1871, "bond_tr": 1871, "bill_rate": 1880}),
        "SWE": ("Sweden", "Svezia", "SEK",
                {"eq_tr": 1871, "bond_tr": 1871, "bill_rate": 1870}),
    }
)  # fmt: skip
"""The countries with JST blocks."""
_JST_KINDS = {
    "equity": ("eq_tr", "equity", "equities", "Azioni"),
    "bonds": ("bond_tr", "government_bond", "government bonds", "Titoli di Stato"),
    "bills": ("bill_rate", "cash", "bills", "Titoli a breve"),
}
_JST_METHOD = {
    "eq_tr": "JST equity total return, (p[t] + d[t]) / p[t-1] - 1",
    "bond_tr": "JST government bond total return, (p[t] + coupon[t]) / p[t-1] - 1",
    "bill_rate": "JST bill return of the year, coupon[t] / p[t-1]",
}


def _jst(column: str) -> Callable[[Mapping[str, Dataset]], pd.Series]:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        frame = data[JST_DATASET].data
        series = frame[column] if column in frame.columns else pd.Series(dtype=float)
        first, last = series.first_valid_index(), series.last_valid_index()
        if first is None:
            raise ValidationError(f"the JST file has no {column}")
        return series.loc[first:last]

    return build


def _jst_blocks() -> list[BuildingBlock]:
    out = []
    for iso, (country_en, country_it, currency, firsts) in JST_COUNTRIES.items():
        for kind, (variable, asset_class, noun_en, noun_it) in _JST_KINDS.items():
            out.append(
                BuildingBlock(
                    f"jst_{kind}_{iso.lower()}",
                    f"{country_en}: {noun_en} (JST, annual)",
                    f"{country_it}: {noun_it.lower()} (JST, annuale)",
                    asset_class,
                    currency,
                    (JST_DATASET,),
                    "published",
                    f"{_JST_METHOD[variable]}; nominal, annual, local currency of the time; "
                    "Jorda, Knoll, Kuvshinov, Schularick and Taylor (2019)",
                    str(firsts[variable]),
                    _jst(f"{iso}.{variable}"),
                    frequency=Frequency.ANNUAL,
                    deflator=_jst(f"{iso}.inflation"),
                )
            )
    return out


def _cash(data: Mapping[str, Dataset]) -> pd.Series:
    return cash_returns(data["eonia"].data["EONIA"], data["estr"].data["ESTR"])


def _inflation(data: Mapping[str, Dataset]) -> pd.Series:
    return inflation_returns(data["hicp_euro_area"].data["HICP"])


def us_inflation(data: Mapping[str, Dataset]) -> pd.Series:
    """Return US inflation, the monthly change of the CPI-U (October 2025 as the Treasury)."""
    return inflation_returns(_us_cpi(data))


def uk_inflation(data: Mapping[str, Dataset]) -> pd.Series:
    """Return UK inflation, the month-on-month change of the CPI (D7BT)."""
    return inflation_returns(data[UK_CPI_DATASET].data["CPI"])


def _us_cpi(data: Mapping[str, Dataset]) -> pd.Series:
    return complete_us_cpi(cpi_index([data[name] for name in CPI_DATASETS]))


def _tips(years: int) -> Callable[[Mapping[str, Dataset]], pd.Series]:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        curve = data[US_REAL_CURVE_DATASET].data
        short, long = curve[f"TIPSY{years - 1:02d}"], curve[f"TIPSY{years:02d}"]
        return tips_returns(short, long, _us_cpi(data), maturity=years)

    return build


def _gold(data: Mapping[str, Dataset]) -> pd.Series:
    before = GOLD_SWITCH - pd.offsets.MonthEnd(1)
    value = data["eurosystem_gold_value"].data["GOLD_EUR"].loc[:before]
    ounces = data["eurosystem_gold_ounces"].data["OUNCES"].loc[:before]
    snb = data[GOLD_DATASET].data.loc[before:]
    return gold_returns(
        implied_gold_price(value, ounces),
        implied_gold_price(snb["VALUE_USD"], snb["OUNCES"]),
        data[FX_DATASET].data,
    )


_GOLD = BuildingBlock(
    "gold_implied",
    "Gold",
    "Oro",
    "gold",
    "USD",
    (GOLD_DATASET, "eurosystem_gold_value", "eurosystem_gold_ounces", FX_DATASET),
    "published",
    "Month-end price of a fine ounce implied by central banks' reserves, value over fine ounces: "
    "the Eurosystem's in euros (ECB) at the ECB's last dollar rate of the month to December "
    "2010, the Swiss National Bank's in dollars from January 2011; each return within one "
    "source; the banks value gold at the London price; no income, no storage or fund costs",
    "2000-01",
    _gold,
)


def _inflation_22_2() -> list[BuildingBlock]:
    """Return US and UK inflation and the US inflation-linked bonds of design note 22.2b."""
    tips = [
        BuildingBlock(
            f"us_tips_{y}y",
            f"US inflation-linked Treasuries (TIPS), {y} years",
            f"Titoli di Stato USA indicizzati all'inflazione (TIPS), {y} anni",
            "inflation_linked",
            "USD",
            (US_REAL_CURVE_DATASET, *CPI_DATASETS),
            "model",
            f"Model: a {y}-year real zero-coupon bond on the Federal Reserve Board's daily TIPS "
            "curve (staff research; it carries the liquidity of TIPS), its principal indexed to "
            "the Treasury's reference CPI (the CPI-U of three months before, by day), rolled at "
            "each month's last observation; without the floor at maturity; " + ZERO_DURATION,
            "1999-02",
            _tips(y),
        )
        for y in TIPS_MATURITIES
    ]
    return [
        BuildingBlock(
            "us_inflation",
            "US inflation",
            "Inflazione USA",
            "inflation",
            "USD",
            CPI_DATASETS,
            "published",
            "Month-on-month change of the US CPI-U (all items, city average, not seasonally "
            "adjusted); October 2025, not published, set to 325.604 as by the US Treasury",
            "1921-02",
            us_inflation,
        ),
        BuildingBlock(
            "uk_inflation",
            "UK inflation",
            "Inflazione britannica",
            "inflation",
            "GBP",
            (UK_CPI_DATASET,),
            "published",
            "Month-on-month change of the UK CPI (D7BT, all items, not seasonally adjusted)",
            "1988-02",
            uk_inflation,
        ),
        *tips,
    ]


def _bonds_22_2() -> list[BuildingBlock]:
    """Return the US, UK and Swiss government bond blocks and pound cash of design note 22.2."""
    rows = [
        (f"us_gov_{y}y", f"US Treasury bonds, {y} years", f"Titoli di Stato USA, {y} anni", "USD",
         US_CURVE_DATASET, f"Model: a {y}-year zero-coupon bond on the Federal Reserve Board's "
         "daily Treasury curve (staff research, without bills and the newest issues), rolled at "
         f"each month's last observation; {ZERO_DURATION}", _TREASURY_FIRST[y], _treasury(y))
        for y in BOND_MATURITIES
    ]  # fmt: skip
    rows += [
        (f"uk_gov_{y}y", f"UK government bonds, {y} years",
         f"Titoli di Stato britannici, {y} anni", "GBP", UK_CURVE_DATASET,
         f"Model: a {y}-year zero-coupon bond on the Bank of England's nominal gilt curve, rolled "
         "each month from month end to month end; another supplier of bond prices from 18 December "
         f"2026; {ZERO_DURATION}", _GILT_FIRST[y], _gilt(y))
        for y in BOND_MATURITIES
    ]  # fmt: skip
    rows += [
        (f"swiss_gov_{y}y", f"Swiss Confederation bonds, {y} years",
         f"Titoli di Stato svizzeri, {y} anni", "CHF", SWISS_CURVE_DATASET,
         f"Model: a {y}-year zero-coupon bond on the Swiss National Bank's curve (prices of 11 am; "
         "a new method from August 2025), its annual rates made continuous, rolled each month "
         f"from month end to month end; {ZERO_DURATION}", "1988-02", _swiss(y))
        for y in _SWISS_MATURITIES
    ]  # fmt: skip
    return [
        *(
            BuildingBlock(
                key, en, it, "government_bond", currency, (data,), "model", method, first, build
            )
            for key, en, it, currency, data, method, first, build in rows
        ),
        BuildingBlock(
            "uk_cash",
            "Pound cash",
            "Liquidità in sterline",
            "cash",
            "GBP",
            (SONIA_DATASET,),
            "published",
            "SONIA, compounded ACT/365; the business days are the days SONIA was published",
            "1997-02",
            lambda data: sonia_returns(data[SONIA_DATASET].data["SONIA"]),
        ),
    ]


def _par_curve(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a parsed par curve with its ``Y<nn>`` columns as maturities in years."""
    return frame.rename(columns=lambda name: int(str(name)[1:]))


def _belgian(years: int) -> Callable[[Mapping[str, Dataset]], pd.Series]:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        par = _par_curve(data[OLO_CURVE_DATASET].data)
        return curve_bond_returns(par, maturity=years, coupons_per_year=1, closed_month=False)

    return build


def _japanese(years: int) -> Callable[[Mapping[str, Dataset]], pd.Series]:
    def build(data: Mapping[str, Dataset]) -> pd.Series:
        curve = combine_jgb_curves(
            data[JGB_HISTORY_DATASET].data, data[JGB_CURRENT_DATASET].data
        ).loc[_JGB_FROM[years] :]
        par = _par_curve(curve)
        return curve_bond_returns(par, maturity=years, coupons_per_year=2, closed_month=True)

    return build


_PAR = (
    "the published yields taken as par yields (the source does not say) and bootstrapped to "
    "zero-coupon rates"
)


def _bonds_22_4() -> list[BuildingBlock]:
    """Return the Belgian and Japanese government bond blocks of design note 22.4."""
    rows: list[tuple[str, str, str, str, tuple[str, ...], str, str, Build]] = [
        (f"belgium_gov_{y}y", f"Belgian government bonds, {y} years",
         f"Titoli di Stato belgi, {y} anni", "EUR", (OLO_CURVE_DATASET,),
         f"Model: a {y}-year zero-coupon bond on the National Bank of Belgium's daily OLO curve "
         f"at fixed residual terms, {_PAR}, annual coupons, rolled at each month's last "
         f"observation; {ZERO_DURATION}", "1994-01", _belgian(y))
        for y in BELGIAN_MATURITIES
    ]  # fmt: skip
    rows += [
        (f"japan_gov_{y}y", f"Japanese government bonds, {y} years",
         f"Titoli di Stato giapponesi, {y} anni", "JPY", (JGB_HISTORY_DATASET, JGB_CURRENT_DATASET),
         f"Model: a {y}-year zero-coupon bond on the Ministry of Finance's daily curve of coupon "
         f"JGBs, {_PAR}, semi-annual coupons, rolled at each month's last observation; a month "
         f"counts once the files hold a day of the next; {ZERO_DURATION}",
         _JGB_FIRST[y], _japanese(y))
        for y in JAPANESE_MATURITIES
    ]  # fmt: skip
    return [
        BuildingBlock(
            key,
            en,
            it,
            "government_bond",
            currency,
            data,
            "model",
            method,
            first,
            build,
            legacy_currency="BEF" if currency == "EUR" else None,
        )
        for key, en, it, currency, data, method, first, build in rows
    ]


_MARKET = "Mkt-RF + RF of the Ken French Data Library: value-weighted, total return, USD"
_REGIONS = (  # id, names, dataset, what it holds (design note 22.1)
    ("japan_equity", "Japanese equities", "Azioni giapponesi", "Japan_3_Factors", "Japan"),
    ("asia_pacific_equity", "Asia-Pacific equities, without Japan",
     "Azioni Asia-Pacifico, senza Giappone", "Asia_Pacific_ex_Japan_3_Factors",
     "Australia, Hong Kong, New Zealand and Singapore"),
    ("north_america_equity", "North American equities", "Azioni nordamericane",
     "North_America_3_Factors", "the United States and Canada"),
    ("world_ex_us_equity", "Developed-market equities, without the US",
     "Azioni dei mercati sviluppati, senza USA", "Developed_ex_US_3_Factors",
     "the developed markets outside the United States, Canada included"),
)  # fmt: skip
_COUNTRIES = (  # column of the country file, names, first month
    ("italy", "Italian equities", "Azioni italiane", "1975-01"),
    ("germany", "German equities", "Azioni tedesche", "1975-01"),
    ("france", "French equities", "Azioni francesi", "1975-01"),
    ("spain", "Spanish equities", "Azioni spagnole", "1975-01"),
    ("switzerland", "Swiss equities", "Azioni svizzere", "1975-01"),
    ("uk", "UK equities", "Azioni del Regno Unito", "1975-01"),
    ("canada", "Canadian equities", "Azioni canadesi", "1977-01"),
    ("australia", "Australian equities", "Azioni australiane", "1975-01"),
    # design note 22.16
    ("netherlands", "Dutch equities", "Azioni olandesi", "1975-01"),
    ("sweden", "Swedish equities", "Azioni svedesi", "1975-01"),
    ("belgium", "Belgian equities", "Azioni belghe", "1975-01"),
    ("denmark", "Danish equities", "Azioni danesi", "1989-01"),
    ("norway", "Norwegian equities", "Azioni norvegesi", "1975-01"),
    ("finland", "Finnish equities", "Azioni finlandesi", "1988-01"),
    ("austria", "Austrian equities", "Azioni austriache", "1987-01"),
    ("ireland", "Irish equities", "Azioni irlandesi", "1991-01"),
    ("hong_kong", "Hong Kong equities", "Azioni di Hong Kong", "1975-01"),
    ("singapore", "Singapore equities", "Azioni di Singapore", "1975-01"),
    ("new_zealand", "New Zealand equities", "Azioni neozelandesi", "1988-01"),
)
_COUNTRY_METHOD = (
    "Value-weighted market of the country's firms with book-to-market data, Ken French Data "
    "Library: total return, USD, as published; not an MSCI index; the file is updated about "
    "once a year and ends in a December"
)
_CORNERS = (  # id, names, column of 6_Portfolios_2x3
    ("us_large_value", "US large-cap value", "Azioni USA grandi, value", "BIG HiBM"),
    ("us_large_growth", "US large-cap growth", "Azioni USA grandi, growth", "BIG LoBM"),
    ("us_small_value", "US small-cap value", "Azioni USA piccole, value", "SMALL HiBM"),
    ("us_small_growth", "US small-cap growth", "Azioni USA piccole, growth", "SMALL LoBM"),
)
_CORNER_METHOD = (
    "Value-weighted portfolio {column!r} of the Ken French Data Library: total return, USD, as "
    "published; value and growth are the top and bottom 30 % by book-to-market alone, large and "
    "small are split at the median NYSE size"
)
_SMALL_METHOD = (
    "Value-weighted portfolio 'Lo 30' of the Ken French Data Library: total return, USD, as "
    "published; stocks below the 30th percentile of NYSE size, smaller than those of the usual "
    "small-cap indices"
)
_INDUSTRIES = (  # id, names, column of 10_Industry_Portfolios, what it holds
    ("nondurables", "consumer non-durables", "beni di consumo non durevoli", "NoDur",
     "food, tobacco, textiles, apparel, leather and toys"),
    ("durables", "consumer durables", "beni di consumo durevoli", "Durbl",
     "cars, televisions, furniture and household appliances"),
    ("manufacturing", "manufacturing", "industria manifatturiera", "Manuf",
     "machinery, trucks, planes, chemicals, office furniture and paper"),
    ("energy", "energy", "energia", "Enrgy", "oil, gas and coal"),
    ("technology", "technology", "tecnologia", "HiTec",
     "computers, software and electronic equipment"),
    ("telecom", "telecoms", "telecomunicazioni", "Telcm", "telephone and television transmission"),
    ("shops", "shops", "commercio", "Shops", "wholesale, retail and some services"),
    ("health", "health care", "sanità", "Hlth", "health care, medical equipment and drugs"),
    ("utilities", "utilities", "servizi di pubblica utilità", "Utils", "utilities"),
    ("other", "other, with finance", "altro, con la finanza", "Other",
     "all the rest: banks and insurers, mines, construction, transport, hotels, business "
     "services and entertainment"),
)  # fmt: skip
_INDUSTRY_METHOD = (
    "Value-weighted industry portfolio {column!r} of the Ken French Data Library: total return, "
    "USD, as published; {holds}; industries by SIC code, not GICS sectors"
)


def _equities_22_1() -> list[BuildingBlock]:
    """Return the region, country, size, value and industry blocks of design note 22.1."""
    rows = [
        (key, en, it, dataset, f"{_MARKET}; {holds}", "1990-07", market(dataset))
        for key, en, it, dataset, holds in _REGIONS
    ]
    rows += [
        (f"{column}_equity", en, it, COUNTRIES_DATASET, _COUNTRY_METHOD, first,
         published(COUNTRIES_DATASET, column))
        for column, en, it, first in _COUNTRIES
    ]  # fmt: skip
    rows.append(
        ("japan_equity_1975", "Japanese equities, from 1975", "Azioni giapponesi, dal 1975",
         COUNTRIES_DATASET, _COUNTRY_METHOD + "; another set of firms than the block japan_equity",
         "1975-01", published(COUNTRIES_DATASET, "japan"))
    )  # fmt: skip
    size = "Portfolios_Formed_on_ME"
    rows.append(
        ("us_small_equity", "US small-cap equities", "Azioni USA piccole", size, _SMALL_METHOD,
         "1926-07", published(size, "Lo 30"))
    )  # fmt: skip
    corners = "6_Portfolios_2x3"
    rows += [
        (key, en, it, corners, _CORNER_METHOD.format(column=column), "1926-07",
         published(corners, column))
        for key, en, it, column in _CORNERS
    ]  # fmt: skip
    industries = "10_Industry_Portfolios"
    rows += [
        (f"us_industry_{key}", f"US industry: {en}", f"Settore USA: {it}", industries,
         _INDUSTRY_METHOD.format(column=column, holds=holds), "1926-07",
         published(industries, column))
        for key, en, it, column, holds in _INDUSTRIES
    ]  # fmt: skip
    return [
        BuildingBlock(key, en, it, "equity", "USD", (dataset,), "published", method, first, build)
        for key, en, it, dataset, method, first, build in rows
    ]


_ENTRIES = [
    BuildingBlock(
        "us_equity",
        "US equities",
        "Azioni USA",
        "equity",
        "USD",
        ("F-F_Research_Data_Factors",),
        "published",
        _MARKET,
        "1926-07",
        market("F-F_Research_Data_Factors"),
    ),
    BuildingBlock(
        "developed_equity",
        "Developed-market equities",
        "Azioni dei mercati sviluppati",
        "equity",
        "USD",
        ("Developed_3_Factors",),
        "published",
        _MARKET,
        "1990-07",
        market("Developed_3_Factors"),
    ),
    BuildingBlock(
        "europe_equity",
        "European equities",
        "Azioni europee",
        "equity",
        "USD",
        ("Europe_3_Factors",),
        "published",
        _MARKET,
        "1990-07",
        market("Europe_3_Factors"),
    ),
    BuildingBlock(
        "emerging_equity",
        "Emerging-market equities",
        "Azioni dei mercati emergenti",
        "equity",
        "USD",
        ("Emerging_5_Factors",),
        "published",
        _MARKET,
        "1989-07",
        market("Emerging_5_Factors"),
    ),
    *_equities_22_1(),
    *(
        BuildingBlock(
            f"euro_gov_{years}y",
            f"Euro government bonds, {years} years",
            f"Titoli di Stato in euro, {years} anni",
            "government_bond",
            "EUR",
            (f"yc_aaa_spot_{years - 1}y", f"yc_aaa_spot_{years}y"),
            "model",
            f"Model: a {years}-year zero-coupon bond on the ECB AAA curve, rolled each month; "
            "a zero has a longer duration than a coupon-bond index of the same maturity",
            "2004-10",
            _bond(years),
        )
        for years in BOND_MATURITIES
    ),
    *(
        BuildingBlock(
            f"german_gov_{years}y",
            f"German government bonds, {years} years",
            f"Titoli di Stato tedeschi, {years} anni",
            "government_bond",
            "EUR",
            (f"bund_spot_{years - 1}y", f"bund_spot_{years}y"),
            "model",
            f"Model: a {years}-year zero-coupon bond on the Bundesbank's curve of listed Federal "
            "securities, rolled each month from month end to month end; Deutsche Mark before "
            "1999; a zero has a longer duration than a coupon-bond index of the same maturity",
            _BUND_FIRST[years],
            _bund(years),
            legacy_currency="DEM",
        )
        for years in BOND_MATURITIES
    ),
    BuildingBlock(
        "euro_cash",
        "Euro cash",
        "Liquidità in euro",
        "cash",
        "EUR",
        ("eonia", "estr"),
        "published",
        "EONIA to September 2019, then €STR (no spread adjustment), compounded ACT/360",
        "1999-02",
        _cash,
    ),
    BuildingBlock(
        "us_cash",
        "US dollar cash",
        "Liquidità in dollari",
        "cash",
        "USD",
        ("F-F_Research_Data_Factors",),
        "published",
        "RF of the Ken French Data Library: the return of one-month US Treasury bills, from "
        "Ibbotson to May 2024 and from an ICE BofA index after it; published to 0.01 % a month",
        "1926-07",
        published("F-F_Research_Data_Factors", "RF"),
    ),
    BuildingBlock(
        "euro_inflation",
        "Euro-area inflation",
        "Inflazione dell'area euro",
        "inflation",
        "EUR",
        ("hicp_euro_area",),
        "published",
        "Month-on-month change of the euro-area HICP (not seasonally adjusted)",
        "1996-02",
        _inflation,
    ),
]
_ENTRIES.extend(_bonds_22_2())
_ENTRIES.extend(_bonds_22_4())
_ENTRIES.extend(_inflation_22_2())
_ENTRIES.append(_GOLD)
_ENTRIES.extend(more_blocks())
_ENTRIES.extend(_jst_blocks())
CATALOGUE: Mapping[str, BuildingBlock] = MappingProxyType({b.id: b for b in _ENTRIES})
"""Every building block, by identifier."""


def block(block_id: str) -> BuildingBlock:
    """Return the block ``block_id``, or raise naming the known ones."""
    if block_id not in CATALOGUE:
        raise ValidationError(f"unknown building block {block_id!r}; known: {sorted(CATALOGUE)}")
    return CATALOGUE[block_id]


def check_own_key(key: str) -> None:
    """Refuse an own series key that is not a plain name or is a catalogue identifier."""
    if not _OWN_KEY.match(key):
        raise ValidationError(
            f"own series {key!r}: use lower-case letters, digits and underscores (at most 40)"
        )
    if key in CATALOGUE:
        raise ValidationError(f"own series {key!r} has the name of a catalogue block")


def own_block(
    key: str,
    returns: pd.Series,
    *,
    name_en: str,
    name_it: str,
    asset_class: str,
    currency: str,
    method: str,
) -> BuildingBlock:
    """Return a block for one run from the owner's monthly ``returns`` (see the module note).

    ``key`` names the block and its output column: lower-case letters, digits and
    underscores, not a catalogue identifier.
    """
    check_own_key(key)
    if asset_class not in OWN_ASSET_CLASSES:
        raise ValidationError(f"own series {key!r}: asset_class must be one of {OWN_ASSET_CLASSES}")
    if not name_en.strip() or not name_it.strip():
        raise ValidationError(f"own series {key!r}: give a name in English and in Italian")
    if returns.empty:
        raise ValidationError(f"own series {key!r} has no returns")
    first = f"{pd.Timestamp(returns.index[0]):%Y-%m}"
    return BuildingBlock(
        key, name_en, name_it, asset_class, currency, (), OWN, method, first,
        lambda _data: returns,
    )  # fmt: skip
