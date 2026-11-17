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
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import pandas as pd

from qrlab.blocks.series import (
    bond_returns,
    cash_returns,
    inflation_returns,
    market_returns,
    monthly_curve_bond_returns,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.jst import DATASET as JST_DATASET
from qrlab.data.provenance import Dataset

__all__ = [
    "BOND_MATURITIES",
    "CATALOGUE",
    "JST_COUNTRIES",
    "OWN",
    "OWN_ASSET_CLASSES",
    "BuildingBlock",
    "block",
    "check_own_key",
    "own_block",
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


@dataclass(frozen=True)
class BuildingBlock:
    """One asset class with its sources and how its returns are built.

    ``first_month`` is the first period the source can give (``YYYY-MM``, or ``YYYY`` for an
    annual block), for the catalogue and the coverage table; a run uses the periods its files
    actually hold. ``deflator``, when given, builds the block's own inflation for real terms
    (JST's CPI of the same country); otherwise real terms use the euro-area HICP.
    """

    id: str
    name_en: str
    name_it: str
    asset_class: str  # equity, government_bond, cash or inflation; see OWN_ASSET_CLASSES
    currency: str  # as published
    datasets: tuple[str, ...]
    construction: str  # "published", "model" or OWN
    method: str
    first_month: str
    build: Callable[[Mapping[str, Dataset]], pd.Series] = field(repr=False, compare=False)
    frequency: Frequency = Frequency.MONTHLY
    deflator: Callable[[Mapping[str, Dataset]], pd.Series] | None = field(
        default=None, repr=False, compare=False
    )

    def returns(self, datasets: Mapping[str, Dataset]) -> pd.Series:
        """Return the block's returns in its own currency (named after the block)."""
        missing = [name for name in self.datasets if name not in datasets]
        if missing:
            raise ValidationError(f"{self.id}: missing source data {missing}")
        return self.build(datasets).rename(self.id)


def _market(dataset: str) -> Callable[[Mapping[str, Dataset]], pd.Series]:
    return lambda data: market_returns(data[dataset].data)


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


_MARKET = "Mkt-RF + RF of the Ken French Data Library: value-weighted, total return, USD"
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
        _market("F-F_Research_Data_Factors"),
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
        _market("Developed_3_Factors"),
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
        _market("Europe_3_Factors"),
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
        _market("Emerging_5_Factors"),
    ),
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
