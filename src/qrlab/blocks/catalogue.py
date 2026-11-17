"""The catalogue of building blocks (design note 14.1).

A building block is an asset class with a monthly history: an index proxy as published, or a
model with the model named. Each block names the source datasets it needs (by their dataset
names in the raw store) and how its monthly returns are built from them, in the currency it is
published in. Adding a block is adding an entry here and its test.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import pandas as pd

from qrlab.blocks.series import bond_returns, cash_returns, inflation_returns, market_returns
from qrlab.core.errors import ValidationError
from qrlab.data.provenance import Dataset

__all__ = ["BOND_MATURITIES", "CATALOGUE", "BuildingBlock", "block"]

BOND_MATURITIES = (2, 5, 10, 20)
"""Maturities (years) of the euro government bond blocks."""


@dataclass(frozen=True)
class BuildingBlock:
    """One asset class with its sources and how its monthly returns are built.

    ``first_month`` is the first month the source can give (``YYYY-MM``), for the catalogue
    and the coverage table; a run uses the months its files actually hold.
    """

    id: str
    name_en: str
    name_it: str
    asset_class: str  # equity, government_bond, cash or inflation
    currency: str  # as published
    datasets: tuple[str, ...]
    construction: str  # "published" or "model"
    method: str
    first_month: str
    build: Callable[[Mapping[str, Dataset]], pd.Series] = field(repr=False, compare=False)

    def returns(self, datasets: Mapping[str, Dataset]) -> pd.Series:
        """Return the block's monthly returns in its own currency (named after the block)."""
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
CATALOGUE: Mapping[str, BuildingBlock] = MappingProxyType({b.id: b for b in _ENTRIES})
"""Every building block, by identifier."""


def block(block_id: str) -> BuildingBlock:
    """Return the block ``block_id``, or raise naming the known ones."""
    if block_id not in CATALOGUE:
        raise ValidationError(f"unknown building block {block_id!r}; known: {sorted(CATALOGUE)}")
    return CATALOGUE[block_id]
