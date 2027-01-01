"""The factor files of ``explain_lab`` and what a config's factors need (design note 22.19).

Kenneth French publishes the share factors of three regions, in dollars: five factors and
momentum, each in a file of its own. Single countries and the emerging markets come from Global
Factor Data (:mod:`qrlab.data.jkp`, design note 22.22): the market in one file, its themes, of
which the same five are used, in another, and the US Treasury bill from Kenneth French's US file.

Bonds and gold are factors built from the lab's blocks, as
the block's return minus cash. The needs are worked out from the settings as typed, so that a
form can ask for the same files a run will read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pandas as pd

from qrlab.blocks import (
    CATALOGUE,
    NATIVE,
    NO_EURO_HISTORY,
    BuildingBlock,
    needed_datasets,
)
from qrlab.core.errors import ValidationError
from qrlab.data import jkp
from qrlab.data.provenance import Dataset
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.schema import InputSpec

__all__ = [
    "BONDS",
    "DOLLARS",
    "GOLD",
    "INPUTS",
    "INPUT_OF",
    "MARKET_BLOCKS",
    "REGIONS",
    "SHARES",
    "SINGLE",
    "Needs",
    "default_blocks",
    "dollars",
    "input_specs",
    "needs",
    "share_factors",
    "share_files",
]

REGIONS: Mapping[str, tuple[str, str]] = {
    "developed": ("Developed_5_Factors", "Developed_Mom_Factor"),
    "europe": ("Europe_5_Factors", "Europe_Mom_Factor"),
    "us": ("F-F_Research_Data_5_Factors_2x3", "F-F_Momentum_Factor"),
}
"""Region -> its five-factor file and its momentum file."""
SINGLE: Mapping[str, str] = {
    area: area
    for area in jkp.JKP_AREAS
    if area not in ("united_states", "developed")  # Kenneth French has them, with more history
}
"""Region -> its area in Global Factor Data."""
_BILLS = "F-F_Research_Data_5_Factors_2x3"  # the US Treasury bill the areas' market is above
MARKET_BLOCKS: Mapping[str, str] = {
    "developed": "developed_equity",
    "europe": "europe_equity",
    "us": "us_equity",
}
"""Region -> the block that holds the same shares as its market factor."""
SHARES: Mapping[str, str] = {
    "market": "Mkt-RF",
    "size": "SMB",
    "value": "HML",
    "profitability": "RMW",
    "investment": "CMA",
    "momentum": "momentum",  # Mom in the US file, WML in the others
}
"""Share factor -> its column in the files."""
INPUTS: Mapping[str, str] = {
    f"{what}_{region}": dataset
    for region, files in REGIONS.items()
    for what, dataset in zip(("factors", "momentum"), files, strict=True)
} | {
    f"{what}_{region}": jkp.jkp_dataset(area, what)
    for region, area in SINGLE.items()
    for what in ("market", "themes")
}
"""Input name -> source dataset."""
INPUT_OF = {dataset: name for name, dataset in INPUTS.items()}

BONDS = frozenset({"government_bond", "inflation_linked", "credit"})
GOLD = "gold"
DOLLARS = "share_factors"
"""The share factors' months and currency, among the blocks' returns."""
_BOND_FACTOR = {
    "EUR": "euro_gov_10y",
    "GBP": "uk_gov_10y",
    "CHF": "swiss_gov_10y",
    "JPY": "japan_gov_10y",
}
_OTHER_BONDS = "us_gov_10y"
_GOLD_FACTOR = "gold_implied"


def input_specs() -> tuple[InputSpec, ...]:
    """Return the factor files, for the kind's schema."""
    return tuple(
        s.file(
            name,
            f"Source file of {dataset}, from the raw store (qrlab fetch) or downloaded by hand.",
            f"File sorgente di {dataset}, dall'archivio dei dati grezzi (qrlab fetch) o scaricato "
            "a mano.",
            required=False,
        )
        for name, dataset in INPUTS.items()
    )


def default_blocks(classes: set[str], currency: str) -> tuple[str, ...]:
    """Return the factors a portfolio of these asset classes needs besides the shares'.

    Ten-year government bonds of the investor's currency (US ones when there are none) if it
    holds any bond, and gold if it holds gold.
    """
    bonds = (_BOND_FACTOR.get(currency, _OTHER_BONDS),) if classes & BONDS else ()
    return (*bonds, *((_GOLD_FACTOR,) if GOLD in classes else ()))


@dataclass(frozen=True)
class Needs:
    """What an ``explain_lab`` config reads besides its own blocks' data."""

    blocks: tuple[str, ...] = ()  # the chosen blocks, then cash and the factors' blocks
    factor_blocks: tuple[str, ...] = ()  # the blocks used as factors
    files: tuple[str, ...] = ()  # the factor files' datasets
    datasets: tuple[str, ...] = field(default=())  # the blocks' datasets, exchange rates included


def _held_classes(parameters: Mapping[str, object], blocks: list[str]) -> set[str]:
    """Return the asset classes the portfolios hold, own series included."""
    own = parameters.get("own_series")
    classes = {name: CATALOGUE[name].asset_class for name in blocks if name in CATALOGUE}
    for key, spec in own.items() if isinstance(own, Mapping) else ():
        if isinstance(spec, Mapping):
            classes[str(key)] = str(spec.get("asset_class"))
    portfolios = parameters.get("candidates")
    held: set[str] = set()
    for weights in portfolios.values() if isinstance(portfolios, Mapping) else ():
        if isinstance(weights, Mapping):
            held |= {classes[str(k)] for k, w in weights.items() if w and str(k) in classes}
    return held


def dollars(index: pd.DatetimeIndex) -> BuildingBlock:
    """Return a dollar held still: its return in another currency is the exchange rate's."""
    return BuildingBlock(
        DOLLARS, "The factors' dollar", "Il dollaro dei fattori", "cash", "USD", (),
        "model", "a dollar held still", "",
        lambda _data: pd.Series(0.0, index=index),
    )  # fmt: skip


def needs(parameters: Mapping[str, object]) -> Needs:
    """Return what a config's settings, as typed, make it read.

    Settings the kind would refuse add nothing here: the kind says what is wrong.

    Raises
    ------
    ValidationError
        For a block that is not in the catalogue.
    """
    given, currency = parameters.get("blocks"), str(parameters.get("currency"))
    chosen = [str(x) for x in given] if isinstance(given, list) else []
    spec = parameters.get("factors")
    files: tuple[str, ...] = ()
    factor_blocks: tuple[str, ...] = ()
    if isinstance(spec, Mapping):
        shares = spec.get("shares")
        shares = shares if isinstance(shares, list) else []
        region = str(spec.get("region"))
        if shares and (region in REGIONS or region in SINGLE):
            files = share_files(region, [str(x) for x in shares])
        typed = spec.get("blocks")
        if isinstance(typed, list):
            factor_blocks = tuple(dict.fromkeys(str(x) for x in typed))
        else:
            factor_blocks = default_blocks(_held_classes(parameters, chosen), currency)
    cash = [str(parameters["risk_free"])] if "risk_free" in parameters else []
    blocks = tuple(dict.fromkeys([*chosen, *cash, *factor_blocks]))
    euro = str(parameters.get("euro_before_1999", NO_EURO_HISTORY))
    own = [dollars(pd.DatetimeIndex([]))] if files and currency != NATIVE else []
    datasets = needed_datasets(
        blocks, currency=currency, real=False, own=own, euro_before_1999=euro
    )
    return Needs(blocks, factor_blocks, files, tuple(datasets))


def share_files(region: str, shares: Sequence[str]) -> tuple[str, ...]:
    """Return the files the chosen share factors of a region come from."""
    if region in SINGLE:
        area = SINGLE[region]
        themes = (jkp.jkp_dataset(area, "themes"),) if set(shares) - {"market"} else ()
        return (jkp.jkp_dataset(area, "market"), *themes, _BILLS)
    return REGIONS[region] if "momentum" in shares else REGIONS[region][:1]


def _single_market(
    datasets: Mapping[str, Dataset], region: str, shares: Sequence[str]
) -> pd.DataFrame:
    """Return an area's factors under the names of Kenneth French's columns."""
    files = share_files(region, shares)
    parts = [datasets[files[0]].data[jkp.JKP_MARKET].rename("Mkt-RF")]
    if len(files) == 3:
        themes = datasets[files[1]].data
        parts += [themes[name].rename(SHARES[name]) for name in shares if name != "market"]
    bills = datasets[_BILLS].data["RF"]
    parts.append(bills.set_axis(pd.DatetimeIndex(bills.index) + pd.offsets.MonthEnd(0)))
    return pd.concat(parts, axis=1, join="inner")


def share_factors(
    datasets: Mapping[str, Dataset], region: str, shares: tuple[str, ...]
) -> pd.DataFrame:
    """Return the region's market, the chosen factors and the file's own rate, by month.

    The months are those both files have. The columns are the files' (``Mkt-RF``, ``RF``, …) and
    ``momentum``.
    """
    if region in SINGLE:
        frame = _single_market(datasets, region, shares)
    else:
        five, momentum = REGIONS[region]
        frame = datasets[five].data
        if "momentum" in shares:
            other = datasets[momentum].data.iloc[:, 0].rename("momentum")
            frame = pd.concat([frame, other], axis=1, join="inner")
    wanted = [SHARES[name] for name in shares if name != "market"]
    out = frame[["Mkt-RF", *wanted, "RF"]].dropna()
    if out.empty:
        raise ValidationError(f"the factor files of {region} share no month")
    index = pd.DatetimeIndex(out.index)
    if len(index) != len(pd.period_range(index[0], index[-1], freq="M")):
        raise ValidationError(f"the factor files of {region} miss a month")
    return out.set_axis(index + pd.offsets.MonthEnd(0), axis=0)
