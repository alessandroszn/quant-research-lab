"""The indicators of ``economy``: their file, their lines and how they are read (note 22.22, D).

An indicator is one group of series of a public source: house prices, debts, stress, commodities.
Its lines are areas (the BIS's two-letter codes, ``XM`` the euro area) or, for commodities and
bond spreads, parts of the same thing. :data:`INDICATORS` says for each its dataset, its lines and
its form: an ``index`` (prices, read by how much they change) or a ``share`` (read as it is).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.data import bis, bis_economy, ecb, ecb_stress, federal_reserve, world_bank
from qrlab.data.provenance import Dataset, Provenance
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._studies import raw_provenance
from qrlab.experiments.schema import InputSpec

__all__ = ["INDICATORS", "INPUTS", "INPUT_OF", "Indicator", "input_specs", "load"]

_FIRST = "IT XM DE FR ES NL BE AT PT GR IE FI GB CH US JP CN"  # the ones looked for most, first


def _areas(codes: str) -> tuple[str, ...]:
    """Return the codes with the best known first and the groups of countries last."""
    given = codes.split()
    first = [c for c in _FIRST.split() if c in given]
    groups = [c for c in given if c in {"4T", "5A", "5R", "G2", "XW"}]
    return (*first, *(c for c in given if c not in {*first, *groups}), *groups)


_HOUSES = _areas(
    "4T 5R AT AU BE BG BR CA CH CL CN CO CY CZ DE DK EE ES FI FR GB GR HK HR HU ID IE IL IN IS IT "
    "JP KR LT LU LV MA MK MT MX MY NL NO NZ PE PH PL PT RO RS RU SE SG SI SK TH TR US XM XW ZA"
)
_CURRENCIES = _areas(
    "AE AR AT AU BA BE BG BR CA CH CL CN CO CY CZ DE DK DZ EE ES FI FR GB GR HK HR HU ID IE IL IN "
    "IS IT JP KR LT LU LV MA MK MT MX MY NL NO NZ PE PH PL PT RO RS RU SA SE SG SI SK TH TR TW US "
    "XM ZA"
)
_CREDIT = _areas(
    "4T 5A 5R AR AT AU BE BR CA CH CL CN CO CZ DE DK ES FI FR G2 GB GR HK HU ID IE IL IN IT JP KR "
    "LU MX MY NL NO NZ PL PT RU SA SE SG TH TR US XM ZA"
)
_PUBLIC = _areas(
    "5A 5R AT AU BE CA CH CL CZ DE DK ES FI FR G2 GB GR HU IE IL IT JP KR LU NL NO PL PT SE TR US "
    "XM"
)
_SERVICE = _areas(
    "AU BE BR CA CH CN CZ DE DK ES FI FR GB HK HU ID IN IT JP KR MX MY NL NO PL PT RU SE TH TR US "
    "ZA"
)


@dataclass(frozen=True)
class Indicator:
    """One indicator: where it comes from, its lines, and whether it is an index or a share."""

    source: str
    dataset: str
    terms: str
    lines: tuple[str, ...]
    index: bool  # an index is compared from 100; a share is read as it is
    parse: Callable[[bytes, Provenance], Dataset]
    daily: bool = False  # read as the average of each month


def _bis(name: str, lines: tuple[str, ...]) -> Indicator:
    spec = bis_economy.BIS_INDICATORS[name]
    return Indicator(
        bis.SOURCE, spec.dataset, bis.TERMS, lines, index=spec.is_index,
        parse=partial(bis_economy.parse_bis_indicator, name=name),
    )  # fmt: skip


def _stress(name: str, lines: str) -> Indicator:
    return Indicator(
        ecb.SOURCE, ecb_stress.STRESS_DATASET, ecb.TERMS, _areas(lines), index=False,
        parse=partial(ecb_stress.parse_stress, name=name), daily=True,
    )  # fmt: skip


INDICATORS: Mapping[str, Indicator] = MappingProxyType(
    {
        "house_prices": _bis("house_prices", _HOUSES),
        "house_prices_real": _bis("house_prices_real", _HOUSES),
        "commercial_prices": _bis(
            "commercial_prices", _areas(" ".join(sorted(bis_economy.COMMERCIAL_SERIES)))
        ),
        "commodity_prices": Indicator(
            world_bank.SOURCE, world_bank.COMMODITY_DATASET, world_bank.TERMS,
            tuple(world_bank.COMMODITY_INDICES), index=True, parse=world_bank.parse_commodities,
        ),
        "currency_strength": _bis("currency_strength", _CURRENCIES),
        "currency_strength_real": _bis("currency_strength_real", _CURRENCIES),
        "credit_private": _bis("credit_private", _CREDIT),
        "credit_households": _bis("credit_households", _CREDIT),
        "credit_companies": _bis("credit_companies", _CREDIT),
        "credit_government": _bis("credit_government", _PUBLIC),
        "debt_service": _bis("debt_service", _SERVICE),
        "debt_service_households": _bis(
            "debt_service_households", _areas("AU BE CA DE DK ES FI FR GB IT JP KR NL NO PT SE US")
        ),
        "financial_stress": _stress(
            "financial_stress", "AT BE CN DE ES FI FR GB IE IT NL PT US XM"
        ),
        "government_stress": _stress("government_stress", "AT BE DE ES FI FR GR IE IT NL PT XM"),
        "bond_spreads": Indicator(
            federal_reserve.SOURCE, federal_reserve.BOND_PREMIUM_DATASET, federal_reserve.TERMS,
            tuple(federal_reserve.BOND_PREMIUM_COLUMNS.values()), index=False,
            parse=federal_reserve.parse_bond_premium,
        ),
    }
)  # fmt: skip
"""Name -> indicator, in the order they are offered."""

INPUTS: Mapping[str, str] = {
    "bis_houses": bis_economy.BIS_HOUSES_DATASET,
    "bis_offices": bis_economy.BIS_COMMERCIAL_DATASET,
    "bis_currencies": bis_economy.BIS_EFFECTIVE_FX_DATASET,
    "bis_credit": bis_economy.BIS_CREDIT_DATASET,
    "bis_debt_service": bis_economy.BIS_DEBT_SERVICE_DATASET,
    "ecb_stress": ecb_stress.STRESS_DATASET,
    "commodities": world_bank.COMMODITY_DATASET,
    "us_bond_premium": federal_reserve.BOND_PREMIUM_DATASET,
}
"""Input name -> source dataset."""
INPUT_OF = {dataset: name for name, dataset in INPUTS.items()}


def input_specs() -> tuple[InputSpec, ...]:
    """Return the indicators' files, for the kind's schema."""
    return tuple(
        s.file(
            name,
            f"Source file of {dataset}, from the raw store (qrlab fetch).",
            f"File sorgente di {dataset}, dall'archivio dei dati grezzi (qrlab fetch).",
            required=False,
        )
        for name, dataset in INPUTS.items()
    )


def load(path: Path, name: str) -> tuple[pd.DataFrame, Dataset]:
    """Read one indicator: its lines by month or quarter end, and the dataset they come from.

    A daily one becomes the average of each month; the last month counts once the file holds a
    day of the next.
    """
    spec = INDICATORS[name]
    provenance = raw_provenance(path, source=spec.source, dataset=spec.dataset, terms=spec.terms)
    dataset = spec.parse(path.read_bytes(), provenance)
    data = dataset.data
    if spec.daily:
        monthly = data.resample("ME").mean().iloc[:-1]
        if monthly.empty:
            raise ValidationError(f"{name}: the file holds no whole month")
        data = monthly
    return data, dataset
