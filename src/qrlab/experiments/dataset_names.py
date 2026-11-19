"""The building blocks' datasets in plain words (design note 14.6b, step R11).

The raw store knows a dataset by its code (``hicp_euro_area``, ``yc_aaa_spot_10y``,
``F-F_Research_Data_Factors``). The Data screen and Home show it by what it is, with its source
in brackets. A dataset not declared here is shown by its code.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType

__all__ = ["DATASET_NAMES", "dataset_name"]

DATASET_NAMES: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "F-F_Research_Data_Factors": (
            "US stock market and factors (Kenneth R. French)",
            "Mercato azionario USA e fattori (Kenneth R. French)",
        ),
        "Developed_3_Factors": (
            "Developed stock markets and factors (Kenneth R. French)",
            "Mercati azionari sviluppati e fattori (Kenneth R. French)",
        ),
        "Europe_3_Factors": (
            "European stock markets and factors (Kenneth R. French)",
            "Mercati azionari europei e fattori (Kenneth R. French)",
        ),
        "Emerging_5_Factors": (
            "Emerging stock markets and factors (Kenneth R. French)",
            "Mercati azionari emergenti e fattori (Kenneth R. French)",
        ),
        "eurofxref-hist": ("Euro exchange rates (ECB)", "Tassi di cambio dell'euro (BCE)"),
        "eonia": ("EONIA overnight rate (ECB)", "Tasso overnight EONIA (BCE)"),
        "estr": ("\N{EURO SIGN}STR overnight rate (ECB)", "Tasso overnight \N{EURO SIGN}STR (BCE)"),
        "hicp_euro_area": (
            "Euro-area inflation, HICP (ECB)",
            "Inflazione dell'area euro, HICP (BCE)",
        ),
        "JSTdatasetR6": (
            "Jordà-Schularick-Taylor macro-history database",
            "Banca dati macrostorica Jordà-Schularick-Taylor",
        ),
    }
)
"""Dataset code -> (English, Italian); the yield curves are named by their maturity below."""

_CURVES = (
    (
        re.compile(r"yc_aaa_spot_(\d+)y"),
        "Euro AAA government yield, {years} (ECB)",
        "Rendimento dei titoli di Stato AAA in euro, {years} (BCE)",
    ),
    (
        re.compile(r"bund_spot_(\d+)y"),
        "German government yield, {years} (Bundesbank)",
        "Rendimento dei titoli di Stato tedeschi, {years} (Bundesbank)",
    ),
)


def dataset_name(dataset: str, language: str) -> str:
    """Return a dataset in plain words in ``language`` (``"en"`` or ``"it"``); else its code."""
    italian = language == "it"
    if dataset in DATASET_NAMES:
        return DATASET_NAMES[dataset][italian]
    for pattern, en, it in _CURVES:
        match = pattern.fullmatch(dataset)
        if match:
            count = int(match.group(1))
            years = (
                f"{count} ann{'o' if count == 1 else 'i'}"
                if italian
                else f"{count} year{'' if count == 1 else 's'}"
            )
            return (it if italian else en).format(years=years)
    return dataset
