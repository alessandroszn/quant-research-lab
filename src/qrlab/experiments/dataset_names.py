"""The building blocks' datasets in plain words (design note 14.6b, step R11).

The raw store knows a dataset by its code (``hicp_euro_area``, ``yc_aaa_spot_10y``,
``F-F_Research_Data_Factors``). The Data screen and Home show it by what it is, with its source
in brackets. A dataset not declared here is shown by its code.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType

from qrlab.data.jkp import JKP_AREAS, JKP_DATASETS
from qrlab.experiments.labels._economy import REGIONS

__all__ = ["DATASET_NAMES", "dataset_group", "dataset_name", "dataset_order", "dataset_role"]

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
        "Developed_5_Factors": (
            "Five share factors, developed markets (Kenneth R. French)",
            "Cinque fattori azionari, mercati sviluppati (Kenneth R. French)",
        ),
        "Developed_Mom_Factor": (
            "Momentum factor, developed markets (Kenneth R. French)",
            "Fattore momentum, mercati sviluppati (Kenneth R. French)",
        ),
        "Europe_5_Factors": (
            "Five share factors, Europe (Kenneth R. French)",
            "Cinque fattori azionari, Europa (Kenneth R. French)",
        ),
        "Europe_Mom_Factor": (
            "Momentum factor, Europe (Kenneth R. French)",
            "Fattore momentum, Europa (Kenneth R. French)",
        ),
        "F-F_Research_Data_5_Factors_2x3": (
            "Five share factors, United States (Kenneth R. French)",
            "Cinque fattori azionari, Stati Uniti (Kenneth R. French)",
        ),
        "F-F_Momentum_Factor": (
            "Momentum factor, United States (Kenneth R. French)",
            "Fattore momentum, Stati Uniti (Kenneth R. French)",
        ),
        "Japan_3_Factors": (
            "Japanese stock market and factors (Kenneth R. French)",
            "Mercato azionario giapponese e fattori (Kenneth R. French)",
        ),
        "Asia_Pacific_ex_Japan_3_Factors": (
            "Asia-Pacific stock markets without Japan, and factors (Kenneth R. French)",
            "Mercati azionari Asia-Pacifico senza Giappone, e fattori (Kenneth R. French)",
        ),
        "North_America_3_Factors": (
            "North American stock markets and factors (Kenneth R. French)",
            "Mercati azionari nordamericani e fattori (Kenneth R. French)",
        ),
        "Developed_ex_US_3_Factors": (
            "Developed stock markets without the US, and factors (Kenneth R. French)",
            "Mercati azionari sviluppati senza USA, e fattori (Kenneth R. French)",
        ),
        "F-F_International_Countries": (
            "Stock markets of single countries (Kenneth R. French)",
            "Mercati azionari dei singoli paesi (Kenneth R. French)",
        ),
        "10_Industry_Portfolios": (
            "US stocks by industry, 10 groups (Kenneth R. French)",
            "Azioni USA per settore, 10 gruppi (Kenneth R. French)",
        ),
        "6_Portfolios_2x3": (
            "US stocks by size and value (Kenneth R. French)",
            "Azioni USA per dimensione e valore (Kenneth R. French)",
        ),
        "Portfolios_Formed_on_ME": (
            "US stocks by size (Kenneth R. French)",
            "Azioni USA per dimensione (Kenneth R. French)",
        ),
        "eurofxref-hist": ("Euro exchange rates (ECB)", "Tassi di cambio dell'euro (BCE)"),
        "feds200628": (
            "US government yield curve (Federal Reserve Board)",
            "Curva dei titoli di Stato USA (Federal Reserve)",
        ),
        "feds200805": (
            "US inflation-linked yield curve, TIPS (Federal Reserve Board)",
            "Curva dei titoli USA indicizzati all'inflazione, TIPS (Federal Reserve)",
        ),
        "D7BT": (
            "UK consumer prices, CPI (Office for National Statistics)",
            "Prezzi al consumo britannici, CPI (Office for National Statistics)",
        ),
        "glcnominalmonthedata": (
            "UK government yield curve (Bank of England)",
            "Curva dei titoli di Stato britannici (Bank of England)",
        ),
        "sonia": (
            "SONIA overnight rate (Bank of England)",
            "Tasso overnight SONIA (Bank of England)",
        ),
        "snbimfra_gold": (
            "Gold reserves, value and fine ounces (Swiss National Bank)",
            "Riserve d'oro, valore e once (Banca nazionale svizzera)",
        ),
        "eurosystem_gold_value": (
            "Eurosystem gold reserves, value in euros (ECB)",
            "Riserve d'oro dell'Eurosistema, valore in euro (BCE)",
        ),
        "eurosystem_gold_ounces": (
            "Eurosystem gold reserves, fine ounces (ECB)",
            "Riserve d'oro dell'Eurosistema, once di fino (BCE)",
        ),
        "confederation_spot_rates": (
            "Swiss government yield curve (Swiss National Bank)",
            "Curva dei titoli di Stato svizzeri (Banca nazionale svizzera)",
        ),
        "nbb_olo_curve": (
            "Belgian government yield curve (National Bank of Belgium)",
            "Curva dei titoli di Stato belgi (Banca nazionale del Belgio)",
        ),
        "jgbcme_all": (
            "Japanese government bond yields, history (Ministry of Finance)",
            "Rendimenti dei titoli di Stato giapponesi, storico (Ministero delle Finanze)",
        ),
        "jgbcme": (
            "Japanese government bond yields, this month (Ministry of Finance)",
            "Rendimenti dei titoli di Stato giapponesi, mese in corso (Ministero delle Finanze)",
        ),
        "eonia": ("EONIA overnight rate (ECB)", "Tasso overnight EONIA (BCE)"),
        "estr": ("\N{EURO SIGN}STR overnight rate (ECB)", "Tasso overnight \N{EURO SIGN}STR (BCE)"),
        "hicp_euro_area": (
            "Euro-area inflation, HICP (ECB)",
            "Inflazione dell'area euro, HICP (BCE)",
        ),
        "Developed_6_Portfolios_ME_BE-ME": (
            "Developed-market stocks by size and value (Kenneth R. French)",
            "Azioni dei mercati sviluppati per dimensione e valore (Kenneth R. French)",
        ),
        "Developed_6_Portfolios_ME_OP": (
            "Developed-market stocks by size and profitability (Kenneth R. French)",
            "Azioni dei mercati sviluppati per dimensione e redditività (Kenneth R. French)",
        ),
        "Developed_6_Portfolios_ME_Prior_12_2": (
            "Developed-market stocks by size and past returns (Kenneth R. French)",
            "Azioni dei mercati sviluppati per dimensione e andamento passato (Kenneth R. French)",
        ),
        "Europe_6_Portfolios_ME_BE-ME": (
            "European stocks by size and value (Kenneth R. French)",
            "Azioni europee per dimensione e valore (Kenneth R. French)",
        ),
        "Europe_6_Portfolios_ME_OP": (
            "European stocks by size and profitability (Kenneth R. French)",
            "Azioni europee per dimensione e redditività (Kenneth R. French)",
        ),
        "Europe_6_Portfolios_ME_Prior_12_2": (
            "European stocks by size and past returns (Kenneth R. French)",
            "Azioni europee per dimensione e andamento passato (Kenneth R. French)",
        ),
        "Emerging_Markets_6_Portfolios_ME_BE-ME": (
            "Emerging-market stocks by size and value (Kenneth R. French)",
            "Azioni dei mercati emergenti per dimensione e valore (Kenneth R. French)",
        ),
        "Emerging_Markets_6_Portfolios_ME_OP": (
            "Emerging-market stocks by size and profitability (Kenneth R. French)",
            "Azioni dei mercati emergenti per dimensione e redditività (Kenneth R. French)",
        ),
        "Emerging_Markets_6_Portfolios_ME_Prior_12_2": (
            "Emerging-market stocks by size and past returns (Kenneth R. French)",
            "Azioni dei mercati emergenti per dimensione e andamento passato (Kenneth R. French)",
        ),
        "6_Portfolios_ME_OP_2x3": (
            "US stocks by size and profitability (Kenneth R. French)",
            "Azioni USA per dimensione e redditività (Kenneth R. French)",
        ),
        "6_Portfolios_ME_Prior_12_2": (
            "US stocks by size and past returns (Kenneth R. French)",
            "Azioni USA per dimensione e andamento passato (Kenneth R. French)",
        ),
        "Portfolios_Formed_on_VAR": (
            "US stocks by volatility (Kenneth R. French)",
            "Azioni USA per volatilità (Kenneth R. French)",
        ),
        "Portfolios_Formed_on_D-P": (
            "US stocks by dividend yield (Kenneth R. French)",
            "Azioni USA per dividendo (Kenneth R. French)",
        ),
        "49_Industry_Portfolios": (
            "US stocks by industry, 49 groups (Kenneth R. French)",
            "Azioni USA per settore, 49 gruppi (Kenneth R. French)",
        ),
        "WS_XRU": (
            "Exchange rates of the world since the 1950s (BIS)",
            "Tassi di cambio del mondo dagli anni Cinquanta (BRI)",
        ),
        "WS_CBPOL": (
            "Central banks' policy rates (BIS)",
            "Tassi ufficiali delle banche centrali (BRI)",
        ),
        "WS_LONG_CPI": (
            "Consumer prices of the world, long series (BIS)",
            "Prezzi al consumo del mondo, serie lunghe (BRI)",
        ),
        "prc_hicp_minr": (
            "Consumer prices by country, HICP (Eurostat)",
            "Prezzi al consumo per Paese, HICP (Eurostat)",
        ),
        "CHAW": (
            "UK retail prices, RPI (Office for National Statistics)",
            "Prezzi al dettaglio britannici, RPI (Office for National Statistics)",
        ),
        "glcrealmonthedata": (
            "UK inflation-linked yield curve (Bank of England)",
            "Curva dei titoli britannici indicizzati all'inflazione (Bank of England)",
        ),
        "saron": (
            "SARON overnight rate (Swiss National Bank)",
            "Tasso overnight SARON (Banca nazionale svizzera)",
        ),
        "boj_call_rate": (
            "Overnight call rate (Bank of Japan)",
            "Tasso overnight in yen (Banca del Giappone)",
        ),
        "corra": (
            "CORRA overnight rate (Bank of Canada)",
            "Tasso overnight CORRA (Banca del Canada)",
        ),
        "WS_SPP": ("House prices by country (BIS)", "Prezzi delle case per Paese (BRI)"),
        "WS_CPP": (
            "Prices of offices and shops by country (BIS)",
            "Prezzi di uffici e negozi per Paese (BRI)",
        ),
        "WS_EER": (
            "Strength of the currencies, by country (BIS)",
            "Forza delle valute, per Paese (BRI)",
        ),
        "WS_TC": ("Debt over GDP by country (BIS)", "Debiti sul PIL per Paese (BRI)"),
        "WS_DSR": (
            "What debts take of income, by country (BIS)",
            "Quanto reddito va in rate, per Paese (BRI)",
        ),
        "ciss": ("Financial stress by country (ECB)", "Tensione finanziaria per Paese (BCE)"),
        "pink_sheet": (
            "Commodity price indices (World Bank)",
            "Indici dei prezzi delle materie prime (Banca Mondiale)",
        ),
        "ebp": (
            "What US companies pay above the state (Federal Reserve)",
            "Quanto pagano le imprese USA in più dello Stato (Federal Reserve)",
        ),
        **{
            f"jkp_{area}_{what}": (
                f"{en}, {REGIONS[name][0]} (Global Factor Data)",
                f"{it}, {REGIONS[name][1]} (Global Factor Data)",
            )
            for name, area in JKP_AREAS.items()
            for what, en, it in (
                ("market", "Share market", "Mercato azionario"),
                ("themes", "Share factors by theme", "Fattori azionari per tema"),
            )
        },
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
        re.compile(r"CUUR0000SA0_(\d{4})_(\d{4})"),
        "US consumer prices, CPI-U, {first} to {last} (Bureau of Labor Statistics)",
        "Prezzi al consumo USA, CPI-U, dal {first} al {last} (Bureau of Labor Statistics)",
    ),
    (
        re.compile(r"bund_spot_(\d+)y"),
        "German government yield, {years} (Bundesbank)",
        "Rendimento dei titoli di Stato tedeschi, {years} (Bundesbank)",
    ),
    (
        re.compile(r"hqm_end_of_month_(\d{4})_(\d{4})"),
        "US company bond yield curve, {first} to {last} (US Treasury)",
        "Curva delle obbligazioni aziendali USA, dal {first} al {last} (Tesoro USA)",
    ),
    (
        re.compile(r"EIOPA_RFR_(\d{4})(\d{2})\d{2}"),
        "Euro swap curve at the end of {last}/{first} (EIOPA)",
        "Curva degli swap in euro a fine {last}/{first} (EIOPA)",
    ),
)

_GROUPS = (
    ("Euro AAA government yields, by maturity (ECB)",
     "Rendimenti dei titoli di Stato AAA in euro, per scadenza (BCE)"),
    ("US consumer prices, CPI-U, by decade (Bureau of Labor Statistics)",
     "Prezzi al consumo USA, CPI-U, per decennio (Bureau of Labor Statistics)"),
    ("German government yields, by maturity (Bundesbank)",
     "Rendimenti dei titoli di Stato tedeschi, per scadenza (Bundesbank)"),
    ("US company bond yield curve, by five years (US Treasury)",
     "Curva delle obbligazioni aziendali USA, a quinquenni (Tesoro USA)"),
    ("Euro swap curves, by month (EIOPA)", "Curve degli swap in euro, per mese (EIOPA)"),
)  # fmt: skip
"""One name for each of :data:`_CURVES`, in its order: the many files of one series."""


def dataset_group(dataset: str, language: str) -> str | None:
    """Return the name of the curve or series a dataset is one piece of; ``None`` for others."""
    for (pattern, _, _), names in zip(_CURVES, _GROUPS, strict=True):
        if pattern.fullmatch(dataset):
            return names[language == "it"]
    return None


_ROLES = {
    "EIOPA_RFR": ("the swaps", "gli swap"),
    "eurofxref-hist": ("every conversion between currencies", "ogni conversione tra valute"),
    "hicp_euro_area": ("every value after euro inflation",
                       "ogni valore al netto dell'inflazione in euro"),
    **dict.fromkeys(
        ("WS_SPP", "WS_CPP", "WS_EER", "WS_TC", "WS_DSR", "ciss", "pink_sheet", "ebp"),
        ("the Economy page", "la pagina Economia"),
    ),
    **dict.fromkeys(JKP_DATASETS, ("share factors by country", "i fattori azionari per Paese")),
    "WS_XRU": ("results in euros before 1999, when you ask for them",
               "i risultati in euro prima del 1999, quando li chiedi"),
    "WS_LONG_CPI": ("inflation in euros before 1996, when you ask for it",
                    "l'inflazione in euro prima del 1996, quando la chiedi"),
}  # fmt: skip


def dataset_role(dataset: str, language: str) -> str:
    """Return what a dataset is read for besides the blocks built on it; empty for most."""
    key = "EIOPA_RFR" if dataset.startswith("EIOPA_RFR_") else dataset
    return _ROLES[key][language == "it"] if key in _ROLES else ""


def dataset_order(dataset: str) -> tuple[int, ...]:
    """Return the numbers in a piece's code (2 years before 10), to list a curve in order."""
    return tuple(int(n) for n in re.findall(r"\d+", dataset))


def dataset_name(dataset: str, language: str) -> str:
    """Return a dataset in plain words in ``language`` (``"en"`` or ``"it"``); else its code."""
    italian = language == "it"
    if dataset in DATASET_NAMES:
        return DATASET_NAMES[dataset][italian]
    for pattern, en, it in _CURVES:
        match = pattern.fullmatch(dataset)
        if match and match.lastindex == 2:  # a decade of the US CPI, a year and a month
            first, last = match.groups()
            return (it if italian else en).format(first=first, last=last)
        if match:
            count = int(match.group(1))
            years = (
                f"{count} ann{'o' if count == 1 else 'i'}"
                if italian
                else f"{count} year{'' if count == 1 else 's'}"
            )
            return (it if italian else en).format(years=years)
    return dataset
