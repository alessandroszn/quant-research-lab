"""The words of the economy's series and of the factors area by area (design note 22.22, D)."""

from __future__ import annotations

from collections.abc import Mapping

from qrlab.experiments.labels._explain import FACTORS
from qrlab.experiments.labels._words import IDX, PV, K, N, P, R, T, TableLabels, _l

__all__ = ["ALL_FACTORS", "AREAS", "INDICATORS", "LINES", "REGIONS", "TABLES"]

_Words = tuple[str, str]  # English, Italian

AREAS: Mapping[str, _Words] = {
    "4T": ("Emerging economies", "Economie emergenti"),
    "5A": ("All reporting economies", "Tutte le economie censite"),
    "5R": ("Advanced economies", "Economie avanzate"),
    "AE": ("United Arab Emirates", "Emirati Arabi Uniti"),
    "AR": ("Argentina", "Argentina"),
    "AT": ("Austria", "Austria"),
    "AU": ("Australia", "Australia"),
    "BA": ("Bosnia and Herzegovina", "Bosnia ed Erzegovina"),
    "BE": ("Belgium", "Belgio"),
    "BG": ("Bulgaria", "Bulgaria"),
    "BR": ("Brazil", "Brasile"),
    "CA": ("Canada", "Canada"),
    "CH": ("Switzerland", "Svizzera"),
    "CL": ("Chile", "Cile"),
    "CN": ("China", "Cina"),
    "CO": ("Colombia", "Colombia"),
    "CY": ("Cyprus", "Cipro"),
    "CZ": ("Czechia", "Cechia"),
    "DE": ("Germany", "Germania"),
    "DK": ("Denmark", "Danimarca"),
    "DZ": ("Algeria", "Algeria"),
    "EE": ("Estonia", "Estonia"),
    "ES": ("Spain", "Spagna"),
    "FI": ("Finland", "Finlandia"),
    "FR": ("France", "Francia"),
    "G2": ("G20 economies", "Economie del G20"),
    "GB": ("United Kingdom", "Regno Unito"),
    "GR": ("Greece", "Grecia"),
    "HK": ("Hong Kong", "Hong Kong"),
    "HR": ("Croatia", "Croazia"),
    "HU": ("Hungary", "Ungheria"),
    "ID": ("Indonesia", "Indonesia"),
    "IE": ("Ireland", "Irlanda"),
    "IL": ("Israel", "Israele"),
    "IN": ("India", "India"),
    "IS": ("Iceland", "Islanda"),
    "IT": ("Italy", "Italia"),
    "JP": ("Japan", "Giappone"),
    "KR": ("South Korea", "Corea del Sud"),
    "LT": ("Lithuania", "Lituania"),
    "LU": ("Luxembourg", "Lussemburgo"),
    "LV": ("Latvia", "Lettonia"),
    "MA": ("Morocco", "Marocco"),
    "MK": ("North Macedonia", "Macedonia del Nord"),
    "MT": ("Malta", "Malta"),
    "MX": ("Mexico", "Messico"),
    "MY": ("Malaysia", "Malaysia"),
    "NL": ("Netherlands", "Paesi Bassi"),
    "NO": ("Norway", "Norvegia"),
    "NZ": ("New Zealand", "Nuova Zelanda"),
    "PE": ("Peru", "Perù"),
    "PH": ("Philippines", "Filippine"),
    "PL": ("Poland", "Polonia"),
    "PT": ("Portugal", "Portogallo"),
    "RO": ("Romania", "Romania"),
    "RS": ("Serbia", "Serbia"),
    "RU": ("Russia", "Russia"),
    "SA": ("Saudi Arabia", "Arabia Saudita"),
    "SE": ("Sweden", "Svezia"),
    "SG": ("Singapore", "Singapore"),
    "SI": ("Slovenia", "Slovenia"),
    "SK": ("Slovakia", "Slovacchia"),
    "TH": ("Thailand", "Thailandia"),
    "TR": ("Türkiye", "Turchia"),
    "TW": ("Taiwan", "Taiwan"),
    "US": ("United States", "Stati Uniti"),
    "XM": ("Euro area", "Area euro"),
    "XW": ("World", "Mondo"),
    "ZA": ("South Africa", "Sudafrica"),
}
"""The two-letter codes of the BIS."""

LINES: Mapping[str, _Words] = {
    **AREAS,
    "commodities": ("All commodities", "Tutte le materie prime"),
    "energy": ("Energy", "Energia"),
    "non_energy": ("Everything but energy", "Tutto tranne l'energia"),
    "agriculture": ("Agriculture", "Agricoltura"),
    "beverages": ("Coffee, cocoa and tea", "Caffè, cacao e tè"),
    "food": ("Food", "Alimentari"),
    "raw_materials": ("Timber, cotton and rubber", "Legname, cotone e gomma"),
    "fertilizers": ("Fertilisers", "Fertilizzanti"),
    "metals": ("Industrial metals", "Metalli industriali"),
    "precious_metals": ("Precious metals", "Metalli preziosi"),
    "credit_spread": ("Extra yield over the state's", "Rendimento in più dello Stato"),
    "excess_premium": (
        "The part expected defaults do not explain",
        "La parte che i fallimenti attesi non spiegano",
    ),
}
"""Every line of the kind ``economy``: an area, or a part of an indicator."""

INDICATORS: Mapping[str, _Words] = {
    "house_prices": ("House prices", "Prezzi delle case"),
    "house_prices_real": (
        "House prices after inflation",
        "Prezzi delle case tolta l'inflazione",
    ),
    "commercial_prices": ("Prices of offices and shops", "Prezzi di uffici e negozi"),
    "commodity_prices": ("Commodity prices, in dollars", "Prezzi delle materie prime, in dollari"),
    "currency_strength": ("Strength of the currency", "Forza della valuta"),
    "currency_strength_real": (
        "Strength of the currency after inflation",
        "Forza della valuta tolta l'inflazione",
    ),
    "credit_private": (
        "Debt of households and companies, over GDP",
        "Debiti di famiglie e imprese, sul PIL",
    ),
    "credit_households": ("Debt of households, over GDP", "Debiti delle famiglie, sul PIL"),
    "credit_companies": ("Debt of companies, over GDP", "Debiti delle imprese, sul PIL"),
    "credit_government": ("Public debt, over GDP", "Debito pubblico, sul PIL"),
    "debt_service": ("Debt payments, over income", "Rate dei debiti, sul reddito"),
    "debt_service_households": (
        "Debt payments of households, over income",
        "Rate dei debiti delle famiglie, sul reddito",
    ),
    "financial_stress": ("Financial stress", "Tensione finanziaria"),
    "government_stress": ("Stress of government bonds", "Tensione sui titoli di Stato"),
    "bond_spreads": (
        "What US companies pay above the state",
        "Quanto pagano le imprese USA in più dello Stato",
    ),
}
"""The kind ``economy``'s indicators."""

REGIONS: Mapping[str, _Words] = {
    "italy": AREAS["IT"], "germany": AREAS["DE"], "france": AREAS["FR"],
    "united_kingdom": AREAS["GB"], "spain": AREAS["ES"], "netherlands": AREAS["NL"],
    "switzerland": AREAS["CH"], "sweden": AREAS["SE"], "united_states": AREAS["US"],
    "japan": AREAS["JP"], "developed": ("Developed countries", "Paesi sviluppati"),
    "emerging": ("Emerging countries", "Paesi emergenti"), "world": AREAS["XW"],
    "world_ex_us": ("World without the US", "Mondo senza Stati Uniti"),
}  # fmt: skip
"""The areas of Global Factor Data."""

ALL_FACTORS: Mapping[str, _Words] = {
    "market": FACTORS["market"],
    "accruals": ("Low accruals", "Utili di cassa"),
    "debt_issuance": ("Little new debt", "Poco debito nuovo"),
    "investment": FACTORS["investment"],
    "low_leverage": ("Low leverage", "Poca leva"),
    "low_risk": ("Low risk", "Basso rischio"),
    "momentum": FACTORS["momentum"],
    "profit_growth": ("Profit growth", "Crescita degli utili"),
    "profitability": FACTORS["profitability"],
    "quality": ("Quality", "Qualità"),
    "seasonality": ("Seasonality", "Stagionalità"),
    "short_term_reversal": ("Short-term reversal", "Inversione a breve"),
    "size": FACTORS["size"],
    "value": FACTORS["value"],
}
"""The market and the 13 themes."""

_POINTS = ("In points: the later value minus the earlier one.",
           "In punti: il valore dopo meno quello prima.")  # fmt: skip
_COUNTED = (
    "How many of the earlier values were lower than the one at the start of the fall.",
    "Quanti dei valori precedenti erano più bassi di quello all'inizio della caduta.",
)
_CORRECTED = ("Corrected for how many averages are tested together.",
              "Corretto per quante medie si provano insieme.")  # fmt: skip

TABLES: Mapping[tuple[str, str], TableLabels] = {
    ("economy", "levels"): TableLabels(
        "The lines, 100 at the start",
        "Le linee, 100 all'inizio",
        {"date": _l("Date", "Data", T), **{k: _l(*w, N) for k, w in LINES.items()}},
        others=N,
    ),
    ("economy", "shares"): TableLabels(
        "The lines, date by date",
        "Le linee, data per data",
        {"date": _l("Date", "Data", T), **{k: _l(*w, P) for k, w in LINES.items()}},
        others=P,
    ),
    ("economy", "summary"): TableLabels(
        "Where each one stands",
        "A che punto è ognuna",
        {
            "line": _l("Line", "Linea", T),
            "first_date": _l("From", "Dal", T),
            "last_date": _l("Last value of", "Ultimo valore di", T),
            "latest_level": _l("Last value, 100 at the start", "Ultimo valore, 100 all'inizio",
                               N),
            "latest_share": _l("Last value", "Ultimo valore", P),
            "change_1y": _l("Change in a year", "Variazione in un anno", P),
            "change_5y": _l("Change in five years", "Variazione in cinque anni", P),
            "change_whole": _l("Change since the start", "Variazione dall'inizio", P),
            "difference_1y": _l("Difference in a year", "Differenza in un anno", P, *_POINTS),
            "difference_5y": _l("Difference in five years", "Differenza in cinque anni", P,
                                *_POINTS),
            "difference_whole": _l("Difference since the start", "Differenza dall'inizio", P,
                                   *_POINTS),
            "highest_on": _l("Highest in", "Massimo a", T),
            "highest_level": _l("Highest value", "Valore massimo", N),
            "highest_share": _l("Highest value", "Valore massimo", P),
            "below_highest": _l("Distance from the highest", "Distanza dal massimo", P),
        },
    ),
    ("economy", "falls"): TableLabels(
        "The portfolio's worst falls",
        "Le cadute peggiori del portafoglio",
        {
            "fall": _l("Fall", "Caduta", K),
            "began": _l("Began after", "Iniziata dopo", T),
            "lowest_month": _l("Lowest in", "Punto più basso", T),
            "recovered": _l("Recovered in", "Recuperata a", T),
            "depth": _l("Depth", "Profondità", P),
        },
    ),
    ("economy", "around_falls"): TableLabels(
        "How things stood when each fall began",
        "Com'erano le cose quando è iniziata ogni caduta",
        {
            "fall": _l("Fall", "Caduta", K),
            "line": _l("Line", "Linea", T),
            "share_at_start": _l("Value at the start", "Valore all'inizio", P),
            "change_before": _l("Change in the year before", "Variazione nell'anno prima", P),
            "change_during": _l("Change during the fall", "Variazione durante la caduta", P),
            "difference_before": _l("Difference in the year before", "Differenza nell'anno prima",
                                    P, *_POINTS),
            "difference_during": _l("Difference during the fall", "Differenza durante la caduta",
                                    P, *_POINTS),
            "higher_than": _l("Higher than this share of its past",
                              "Più alto di questa quota del suo passato", P, *_COUNTED),
        },
    ),
    ("factor_premia", "premia"): TableLabels(
        "What each factor paid",
        "Quanto ha pagato ogni fattore",
        {
            "area": _l("Country or region", "Paese o regione", T),
            "factor": _l("Factor", "Fattore", T),
            "first_month": _l("From", "Dal", T),
            "last_month": _l("To", "Al", T),
            "months": _l("Months", "Mesi", K),
            "premium": _l("Average a year", "Media all'anno", P,
                          "The monthly average times 12, in dollars, before every cost.",
                          "La media mensile per 12, in dollari, prima di ogni costo."),
            "volatility": _l("Volatility a year", "Volatilità annua", P),
            "sharpe": _l("Sharpe ratio", "Indice di Sharpe", R),
            "tvalue": _l("t statistic", "Statistica t", R),
            "pvalue": _l("p-value", "p-value", PV,
                         "How often luck alone would make an average this far from zero.",
                         "Quanto spesso la sola fortuna farebbe una media così lontana da zero."),
            "adjusted_pvalue": _l("Corrected p-value", "p-value corretto", PV, *_CORRECTED),
            "significant": _l("More than luck", "Più che fortuna", T,
                              "After the correction, at the significance you chose.",
                              "Dopo la correzione, alla significatività che hai scelto."),
        },
    ),
    ("factor_premia", "cumulative"): TableLabels(
        "Growth of 1 in each factor",
        "Crescita di 1 in ogni fattore",
        {"date": _l("Date", "Data", T), "area": _l("Country or region", "Paese o regione", T),
         **{k: _l(*w, IDX) for k, w in ALL_FACTORS.items()}},
        others=IDX,
    ),
    ("factor_premia", "periods"): TableLabels(
        "Before and after",
        "Prima e dopo",
        {
            "area": _l("Country or region", "Paese o regione", T),
            "factor": _l("Factor", "Fattore", T),
            "months_before": _l("Months before", "Mesi prima", K),
            "months_after": _l("Months after", "Mesi dopo", K),
            "premium_before": _l("Average a year, before", "Media all'anno, prima", P),
            "premium_after": _l("Average a year, after", "Media all'anno, dopo", P),
            "difference": _l("Difference", "Differenza", P),
            "tvalue": _l("t statistic", "Statistica t", R),
            "pvalue": _l("p-value", "p-value", PV,
                         "How often luck alone would make a difference this large.",
                         "Quanto spesso la sola fortuna farebbe una differenza così grande."),
        },
    ),
}  # fmt: skip
