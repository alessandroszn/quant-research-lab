"""The tables of the two *explain* kinds: factors, parts, luck (design notes 22.19, 22.19b)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from qrlab.experiments.labels._words import (
    COMMON,
    IDX,
    NM,
    PV,
    K,
    Label,
    P,
    R,
    T,
    TableLabels,
    Y,
    _l,
)

__all__ = ["FACTORS", "TABLES"]

FACTORS: Mapping[str, tuple[str, str]] = {
    "market": ("Share market", "Mercato azionario"),
    "size": ("Size", "Dimensione"),
    "value": ("Value", "Valore"),
    "profitability": ("Profitability", "Redditività"),
    "investment": ("Investment", "Investimento"),
    "momentum": ("Momentum", "Momentum"),
}
"""The share factors' names; a factor built from a block has the block's."""

_FROM, _TO = "Interval from", "Interval to"
_FROM_IT, _TO_IT = "Intervallo da", "Intervallo a"
_ERROR = ("Standard error", "Errore standard")
_HOLM = _l(
    "p-value, Holm",
    "p-value, Holm",
    PV,
    "Corrected for the number of portfolios compared.",
    "Corretto per il numero di portafogli confrontati.",
)

_LAB: Mapping[tuple[str, str], TableLabels] = {
    ("explain_lab", "summary"): TableLabels(
        "The portfolios side by side",
        "I portafogli a confronto",
        {
            "yearly_cost": _l(
                "Yearly cost taken off",
                "Costo annuo tolto",
                P,
                "The cost typed for the portfolio; zero when none was.",
                "Il costo scritto per il portafoglio; zero se non ce n'è uno.",
            ),
        },
    ),
    ("explain_lab", "growth"): TableLabels(
        "Growth of 1",
        "Crescita di 1",
        {"date": COMMON["date"], "reference": _l("Reference", "Riferimento", IDX)},
        others=IDX,
        named=True,
    ),
    ("explain_lab", "exposures"): TableLabels(
        "What each portfolio depends on",
        "Da cosa dipende ogni portafoglio",
        {
            "factor": _l("Factor", "Fattore", NM),
            "sensitivity": _l(
                "Sensitivity",
                "Sensibilità",
                R,
                "How much the portfolio moved when the factor moved by 1 %, the others still.",
                "Quanto si è mosso il portafoglio quando il fattore si muoveva dell'1 %, a parità "
                "degli altri.",
            ),
            "standard_error": _l(*_ERROR, R),
            "lower": _l(_FROM, _FROM_IT, R),
            "upper": _l(_TO, _TO_IT, R),
            "tvalue": _l("t statistic", "Statistica t", R),
            "pvalue": _l("p-value", "p-value", PV),
            "factor_return": _l("The factor's yearly return", "Rendimento annuo del fattore", P),
            "contribution": _l(
                "Contribution a year",
                "Contributo all'anno",
                P,
                "The sensitivity times the factor's yearly return.",
                "La sensibilità per il rendimento annuo del fattore.",
            ),
        },
    ),
    ("explain_lab", "unexplained"): TableLabels(
        "What the factors leave unexplained",
        "Cosa resta senza spiegazione",
        {
            "excess_return": _l(
                "Yearly return above cash", "Rendimento annuo oltre la liquidità", P
            ),
            "explained": _l("Explained by the factors", "Spiegato dai fattori", P),
            "unexplained": _l(
                "Unexplained, a year",
                "Non spiegato, all'anno",
                P,
                "Not skill: luck, a missing factor, or a choice the factors do not see.",
                "Non è bravura: può essere fortuna, un fattore che manca o una scelta che i "
                "fattori non vedono.",
            ),
            "standard_error": _l(*_ERROR, P),
            "lower": _l(_FROM, _FROM_IT, P),
            "upper": _l(_TO, _TO_IT, P),
            "tvalue": _l("t statistic", "Statistica t", R),
            "pvalue": _l("p-value", "p-value", PV),
            "adjusted_pvalue": _HOLM,
            "r_squared": _l(
                "Share of the movements explained",
                "Quota dei movimenti spiegata",
                P,
                "The regression's R squared.",
                "L'R quadro della regressione.",
            ),
        },
    ),
    ("explain_lab", "rolling"): TableLabels(
        "Sensitivities over moving windows",
        "Sensibilità su finestre mobili",
        {
            "date": _l("Window up to", "Finestra fino al", T),
            **{name: _l(en, it, R) for name, (en, it) in FACTORS.items()},
            **{
                f"{name}_{edge}": _l(f"{en}, {e}", f"{it}, {i}", R)
                for name, (en, it) in FACTORS.items()
                for edge, e, i in (
                    ("lower", "interval from", "intervallo da"),
                    ("upper", "interval to", "intervallo a"),
                )
            },
        },
        others=R,
    ),
    ("explain_lab", "attribution"): TableLabels(
        "Where the difference in return comes from",
        "Da dove viene la differenza di rendimento",
        {
            "part": _l("Part", "Parte", T),
            "segment": _l("Of what", "Di cosa", T),
            "effect": _l(
                "Effect over the whole period",
                "Effetto su tutto il periodo",
                P,
                "In points of the whole period's return; the rows add up to the total.",
                "In punti del rendimento di tutto il periodo; le righe sommano al totale.",
            ),
        },
    ),
    ("explain_lab", "difference"): TableLabels(
        "Is the difference luck?",
        "La differenza è fortuna?",
        {
            "reference_sharpe": _l("Sharpe ratio, reference", "Indice di Sharpe, riferimento", R),
            "sharpe_difference": _l("Difference of the two", "Differenza fra i due", R),
            "standard_error": _l(*_ERROR, R),
            "lower": _l(_FROM, _FROM_IT, R),
            "upper": _l(_TO, _TO_IT, R),
            "pvalue": _l(
                "p-value",
                "p-value",
                PV,
                "How often luck alone would make a difference at least this large.",
                "Quanto spesso la sola fortuna farebbe una differenza almeno così grande.",
            ),
            "adjusted_pvalue": _HOLM,
            "smallest_visible": _l(
                "Smallest visible difference",
                "Minima differenza visibile",
                R,
                "The difference these years would find four times out of five.",
                "La differenza che questi anni scoprirebbero quattro volte su cinque.",
            ),
            "years_needed": _l(
                "Years needed for this one",
                "Anni necessari per questa",
                Y,
                "The years of data that would find a difference of this size four times out of "
                "five.",
                "Gli anni di dati che scoprirebbero una differenza così quattro volte su cinque.",
            ),
            "years": _l("Years of data", "Anni di dati", Y),
        },
    ),
    ("explain_lab", "other_block_lengths"): TableLabels(
        "The same test with other block lengths",
        "Lo stesso test con altre lunghezze dei blocchi",
        {
            "block_length": _l("Months drawn together", "Mesi estratti insieme", K),
            "pvalue": _l("p-value", "p-value", PV),
            "lower": _l(_FROM, _FROM_IT, R),
            "upper": _l(_TO, _TO_IT, R),
        },
    ),
    ("explain_lab", "warnings"): TableLabels(
        "What to be careful about",
        "A cosa fare attenzione",
        {"warning": _l("Warning", "Avviso", T)},
    ),
}

_VIEW = _l("Of what", "Di cosa", T)


def _real(table: str, en: str = "", it: str = "", **columns: Label) -> TableLabels:
    """Return a table of the lab as the real portfolio has it, with its title and new columns."""
    found = _LAB["explain_lab", table]
    kept = {k: v for k, v in found.columns.items() if k not in ("adjusted_pvalue", "yearly_cost")}
    return replace(found, en=en or found.en, it=it or found.it, columns={**columns, **kept})


_REAL: Mapping[tuple[str, str], TableLabels] = {
    ("explain_portfolio", "questions"): TableLabels(
        "The questions, and the months each one uses",
        "Le domande, e i mesi che usa ognuna",
        {
            "question": _l("Question", "Domanda", T),
            "view": _VIEW,
            "first": _l("From", "Da", T),
            "last": _l("To", "A", T),
            "left_out": _l("Why it was left out", "Perché è rimasta fuori", T),
        },
    ),
    ("explain_portfolio", "summary"): _real(
        "summary", "The portfolio and the reference", "Il portafoglio e il riferimento"
    ),
    ("explain_portfolio", "growth"): _real(
        "growth", portfolio=_l("Your portfolio", "Il tuo portafoglio", IDX)
    ),
    ("explain_portfolio", "exposures"): _real(
        "exposures", "What the portfolio depends on", "Da cosa dipende il portafoglio", view=_VIEW
    ),
    ("explain_portfolio", "unexplained"): _real("unexplained", view=_VIEW),
    ("explain_portfolio", "rolling"): _real("rolling", view=_VIEW),
    ("explain_portfolio", "today"): TableLabels(
        "Today's funds",
        "I fondi di oggi",
        {
            "weight": _l("Weight on the last day", "Peso nell'ultimo giorno", P),
            "first": _l("First whole month of prices", "Primo mese intero di prezzi", T),
        },
    ),
    ("explain_portfolio", "attribution"): _real("attribution"),
    ("explain_portfolio", "difference"): _real("difference"),
    ("explain_portfolio", "other_block_lengths"): _real("other_block_lengths"),
    ("explain_portfolio", "warnings"): _real("warnings"),
}
"""The real portfolio's tables (22.19b): the lab's, for one portfolio seen in two ways."""

TABLES: Mapping[tuple[str, str], TableLabels] = {**_LAB, **_REAL}
