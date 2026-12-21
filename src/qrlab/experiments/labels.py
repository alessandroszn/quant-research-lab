"""Labels and units of every output, in Italian and English (design note 14.6b, step R2).

Each analysis writes tables and scalars whose columns are named for code (``p_goal``,
``annual_volatility``). This module says what each one is, in words a person uses, and in
which unit it is written, so that the app, the command line and the reports show the same
thing:

- **per table:** a title, and a label and unit for each column. A column name can mean
  different things in different tables (``developed_equity`` is a growth index in one, a
  weight in another, a correlation in a third), so tables override the common glossary;
- **dynamic columns:** columns named after blocks, candidates or bands follow a rule
  (``balanced_p50`` is *balanced, 50th percentile*);
- **scalars:** the same, per kind.

Nothing here computes a number: :func:`format_value` only writes one in a unit and a
language. A fraction in ``percent`` is shown times 100 (``0.0287`` is ``2,9 %``).
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

from qrlab.blocks import CATALOGUE
from qrlab.reporting.formatting import (
    Language,
    format_number,
    format_percent,
    format_significant,
    style_for,
)

__all__ = [
    "ADVICE_NOTE",
    "COMMON",
    "KIND_NOTES",
    "SCALARS",
    "TABLES",
    "Label",
    "Note",
    "TableLabels",
    "Unit",
    "column_label",
    "format_value",
    "kind_notes",
    "scalar_label",
    "table_title",
]


class Unit(Enum):
    """How a value is written."""

    PERCENT = "percent"  # a fraction shown as a percentage
    MONEY = "money"  # an amount in the run's currency
    INDEX = "index"  # a growth index (1 = the start)
    RATIO = "ratio"  # a dimensionless ratio (Sharpe, bets, a share above 1)
    CORRELATION = "correlation"
    NUMBER = "number"  # anything else numeric
    COUNT = "count"
    YEARS = "years"
    PERIODS = "periods"
    PVALUE = "pvalue"
    TEXT = "text"  # also dates and periods written as text
    BLOCK = "block"  # a building block's id, shown by its name in the catalogue
    SETTING = "setting"  # a setting of the backtest lab by its key, shown by its name
    BOOL = "bool"


@dataclass(frozen=True)
class Label:
    """What a column or scalar is, in both languages, and its unit."""

    en: str
    it: str
    unit: Unit
    help_en: str = ""
    help_it: str = ""

    def text(self, language: str) -> str:
        """Return the label in ``language`` (``it`` or ``en``)."""
        return self.it if language == "it" else self.en


def _l(en: str, it: str, unit: Unit, help_en: str = "", help_it: str = "") -> Label:
    return Label(en, it, unit, help_en, help_it)


P, M, IDX, R, C, N = Unit.PERCENT, Unit.MONEY, Unit.INDEX, Unit.RATIO, Unit.CORRELATION, Unit.NUMBER
K, Y, PER, PV, T, B = Unit.COUNT, Unit.YEARS, Unit.PERIODS, Unit.PVALUE, Unit.TEXT, Unit.BOOL
S = Unit.SETTING
BLK = Unit.BLOCK

COMMON: Mapping[str, Label] = {
    "": _l("", "", T),
    "Unnamed: 0": _l("", "", T),
    "date": _l("Date", "Data", T),
    "block": _l("Building block", "Mattone", BLK),
    "asset": _l("Asset", "Attivo", T),
    "asset_class": _l("Asset class", "Classe di attivo", T),
    "candidate": _l("Candidate", "Candidato", T),
    "portfolio": _l("Portfolio", "Portafoglio", T),
    "method": _l("Method", "Metodo", T),
    "shock": _l("Shock", "Shock", T),
    "scenario": _l("Scenario", "Scenario", T),
    "episode": _l("Episode", "Episodio", T),
    "description": _l("Description", "Descrizione", T),
    "note": _l("Note", "Nota", T),
    "notes": _l("Notes", "Note", T),
    "source": _l("Source", "Fonte", T),
    "sources": _l("Sources", "Fonti", T),
    "currency": _l("Currency", "Valuta", T),
    "country": _l("Country", "Paese", T),
    "sector": _l("Sector", "Settore", T),
    "isin": _l("ISIN", "ISIN", T),
    "issuer": _l("Issuer", "Emittente", T),
    "security": _l("Security", "Titolo", T),
    "name": _l("Name", "Nome", T),
    "name_en": _l("Name (English)", "Nome (inglese)", T),
    "name_it": _l("Name (Italian)", "Nome (italiano)", T),
    "holding": _l("Holding", "Posizione", T),
    "kind": _l("Kind", "Tipo", T),
    "weight": _l("Weight", "Peso", P),
    "horizon_years": _l("Horizon (years)", "Orizzonte (anni)", Y),
    "years": _l("Years", "Anni", Y),
    "months": _l("Months", "Mesi", K),
    "periods": _l("Periods", "Periodi", K),
    "windows": _l("Windows", "Finestre", K),
    "cohorts": _l("Cohorts", "Coorti", K),
    "origins": _l("Origins", "Origini", K),
    "independent_origins": _l(
        "Independent origins",
        "Origini indipendenti",
        K,
        "Non-overlapping origins: the only ones tested.",
        "Origini che non si sovrappongono: le sole su cui si fanno i test.",
    ),
    "trades": _l("Trades", "Operazioni", K),
    "resamples": _l("Resamples", "Ricampionamenti", K),
    "failed": _l("Failed", "Falliti", K),
    "tests_in_run": _l("Tests in the run", "Test nell'esecuzione", K),
    "annualised_return": _l("Annualised return", "Rendimento annualizzato", P),
    "annualised_volatility": _l("Annualised volatility", "Volatilità annualizzata", P),
    "annual_volatility": _l("Annual volatility", "Volatilità annua", P),
    "annual_return": _l("Annual return", "Rendimento annuo", P),
    "annual_mean": _l("Annual mean", "Media annua", P),
    "annual_mean_log_return": _l("Annual mean (log return)", "Media annua (rendimento log)", P),
    "standard_error_of_mean": _l(
        "Standard error of the mean",
        "Errore standard della media",
        P,
        "How far the window's mean may be from the true one.",
        "Quanto la media della finestra può distare da quella vera.",
    ),
    "max_drawdown": _l("Deepest fall", "Caduta massima", P),
    "worst_drawdown": _l("Deepest fall", "Caduta massima", P),
    "worst_real_drawdown": _l("Deepest real fall", "Caduta reale massima", P),
    "total_return": _l("Total return", "Rendimento totale", P),
    "final_value": _l("Final value", "Valore finale", M),
    "final_real_value": _l("Final value, today's money", "Valore finale, in soldi di oggi", M),
    "nominal_return": _l("Nominal return", "Rendimento nominale", P),
    "real_return": _l("Real return", "Rendimento reale", P),
    "value_change": _l("Change in value", "Variazione di valore", M),
    "real_value_change": _l("Change in value, real", "Variazione di valore, reale", M),
    "contribution": _l("Contribution", "Contributo", P),
    "shocked_return": _l("Shocked return", "Rendimento sotto shock", P),
    "rules": _l("Rules applied", "Regole applicate", T),
    "shocked": _l("Shocked", "Colpito", B),
    "p_goal": _l("Chance of the goal", "Probabilità dell'obiettivo", P),
    "p_goal_se": _l("Standard error (goal)", "Errore standard (obiettivo)", P),
    "p_depleted": _l("Chance of running out", "Probabilità di esaurire", P),
    "reverse_distance": _l(
        "Reverse stress: distance of the largest loss (standard deviations)",
        "Stress inverso: distanza della perdita più grande (deviazioni standard)",
        N,
    ),
    "p_depleted_se": _l("Standard error (running out)", "Errore standard (esaurimento)", P),
    "median_depletion_period": _l(
        "Median period of running out", "Periodo mediano di esaurimento", PER
    ),
    "mean_real": _l("Mean final wealth, real", "Patrimonio finale medio, reale", M),
    "mean_real_se": _l("Standard error (mean)", "Errore standard (media)", M),
    "sequence_worst": _l(
        "Worst early sequence: final wealth", "Peggior sequenza iniziale: patrimonio finale", M
    ),
    "sequence_best": _l(
        "Best early sequence: final wealth", "Miglior sequenza iniziale: patrimonio finale", M
    ),
    "share_higher": _l("Share of paths ahead", "Quota di percorsi in vantaggio", P),
    "share_higher_se": _l("Standard error (share)", "Errore standard (quota)", P),
    "mean_difference": _l("Mean difference", "Differenza media", M),
    "mean_difference_se": _l("Standard error (difference)", "Errore standard (differenza)", M),
    "reference": _l("Compared with", "Confrontato con", T),
    "effective_bets": _l(
        "Effective bets",
        "Scommesse effettive",
        R,
        "How many independent bets the portfolio really makes.",
        "Quante scommesse indipendenti fa davvero il portafoglio.",
    ),
    "sharpe": _l("Sharpe ratio", "Indice di Sharpe", R),
    "es_per_period": _l(
        "Expected shortfall (one period)",
        "Expected shortfall (un periodo)",
        P,
        "The average loss in the worst periods.",
        "La perdita media nei periodi peggiori.",
    ),
    "volatility_contribution": _l("Contribution to volatility", "Contributo alla volatilità", P),
    "volatility_share": _l("Share of the risk", "Quota del rischio", P),
    "es_contribution": _l("Contribution to the shortfall", "Contributo all'expected shortfall", P),
    "es_share": _l("Share of the shortfall", "Quota dell'expected shortfall", P),
    "constraints": _l("Constraints", "Vincoli", T),
    "binding": _l("At their limit", "Al limite", T),
    "breaks": _l("Constraints broken", "Vincoli violati", T),
    "expected_return": _l("Expected return used", "Rendimento atteso usato", P),
    "expected_source": _l("From", "Da", T),
    "point": _l("Point", "Punto", K),
    "spread": _l("Range 5-95", "Intervallo 5-95", P),
    "pit": _l(
        "PIT",
        "PIT",
        R,
        "Where the outcome fell in the simulated range (0 to 1).",
        "Dove è caduto l'esito nell'intervallo simulato (da 0 a 1).",
    ),
    "crps": _l(
        "CRPS",
        "CRPS",
        N,
        "A score of the whole forecast: lower is better.",
        "Un punteggio dell'intera previsione: più basso è meglio.",
    ),
    "mean_crps": _l("Mean CRPS", "CRPS medio", N),
    "crps_minus_first": _l("CRPS against the first method", "CRPS rispetto al primo metodo", N),
    "crps_minus_first_se": _l(
        "Standard error (CRPS difference)", "Errore standard (differenza di CRPS)", N
    ),
    "mean_pit": _l("Mean PIT", "PIT medio", R),
    "share_below_p5": _l("Below the 5th percentile", "Sotto il 5° percentile", P),
    "share_above_p95": _l("Above the 95th percentile", "Sopra il 95° percentile", P),
    "below_p5": _l("Below the 5th percentile", "Sotto il 5° percentile", B),
    "above_p95": _l("Above the 95th percentile", "Sopra il 95° percentile", B),
    "independent": _l("Independent", "Indipendente", B),
    "origin": _l("Origin", "Origine", T),
    "window_first": _l("Window from", "Finestra dal", T),
    "window_last": _l("Window to", "Finestra al", T),
    "realised": _l("Outcome (log return)", "Esito (rendimento log)", P),
    "band": _l("Band (%)", "Banda (%)", N),
    "nominal": _l("Promised", "Promessa", P),
    "observed": _l("Observed", "Osservata", P),
    "observed_independent": _l(
        "Observed, independent origins", "Osservata, origini indipendenti", P
    ),
    "p_value": _l("p-value", "p-value", PV),
    "p_holm": _l("p-value, Holm", "p-value, Holm", PV),
    "ks_p_value": _l("Kolmogorov-Smirnov p-value", "p-value di Kolmogorov-Smirnov", PV),
    "ks_p_holm": _l("Kolmogorov-Smirnov p-value, Holm", "p-value di Kolmogorov-Smirnov, Holm", PV),
    "share_below_zero": _l("Share of windows below zero", "Quota di finestre sotto zero", P),
    "worst": _l("Worst (annualised)", "Peggiore (annualizzato)", P),
    "median": _l("Median (annualised)", "Mediana (annualizzata)", P),
    "best": _l("Best (annualised)", "Migliore (annualizzato)", P),
    "worst_from": _l("Worst from", "Peggiore dal", T),
    "worst_to": _l("Worst to", "Peggiore al", T),
    "drawdown": _l("Fall no.", "Caduta n.", K),
    "peak": _l("Peak", "Massimo", T),
    "trough": _l("Trough", "Minimo", T),
    "recovery": _l("Recovered", "Recuperato", T),
    "recovered": _l("Recovered", "Recuperato", T),
    "depth": _l("Depth", "Profondità", P),
    "periods_to_trough": _l("Periods to the trough", "Periodi fino al minimo", PER),
    "periods_to_recovery": _l("Periods to recover", "Periodi per recuperare", PER),
    "periods_to_recover": _l("Periods to recover", "Periodi per recuperare", PER),
    "covered": _l("In the data", "Nei dati", B),
    "dating": _l("Dates from", "Date da", T),
    "measure": _l("Measure", "Misura", T),
    "worst_start": _l("Worst start", "Inizio peggiore", T),
    "best_start": _l("Best start", "Inizio migliore", T),
    "share_depleted": _l("Share that ran out", "Quota esaurita", P),
    "share_lost": _l("Share that lost money", "Quota in perdita", P),
    "start": _l("Start", "Inizio", T),
    "end": _l("End", "Fine", T),
    "depleted": _l("Ran out", "Esaurito", B),
    "depleted_on": _l("Ran out in", "Esaurito nel", T),
    "paid_in_real": _l("Paid in, real", "Versato, reale", M),
    "taken_out_real": _l("Taken out, real", "Prelevato, reale", M),
    "money_weighted_return": _l("Money-weighted return", "Rendimento ponderato per il denaro", P),
    "money_weighted_real_return": _l(
        "Money-weighted real return", "Rendimento reale ponderato per il denaro", P
    ),
    "gross": _l("Value before costs", "Valore prima dei costi", M),
    "net": _l("Value after costs and taxes", "Valore dopo costi e tasse", M),
    "gross_real": _l("Value before costs, real", "Valore prima dei costi, reale", M),
    "net_real": _l("Value after costs and taxes, real", "Valore dopo costi e tasse, reale", M),
    "net_return": _l("Return after costs", "Rendimento dopo i costi", P),
    "net_real_return": _l("Real return after costs", "Rendimento reale dopo i costi", P),
    "flow": _l("Flow", "Flusso", M),
    "requested": _l("Requested", "Richiesto", M),
    "made": _l("Made", "Eseguito", M),
    "cost": _l("Costs", "Costi", M),
    "tax": _l("Taxes", "Tasse", M),
    "traded": _l("Traded", "Scambiato", M),
    "turnover": _l("Turnover", "Rotazione", P),
    "executed": _l("Executed", "Eseguito il", T),
    "decided": _l("Decided", "Deciso il", T),
    "period": _l("Period", "Periodo", T),
    "ledger": _l("Ledger", "Conto", T),
    "first_month": _l("First month", "Primo mese", T),
    "last_month": _l("Last month", "Ultimo mese", T),
    "first_year": _l("First year", "Primo anno", T),
    "last_year": _l("Last year", "Ultimo anno", T),
    "first_date": _l("From", "Dal", T),
    "last_date": _l("To", "Al", T),
    "worst_12_months": _l("Worst 12 months", "Peggiori 12 mesi", P),
    "construction": _l("How it is built", "Come è costruito", T),
    "published_currency": _l("Published in", "Pubblicato in", T),
    "interpolated_years": _l("Years interpolated", "Anni interpolati", T),
    "series": _l("Series", "Serie", BLK),
    "after_tax": _l("After taxes", "Dopo le tasse", M),
    "real": _l("Real", "Reale", M),
    "change": _l("Change", "Variazione", T),
    "key": _l("Key", "Chiave", T),
    "median_real": _l("Median, real", "Mediana, reale", M),
    "base_return": _l("Return in its currency", "Rendimento nella sua valuta", P),
    "local_return": _l("Local return", "Rendimento locale", P),
    "fx_return": _l("Currency effect", "Effetto cambio", P),
    "pnl": _l("Profit or loss", "Utile o perdita", M),
    "portfolio_return": _l("Portfolio return", "Rendimento del portafoglio", P),
    "not_covered_weight": _l("Weight not covered", "Peso non coperto", P),
    "var": _l("Value at risk", "Value at risk", P),
    "es": _l("Expected shortfall", "Expected shortfall", P),
    "exceedance": _l("Loss beyond the VaR", "Perdita oltre il VaR", B),
    "return": _l("Return", "Rendimento", P),
    "volatility": _l("Volatility", "Volatilità", P),
    "marginal_volatility": _l("Marginal volatility", "Volatilità marginale", P),
    "historical_es": _l("Historical expected shortfall", "Expected shortfall storico", P),
    "historical_es_share": _l("Share of historical ES", "Quota dell'ES storico", P),
    "normal_es": _l("Normal expected shortfall", "Expected shortfall normale", P),
    "normal_es_share": _l("Share of normal ES", "Quota dell'ES normale", P),
    "mean_return": _l("Mean return (one period)", "Rendimento medio (un periodo)", P),
    "cumulative_twr": _l("Time-weighted return, cumulative", "Rendimento TWR cumulato", P),
    "row": _l("Row", "Riga", K),
    "check": _l("Check", "Controllo", T),
    "severity": _l("Severity", "Gravità", T),
    "subject": _l("Subject", "Oggetto", T),
    "threshold": _l("Threshold", "Soglia", N),
    "underlying_currency": _l("Underlying currency", "Valuta sottostante", T),
}
"""Columns whose meaning is the same in every table."""


def _block_name(block_id: str, language: str) -> str | None:
    item = CATALOGUE.get(block_id)
    if item is None:
        return None
    return item.name_it if language == "it" else item.name_en


@dataclass(frozen=True)
class TableLabels:
    """A table's title, its own column labels, and the label of its other columns.

    ``others`` labels every column the table names after a block, an asset or a candidate
    (its text is that name, or the block's name in the catalogue). With ``named`` those
    columns carry names the owner typed, which never mean a common column (a strategy called
    ``volatility`` is a strategy).
    """

    en: str
    it: str
    columns: Mapping[str, Label] = field(default_factory=dict)
    others: Unit | None = None
    named: bool = False


_DIFF = "Difference from the reference"
_DIFF_IT = "Differenza dal riferimento"


def _quantiles(name: str, en: str, it: str, unit: Unit) -> dict[str, Label]:
    """Label the median, 5th and 95th percentiles of a difference across paths."""
    return {
        f"{name}_median": _l(f"{en}: median", f"{it}: mediana", unit),
        f"{name}_p05": _l(f"{en}: 5th percentile", f"{it}: 5° percentile", unit),
        f"{name}_p95": _l(f"{en}: 95th percentile", f"{it}: 95° percentile", unit),
    }


_ONE_OVER_N_TEST = {
    "dataset": _l("Data", "Dati", T),
    "window": _l("Window (months)", "Finestra (mesi)", K),
    "cost_per_unit": _l("Cost per unit traded", "Costo per unità scambiata", N),
    "strategy": _l("Strategy", "Strategia", T),
    "robust": _l("Robust version", "Versione robusta", T),
    "sample": _l("Sample version", "Versione campionaria", T),
    "difference_per_month": _l("Sharpe difference a month", "Differenza di Sharpe al mese", R),
    "z_hac": _l("z (HAC)", "z (HAC)", R),
    "pvalue_hac": _l("p-value (HAC)", "p-value (HAC)", PV),
    "z_jkm": _l("z (Jobson-Korkie-Memmel)", "z (Jobson-Korkie-Memmel)", R),
    "pvalue_jkm": _l("p-value (Jobson-Korkie-Memmel)", "p-value (Jobson-Korkie-Memmel)", PV),
    "sharpe_low": _l("Sharpe difference: low end", "Differenza di Sharpe: estremo basso", R),
    "sharpe_high": _l("Sharpe difference: high end", "Differenza di Sharpe: estremo alto", R),
    "ceq_difference_annual": _l(
        "Certainty-equivalent difference a year", "Differenza di equivalente certo all'anno", P
    ),
    "ceq_low_annual": _l("Its low end", "Suo estremo basso", P),
    "ceq_high_annual": _l("Its high end", "Suo estremo alto", P),
    "holm": _l("p-value, Holm", "p-value, Holm", PV),
    "bh": _l("p-value, Benjamini-Hochberg", "p-value, Benjamini-Hochberg", PV),
}
_REBALANCING_RUN = {
    "path": _l("Path", "Percorso", K),
    "policy": _l("Policy", "Regola", T),
    "after_tax_wealth": _l("Wealth after taxes", "Patrimonio dopo le tasse", M),
    "after_tax_return": _l("Return after taxes, a year", "Rendimento dopo le tasse, annuo", P),
    "volatility": _l("Volatility", "Volatilità", P),
    "max_drawdown": _l("Deepest fall", "Caduta massima", P),
    "mean_abs_deviation": _l("Mean drift from the target", "Deriva media dall'obiettivo", P),
    "max_abs_deviation": _l("Largest drift from the target", "Deriva massima dall'obiettivo", P),
    "final_equity_weight": _l("Equity weight at the end", "Peso azionario alla fine", P),
    "annual_turnover": _l("Turnover a year", "Rotazione annua", P),
    "costs": _l("Costs", "Costi", M),
    "taxes": _l("Taxes", "Tasse", M),
    "deferred_tax": _l("Tax deferred", "Tasse differite", M),
    "after_tax_wealth_p05": _l(
        "Wealth after taxes: 5th percentile", "Patrimonio dopo le tasse: 5° percentile", M
    ),
    "after_tax_wealth_p95": _l(
        "Wealth after taxes: 95th percentile", "Patrimonio dopo le tasse: 95° percentile", M
    ),
    "paths": _l("Paths", "Percorsi", K),
}
_ZOO_DECAY = {
    "beta_post_sample": _l("Change after the sample", "Variazione dopo il campione", P),
    "beta_post_publication": _l("Change after publication", "Variazione dopo la pubblicazione", P),
    "se_post_sample": _l("Its standard error (sample)", "Suo errore standard (campione)", P),
    "se_post_publication": _l(
        "Its standard error (publication)", "Suo errore standard (pubblicazione)", P
    ),
    "p_post_sample": _l("p-value (after the sample)", "p-value (dopo il campione)", PV),
    "p_post_publication": _l("p-value (after publication)", "p-value (dopo la pubblicazione)", PV),
    "difference": _l("Publication minus sample", "Pubblicazione meno campione", P),
    "p_difference": _l("p-value of the difference", "p-value della differenza", PV),
    "in_sample_mean": _l("Mean in sample, a month", "Media in campione, mensile", P),
    "decay_post_sample": _l("Decay after the sample", "Calo dopo il campione", P),
    "decay_post_publication": _l("Decay after publication", "Calo dopo la pubblicazione", P),
    "nobs": _l("Observations", "Osservazioni", K),
    "n_predictors": _l("Predictors", "Predittori", K),
    "n_months": _l("Months", "Mesi", K),
}
_ZOO_CATEGORY_COLUMNS = {
    "in_sample_mean", "beta_post_sample", "se_post_sample", "p_post_sample",
    "decay_post_sample", "beta_post_publication", "se_post_publication",
    "p_post_publication", "decay_post_publication",
}  # fmt: skip
_ZOO_ROMANO_WOLF = {
    "predictor": _l("Predictor", "Predittore", T),
    "mean": _l("Mean return a month", "Rendimento medio mensile", P),
    "statistic": _l("t statistic (HAC)", "Statistica t (HAC)", R),
    "pvalue": _l("Bootstrap p-value, single", "p-value bootstrap, singolo", PV),
    "adjusted": _l("p-value, Romano-Wolf", "p-value, Romano-Wolf", PV),
    "rejected": _l("Significant (Romano-Wolf)", "Significativo (Romano-Wolf)", B),
    "n": _l("Months", "Mesi", K),
    "thin_draws": _l("Draws too thin", "Estrazioni troppo povere", K),
}
_ZOO_TEST = {
    "predictor": _l("Predictor", "Predittore", T),
    "mean": _l("Mean return a month", "Rendimento medio mensile", P),
    "t": _l("t statistic", "Statistica t", R),
    "p": _l("p-value", "p-value", PV),
    "n": _l("Months", "Mesi", K),
}


_COPULA_FIT = TableLabels(
    "The copula fits",
    "Le stime delle copule",
    {
        "family": _l("Family", "Famiglia", T),
        "nu": _l(
            "Degrees of freedom \N{GREEK SMALL LETTER NU} (t copula)",
            "Gradi di libertà \N{GREEK SMALL LETTER NU} (copula t)",
            N,
            "Lower: the assets fall together more often than a normal allows; above 100 the "
            "t copula is effectively Gaussian.",
            "Più bassi: gli attivi cadono insieme più spesso di quanto la normale ammetta; "
            "sopra 100 la copula t è di fatto gaussiana.",
        ),
        "se_nu": _l(
            "Standard error of \N{GREEK SMALL LETTER NU} (understated)",
            "Errore standard di \N{GREEK SMALL LETTER NU} (sottostimato)",
            N,
            "Treats the ranks as known: the true uncertainty is larger.",
            "Tratta i ranghi come noti: l'incertezza vera è più grande.",
        ),
        "theta": _l(
            "\N{GREEK SMALL LETTER THETA} (Clayton copula)",
            "\N{GREEK SMALL LETTER THETA} (copula di Clayton)",
            N,
            "One dependence for every pair, in the lower tail only; higher, stronger.",
            "Una sola dipendenza per tutte le coppie, solo nella coda bassa; più alto, più forte.",
        ),
        "se_theta": _l(
            "Standard error of \N{GREEK SMALL LETTER THETA} (understated)",
            "Errore standard di \N{GREEK SMALL LETTER THETA} (sottostimato)",
            N,
            "Treats the ranks as known: in simulations the true uncertainty is about twice "
            "as large.",
            "Tratta i ranghi come noti: nelle simulazioni l'incertezza vera è circa doppia.",
        ),
        "loglik": _l(
            "Log-likelihood",
            "Log-verosimiglianza",
            N,
            "On the same ranks for every family, so they can be compared.",
            "Sugli stessi ranghi per ogni famiglia, così si possono confrontare.",
        ),
        "aic": _l(
            "AIC",
            "AIC",
            N,
            "Lower is better: twice the parameters less twice the log-likelihood.",
            "Più basso è meglio: due volte i parametri meno due volte la log-verosimiglianza.",
        ),
        "parameters": _l("Parameters", "Parametri", K),
        "observations": _l("Periods used", "Periodi usati", K),
    },
)
"""A copula fit's row, the same in the risk report and the future lab (16.3)."""


_REGIME_FIT = TableLabels(
    "The regimes",
    "I regimi",
    {
        "regime": _l(
            "Regime",
            "Regime",
            T,
            "Numbered from the calmest: regime 1 has the lowest volatility.",
            "Numerati dal più calmo: il regime 1 ha la volatilità più bassa.",
        ),
        "mean_annual": _l(
            "Mean log return a year, in the regime",
            "Rendimento logaritmico medio annuo, nel regime",
            P,
            "Of the portfolio; with every asset fitted, the weighted sum of their log returns.",
            "Del portafoglio; con tutti gli attivi stimati, la somma pesata dei loro "
            "rendimenti logaritmici.",
        ),
        "se_mean_annual": _l(
            "Standard error of the mean",
            "Errore standard della media",
            P,
            "Treats the fit as exact in its own model: from the observed information.",
            "Tratta la stima come esatta nel suo modello: dall'informazione osservata.",
        ),
        "volatility_annual": _l(
            "Volatility a year, in the regime", "Volatilità annua, nel regime", P
        ),
        "se_volatility_annual": _l(
            "Standard error of the volatility", "Errore standard della volatilità", P
        ),
        "duration_periods": _l(
            "Expected duration (periods)",
            "Durata attesa (periodi)",
            N,
            "How long the regime lasts on average once in it: 1 / (1 - p_kk).",
            "Quanto dura in media il regime una volta dentro: 1 / (1 - p_kk).",
        ),
        "se_duration_periods": _l(
            "Standard error of the duration", "Errore standard della durata", N
        ),
        "share": _l(
            "Long-run share of time",
            "Quota di tempo nel lungo periodo",
            P,
            "The chain's stationary distribution.",
            "La distribuzione stazionaria della catena.",
        ),
        "se_share": _l("Standard error of the share", "Errore standard della quota", P),
    },
)
_REGIME_MOMENTS = TableLabels(
    "Each series in each regime",
    "Ogni serie in ogni regime",
    {
        "regime": _l("Regime", "Regime", T),
        "series": _l("Series", "Serie", T),
        "mean_annual": _l("Mean log return a year", "Rendimento logaritmico medio annuo", P),
        "se_mean_annual": _l("Standard error of the mean", "Errore standard della media", P),
        "volatility_annual": _l("Volatility a year", "Volatilità annua", P),
        "se_volatility_annual": _l(
            "Standard error of the volatility", "Errore standard della volatilità", P
        ),
    },
)
_REGIME_CORRELATIONS = TableLabels(
    "Correlations in each regime",
    "Correlazioni in ogni regime",
    {
        "regime": _l("Regime", "Regime", T),
        "pair": _l("Pair", "Coppia", T),
        "correlation": _l(
            "Correlation",
            "Correlazione",
            C,
            "Of the log returns within the regime: usually higher when turbulent.",
            "Dei rendimenti logaritmici dentro il regime: di solito più alta in turbolenza.",
        ),
        "se_correlation": _l(
            "Standard error of the correlation", "Errore standard della correlazione", N
        ),
    },
)
_REGIME_TRANSITION = TableLabels(
    "Moving between regimes",
    "Passare da un regime all'altro",
    {
        "from": _l("From", "Da", T),
        "to": _l("To", "A", T),
        "probability": _l(
            "Probability, from one period to the next",
            "Probabilità, da un periodo al successivo",
            P,
        ),
        "se_probability": _l(
            "Standard error of the probability", "Errore standard della probabilità", P
        ),
    },
)
_REGIME_PROBABILITIES = TableLabels(
    "The regimes through time",
    "I regimi nel tempo",
    others=P,
)
_REGIME_COMPARISON = TableLabels(
    "Regimes against one regime",
    "I regimi contro un regime solo",
    {
        "model": _l("Model", "Modello", T),
        "loglik": _l("Log-likelihood", "Log-verosimiglianza", N),
        "parameters": _l("Parameters", "Parametri", K),
        "aic": _l("AIC", "AIC", N, "Lower is better.", "Più basso è meglio."),
        "bic": _l(
            "BIC",
            "BIC",
            N,
            "Lower is better; it weighs extra parameters more than the AIC. No p-value: the "
            "usual chi-squared does not hold for the number of regimes.",
            "Più basso è meglio; pesa i parametri in più più dell'AIC. Nessun p-value: il "
            "chi quadrato abituale non vale per il numero di regimi.",
        ),
        "observations": _l("Periods used", "Periodi usati", K),
        "starts": _l("Starts tried", "Partenze provate", K),
        "starts_at_best": _l(
            "Starts that reached the best fit",
            "Partenze arrivate alla stima migliore",
            K,
            "Few: the likelihood has several peaks, and the best may not have been found.",
            "Poche: la verosimiglianza ha più picchi, e la migliore può non essere stata trovata.",
        ),
    },
)
"""The regime tables, the same in the risk report and the future lab (16.4)."""


_DATE: Mapping[str, Label] = {"date": COMMON["date"]}
_STRATEGY = _l("Strategy", "Strategia", T)
_PROBLEM = _l("Why it has no figures", "Perché non ha numeri", T)
_GRID_COLUMNS: Mapping[str, Label] = {
    "cell": _l("Combination", "Combinazione", T),
    "lookback": _l("Months looked back", "Mesi guardati indietro", K),
    "skip": _l("Latest months skipped", "Ultimi mesi saltati", K),
    "hold": _l("Blocks held", "Mattoni tenuti", K),
    "target": _l("Volatility aimed at", "Volatilità a cui punta", P),
    "maximum": _l("Most in the mix", "Massimo nel mix", P),
    "shrinkage": _l("Pull of the means", "Avvicinamento delle medie", P),
    "decide_every": _l("Months between decisions", "Mesi tra le decisioni", K),
    "estimation_months": _l("Months of estimation", "Mesi di stima", K),
}
_VARIED: Mapping[str, Label] = {
    **_GRID_COLUMNS,
    "costs": _l("All costs, multiplied by", "Tutti i costi, moltiplicati per", N),
    "execution_lag": _l("Months of delay", "Mesi di ritardo", K),
}
"""Every setting the sensitivity table may name."""

_WORDS: Mapping[str, Label] = {
    "buy": _l("buy", "compri", T),
    "sell": _l("sell", "vendi", T),
    "hold": _l("hold", "possiedi", T),
    "owe": _l("owe", "devi", T),
    "call": _l("call", "call", T),
    "put": _l("put", "put", T),
    "underlying": _l("the underlying", "il sottostante", T),
    "total": _l("Total", "Totale", T),
    "european": _l("only at expiry", "solo a scadenza", T),
    "american": _l("any time", "in ogni momento", T),
    "before_fees": _l("Before fees", "Prima delle commissioni", T),
    "after_fees": _l("After fees", "Dopo le commissioni", T),
    "strategy": _l("the whole strategy", "tutta la strategia", T),
}
"""Codes an options table holds and their words (22.10c)."""

_LAB_GREEKS = {
    "delta": _l(
        "Delta",
        "Delta",
        N,
        "What the value gains if the price rises by 1.",
        "Quanto guadagna il valore se il prezzo sale di 1.",
    ),
    "gamma": _l(
        "Gamma",
        "Gamma",
        N,
        "How much delta changes if the price rises by 1.",
        "Quanto cambia il delta se il prezzo sale di 1.",
    ),
    "vega_per_point": _l(
        "Vega, per point",
        "Vega, per punto",
        M,
        "What the value gains if the volatility rises by 1 point.",
        "Quanto guadagna il valore se la volatilità sale di 1 punto.",
    ),
    "theta_per_day": _l(
        "Theta, per day",
        "Theta, al giorno",
        M,
        "What the value gains as one day goes by, all else equal.",
        "Quanto guadagna il valore se passa un giorno, a parità di tutto.",
    ),
    "rho_per_point": _l(
        "Rho, per point",
        "Rho, per punto",
        M,
        "What the value gains if rates rise by 1 point.",
        "Quanto guadagna il valore se i tassi salgono di 1 punto.",
    ),
}
_MOVES = {
    "spot_move": _l("Move of the price", "Movimento del prezzo", P),
    "spot": _l("Price", "Prezzo", M),
}

TABLES: Mapping[tuple[str, str], TableLabels] = {
    ("study_one_over_n", "performance"): TableLabels(
        "Performance",
        "Risultati",
        {
            **_ONE_OVER_N_TEST,
            "mean": _l("Mean excess return a year", "Extra-rendimento medio annuo", P),
            "volatility": _l("Volatility a year", "Volatilità annua", P),
            "ceq": _l("Certainty equivalent a year", "Equivalente certo annuo", P),
            "turnover": _l("Turnover a month", "Rotazione mensile", P),
            "fallbacks": _l("Fallbacks to 1/N", "Ripieghi su 1/N", K),
            "n": _l("Months", "Mesi", K),
        },
    ),
    ("study_one_over_n", "against_1n"): TableLabels("Against 1/N", "Contro 1/N", _ONE_OVER_N_TEST),
    ("study_one_over_n", "robust_pairs"): TableLabels(
        "Robust against sample estimates", "Stime robuste contro campionarie", _ONE_OVER_N_TEST
    ),
    ("study_factor_zoo", "by_predictor"): TableLabels(
        "Predictor by predictor",
        "Predittore per predittore",
        {
            "predictor": _ZOO_TEST["predictor"],
            **{
                f"{phase}_{what}": _l(
                    f"{en}: {label.en.lower()}", f"{it}: {label.it.lower()}", label.unit
                )
                for phase, en, it in (
                    ("in", "In sample", "In campione"),
                    ("post_sample", "After the sample", "Dopo il campione"),
                    ("post_pub", "After publication", "Dopo la pubblicazione"),
                )
                for what, label in (
                    ("mean", _ZOO_TEST["mean"]),
                    ("t", _ZOO_TEST["t"]),
                    ("p", _ZOO_TEST["p"]),
                    ("n", _ZOO_TEST["n"]),
                )
            },
            "Authors": _l("Authors", "Autori", T),
            "Year": _l("Year", "Anno", T),
            "SampleStartYear": _l("Sample from", "Campione dal", T),
            "SampleEndYear": _l("Sample to", "Campione al", T),
        },
    ),
    ("study_factor_zoo", "in_sample_tests"): TableLabels(
        "In-sample tests", "Test in campione", _ZOO_TEST
    ),
    ("study_factor_zoo", "composite_in_sample"): TableLabels(
        "Composite, in sample",
        "Composito, in campione",
        {
            **_ZOO_TEST,
            "phase": _l("Phase", "Fase", T),
            "months": _l("Months", "Mesi", K),
            "average_predictors": _l("Predictors on average", "Predittori in media", N),
        },
    ),
    ("study_factor_zoo", "composites_later"): TableLabels(
        "Composites, later",
        "Compositi, dopo",
        {
            **_ZOO_TEST,
            "phase": _l("Phase", "Fase", T),
            "months": _l("Months", "Mesi", K),
            "average_predictors": _l("Predictors on average", "Predittori in media", N),
        },
    ),
    ("study_factor_zoo", "decay"): TableLabels(
        "Decay after the sample", "Calo dopo il campione", _ZOO_DECAY
    ),
    ("study_factor_zoo", "romano_wolf_in_sample"): TableLabels(
        "Romano-Wolf, in sample", "Romano-Wolf, in campione", _ZOO_ROMANO_WOLF
    ),
    ("study_factor_zoo", "romano_wolf_post_publication"): TableLabels(
        "Romano-Wolf, after publication", "Romano-Wolf, dopo la pubblicazione", _ZOO_ROMANO_WOLF
    ),
    ("study_factor_zoo", "decay_time_effects"): TableLabels(
        "Decay with calendar time controlled",
        "Calo con il tempo di calendario controllato",
        {
            "specification": _l("Specification", "Specifica", T),
            **_ZOO_DECAY,
            "trend": _l("Trend a decade", "Trend per decennio", P),
            "trend_se": _l("Trend: standard error", "Trend: errore standard", P),
            "trend_p": _l("Trend: p-value", "Trend: p-value", PV),
        },
    ),
    ("study_factor_zoo", "decay_by_category"): TableLabels(
        "Decay by data category",
        "Calo per categoria di dati",
        {
            "group": _l("Group", "Gruppo", T),
            "predictors": _l("Predictors", "Predittori", K),
            **{k: v for k, v in _ZOO_DECAY.items() if k in _ZOO_CATEGORY_COLUMNS},
        },
    ),
    ("study_factor_zoo", "in_sample_counts"): TableLabels(
        "How many pass, in sample",
        "Quanti superano, in campione",
        {
            "rule": _l("Rule", "Regola", T),
            "significant": _l("Significant", "Significativi", K),
            "positive": _l("Positive", "Positivi", K),
            "tested": _l("Tested", "Provati", K),
            "share": _l("Share significant", "Quota significativa", P),
        },
    ),
    ("study_factor_zoo", "post_publication_counts"): TableLabels(
        "How many pass, after publication",
        "Quanti superano, dopo la pubblicazione",
        {
            "rule": _l("Rule", "Regola", T),
            "significant": _l("Significant", "Significativi", K),
            "positive": _l("Positive", "Positivi", K),
            "tested": _l("Tested", "Provati", K),
            "share": _l("Share significant", "Quota significativa", P),
        },
    ),
    ("study_rebalancing", "asset_returns"): TableLabels(
        "Monthly returns", "Rendimenti mensili", others=P
    ),
    ("study_rebalancing", "historical"): TableLabels(
        "On the history", "Sulla storia", _REBALANCING_RUN
    ),
    ("study_rebalancing", "simulated_runs"): TableLabels(
        "Every simulated path", "Ogni percorso simulato", _REBALANCING_RUN
    ),
    ("study_rebalancing", "simulated_summary"): TableLabels(
        "Simulated paths, summary", "Percorsi simulati, sintesi", _REBALANCING_RUN
    ),
    ("study_rebalancing", "against_reference"): TableLabels(
        "Against the reference policy",
        "Contro la regola di riferimento",
        {
            "policy": _l("Policy", "Regola", T),
            **_quantiles(
                "after_tax_wealth",
                f"{_DIFF}: wealth after taxes",
                f"{_DIFF_IT}: patrimonio dopo le tasse",
                M,
            ),
            **_quantiles(
                "mean_abs_deviation", f"{_DIFF}: mean drift", f"{_DIFF_IT}: deriva media", P
            ),
            **_quantiles("volatility", f"{_DIFF}: volatility", f"{_DIFF_IT}: volatilità", P),
            **_quantiles(
                "max_drawdown", f"{_DIFF}: deepest fall", f"{_DIFF_IT}: caduta massima", P
            ),
            **_quantiles(
                "costs_and_taxes", f"{_DIFF}: costs and taxes", f"{_DIFF_IT}: costi e tasse", M
            ),
            "share_wealth_higher": _l(
                "Share of paths with more wealth", "Quota di percorsi con più patrimonio", P
            ),
        },
    ),
    ("study_rebalancing", "hypotheses"): TableLabels(
        "Hypotheses",
        "Ipotesi",
        {
            "hypothesis": _l("Hypothesis", "Ipotesi", T),
            "condition": _l("Condition", "Condizione", T),
            "share": _l("Share of paths", "Quota di percorsi", P),
            "supported": _l("Supported", "Confermata", B),
        },
    ),
    ("study_protection", "hypotheses"): TableLabels(
        "Pre-registered hypotheses",
        "Ipotesi pre-registrate",
        {
            "hypothesis": _l("Hypothesis", "Ipotesi", T),
            "statement": _l("Statement", "Enunciato", T),
            "estimate": _l(
                "Estimate",
                "Stima",
                N,
                "H1, H4 and H5 in returns; H2 a ratio; H3 a Sharpe ratio.",
                "H1, H4 e H5 in rendimenti; H2 un rapporto; H3 uno Sharpe.",
            ),
            "null": _l("Null value", "Valore nullo", N),
            "side": _l("Side", "Lato", T),
            "low": _l("Interval, 5th percentile", "Intervallo, 5° percentile", N),
            "high": _l("Interval, 95th percentile", "Intervallo, 95° percentile", N),
            "p_value": _l("p-value", "p-value", PV),
            "adjusted": _l("p-value, Holm", "p-value, Holm", PV),
            "supported": _l("Supported", "Confermata", B),
            "per_year": _l("A year", "All'anno", P),
        },
    ),
    ("study_protection", "measures"): TableLabels(
        "The three series",
        "Le tre serie",
        {
            "series": _l("Series", "Serie", T),
            "annualised_return": _l("Return a year", "Rendimento annuo", P),
            "annualised_volatility": _l("Volatility a year", "Volatilità annua", P),
            "sharpe": _l("Sharpe ratio", "Indice di Sharpe", R),
            "max_drawdown": _l("Deepest fall", "Caduta massima", P),
            "real_annualised_return": _l("Real return a year", "Rendimento reale annuo", P),
            "real_max_drawdown": _l("Deepest real fall", "Caduta massima reale", P),
            "real_months": _l("Months in real terms", "Mesi in termini reali", K),
        },
    ),
    ("study_protection", "path"): TableLabels(
        "Growth of 1",
        "Crescita di 1",
        {
            "unprotected": _l("Unprotected", "Senza protezione", IDX),
            "put": _l("With the put", "Con la put", IDX),
            "collar": _l("With the collar", "Con il collar", IDX),
            "cash": _l("Euro cash", "Liquidità in euro", IDX),
        },
    ),
    ("study_protection", "sensitivity"): TableLabels(
        "One choice changed at a time",
        "Una scelta cambiata alla volta",
        {
            "change": _l("Change", "Modifica", T),
            "value": _l("Value", "Valore", N),
            "strategy": _l("Strategy", "Strategia", T),
            "applicable": _l("Applicable", "Applicabile", B),
            "return_difference": _l(
                "Return difference a year", "Differenza di rendimento annua", P
            ),
            "volatility_ratio": _l("Volatility ratio", "Rapporto di volatilità", R),
            "sharpe_difference": _l("Sharpe difference", "Differenza di Sharpe", R),
            "drawdown_difference": _l("Deepest fall difference", "Differenza di caduta massima", P),
            "note": _l("Note", "Nota", T),
        },
    ),
    ("study_protection", "break_even"): TableLabels(
        "Break-even volatility ratio",
        "Rapporto di volatilità di pareggio",
        {
            "strategy": _l("Strategy", "Strategia", T),
            "low": _l("Searched from", "Cercato da", R),
            "high": _l("Searched to", "Cercato fino a", R),
            "ratio": _l("Ratio", "Rapporto", R),
            "note": _l("Note", "Nota", T),
        },
    ),
    ("study_volatility_managed", "in_sample"): TableLabels(
        "In sample",
        "In campione",
        {
            "factor": _l("Factor", "Fattore", T),
            "n": _l("Months", "Mesi", K),
            "scale": _l("Scale", "Scala", N),
            "alpha_annual": _l("Alpha a year", "Alfa annuo", P),
            "alpha_t": _l("Alpha's t", "t dell'alfa", R),
            "alpha_pvalue": _l("Alpha's p-value", "p-value dell'alfa", PV),
            "beta": _l("Beta", "Beta", R),
            "appraisal_ratio": _l("Appraisal ratio", "Appraisal ratio", R),
            "r_squared": _l("R squared", "R quadro", R),
            "sharpe_factor": _l("Sharpe, the factor", "Sharpe, il fattore", R),
            "sharpe_managed": _l("Sharpe, managed", "Sharpe, gestito", R),
            "alpha_holm": _l("Alpha's p-value, Holm", "p-value dell'alfa, Holm", PV),
            "alpha_bh": _l(
                "Alpha's p-value, Benjamini-Hochberg", "p-value dell'alfa, Benjamini-Hochberg", PV
            ),
        },
    ),
    ("study_volatility_managed", "out_of_sample"): TableLabels(
        "Out of sample",
        "Fuori campione",
        {
            "factor": _l("Factor", "Fattore", T),
            "n": _l("Months", "Mesi", K),
            "cap": _l("Weight cap", "Tetto del peso", N),
            "cost_per_unit": _l("Cost per unit traded", "Costo per unità scambiata", N),
            "sharpe_factor": _l("Sharpe, the factor", "Sharpe, il fattore", R),
            "sharpe_managed_net": _l(
                "Sharpe, managed, after costs", "Sharpe, gestito, dopo i costi", R
            ),
            "difference_per_period": _l(
                "Sharpe difference a month", "Differenza di Sharpe al mese", R
            ),
            "z_hac": _l("z (HAC)", "z (HAC)", R),
            "pvalue_hac": _l("p-value (HAC)", "p-value (HAC)", PV),
            "bootstrap_low": _l("Bootstrap: low end", "Bootstrap: estremo basso", R),
            "bootstrap_high": _l("Bootstrap: high end", "Bootstrap: estremo alto", R),
            "mean_weight": _l("Mean weight", "Peso medio", R),
            "max_weight": _l("Largest weight", "Peso massimo", R),
            "annual_turnover": _l("Turnover a year", "Rotazione annua", P),
            "holm": _l("p-value, Holm", "p-value, Holm", PV),
            "bh": _l("p-value, Benjamini-Hochberg", "p-value, Benjamini-Hochberg", PV),
        },
    ),
    ("study_volatility_managed", "weights"): TableLabels(
        "Weights over time", "Pesi nel tempo", others=R
    ),
    ("future_lab", "assumptions"): TableLabels("Assumptions", "Ipotesi"),
    ("future_lab", "candidates"): TableLabels("Candidates' outcomes", "Esiti dei candidati"),
    ("future_lab", "correlation"): TableLabels("Correlations", "Correlazioni", others=C),
    ("future_lab", "copula_fit"): _COPULA_FIT,
    ("future_lab", "regime_fit"): _REGIME_FIT,
    ("future_lab", "regime_moments"): _REGIME_MOMENTS,
    ("future_lab", "regime_correlations"): _REGIME_CORRELATIONS,
    ("future_lab", "regime_transition"): _REGIME_TRANSITION,
    ("future_lab", "regime_probabilities"): _REGIME_PROBABILITIES,
    ("future_lab", "regime_comparison"): _REGIME_COMPARISON,
    ("future_lab", "copula_tail"): TableLabels(
        "How the blocks fall together (the copula)",
        "Come i blocchi cadono insieme (la copula)",
        {
            "pair": _l("Pair", "Coppia", T),
            "kendall_tau": _l(
                "Kendall's tau of the fitted copula",
                "Tau di Kendall della copula stimata",
                C,
                "A correlation of ranks: how much more often the pair moves the same way than "
                "the opposite way.",
                "Una correlazione dei ranghi: quanto più spesso la coppia si muove nello stesso "
                "verso che in versi opposti.",
            ),
            "rho": _l("Copula correlation", "Correlazione della copula", C),
            "tail_dependence": _l(
                "Tail dependence \N{GREEK SMALL LETTER LAMDA}",
                "Dipendenza nelle code \N{GREEK SMALL LETTER LAMDA}",
                P,
                "The chance that one is in its most extreme fall given that the other is; zero "
                "for a Gaussian copula.",
                "La probabilità che uno sia nella sua caduta più estrema dato che lo è l'altro; "
                "zero per una copula gaussiana.",
            ),
        },
    ),
    ("future_lab", "fan_real"): TableLabels(
        "Wealth over time, real", "Patrimonio nel tempo, reale"
    ),
    ("future_lab", "paired"): TableLabels("Candidates compared", "Candidati a confronto"),
    ("future_lab", "sensitivity"): TableLabels(
        "One assumption changed at a time",
        "Un'ipotesi cambiata alla volta",
        {"applicable": _l("Applies", "Si applica", B)},
    ),
    ("future_lab", "drawdowns"): TableLabels(
        "Deepest falls, one unit invested",
        "Cadute più profonde, un'unità investita",
        {
            **{
                f"max_drawdown_p{q}": _l(
                    f"Deepest fall, {q}th percentile",
                    f"Caduta massima, {q}° percentile",
                    P,
                    "Of one unit invested without flows or taxes, net of the annual cost, in "
                    "real terms, over the horizon.",
                    "Di un'unità investita senza flussi né imposte, al netto del costo annuo, in "
                    "termini reali, sull'orizzonte.",
                )
                for q in (5, 50, 95)
            },
            **{
                f"p_deeper_{d}": _l(
                    f"Chance of a fall deeper than {d}%",
                    f"Probabilità di una caduta oltre il {d} %",
                    P,
                )
                for d in (20, 30)
            },
            **{
                f"p_deeper_{d}_se": _l(
                    f"Standard error (fall beyond {d}%)", f"Errore standard (caduta oltre {d} %)", P
                )
                for d in (20, 30)
            },
        },
    ),
    ("projection", "fan_real"): TableLabels(
        "Wealth over time, real", "Patrimonio nel tempo, reale"
    ),
    ("projection", "terminal"): TableLabels(
        "Final wealth",
        "Patrimonio finale",
        {
            "nominal": _l("Nominal", "Nominale", M),
        },
    ),
    ("projection", "sensitivity"): TableLabels("Sensitivity", "Sensibilità"),
    ("history_lab", "summary"): TableLabels("Summary", "Sintesi"),
    ("history_lab", "path"): TableLabels(
        "Path",
        "Percorso",
        {
            "net_without": _l(
                "Net value without protection",
                "Valore netto senza protezione",
                M,
                "Each sleeve replaced by its block (17.7b).",
                "Ogni sleeve sostituita dal suo blocco (17.7b).",
            ),
            "net_real_without": _l(
                "Net real value without protection", "Valore netto reale senza protezione", M
            ),
        },
    ),
    ("history_lab", "rolling"): TableLabels(
        "Worst and best windows",
        "Finestre peggiori e migliori",
        {
            "p5": _l("5th percentile (annualised)", "5° percentile (annualizzato)", P),
        },
    ),
    ("history_lab", "episodes"): TableLabels("Named episodes", "Episodi storici"),
    ("history_lab", "episode_blocks"): TableLabels(
        "Episodes, block by block", "Episodi, mattone per mattone", others=P
    ),
    ("history_lab", "drawdowns"): TableLabels("Deepest falls", "Cadute più profonde"),
    ("history_lab", "trades"): TableLabels("Rebalancing trades", "Ribilanciamenti"),
    ("history_lab", "protection"): TableLabels(
        "With and without protection",
        "Con e senza protezione",
        {
            "group": _l("Group", "Gruppo", T),
            "without": _l(
                "Without protection",
                "Senza protezione",
                P,
                "Each sleeve replaced by its block, from the same month.",
                "Ogni sleeve sostituita dal suo blocco, dallo stesso mese.",
            ),
            "with": _l("With protection", "Con protezione", P),
            "difference": _l(
                "Difference", "Differenza", P, "With less without.", "Con meno senza."
            ),
        },
    ),
    ("history_lab", "rolls"): TableLabels(
        "The options' rolls",
        "I rinnovi delle opzioni",
        {
            "roll": _l("Roll", "Rinnovo", K),
            "sleeve": _l("Sleeve", "Sleeve", T),
            "put_strike": _l(
                "Put strike (share of the value)", "Strike della put (quota del valore)", P
            ),
            "call_strike": _l(
                "Call strike (share of the value)", "Strike della call (quota del valore)", P
            ),
            "put_volatility": _l("Put volatility (mid)", "Volatilità della put (media)", P),
            "call_volatility": _l("Call volatility (mid)", "Volatilità della call (media)", P),
            "rate": _l("Rate (continuous, a year)", "Tasso (continuo, annuo)", P),
            "put_ask": _l(
                "Put paid (ask)",
                "Put pagata (lettera)",
                P,
                "A share of the block's value at the roll.",
                "Una quota del valore del blocco al rinnovo.",
            ),
            "put_mid": _l("Put at mid", "Put a metà", P),
            "call_bid": _l("Call received (bid)", "Call incassata (denaro)", P),
            "call_mid": _l("Call at mid", "Call a metà", P),
            "premium": _l(
                "Net premium (share of the sleeve)", "Premio netto (quota della sleeve)", P
            ),
            "spread_paid": _l(
                "Spread paid (share of the sleeve)", "Spread pagato (quota della sleeve)", P
            ),
            "put_payoff": _l(
                "Put's payoff at expiry",
                "Incasso della put a scadenza",
                P,
                "A share of the sleeve's value at the roll; empty before expiry.",
                "Una quota del valore della sleeve al rinnovo; vuoto prima della scadenza.",
            ),
            "call_payoff": _l("Call's payoff at expiry", "Pagamento della call a scadenza", P),
            "expired": _l("Expired", "Scaduta", B),
        },
    ),
    ("history_lab", "protection_sensitivity"): TableLabels(
        "Protection, with the pricing rule changed",
        "Protezione, con la regola di prezzo cambiata",
        {
            "applicable": _l("Applies", "Si applica", B),
            "return_difference": _l(
                "Return against no protection", "Rendimento rispetto a nessuna protezione", P
            ),
            "drawdown_difference": _l(
                "Deepest fall against no protection",
                "Caduta massima rispetto a nessuna protezione",
                P,
            ),
        },
    ),
    ("history_lab", "flows"): TableLabels("Contributions and withdrawals", "Versamenti e prelievi"),
    ("history_lab", "cohorts"): TableLabels("Every start date", "Ogni data di inizio"),
    ("history_lab", "cohort_summary"): TableLabels(
        "Start dates, summary",
        "Date di inizio, sintesi",
        {
            **{
                f"p{q}": _l(f"{q}th percentile", f"{q}° percentile", M) for q in (5, 25, 50, 75, 95)
            },
        },
    ),
    ("asset_history", "summary"): TableLabels("Summary", "Sintesi"),
    ("asset_history", "coverage"): TableLabels("Blocks and sources", "Mattoni e fonti"),
    ("asset_history", "growth"): TableLabels("Growth of 1", "Crescita di 1", others=IDX),
    ("asset_history", "returns"): TableLabels("Returns", "Rendimenti", others=P),
    ("asset_history", "against_blocks"): TableLabels(
        "Your series against their blocks",
        "Le tue serie rispetto ai loro mattoni",
        {
            "blocks": _l("Blocks and shares", "Mattoni e quote", T),
            "fund_annualised": _l("Series, annualised", "Serie, annualizzato", P),
            "blocks_annualised": _l("Blocks, annualised", "Mattoni, annualizzato", P),
            "block_difference": _l(
                "Difference from the blocks, a year",
                "Differenza dai mattoni, all'anno",
                P,
                "The series' annualised return minus its blocks': it includes the fund's "
                "tracking of its index and the index's difference from the blocks, so it is not "
                "a tracking difference.",
                "Il rendimento annualizzato della serie meno quello dei suoi mattoni: include lo "
                "scarto del fondo dal suo indice e quello dell'indice dai mattoni, quindi non è "
                "una tracking difference.",
            ),
            "block_tracking_error": _l(
                "Tracking error against the blocks",
                "Tracking error rispetto ai mattoni",
                P,
                "The annualised standard deviation of the monthly differences from the blocks.",
                "La deviazione standard annualizzata delle differenze mensili dai mattoni.",
            ),
            "ter": _l("TER", "TER", P),
            "difference_plus_ter": _l(
                "Difference plus TER",
                "Differenza più TER",
                P,
                "Zero if the series lost exactly its TER against its blocks.",
                "Zero se la serie ha perso esattamente il suo TER rispetto ai mattoni.",
            ),
        },
    ),
    ("asset_history", "against_blocks_years"): TableLabels(
        "Your series against their blocks, year by year",
        "Le tue serie rispetto ai loro mattoni, anno per anno",
        {
            "year": _l("Year", "Anno", T),
            "fund": _l("Series", "Serie", P),
            "blocks": _l("Blocks", "Mattoni", P),
            "difference": _l("Difference", "Differenza", P),
        },
    ),
    ("asset_history", "against_blocks_fit"): TableLabels(
        "Beta and correlation with the blocks",
        "Beta e correlazione con i mattoni",
        {
            "correlation": _l("Correlation", "Correlazione", C),
            "beta": _l(
                "Beta",
                "Beta",
                R,
                "The slope of the series' monthly returns on its blocks' (an estimate).",
                "La pendenza dei rendimenti mensili della serie su quelli dei mattoni (una stima).",
            ),
        },
    ),
    ("model_check", "origins"): TableLabels("Every origin", "Ogni origine"),
    ("model_check", "coverage"): TableLabels("Coverage of the bands", "Copertura delle bande"),
    ("model_check", "pit"): TableLabels("PIT histogram", "Istogramma PIT"),
    ("model_check", "scores"): TableLabels("Scores", "Punteggi"),
    ("fama_macbeth", "premia"): TableLabels(
        "Factor premia, per month",
        "Premi dei fattori, al mese",
        {
            "coefficient": _l("Coefficient", "Coefficiente", T),
            "premium": _l(
                "Premium a month",
                "Premio al mese",
                P,
                "The mean of the monthly cross-sectional coefficients (const: the zero-beta rate "
                "in excess of the risk-free rate).",
                "La media dei coefficienti cross-section mensili (const: il tasso a beta zero "
                "oltre il tasso privo di rischio).",
            ),
            "std_error": _l(
                "Standard error (Fama-MacBeth)",
                "Errore standard (Fama-MacBeth)",
                P,
                "From the spread of the monthly coefficients, with the stated Newey-West lags; "
                "it ignores that the betas are estimated.",
                "Dalla dispersione dei coefficienti mensili, con i ritardi di Newey-West "
                "indicati; ignora che le beta sono stimate.",
            ),
            "tvalue": _l("t (Fama-MacBeth)", "t (Fama-MacBeth)", R),
            "pvalue": _l("p-value (Fama-MacBeth)", "p-value (Fama-MacBeth)", PV),
            "std_error_shanken": _l(
                "Standard error (Shanken)",
                "Errore standard (Shanken)",
                P,
                "Corrected for the estimated betas; it assumes errors that are iid over time.",
                "Corretto per le beta stimate; presuppone errori iid nel tempo.",
            ),
            "tvalue_shanken": _l("t (Shanken)", "t (Shanken)", R),
            "pvalue_shanken": _l("p-value (Shanken)", "p-value (Shanken)", PV),
            "factor_mean": _l(
                "Factor's mean a month",
                "Media del fattore al mese",
                P,
                "For a traded factor, a premium far from it is a sign of misspecification.",
                "Per un fattore negoziato, un premio lontano da questa media indica un modello "
                "mal specificato.",
            ),
        },
    ),
    ("fama_macbeth", "assets"): TableLabels(
        "Test portfolios: average and fitted returns",
        "Portafogli di prova: rendimenti medi e stimati",
        {
            "mean_excess_return": _l(
                "Mean excess return a month", "Rendimento medio in eccesso al mese", P
            ),
            "fitted": _l("Fitted a month", "Stimato al mese", P),
            "pricing_error": _l(
                "Pricing error a month",
                "Errore di prezzo al mese",
                P,
                "The mean excess return the factors leave unexplained.",
                "Il rendimento medio in eccesso che i fattori non spiegano.",
            ),
            "time_series_alpha": _l(
                "Time-series alpha a month",
                "Alfa nel tempo al mese",
                P,
                "The intercept of the portfolio's regression on the factors, which GRS tests.",
                "L'intercetta della regressione del portafoglio sui fattori, che GRS verifica.",
            ),
            "alpha_tvalue": _l("t of the alpha", "t dell'alfa", R),
            **{
                f"beta_{name}": _l(f"Beta on {name}", f"Beta su {name}", N)
                for name in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
            },
        },
    ),
    ("fama_macbeth", "joint_tests"): TableLabels(
        "Joint tests of the pricing errors",
        "Test congiunti degli errori di prezzo",
        {
            "test": _l("Test", "Test", T),
            "statistic": _l(
                "Statistic",
                "Statistica",
                N,
                "grs: Gibbons, Ross and Shanken's F on the time-series intercepts; fm_chi2 and "
                "fm_chi2_shanken: the chi-squared of the cross-sectional pricing errors.",
                "grs: la F di Gibbons, Ross e Shanken sulle intercette delle regressioni nel "
                "tempo; fm_chi2 e fm_chi2_shanken: il chi quadro degli errori di prezzo "
                "cross-section.",
            ),
            "distribution": _l("Distribution", "Distribuzione", T),
            "df_num": _l("Degrees of freedom", "Gradi di libertà", K),
            "df_den": _l("Degrees of freedom (denominator)", "Gradi di libertà (denominatore)", K),
            "pvalue": _l(
                "p-value",
                "p-value",
                PV,
                "In sample; exact for GRS only if the errors are normal and independent over time.",
                "In campione; esatto per GRS solo se gli errori sono normali e indipendenti nel "
                "tempo.",
            ),
            "sharpe_factors": _l(
                "Best Sharpe ratio of the factors, a month",
                "Miglior Sharpe dei fattori, al mese",
                R,
                "The largest Sharpe ratio a mix of the factors reached in the sample.",
                "Il più alto indice di Sharpe raggiunto da un mix dei fattori nel campione.",
            ),
            "sharpe_all": _l(
                "Best Sharpe ratio with the portfolios, a month",
                "Miglior Sharpe con i portafogli, al mese",
                R,
                "The same, with the test portfolios added: GRS asks whether they raise it.",
                "Lo stesso, aggiungendo i portafogli di prova: GRS chiede se lo alzano.",
            ),
            "assumption": _l("What it assumes", "Cosa presuppone", T),
        },
    ),
    ("fama_macbeth", "per_period"): TableLabels(
        "Cross-sectional coefficients, month by month",
        "Coefficienti cross-section, mese per mese",
        {
            name: _l(name, name, P)
            for name in ("const", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
        },
    ),
    ("fama_macbeth", "cumulative"): TableLabels(
        "Cross-sectional coefficients, summed over time",
        "Coefficienti cross-section, sommati nel tempo",
        {
            name: _l(name, name, P)
            for name in ("const", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
        },
    ),
    ("fama_macbeth_characteristics", "premia"): TableLabels(
        "Characteristic premia, per month",
        "Premi delle caratteristiche, al mese",
        {
            "coefficient": _l("Coefficient", "Coefficiente", T),
            "premium": _l(
                "Premium a month",
                "Premio al mese",
                N,
                "In decimals (0.001 is 0.1 % a month): the mean of the monthly cross-sectional "
                "coefficients. For log_size, the extra monthly return for one unit more of log "
                "size; const is the intercept.",
                "In decimali (0,001 è lo 0,1 % al mese): la media dei coefficienti "
                "cross-section mensili. Per log_size, il rendimento mensile in più per un'unità "
                "in più di logaritmo della dimensione; const è l'intercetta.",
            ),
            "std_error": _l(
                "Standard error (Fama-MacBeth)",
                "Errore standard (Fama-MacBeth)",
                N,
                "In decimals, from the spread of the monthly coefficients, with the stated "
                "Newey-West lags; the characteristics are observed, so no Shanken correction "
                "applies.",
                "Dalla dispersione dei coefficienti mensili, con i ritardi di Newey-West "
                "indicati; le caratteristiche sono osservate, quindi la correzione di Shanken "
                "non si applica.",
            ),
            "tvalue": _l("t (Fama-MacBeth)", "t (Fama-MacBeth)", R),
            "pvalue": _l("p-value (Fama-MacBeth)", "p-value (Fama-MacBeth)", PV),
        },
    ),
    ("fama_macbeth_characteristics", "per_period"): TableLabels(
        "Cross-sectional coefficients, month by month",
        "Coefficienti cross-section, mese per mese",
        {
            "const": _l("const", "const", N),
            "log_size": _l("log_size", "log_size", N),
            "portfolios": _l(
                "Portfolios that month",
                "Portafogli quel mese",
                K,
                "Those with a return that month and every characteristic the stated lag before.",
                "Quelli con un rendimento quel mese e ogni caratteristica al ritardo indicato.",
            ),
            "r_squared": _l("Cross-sectional R-squared", "R quadro cross-section", R),
        },
    ),
    ("fama_macbeth_characteristics", "cumulative"): TableLabels(
        "Cross-sectional coefficients, summed over time",
        "Coefficienti cross-section, sommati nel tempo",
        {name: _l(name, name, N) for name in ("const", "log_size")},
    ),
    ("fama_macbeth_characteristics", "assets"): TableLabels(
        "Test portfolios over the months they are in",
        "Portafogli di prova nei mesi in cui ci sono",
        {
            "mean_excess_return": _l(
                "Mean excess return a month",
                "Rendimento medio in eccesso al mese",
                P,
                "Over the months the portfolio is in the regressions.",
                "Sui mesi in cui il portafoglio entra nelle regressioni.",
            ),
            "pricing_error": _l(
                "Pricing error a month",
                "Errore di prezzo al mese",
                P,
                "The mean residual over the months the portfolio is in.",
                "Il residuo medio sui mesi in cui il portafoglio è presente.",
            ),
            "months": _l("Months in", "Mesi presenti", K),
            "mean_log_size": _l(
                "Mean log size",
                "Log della dimensione, media",
                N,
                "The mean of the log of the average firm size (millions of USD) used.",
                "La media del logaritmo della dimensione media delle imprese (milioni di USD) "
                "usato.",
            ),
        },
    ),
    ("fama_macbeth_characteristics", "skipped"): TableLabels(
        "Months left out",
        "Mesi esclusi",
        {"reason": _l("Why", "Perché", T)},
    ),
    ("option_pricing", "prices"): TableLabels(
        "Values and Greeks",
        "Valori e greche",
        {
            "contract": _l("Contract", "Contratto", T),
            "type": _l("Call or put", "Call o put", T),
            "strike": _l("Strike", "Strike", M),
            "expiry": _l("Expiry", "Scadenza", T),
            "years": _l("Years to expiry", "Anni alla scadenza", Y),
            "price": _l(
                "Model value",
                "Valore del modello",
                M,
                "A model value, not a quote.",
                "Un valore di modello, non una quotazione.",
            ),
            "delta": _l(
                "Delta",
                "Delta",
                N,
                "Change in value per unit of the underlying.",
                "Variazione del valore per unità del sottostante.",
            ),
            "gamma": _l(
                "Gamma",
                "Gamma",
                N,
                "Change in delta per unit of the underlying.",
                "Variazione del delta per unità del sottostante.",
            ),
            "vega": _l("Vega (per 1.00 of volatility)", "Vega (per 1,00 di volatilità)", M),
            "vega_per_point": _l(
                "Vega (per point of volatility)", "Vega (per punto di volatilità)", M
            ),
            "theta": _l(
                "Theta (a year)",
                "Theta (all'anno)",
                M,
                "Change in value as the valuation date moves on, spot, volatility and rates held.",
                "Variazione del valore col passare del tempo, a spot, volatilità e tassi fermi.",
            ),
            "theta_per_day": _l("Theta (a day)", "Theta (al giorno)", M),
            "rho": _l(
                "Rho (per 1.00 of rates)",
                "Rho (per 1,00 di tassi)",
                M,
                "Change in value for a parallel shift of the zero rates.",
                "Variazione del valore per uno spostamento parallelo dei tassi zero.",
            ),
            "d1": _l("d1", "d1", N),
            "d2": _l("d2", "d2", N),
            # Heston (17.6c)
            "implied_volatility": _l(
                "Black-76 implied volatility",
                "Volatilità implicita di Black-76",
                P,
                "The model value's, on the expiry's forward.",
                "Quella del valore di modello, sul forward della scadenza.",
            ),
            "forward": _l("Forward at expiry", "Forward a scadenza", M),
            "discount": _l("Discount factor at expiry", "Fattore di sconto a scadenza", N),
            "cos_terms": _l(
                "COS terms",
                "Termini di COS",
                K,
                "Doubled until two values differ by less than 1e-10 of the forward.",
                "Raddoppiati finché due valori differiscono di meno di 1e-10 del forward.",
            ),
            "series_error": _l(
                "COS series error",
                "Errore della serie COS",
                M,
                "The change on the last doubling of the terms.",
                "La variazione all'ultimo raddoppio dei termini.",
            ),
            "range_error": _l(
                "COS range error",
                "Errore dell'intervallo COS",
                M,
                "The change on a range 1.5 times wider.",
                "La variazione su un intervallo 1,5 volte più ampio.",
            ),
            "lewis": _l(
                "Lewis's integral",
                "Integrale di Lewis",
                M,
                "The second route from the characteristic function.",
                "Il secondo calcolo dalla funzione caratteristica.",
            ),
            "lewis_error": _l("Lewis's quadrature error", "Errore di quadratura di Lewis", M),
            "d_v0": _l(
                "Derivative in v0",
                "Derivata in v0",
                M,
                "Central differences, per 1.00 of variance.",
                "Differenze centrate, per 1,00 di varianza.",
            ),
            "d_kappa": _l(
                "Derivative in kappa",
                "Derivata in kappa",
                M,
                "Central differences.",
                "Differenze centrate.",
            ),
            "d_theta": _l(
                "Derivative in theta",
                "Derivata in theta",
                M,
                "Central differences, per 1.00 of long-run variance.",
                "Differenze centrate, per 1,00 di varianza di lungo periodo.",
            ),
            "d_sigma": _l(
                "Derivative in sigma",
                "Derivata in sigma",
                M,
                "Central differences.",
                "Differenze centrate.",
            ),
            "d_rho": _l(
                "Derivative in rho",
                "Derivata in rho",
                M,
                "Central differences.",
                "Differenze centrate.",
            ),
            "d_rate": _l(
                "Derivative in the rates",
                "Derivata nei tassi",
                M,
                "A parallel shift of the zero rates, per 1.00.",
                "Uno spostamento parallelo dei tassi zero, per 1,00.",
            ),
            "standard_error": _l("Standard error", "Errore standard", M),
            "plain": _l(
                "Value without the control",
                "Valore senza il controllo",
                M,
                "The same paths, no control variate.",
                "Gli stessi percorsi, senza variabile di controllo.",
            ),
            "plain_standard_error": _l(
                "Standard error without the control", "Errore standard senza il controllo", M
            ),
            "bias": _l(
                "Bias by halving the step",
                "Bias dimezzando il passo",
                M,
                "These steps less half as many, on the same numbers: the coarser run's bias.",
                "Questi passi meno la metà, sugli stessi numeri: il bias del calcolo più "
                "grossolano.",
            ),
            "bias_standard_error": _l("Standard error of the bias", "Errore standard del bias", M),
            "cos_vanilla": _l(
                "Vanilla by COS",
                "Vanilla con COS",
                M,
                "The contract without its barrier: the reference, or the control's mean.",
                "Il contratto senza barriera: il riferimento, o la media del controllo.",
            ),
            "control_correlation": _l(
                "Correlation with the control", "Correlazione con il controllo", C
            ),
            "variance_ratio": _l(
                "Variance reduction",
                "Riduzione della varianza",
                R,
                "The plain estimator's variance over this one's.",
                "La varianza dello stimatore semplice su quella di questo.",
            ),
            "scheme": _l(
                "Scheme",
                "Schema",
                T,
                "qe_m: QE with the martingale correction; qe: without; euler: full truncation.",
                "qe_m: QE con la correzione di martingala; qe: senza; euler: troncamento completo.",
            ),
            "style": _l("Exercise", "Esercizio", T),
            "barrier": _l("Barrier", "Barriera", T),
            "barrier_level": _l("Barrier level", "Livello della barriera", M),
            "method": _l("Method", "Metodo", T),
            "steps": _l(
                "Steps",
                "Passi",
                K,
                "A tree's steps, or a grid's steps in the spot.",
                "I passi di un albero, o quelli di una griglia nello spot.",
            ),
            "time_steps": _l("Time steps", "Passi nel tempo", K),
            "price_standard_error": _l(
                "Standard error of the value",
                "Errore standard del valore",
                M,
                "A Monte Carlo value is an estimate: its standard error says how far it may be.",
                "Un valore Monte Carlo è una stima: l'errore standard dice quanto può scostarsi.",
            ),
            "price_lower": _l("Value: 95 % interval, low", "Valore: intervallo al 95 %, basso", M),
            "price_upper": _l("Value: 95 % interval, high", "Valore: intervallo al 95 %, alto", M),
            "delta_standard_error": _l("Standard error of delta", "Errore standard del delta", N),
            "gamma_standard_error": _l("Standard error of gamma", "Errore standard del gamma", N),
            "vega_standard_error": _l("Standard error of vega", "Errore standard del vega", M),
            "theta_standard_error": _l("Standard error of theta", "Errore standard del theta", M),
            "rho_standard_error": _l("Standard error of rho", "Errore standard del rho", M),
            "generator": _l(
                "Numbers",
                "Numeri",
                T,
                "pseudo: pseudo-random numbers; sobol: scrambled Sobol points.",
                "pseudo: numeri pseudo-casuali; sobol: punti di Sobol rimescolati.",
            ),
            "paths": _l(
                "Paths", "Percorsi", K, "Per scrambling with Sobol.", "Per ripetizione con Sobol."
            ),
            "replications": _l("Sobol scramblings", "Ripetizioni di Sobol", K),
            "antithetic": _l("Antithetic pairs", "Coppie antitetiche", B),
            "control_variate": _l("Control variate", "Variabile di controllo", B),
            "payoff": _l("Payoff", "Payoff", T),
            "approximation": _l(
                "Approximation",
                "Approssimazione",
                B,
                "True for a barrier watched on dates: Broadie, Glasserman and Kou's shift.",
                "Vero per una barriera osservata su date: lo spostamento di Broadie, "
                "Glasserman e Kou.",
            ),
            "dates": _l(
                "Monitoring dates",
                "Date di osservazione",
                K,
                "Empty when the path is watched continuously.",
                "Vuoto quando il percorso è osservato in continuo.",
            ),
            "greeks": _l(
                "Greeks by",
                "Greche con",
                T,
                "bump: central bumps on the same numbers; likelihood_ratio: for a payoff that "
                "jumps.",
                "bump: variazioni centrate sugli stessi numeri; likelihood_ratio: per un payoff "
                "che salta.",
            ),
            "closed_form": _l("Closed form", "Formula chiusa", M),
            "closed_form_kind": _l(
                "Closed form is",
                "La formula chiusa è",
                T,
                "exact, BGK approximation, or none.",
                "esatta, approssimazione BGK, o assente.",
            ),
            "continuous": _l(
                "Watched continuously",
                "Osservata in continuo",
                M,
                "The same contract watched continuously, in closed form.",
                "Lo stesso contratto osservato in continuo, in formula chiusa.",
            ),
            "control": _l(
                "Control",
                "Controllo",
                T,
                "terminal: the discounted terminal price; geometric: the geometric average's "
                "payoff.",
                "terminal: il prezzo finale scontato; geometric: il payoff della media geometrica.",
            ),
        },
    ),
    ("option_pricing", "smile"): TableLabels(
        "The model's smile",
        "Lo smile del modello",
        {
            "moneyness": _l(
                "Log-moneyness over the square root of the time",
                "Log-moneyness sulla radice del tempo",
                N,
                "ln(strike / forward) / sqrt(T): the same grid at every expiry.",
                "ln(strike / forward) / sqrt(T): la stessa griglia a ogni scadenza.",
            ),
            "log_moneyness": _l(
                "Log-moneyness",
                "Log-moneyness",
                N,
                "ln(strike / forward).",
                "ln(strike / forward).",
            ),
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "forward": _l("Forward", "Forward", M),
            "strike": _l("Strike", "Strike", M),
            "implied_volatility": _l(
                "Implied volatility",
                "Volatilità implicita",
                P,
                "Black-76's, of Heston's out-of-the-money value; empty where none gives it.",
                "Quella di Black-76, del valore out-of-the-money di Heston; vuota dove nessuna lo "
                "dà.",
            ),
        },
    ),
    ("option_pricing", "step_bias"): TableLabels(
        "The schemes' bias as the step shrinks",
        "Il bias degli schemi al ridursi del passo",
        {
            "steps": _l("Steps", "Passi", K),
            "series": _l("Contract and scheme", "Contratto e schema", T),
            "contract": _l("Contract", "Contratto", T),
            "scheme": _l(
                "Scheme",
                "Schema",
                T,
                "qe_m: QE with the martingale correction; qe: without; euler: full truncation.",
                "qe_m: QE con la correzione di martingala; qe: senza; euler: troncamento completo.",
            ),
            "value": _l(
                "Value at these steps",
                "Valore a questi passi",
                M,
                "Without the control, so that the scheme's bias shows.",
                "Senza il controllo, perché si veda il bias dello schema.",
            ),
            "standard_error": _l("Standard error", "Errore standard", M),
            "bias": _l(
                "Bias by halving the step",
                "Bias dimezzando il passo",
                M,
                "These steps less half as many, on the same numbers.",
                "Questi passi meno la metà, sugli stessi numeri.",
            ),
            "bias_standard_error": _l("Standard error of the bias", "Errore standard del bias", M),
            "reference": _l(
                "COS",
                "COS",
                M,
                "The vanilla's value by the characteristic function; none for a barrier.",
                "Il valore della vanilla dalla funzione caratteristica; nessuno per una barriera.",
            ),
            "difference": _l("Paths less COS", "Percorsi meno COS", M),
        },
    ),
    ("option_pricing", "greeks"): TableLabels(
        "Each Greek by each estimator",
        "Ogni greca con ogni stimatore",
        {
            "id": _l("Greek and estimator", "Greca e stimatore", T),
            "contract": _l("Contract", "Contratto", T),
            "greek": _l("Greek", "Greca", T),
            "estimator": _l(
                "Estimator",
                "Stimatore",
                T,
                "Pathwise (mixed for gamma) or likelihood ratio, on the same paths.",
                "Pathwise (misto per gamma) o likelihood ratio, sugli stessi percorsi.",
            ),
            "estimate": _l("Estimate", "Stima", N),
            "standard_error": _l("Standard error", "Errore standard", N),
            "closed_form": _l("Closed form", "Formula chiusa", N),
            "distance": _l(
                "Distance (standard errors)",
                "Distanza (errori standard)",
                N,
                "The estimate minus the closed form, in standard errors.",
                "La stima meno la formula chiusa, in errori standard.",
            ),
            "variance_per_path": _l(
                "Variance per path",
                "Varianza per percorso",
                N,
                "The estimator's variance for one path: the lower, the fewer paths it needs.",
                "La varianza dello stimatore per un percorso: più è bassa, meno percorsi servono.",
            ),
        },
    ),
    ("option_pricing", "variance_reduction"): TableLabels(
        "What each technique saves",
        "Cosa risparmia ogni tecnica",
        {
            "technique": _l("Technique", "Tecnica", T),
            "contract": _l("Contract", "Contratto", T),
            "generator": _l("Numbers", "Numeri", T),
            "antithetic": _l("Antithetic pairs", "Coppie antitetiche", B),
            "control_variate": _l("Control variate", "Variabile di controllo", B),
            "paths": _l(
                "Paths", "Percorsi", K, "Per scrambling with Sobol.", "Per ripetizione con Sobol."
            ),
            "replications": _l("Sobol scramblings", "Ripetizioni di Sobol", K),
            "value": _l("Estimate", "Stima", M),
            "standard_error": _l("Standard error", "Errore standard", M),
            "variance_ratio": _l(
                "Variance ratio",
                "Rapporto di varianza",
                N,
                "Plain pseudo-random variance over this one's at the same numbers: how many "
                "times fewer paths it needs.",
                "La varianza dei numeri pseudo-casuali semplici su quella di questa tecnica, a "
                "parità di numeri: quante volte meno percorsi le servono.",
            ),
            "closed_form": _l("Closed form", "Formula chiusa", M),
            "control": _l("Control", "Controllo", T),
        },
    ),
    ("option_pricing", "convergence"): TableLabels(
        "The value as the steps grow",
        "Il valore al crescere dei passi",
        {
            "steps": _l("Steps", "Passi", K),
            "paths": _l(
                "Paths", "Percorsi", K, "Per scrambling with Sobol.", "Per ripetizione con Sobol."
            ),
            "standard_error": _l("Standard error", "Errore standard", M),
            "lower": _l("95 % interval, low", "Intervallo al 95 %, basso", M),
            "upper": _l("95 % interval, high", "Intervallo al 95 %, alto", M),
            "contract": _l("Contract", "Contratto", T),
            "time_steps": _l("Time steps", "Passi nel tempo", K),
            "value": _l("Value at these steps", "Valore a questi passi", M),
            "reference": _l(
                "Closed form",
                "Formula chiusa",
                M,
                "Black-Scholes or the barrier formula; none for American options.",
                "Black-Scholes o la formula delle barriere; nessuna per le americane.",
            ),
            "difference": _l("Difference from the closed form", "Differenza dalla formula", M),
        },
    ),
    ("option_pricing", "exercise_boundary"): TableLabels(
        "Early-exercise boundary",
        "Frontiera di esercizio anticipato",
        {
            "years": _l("Years from today", "Anni da oggi", Y),
            "contract": _l("Contract", "Contratto", T),
            "critical_spot": _l(
                "Critical spot",
                "Spot critico",
                M,
                "A put is exercised at or below it, a call at or above it.",
                "Una put si esercita a questo spot o sotto, una call a questo spot o sopra.",
            ),
        },
    ),
    ("option_pricing", "checks"): TableLabels(
        "Each value checked a second way",
        "Ogni valore controllato in un secondo modo",
        {
            "id": _l("Check", "Controllo", T),
            "check": _l("What is checked", "Cosa si controlla", T),
            "contract": _l("Contract", "Contratto", T),
            "value": _l("Value", "Valore", N),
            "second_route": _l(
                "Second route",
                "Secondo calcolo",
                N,
                "Put-call parity, a central finite difference or the implied "
                "volatility's round trip.",
                "Parità put-call, una differenza finita centrata o il ritorno "
                "dalla volatilità implicita.",
            ),
            "difference": _l("Difference", "Differenza", N),
            "tolerance": _l("Tolerance", "Tolleranza", N),
            "passed": _l("Within the tolerance", "Entro la tolleranza", B),
        },
    ),
    ("option_pricing", "profiles"): TableLabels(
        "Value and Greeks across the spot",
        "Valore e greche al variare dello spot",
        {
            "spot": _l("Spot", "Spot", M),
            "contract": _l("Contract", "Contratto", T),
            "value": _l("Model value today", "Valore di modello oggi", M),
            "payoff_at_expiry": _l("Payoff at expiry", "Valore a scadenza", M),
            "delta": _l("Delta", "Delta", N),
            "gamma": _l("Gamma", "Gamma", N),
            "vega": _l("Vega (per 1.00 of volatility)", "Vega (per 1,00 di volatilità)", M),
            "standard_error": _l("Standard error of the value", "Errore standard del valore", M),
            "delta_standard_error": _l("Standard error of delta", "Errore standard del delta", N),
            "closed_form": _l("Closed form", "Formula chiusa", M),
            "closed_form_delta": _l("Closed form's delta", "Delta della formula chiusa", N),
        },
    ),
    ("option_pricing", "position"): TableLabels(  # 17.7c
        "The position across the spot",
        "La posizione al variare dello spot",
        {
            "spot": _l("Spot", "Spot", M),
            "value": _l("Value today", "Valore oggi", M),
            "payoff_at_expiry": _l("Payoff at expiry", "Valore a scadenza", M),
            "profit_at_expiry": _l(
                "Profit at expiry, at face value",
                "Profitto a scadenza, a valore facciale",
                M,
                "The payoff at expiry less the cost today, not carried at the rate, without "
                "the underlying's dividends.",
                "Il valore a scadenza meno il costo di oggi, non capitalizzato al tasso, senza "
                "i dividendi del sottostante.",
            ),
            "delta": _l("Delta", "Delta", N),
            "gamma": _l("Gamma", "Gamma", N),
            "vega": _l("Vega (per 1.00 of volatility)", "Vega (per 1,00 di volatilità)", M),
            "theta": _l("Theta (a year)", "Theta (annuo)", M),
        },
    ),
    ("option_pricing", "position_summary"): TableLabels(  # 17.7c
        "The position: cost, Greeks and expiry",
        "La posizione: costo, greche e scadenza",
        {
            "measure": _l("Measure", "Misura", T),
            "value": _l("Value", "Valore", N),
        },
    ),
    ("options_lab", "legs"): TableLabels(  # 22.10c
        "Your options, one by one",
        "Le tue opzioni, una per una",
        {
            "leg": _l("Option", "Opzione", S),
            "side": _l("You", "Tu", S),
            "quantity": _l("How many", "Quante", N),
            "type": _l("Type", "Tipo", S),
            "style": _l("Exercise", "Esercizio", S),
            "strike": _l("Strike", "Strike", M),
            "strike_share": _l("Strike, on today's price", "Strike, sul prezzo di oggi", P),
            "expiry": _l("Expiry", "Scadenza", T),
            "days": _l("Days to expiry", "Giorni alla scadenza", K),
            "volatility": _l("Volatility used", "Volatilità usata", P),
            "price": _l(
                "Model value of one, per unit",
                "Valore di modello di una, per unità",
                M,
                "A model value, not a quote.",
                "Un valore di modello, non una quotazione.",
            ),
            "cost": _l(
                "What it costs",
                "Quanto costa",
                M,
                "Below zero: you receive it.",
                "Sotto zero: lo ricevi.",
            ),
            **_LAB_GREEKS,
        },
    ),
    ("options_lab", "summary"): TableLabels(
        "Cost, best and worst result",
        "Costo, risultato migliore e peggiore",
        {
            "basis": _l("Counted", "Conto", S),
            "cost": _l(
                "Cost today",
                "Costo oggi",
                M,
                "Below zero: you receive it.",
                "Sotto zero: lo ricevi.",
            ),
            "fees": _l("Fees", "Commissioni", M),
            "max_gain": _l(
                "Best result at the first expiry",
                "Risultato migliore alla prima scadenza",
                M,
                "\N{INFINITY} means it grows without limit with the price.",
                "\N{INFINITY} vuol dire che cresce senza limite con il prezzo.",
            ),
            "max_gain_spot": _l(
                "Price at which it is the best",
                "Prezzo a cui è il migliore",
                M,
                "Missing when the result only comes closer to it as the price rises.",
                "Manca quando il risultato ci si avvicina soltanto, man mano che il prezzo sale.",
            ),
            "max_loss": _l(
                "Worst result at the first expiry",
                "Risultato peggiore alla prima scadenza",
                M,
                "-\N{INFINITY} means the loss has no limit.",
                "-\N{INFINITY} vuol dire che la perdita non ha limite.",
            ),
            "max_loss_spot": _l("Price at which it is the worst", "Prezzo a cui è il peggiore", M),
            "horizon": _l("First expiry", "Prima scadenza", T),
            "days": _l("Days to it", "Giorni che mancano", K),
            "exact": _l(
                "Exact",
                "Esatto",
                B,
                "No: the options end on different days, and the results are searched.",
                "No: le opzioni finiscono in giorni diversi e i risultati sono cercati.",
            ),
        },
    ),
    ("options_lab", "break_evens"): TableLabels(
        "Prices at which you neither gain nor lose",
        "Prezzi a cui non guadagni e non perdi",
        {
            "break_even": _l("Break-even", "Pareggio", T),
            "basis": _l("Counted", "Conto", S),
            "spot": _l("Price at the first expiry", "Prezzo alla prima scadenza", M),
            "move": _l("From today's price", "Dal prezzo di oggi", P),
            "until": _l(
                "And up to",
                "E fino a",
                M,
                "The result is zero from the first price to this one.",
                "Il risultato è zero dal primo prezzo a questo.",
            ),
        },
    ),
    ("options_lab", "profile"): TableLabels(
        "The result at every price",
        "Il risultato a ogni prezzo",
        {
            "spot": _l("Price of the underlying", "Prezzo del sottostante", M),
            "profit_at_horizon": _l(
                "Result at the first expiry", "Risultato alla prima scadenza", M
            ),
            "net_profit_at_horizon": _l(
                "Result at the first expiry, after fees",
                "Risultato alla prima scadenza, dopo le commissioni",
                M,
            ),
            "profit_today": _l("Result today", "Risultato oggi", M),
            "value_today": _l("Value today", "Valore oggi", M),
            "value_at_horizon": _l("Value at the first expiry", "Valore alla prima scadenza", M),
            **_LAB_GREEKS,
        },
    ),
    ("options_lab", "what_if_volatility"): TableLabels(
        "Today, if the price and the volatility move",
        "Oggi, se si muovono il prezzo e la volatilità",
        _MOVES,
    ),
    ("options_lab", "what_if_time"): TableLabels(
        "As the days go by, if the price moves",
        "Col passare dei giorni, se il prezzo si muove",
        _MOVES,
    ),
    ("options_lab", "simulation"): TableLabels(
        "The same value on random paths",
        "Lo stesso valore su percorsi casuali",
        {
            "what": _l("What", "Cosa", S),
            "paths": _l("Paths", "Percorsi", K),
            "antithetic": _l("Mirrored paths", "Percorsi speculari", B),
            "value": _l("Estimate", "Stima", M),
            "standard_error": _l("Standard error", "Errore standard", M),
            "lower": _l("95 % interval, low", "Intervallo al 95 %, basso", M),
            "upper": _l("95 % interval, high", "Intervallo al 95 %, alto", M),
            "reference": _l("Formula", "Formula", M),
            "difference": _l("Difference", "Differenza", M),
            "variance_ratio": _l(
                "Variance saved by mirroring",
                "Varianza risparmiata dagli speculari",
                N,
                "2 means as precise as twice the paths.",
                "2 vuol dire preciso come con il doppio dei percorsi.",
            ),
        },
    ),
    ("options_lab", "checks"): TableLabels(
        "Each result checked a second way",
        "Ogni risultato controllato in un secondo modo",
        {
            "id": _l("Check", "Controllo", T),
            "check": _l("What is checked", "Cosa si controlla", T),
            "contract": _l("Option", "Opzione", S),
            "value": _l("Value", "Valore", N),
            "second_route": _l("Second route", "Secondo calcolo", N),
            "difference": _l("Difference", "Differenza", N),
            "tolerance": _l("Tolerance", "Tolleranza", N),
            "passed": _l("Within tolerance", "Entro la tolleranza", B),
            "note": _l("Note", "Nota", T),
        },
    ),
    ("option_pricing", "implied"): TableLabels(
        "Implied volatilities",
        "Volatilità implicite",
        {
            "contract": _l("Contract", "Contratto", T),
            "market_price": _l("Price given", "Prezzo dato", M),
            "implied_volatility": _l(
                "Implied volatility",
                "Volatilità implicita",
                P,
                "The volatility at which the model gives the price.",
                "La volatilità a cui il modello dà il prezzo.",
            ),
            "model_price": _l(
                "Model value at the stated volatility",
                "Valore di modello alla volatilità indicata",
                M,
            ),
        },
    ),
    ("hedging_lab", "frontier"): TableLabels(
        "Risk against cost as the hedge is rebalanced more often",
        "Rischio contro costo al crescere dei ribilanciamenti",
        {
            "rebalances": _l(
                "Rebalancing dates",
                "Date di ribilanciamento",
                K,
                "The dates the hedge is set, the start included.",
                "Le date in cui si fissa la copertura, inizio compreso.",
            ),
            "hedge": _l("Hedge", "Copertura", T),
            "hedge_volatility": _l(
                "Hedge volatility",
                "Volatilità della copertura",
                P,
                "The volatility of the Black-Scholes deltas.",
                "La volatilità dei delta di Black-Scholes.",
            ),
            "every_days": _l("Every (days)", "Ogni (giorni)", K),
            "mean_pnl": _l(
                "Mean P&L",
                "P&L medio",
                M,
                "Discounted to today, costs paid.",
                "Scontato a oggi, costi pagati.",
            ),
            "mean_pnl_standard_error": _l(
                "Standard error of the mean P&L", "Errore standard del P&L medio", M
            ),
            "sd_pnl": _l(
                "Standard deviation of the P&L",
                "Deviazione standard del P&L",
                M,
                "The hedge's width: what discrete dates and the world leave unhedged.",
                "L'ampiezza della copertura: ciò che date discrete e mondo lasciano scoperto.",
            ),
            "p1": _l("P&L, 1st percentile", "P&L, 1° percentile", M),
            "p5": _l("P&L, 5th percentile", "P&L, 5° percentile", M),
            "p50": _l("P&L, median", "P&L, mediana", M),
            "p95": _l("P&L, 95th percentile", "P&L, 95° percentile", M),
            "expected_shortfall_5": _l(
                "Expected shortfall at 5 %",
                "Expected shortfall al 5 %",
                M,
                "The mean of the worst 5 % of the P&Ls.",
                "La media del 5 % peggiore dei P&L.",
            ),
            "mean_cost": _l(
                "Mean cost", "Costo medio", M, "Discounted to today.", "Scontato a oggi."
            ),
            "mean_cost_standard_error": _l(
                "Standard error of the mean cost", "Errore standard del costo medio", M
            ),
            "mean_turnover": _l(
                "Mean traded value",
                "Valore scambiato medio",
                M,
                "The set-up, the rebalancing and the unwinding, not discounted.",
                "Apertura, ribilanciamenti e chiusura, non scontati.",
            ),
            "leading_sd": _l(
                "Width to leading order",
                "Ampiezza al primo ordine",
                M,
                "An approximation in the step, by quadrature: only where the hedge's volatility "
                "is the GBM world's.",
                "Un'approssimazione nel passo, per quadratura: solo dove la volatilità della "
                "copertura è quella del mondo GBM.",
            ),
            "leading_cost": _l(
                "Cost to leading order",
                "Costo al primo ordine",
                M,
                "An approximation in the step, by quadrature, with the set-up and the unwinding.",
                "Un'approssimazione nel passo, per quadratura, con apertura e chiusura.",
            ),
        },
    ),
    ("hedging_lab", "distribution"): TableLabels(
        "The P&L's distribution, hedge by hedge",
        "La distribuzione del P&L, copertura per copertura",
        {
            "pnl": _l("P&L (a bin's centre)", "P&L (centro della classe)", M),
            "series": _l("Hedge", "Copertura", T),
            "hedge_volatility": _l("Hedge volatility", "Volatilità della copertura", P),
            "every_days": _l("Every (days)", "Ogni (giorni)", K),
            "density": _l(
                "Density",
                "Densità",
                N,
                "The share of paths in the bin, per unit of P&L; the bins are shared.",
                "La quota di percorsi nella classe, per unità di P&L; le classi sono comuni.",
            ),
        },
    ),
    ("hedging_lab", "checks"): TableLabels(
        "Each simulation checked against an identity",
        "Ogni simulazione controllata con un'identità",
        {
            "id": _l("Check", "Controllo", T),
            "check": _l("What is checked", "Cosa si controlla", T),
            "series": _l("Hedge", "Copertura", T),
            "value": _l("Value", "Valore", M),
            "second_route": _l(
                "Second route",
                "Secondo calcolo",
                M,
                "The premium less the world's value, the costs paid, or Lewis's integral.",
                "Il premio meno il valore nel mondo, i costi pagati, o l'integrale di Lewis.",
            ),
            "difference": _l("Difference", "Differenza", M),
            "tolerance": _l("Tolerance", "Tolleranza", M),
            "passed": _l("Within the tolerance", "Entro la tolleranza", B),
            "note": _l("Note", "Nota", T),
        },
    ),
    ("vol_surface", "quotes"): TableLabels(
        "Quotes, and which entered the fit",
        "Quotazioni, e quali sono entrate nell'adattamento",
        {
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "strike": _l("Strike", "Strike", M),
            "type": _l("Call or put", "Call o put", T),
            "bid": _l("Bid", "Denaro", M),
            "ask": _l("Ask", "Lettera", M),
            "forward": _l("Forward", "Forward", M),
            "log_moneyness": _l(
                "Log-moneyness",
                "Log-moneyness",
                N,
                "ln(strike / forward).",
                "ln(strike / forward).",
            ),
            "bid_volatility": _l("Bid's implied volatility", "Volatilità implicita del denaro", P),
            "mid_volatility": _l(
                "Mid's implied volatility",
                "Volatilità implicita del medio",
                P,
                "Black-76 on the expiry's forward and discount factor.",
                "Black-76 sul forward e sul fattore di sconto della scadenza.",
            ),
            "ask_volatility": _l(
                "Ask's implied volatility", "Volatilità implicita della lettera", P
            ),
            "used": _l("Entered the fit", "Entrata nell'adattamento", B),
            "reason": _l("Why not", "Perché no", T),
        },
    ),
    ("vol_surface", "forwards"): TableLabels(
        "Forwards and discount factors",
        "Forward e fattori di sconto",
        {
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "discount": _l("Discount factor", "Fattore di sconto", N),
            "forward": _l("Forward", "Forward", M),
            "rate": _l("Rate implied", "Tasso implicito", P),
            "largest_residual": _l(
                "Largest parity residual",
                "Residuo di parità più grande",
                M,
                "Call minus put, less the line, at the strikes used.",
                "Call meno put, meno la retta, agli strike usati.",
            ),
        },
    ),
    ("vol_surface", "fit"): TableLabels(
        "The fit per expiry",
        "L'adattamento per scadenza",
        {
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "quotes": _l("Quotes fitted", "Quotazioni adattate", K),
            "a": _l("SVI a", "SVI a", N),
            "b": _l("SVI b", "SVI b", N),
            "m": _l("SVI m", "SVI m", N),
            "rho": _l("SVI rho", "SVI rho", N),
            "sigma": _l("SVI sigma", "SVI sigma", N),
            "rmse_points": _l(
                "Root mean square error (volatility points)",
                "Errore quadratico medio (punti di volatilità)",
                N,
            ),
            "largest_error_points": _l(
                "Largest error (volatility points)", "Errore più grande (punti di volatilità)", N
            ),
            "inside_spread": _l(
                "Share inside the bid-ask range",
                "Quota dentro la forchetta denaro-lettera",
                P,
            ),
            "lowest_strike_k": _l(
                "Lowest quoted log-moneyness", "Log-moneyness quotata più bassa", N
            ),
            "highest_strike_k": _l(
                "Highest quoted log-moneyness", "Log-moneyness quotata più alta", N
            ),
        },
    ),
    ("vol_surface", "checks"): TableLabels(
        "Static arbitrage, checked on a grid",
        "Arbitraggio statico, controllato su una griglia",
        {
            "check": _l(
                "What is checked",
                "Cosa si controlla",
                T,
                "butterfly: g within an expiry; calendar: total variance across two; forward: "
                "parity against the true forward (synthetic quotes).",
                "butterfly: g in una scadenza; calendar: varianza totale fra due; forward: la "
                "parità contro il forward vero (quotazioni sintetiche).",
            ),
            "expiry": _l("Expiry", "Scadenza", T),
            "later_expiry": _l("Later expiry", "Scadenza successiva", T),
            "value": _l(
                "Smallest value",
                "Valore più piccolo",
                N,
                "g's minimum, the smallest gap in total variance, or the forward's relative gap.",
                "Il minimo di g, il divario più piccolo di varianza totale, o lo scarto relativo "
                "del forward.",
            ),
            "at_log_moneyness": _l("At log-moneyness", "Alla log-moneyness", N),
            "inside_quotes": _l(
                "Violation inside the quoted strikes",
                "Violazione dentro gli strike quotati",
                B,
                "Outside them, the fit's wings decide, not the quotes.",
                "Fuori, decidono le ali dell'adattamento, non le quotazioni.",
            ),
            "left_wing": _l("Left wing's slope", "Pendenza dell'ala sinistra", N),
            "right_wing": _l("Right wing's slope", "Pendenza dell'ala destra", N),
            "passed": _l("Passed", "Superato", B),
            "detail": _l("Result", "Esito", T),
        },
    ),
    ("vol_surface", "surface"): TableLabels(
        "The implied surface",
        "La superficie implicita",
        {
            "log_moneyness": _l("Log-moneyness", "Log-moneyness", N),
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "strike": _l("Strike", "Strike", M),
            "implied_volatility": _l("Implied volatility", "Volatilità implicita", P),
            "total_variance": _l("Total implied variance", "Varianza implicita totale", N),
        },
    ),
    ("vol_surface", "local_volatility"): TableLabels(
        "Local volatility",
        "Volatilità locale",
        {
            "log_moneyness": _l("Log-moneyness", "Log-moneyness", N),
            "time": _l("Years", "Anni", Y),
            "expiry": _l("Expiry (empty between expiries)", "Scadenza (vuota fra le scadenze)", T),
            "strike": _l("Strike", "Strike", M),
            "local_volatility": _l(
                "Local volatility",
                "Volatilità locale",
                P,
                "Dupire's, from the surface's exact derivatives.",
                "Quella di Dupire, dalle derivate esatte della superficie.",
            ),
            "implied_volatility": _l("Implied volatility", "Volatilità implicita", P),
            "reason": _l("Why not defined", "Perché non è definita", T),
        },
    ),
    ("vol_surface", "round_trip"): TableLabels(
        "Each quote valued back under local volatility",
        "Ogni quotazione rivalutata sotto volatilità locale",
        {
            "expiry": _l("Expiry", "Scadenza", T),
            "strike": _l("Strike", "Strike", M),
            "type": _l("Call or put", "Call o put", T),
            "surface_volatility": _l(
                "Surface's implied volatility", "Volatilità della superficie", P
            ),
            "grid_value": _l("Grid value", "Valore sulla griglia", M),
            "grid_volatility": _l(
                "Volatility the grid implies", "Volatilità implicita dalla griglia", P
            ),
            "grid_gap_points": _l(
                "Grid less surface (volatility points)",
                "Griglia meno superficie (punti di volatilità)",
                N,
            ),
            "monte_carlo_value": _l("Monte Carlo value", "Valore Monte Carlo", M),
            "standard_error": _l("Standard error", "Errore standard", M),
            "bias_estimate": _l(
                "Monte Carlo's bias, estimated",
                "Distorsione del Monte Carlo, stimata",
                M,
                "Minus the change from half the steps, on the same increments.",
                "Meno la variazione rispetto a metà dei passi, sugli stessi incrementi.",
            ),
            "monte_carlo_volatility": _l(
                "Volatility Monte Carlo implies", "Volatilità implicita dal Monte Carlo", P
            ),
            "monte_carlo_gap_points": _l(
                "Monte Carlo less surface (volatility points)",
                "Monte Carlo meno superficie (punti di volatilità)",
                N,
            ),
            "reason": _l("Why not valued", "Perché non valutata", T),
        },
    ),
    ("vol_surface", "heston"): TableLabels(
        "Heston calibrated to the quotes",
        "Heston calibrato sulle quotazioni",
        {
            "v0": _l("v0, today's variance", "v0, la varianza di oggi", N),
            "kappa": _l("kappa, the speed of mean reversion", "kappa, la velocità di ritorno", N),
            "theta": _l("theta, the long-run variance", "theta, la varianza di lungo periodo", N),
            "sigma": _l(
                "sigma, the volatility of variance", "sigma, la volatilità della varianza", N
            ),
            "rho": _l(
                "rho, the spot-variance correlation", "rho, la correlazione spot-varianza", C
            ),
            "feller_gap": _l(
                "Feller gap",
                "Scarto di Feller",
                N,
                "2 kappa theta - sigma^2: below zero, the variance can reach 0. Reported, not "
                "imposed.",
                "2 kappa theta - sigma^2: sotto zero, la varianza può toccare 0. Riportato, non "
                "imposto.",
            ),
            "quotes": _l("Quotes fitted", "Quotazioni adattate", K),
            "rmse_points": _l(
                "Root mean square error (volatility points)",
                "Errore quadratico medio (punti di volatilità)",
                N,
            ),
            "largest_error_points": _l(
                "Largest error (volatility points)", "Errore più grande (punti di volatilità)", N
            ),
            "inside_spread": _l(
                "Share inside the bid-ask range", "Quota dentro la forchetta denaro-lettera", P
            ),
            "condition_number": _l(
                "Condition number of J'J",
                "Numero di condizione di J'J",
                N,
                "Large: some combination of parameters barely moves the fit.",
                "Grande: qualche combinazione di parametri sposta appena l'adattamento.",
            ),
            "starts": _l("Starts", "Partenze", K),
            "redraws": _l("Redraws within the spread", "Riestrazioni nello spread", K),
        },
    ),
    ("vol_surface", "heston_fit"): TableLabels(
        "Each quote against Heston",
        "Ogni quotazione contro Heston",
        {
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "strike": _l("Strike", "Strike", M),
            "type": _l("Call or put", "Call o put", T),
            "log_moneyness": _l("Log-moneyness", "Log-moneyness", N),
            "quote_volatility": _l("Mid's implied volatility", "Volatilità implicita del medio", P),
            "bid_volatility": _l("Bid's implied volatility", "Volatilità implicita del denaro", P),
            "ask_volatility": _l(
                "Ask's implied volatility", "Volatilità implicita della lettera", P
            ),
            "model_volatility": _l(
                "Heston's implied volatility", "Volatilità implicita di Heston", P
            ),
            "error_points": _l(
                "Heston less the quote (volatility points)",
                "Heston meno la quotazione (punti di volatilità)",
                N,
            ),
            "inside_spread": _l(
                "Inside the bid-ask range", "Dentro la forchetta denaro-lettera", B
            ),
        },
    ),
    ("vol_surface", "heston_stability"): TableLabels(
        "How firmly the quotes fix Heston",
        "Quanto le quotazioni fissano Heston",
        {
            "part": _l(
                "Part",
                "Parte",
                T,
                "start: one start's end point; redraw: one redraw's fit; redraws: their "
                "percentiles.",
                "start: dove arriva una partenza; redraw: l'adattamento di una riestrazione; "
                "redraws: i loro percentili.",
            ),
            "row": _l("Row", "Riga", T),
            "start_v0": _l("Start: v0", "Partenza: v0", N),
            "start_kappa": _l("Start: kappa", "Partenza: kappa", N),
            "start_theta": _l("Start: theta", "Partenza: theta", N),
            "start_sigma": _l("Start: sigma", "Partenza: sigma", N),
            "start_rho": _l("Start: rho", "Partenza: rho", C),
            "v0": _l("v0", "v0", N),
            "kappa": _l("kappa", "kappa", N),
            "theta": _l("theta", "theta", N),
            "sigma": _l("sigma", "sigma", N),
            "rho": _l("rho", "rho", C),
            "feller_gap": _l("Feller gap", "Scarto di Feller", N),
            "rmse_points": _l(
                "Root mean square error (volatility points)",
                "Errore quadratico medio (punti di volatilità)",
                N,
            ),
            "evaluations": _l("Model evaluations", "Valutazioni del modello", K),
        },
    ),
    ("vol_surface", "prices"): TableLabels(
        "Values under local volatility",
        "Valori sotto volatilità locale",
        {
            "contract": _l("Contract", "Contratto", T),
            "type": _l("Call or put", "Call o put", T),
            "strike": _l("Strike", "Strike", M),
            "expiry": _l("Expiry", "Scadenza", T),
            "barrier": _l("Barrier", "Barriera", T),
            "level": _l("Barrier level", "Livello della barriera", M),
            "local_volatility_value": _l(
                "Value under local volatility",
                "Valore sotto volatilità locale",
                M,
                "A model value, not a quote.",
                "Un valore di modello, non una quotazione.",
            ),
            "delta": _l("Delta", "Delta", N),
            "gamma": _l("Gamma", "Gamma", N),
            "vega": _l(
                "Vega (per 1.00 of a parallel shift of implied volatility)",
                "Vega (per 1,00 di uno spostamento parallelo della volatilità implicita)",
                M,
            ),
            "atm_volatility": _l("At-the-money volatility", "Volatilità at-the-money", P),
            "black_scholes_atm": _l(
                "Black-Scholes at the at-the-money volatility",
                "Black-Scholes alla volatilità at-the-money",
                M,
            ),
            "strike_volatility": _l(
                "The strike's implied volatility", "Volatilità implicita dello strike", P
            ),
            "black_scholes_strike": _l(
                "Black-Scholes at the strike's volatility",
                "Black-Scholes alla volatilità dello strike",
                M,
            ),
            "smile_effect": _l(
                "Local volatility less Black-Scholes at the strike",
                "Volatilità locale meno Black-Scholes allo strike",
                M,
                "Zero for a vanilla, by the round trip; for a barrier, what the smile costs.",
                "Zero per una vanilla, per il ritorno; per una barriera, quanto costa lo smile.",
            ),
            # Heston on the same quotes (17.6c)
            "heston_value": _l(
                "Value under Heston",
                "Valore sotto Heston",
                M,
                "Calibrated to the same quotes: a vanilla by COS, a barrier on paths.",
                "Calibrato sulle stesse quotazioni: una vanilla con COS, una barriera sui "
                "percorsi.",
            ),
            "heston_standard_error": _l(
                "Heston's standard error",
                "Errore standard di Heston",
                M,
                "On paths only.",
                "Solo sui percorsi.",
            ),
            "heston_bias": _l(
                "Heston's bias by halving the step", "Bias di Heston dimezzando il passo", M
            ),
            "heston_method": _l("Heston's method", "Metodo di Heston", T),
            "heston_p5": _l(
                "Heston, 5th percentile over the redraws",
                "Heston, 5° percentile sulle riestrazioni",
                M,
                "Quotes redrawn within the spread, each recalibrated.",
                "Quotazioni riestratte nello spread, ognuna ricalibrata.",
            ),
            "heston_p50": _l(
                "Heston, median over the redraws", "Heston, mediana sulle riestrazioni", M
            ),
            "heston_p95": _l(
                "Heston, 95th percentile over the redraws",
                "Heston, 95° percentile sulle riestrazioni",
                M,
            ),
            "heston_reason": _l("Why Heston gives no value", "Perché Heston non dà valore", T),
            "model_gap": _l(
                "Heston less local volatility",
                "Heston meno volatilità locale",
                M,
                "Two models fitted to the same quotes, on the same contract.",
                "Due modelli adattati alle stesse quotazioni, sullo stesso contratto.",
            ),
            "reason": _l("Why not valued", "Perché non valutato", T),
        },
    ),
    ("shock_lab", "shocks"): TableLabels("Shocks", "Shock"),
    ("shock_lab", "contributions"): TableLabels("Block by block", "Mattone per mattone"),
    ("shock_lab", "coverage"): TableLabels("What each shock touched", "Cosa ha toccato ogni shock"),
    ("shock_lab", "propagated"): TableLabels(
        "Shocks spread through estimated betas",
        "Shock propagati con i beta stimati",
        {
            "move": _l(
                "Propagated return",
                "Rendimento propagato",
                P,
                "What the window's regression gives a block the shock does not touch.",
                "Ciò che la regressione sulla finestra dà a un mattone che lo shock non tocca.",
            ),
            "std_error": _l(
                "Standard error of the propagated return",
                "Errore standard del rendimento propagato",
                P,
                "From the betas' estimation error only.",
                "Solo dall'errore di stima dei beta.",
            ),
            "log_move": _l("Propagated log return", "Rendimento logaritmico propagato", P),
            "log_std_error": _l(
                "Standard error of the log return", "Errore standard del rendimento logaritmico", P
            ),
            "residual_volatility": _l(
                "Residual volatility, per period",
                "Volatilità residua, per periodo",
                P,
                "How far the block strays from its beta in a typical period.",
                "Quanto il mattone si scosta dal suo beta in un periodo tipico.",
            ),
            "r_squared": _l(
                "R²",
                "R²",
                R,
                "How much of the block's moves the shocked blocks explain; low: a weak link.",
                "Quanto dei movimenti del mattone spiegano i mattoni colpiti; basso: un legame "
                "debole.",
            ),
            "beta_from": _l("Propagated from", "Propagato da", T),
            "window": _l("Window", "Finestra", T),
        },
    ),
    ("shock_lab", "reverse"): TableLabels(
        "What it would take: reverse stress tests",
        "Cosa servirebbe: stress test inversi",
        {
            "loss": _l("Loss", "Perdita", P),
            "horizon_periods": _l("Horizon (periods)", "Orizzonte (periodi)", PER),
            "distance": _l(
                "Distance (standard deviations)",
                "Distanza (deviazioni standard)",
                N,
                "How far the most likely move behind the loss is, under a normal model of the "
                "window.",
                "Quanto è lontana la mossa più probabile dietro la perdita, sotto un modello "
                "normale della finestra.",
            ),
            "probability": _l(
                "Probability under the normal model",
                "Probabilità sotto il modello normale",
                P,
                "Phi(-distance), by FORM; fat tails make the true chance larger.",
                "Phi(-distanza), con FORM; le code grasse rendono la vera probabilità più grande.",
            ),
            "worst_return": _l(
                "Worst return over the horizon, in the window",
                "Peggior rendimento sull'orizzonte, nella finestra",
                P,
            ),
            "stretches_lost": _l(
                "Stretches that lost at least the loss",
                "Tratti che hanno perso almeno la perdita",
                K,
                "Overlapping stretches of the horizon's length in the window, weights held.",
                "Tratti sovrapposti della durata dell'orizzonte nella finestra, pesi fermi.",
            ),
            "stretches": _l("Stretches in the window", "Tratti nella finestra", K),
            "window": _l("Window", "Finestra", T),
        },
    ),
    ("shock_lab", "reverse_moves"): TableLabels(
        "The most likely move, block by block",
        "La mossa più probabile, mattone per mattone",
        {
            "loss": _l("Loss", "Perdita", P),
            "move": _l(
                "Move over the horizon",
                "Movimento sull'orizzonte",
                P,
            ),
            "contribution": _l(
                "Contribution to the loss",
                "Contributo alla perdita",
                P,
                "Weight times move: they add up to the loss.",
                "Peso per movimento: sommati danno la perdita.",
            ),
        },
    ),
    ("construction_lab", "inputs"): TableLabels("Inputs from the window", "Dati della finestra"),
    ("construction_lab", "portfolios"): TableLabels("Portfolios", "Portafogli"),
    ("construction_lab", "risk"): TableLabels(
        "Where the risk comes from", "Da dove viene il rischio"
    ),
    ("construction_lab", "frontier"): TableLabels(
        "Efficient frontier", "Frontiera efficiente", others=P
    ),
    ("construction_lab", "black_litterman"): TableLabels(
        "Expected returns by Black-Litterman",
        "Rendimenti attesi con Black-Litterman",
        {
            "row": _l("Block or view", "Mattone o opinione", T),
            "market_weight": _l("Market weight", "Peso di mercato", P),
            "prior": _l(
                "Market's return above cash",
                "Rendimento del mercato oltre la liquidità",
                P,
                "What the market weights imply, before the views.",
                "Ciò che implicano i pesi di mercato, prima delle opinioni.",
            ),
            "posterior": _l(
                "With your views, above cash",
                "Con le tue opinioni, oltre la liquidità",
                P,
                "The market's returns moved towards the views.",
                "I rendimenti del mercato spostati verso le opinioni.",
            ),
            "total_prior": _l("Market's return", "Rendimento del mercato", P),
            "total_posterior": _l("Expected return used", "Rendimento atteso usato", P),
            "target": _l("What the view says", "Cosa dice l'opinione", P),
        },
    ),
    ("construction_lab", "stability"): TableLabels(
        "Stability of the weights",
        "Stabilità dei pesi",
        {
            **{f"p{q}": _l(f"{q}th percentile", f"{q}° percentile", P) for q in (5, 50, 95)},
        },
    ),
    ("backtest", "values"): TableLabels("Values", "Valori"),
    ("backtest", "weights"): TableLabels("Weights", "Pesi", others=P),
    ("backtest", "trades"): TableLabels("Trades", "Operazioni"),
    ("backtest_lab", "summary"): TableLabels(
        "The strategies side by side",
        "Le strategie a confronto",
        {
            "strategy": _STRATEGY,
            "sample": _l(
                "Sample",
                "Campione",
                T,
                "out_of_sample: every number is estimated on past months. in_sample: typed "
                "numbers, which may have been chosen after seeing the same history.",
                "out_of_sample: ogni numero è stimato sui mesi passati. in_sample: numeri scritti, "
                "che possono essere stati scelti dopo aver visto la stessa storia.",
            ),
            "gross_return": _l("Return before costs", "Rendimento prima dei costi", P),
            "worst_year": _l(
                "Worst twelve months",
                "Dodici mesi peggiori",
                P,
                "The lowest return of any twelve months in a row.",
                "Il rendimento più basso di dodici mesi di fila.",
            ),
            "value_if_sold": _l(
                "Final value if all is sold",
                "Valore finale se vendi tutto",
                M,
                "After the cost of selling everything and the tax on the gains still open.",
                "Dopo il costo di vendere tutto e l'imposta sulle plusvalenze ancora aperte.",
            ),
            "annual_turnover": _l(
                "Turnover a year",
                "Rotazione annua",
                P,
                "Bought plus sold, as a share of the portfolio.",
                "Comprato più venduto, come quota del portafoglio.",
            ),
            "rebalances": _l("Rebalancings", "Ribilanciamenti", K),
            "costs_paid": _l("Trading costs paid", "Costi di negoziazione pagati", M),
            "fees_paid": _l("Yearly fees paid", "Costi annui pagati", M),
            "taxes_paid": _l("Taxes paid", "Tasse pagate", M),
            "fallbacks": _l(
                "Decisions that fell back",
                "Decisioni di ripiego",
                K,
                "Maximum Sharpe only: no block was expected to beat the risk-free one, so the "
                "minimum-variance portfolio was held.",
                "Solo massimo Sharpe: nessun mattone era atteso sopra il tasso privo di rischio, "
                "quindi si è tenuto il portafoglio di minima varianza.",
            ),
        },
    ),
    ("backtest_lab", "net_values"): TableLabels(
        "Values after costs and taxes", "Valori dopo costi e tasse", _DATE, others=M, named=True
    ),
    ("backtest_lab", "gross_values"): TableLabels(
        "Values before costs", "Valori prima dei costi", _DATE, others=M, named=True
    ),
    ("backtest_lab", "real_values"): TableLabels(
        "Values after costs, in the start's money",
        "Valori dopo i costi, in moneta dell'inizio",
        _DATE,
        others=M,
        named=True,
    ),
    ("backtest_lab", "drawdowns"): TableLabels(
        "Distance from the last peak", "Distanza dall'ultimo massimo", _DATE, others=P, named=True
    ),
    ("backtest_lab", "weights"): TableLabels(
        "What each strategy held", "Cosa teneva ogni strategia", {"strategy": _STRATEGY}, others=P
    ),
    ("backtest_lab", "trades"): TableLabels("Trades", "Operazioni", {"strategy": _STRATEGY}),
    ("backtest_lab", "years"): TableLabels(
        "Calendar years, after costs",
        "Anni solari, dopo i costi",
        {"year": _l("Year", "Anno", T), "months": _l("Months", "Mesi", K)},
        others=P,
        named=True,
    ),
    ("backtest_lab", "benchmark"): TableLabels(
        "Against the benchmark",
        "Contro il benchmark",
        {
            "strategy": _STRATEGY,
            "return_difference": _l(
                "Return above the benchmark, a year",
                "Rendimento oltre il benchmark, l'anno",
                P,
                "Difference of the two compounded returns after costs.",
                "Differenza dei due rendimenti composti dopo i costi.",
            ),
            "tracking_error": _l(
                "Tracking error",
                "Tracking error",
                P,
                "Yearly volatility of the monthly difference from the benchmark.",
                "Volatilità annua della differenza mensile dal benchmark.",
            ),
            "information_ratio": _l(
                "Information ratio",
                "Information ratio",
                R,
                "Average monthly difference over its volatility, a year; an arithmetic mean, so "
                "its sign can differ from the compounded difference's.",
                "Differenza mensile media sulla sua volatilità, all'anno; è una media aritmetica, "
                "quindi il segno può differire da quello della differenza composta.",
            ),
            "months_ahead": _l("Months ahead", "Mesi in vantaggio", P),
            "sharpe_difference": _l(
                "Sharpe ratio above the benchmark", "Indice di Sharpe oltre il benchmark", R
            ),
            "pvalue": _l(
                "p-value",
                "p-value",
                PV,
                "Of no difference between the two Sharpe ratios (Ledoit-Wolf, HAC).",
                "Di nessuna differenza tra i due indici di Sharpe (Ledoit-Wolf, HAC).",
            ),
            "adjusted_pvalue": _l(
                "p-value, corrected",
                "p-value corretto",
                PV,
                "Corrected for how many strategies are tested (Holm).",
                "Corretto per quante strategie sono messe alla prova (Holm).",
            ),
        },
    ),
    ("backtest_lab", "subperiods"): TableLabels(
        "Part by part",
        "Una parte alla volta",
        {
            "part": _l("Part", "Parte", T),
            "from": _l("From", "Dal", T),
            "to": _l("To", "Al", T),
            "strategy": _STRATEGY,
        },
    ),
    ("backtest_lab", "sensitivity"): TableLabels(
        "What a different number would have done",
        "Cosa cambiava con un numero diverso",
        {
            "strategy": _STRATEGY,
            "setting": _l(
                "Setting",
                "Impostazione",
                Unit.SETTING,
                "One number changed at a time, the rest as typed.",
                "Un numero cambiato alla volta, il resto come scritto.",
            ),
            "value": _l("Value tried", "Valore provato", N),
            "return_change": _l("Change in return", "Variazione del rendimento", P),
            "sharpe_change": _l("Change in Sharpe ratio", "Variazione dell'indice di Sharpe", R),
            "problem": _PROBLEM,
        },
    ),
    ("backtest_lab", "grid"): TableLabels(
        "Every combination",
        "Tutte le combinazioni",
        {
            **_GRID_COLUMNS,
            "sharpe_before": _l(
                "Sharpe ratio up to the date", "Indice di Sharpe fino alla data", R
            ),
            "sharpe_after": _l("Sharpe ratio after it", "Indice di Sharpe dopo la data", R),
            "problem": _PROBLEM,
        },
    ),
    ("backtest_lab", "choice"): TableLabels(
        "The best up to a date, judged after it",
        "La migliore fino a una data, giudicata dopo",
        {
            "until": _l("Chosen up to", "Scelta fino al", T),
            "settings": _l("Settings", "Impostazioni", T),
            "cell": _l("Combination", "Combinazione", T),
            "sharpe_before": _l(
                "Its Sharpe ratio up to the date", "Il suo indice di Sharpe fino alla data", R
            ),
            "sharpe_after": _l("Its Sharpe ratio after it", "Il suo indice di Sharpe dopo", R),
            "median_after": _l(
                "The median combination's, after it",
                "Quello della combinazione mediana, dopo",
                R,
                "If choosing had no skill, the chosen one would land around here.",
                "Se scegliere non servisse a nulla, quella scelta cadrebbe qui intorno.",
            ),
            "rank_after": _l("Its rank after it", "Il suo posto in classifica dopo", K),
            "cells": _l("Combinations ranked", "Combinazioni in classifica", K),
        },
    ),
    ("backtest_lab", "luck"): TableLabels(
        "How much could be luck",
        "Quanto può essere fortuna",
        {
            "best": _l("The best", "Il migliore", T),
            "trials": _l(
                "Trials",
                "Prove",
                K,
                "Every different run of this analysis, and the earlier ones you declared.",
                "Ogni esecuzione diversa di questa analisi, più quelle precedenti che hai "
                "dichiarato.",
            ),
            "sharpe_by_luck": _l(
                "Best Sharpe ratio expected by luck",
                "Miglior indice di Sharpe atteso per fortuna",
                R,
                "The highest of that many trials if none had any skill.",
                "Il più alto tra altrettante prove se nessuna avesse abilità.",
            ),
            "probability": _l(
                "Probability it beats luck",
                "Probabilità che superi la fortuna",
                P,
                "Deflated Sharpe ratio: the probability that the true ratio is above the one "
                "luck gives. 95% is the usual bar.",
                "Deflated Sharpe ratio: la probabilità che il vero indice superi quello dato "
                "dalla fortuna. La soglia abituale è il 95 %.",
            ),
        },
    ),
    ("optimisation", "weights"): TableLabels("Weights", "Pesi"),
    ("risk_report", "var_es"): TableLabels(
        "Value at risk and expected shortfall",
        "Value at risk ed expected shortfall",
        {
            "se_var": _l("Standard error of the VaR", "Errore standard del VaR", P),
            "se_es": _l("Standard error of the ES", "Errore standard dell'ES", P),
        },
    ),
    ("risk_report", "evt_tail"): TableLabels(
        "The tail fit (extreme value theory)",
        "La stima della coda (teoria dei valori estremi)",
        {
            "threshold": _l(
                "Threshold (a loss)",
                "Soglia (una perdita)",
                P,
                "For evt_filtered, the standardised threshold times the next period's volatility.",
                "Per evt_filtered, la soglia standardizzata per la volatilità del prossimo "
                "periodo.",
            ),
            "observations": _l("Losses used", "Perdite usate", K),
            "exceedances": _l("Losses above the threshold", "Perdite sopra la soglia", K),
            "xi": _l(
                "Tail shape ξ",
                "Forma della coda ξ",
                N,
                "Above 0: a fat tail (about 1/n for Student-t with n degrees); 0: exponential.",
                "Sopra 0: coda grassa (circa 1/n per una t di Student con n gradi); 0: "
                "esponenziale.",
            ),
            "se_xi": _l("Standard error of ξ", "Errore standard di ξ", N),
            "beta": _l("Tail scale β", "Scala della coda β", P),
            "se_beta": _l("Standard error of β", "Errore standard di β", P),
            "hill_xi": _l(
                "Hill estimate of ξ",
                "Stima di Hill di ξ",
                N,
                "An independent check on the same losses; it is biased when the threshold is "
                "far from zero.",
                "Un controllo indipendente sulle stesse perdite; è distorto quando la soglia è "
                "lontana da zero.",
            ),
            "next_volatility": _l("Next period's volatility", "Volatilità del prossimo periodo", P),
        },
    ),
    ("risk_report", "evt_stability"): TableLabels(
        "Does the threshold matter?",
        "La soglia conta?",
        {
            "threshold_quantile": _l("Threshold quantile", "Quantile della soglia", P),
            "threshold": _l("Threshold (a loss)", "Soglia (una perdita)", P),
            "exceedances": _l("Losses above the threshold", "Perdite sopra la soglia", K),
            "xi": _l("Tail shape ξ", "Forma della coda ξ", N),
            "se_xi": _l("Standard error of ξ", "Errore standard di ξ", N),
            "modified_scale": _l(
                "Modified scale β - ξu",
                "Scala modificata β - ξu",
                P,
                "Constant above a good threshold, like ξ.",
                "Costante sopra una buona soglia, come ξ.",
            ),
        },
    ),
    ("risk_report", "garch_fit"): TableLabels(
        "The GARCH fit",
        "La stima GARCH",
        {
            "series": _l("Series", "Serie", T),
            "mu": _l("Mean return (one period)", "Rendimento medio (un periodo)", P),
            "se_mu": _l("Standard error of the mean", "Errore standard della media", P),
            "omega": _l("Omega (constant of the variance)", "Omega (costante della varianza)", N),
            "se_omega": _l("Standard error of omega", "Errore standard di omega", N),
            "alpha": _l(
                "Alpha (reaction to the last shock)",
                "Alpha (reazione all'ultimo shock)",
                N,
                "How much the last squared return moves the next variance.",
                "Quanto l'ultimo rendimento al quadrato sposta la varianza successiva.",
            ),
            "se_alpha": _l("Standard error of alpha", "Errore standard di alpha", N),
            "gamma": _l(
                "Gamma (extra reaction to losses)",
                "Gamma (reazione in più alle perdite)",
                N,
                "Above 0: a loss raises volatility more than a gain of the same size.",
                "Sopra 0: una perdita alza la volatilità più di un guadagno uguale.",
            ),
            "se_gamma": _l("Standard error of gamma", "Errore standard di gamma", N),
            "beta": _l("Beta (memory of the variance)", "Beta (memoria della varianza)", N),
            "se_beta": _l("Standard error of beta", "Errore standard di beta", N),
            "nu": _l(
                "Nu (degrees of freedom)",
                "Nu (gradi di libertà)",
                N,
                "Lower means fatter tails; above about 30 the Student-t is close to normal.",
                "Più basso vuol dire code più grasse; sopra circa 30 la t è quasi normale.",
            ),
            "se_nu": _l("Standard error of nu", "Errore standard di nu", N),
            "persistence": _l(
                "Persistence",
                "Persistenza",
                N,
                "alpha + gamma/2 + beta: near 1, volatility shocks last long.",
                "alpha + gamma/2 + beta: vicino a 1, gli shock di volatilità durano a lungo.",
            ),
            "half_life": _l(
                "Half-life of a volatility shock",
                "Emivita di uno shock di volatilità",
                PER,
            ),
            "long_run_volatility_annual": _l(
                "Long-run volatility a year", "Volatilità di lungo periodo annua", P
            ),
            "next_volatility": _l("Next period's volatility", "Volatilità del prossimo periodo", P),
            "loglik": _l("Log-likelihood", "Log-verosimiglianza", N),
            "observations": _l("Returns used", "Rendimenti usati", K),
        },
    ),
    ("risk_report", "garch_diagnostics"): TableLabels(
        "Is the clustering gone?",
        "Il raggruppamento è sparito?",
        {
            "series": _l(
                "Series",
                "Serie",
                T,
                "Returns less their mean, then the same divided by the GARCH volatility.",
                "I rendimenti meno la media, poi gli stessi divisi per la volatilità GARCH.",
            ),
            "test": _l("Test", "Test", T),
            "lags": _l("Lags", "Ritardi", K),
            "statistic": _l("Statistic", "Statistica", N),
            "pvalue": _l(
                "p-value",
                "p-value",
                PV,
                "Low on the standardised residuals: the model has not captured the clustering. "
                "Approximate: the estimated parameters are not corrected for.",
                "Basso sui residui standardizzati: il modello non ha colto il raggruppamento. "
                "Approssimato: non corregge per i parametri stimati.",
            ),
        },
    ),
    ("risk_report", "dcc_fit"): TableLabels(
        "The DCC fit",
        "La stima DCC",
        {
            "model": _l("Model", "Modello", T),
            "a": _l(
                "a (reaction to the last shocks)",
                "a (reazione agli ultimi shock)",
                N,
                "How much the last period's joint surprise moves the next correlations.",
                "Quanto la sorpresa congiunta dell'ultimo periodo sposta le correlazioni.",
            ),
            "se_a": _l(
                "Standard error of a (understated)",
                "Errore standard di a (sottostimato)",
                N,
                "Ignores the first step's estimation error: the true uncertainty is larger.",
                "Ignora l'errore della prima stima: l'incertezza vera è più grande.",
            ),
            "b": _l("b (memory of the correlations)", "b (memoria delle correlazioni)", N),
            "se_b": _l(
                "Standard error of b (understated)", "Errore standard di b (sottostimato)", N
            ),
            "persistence": _l(
                "Persistence (a + b)",
                "Persistenza (a + b)",
                N,
                "Near 1, a change in correlations lasts long.",
                "Vicino a 1, un cambio delle correlazioni dura a lungo.",
            ),
            "loglik": _l("Log-likelihood (correlations)", "Log-verosimiglianza (correlazioni)", N),
            "loglik_constant": _l(
                "Log-likelihood with constant correlations",
                "Log-verosimiglianza a correlazioni costanti",
                N,
            ),
            "gain": _l(
                "Gain over constant correlations",
                "Guadagno sulle correlazioni costanti",
                N,
                "No p-value: the usual chi-squared does not hold at a = b = 0.",
                "Nessun p-value: il chi quadrato abituale non vale in a = b = 0.",
            ),
            "observations": _l("Periods used", "Periodi usati", K),
        },
    ),
    ("risk_report", "dcc_correlations"): TableLabels(
        "DCC correlations through time",
        "Correlazioni DCC nel tempo",
        others=C,
    ),
    ("risk_report", "dcc_forecast"): TableLabels(
        "Next period's DCC correlations",
        "Correlazioni DCC del prossimo periodo",
        others=C,
    ),
    ("risk_report", "copula_fit"): _COPULA_FIT,
    ("risk_report", "copula_correlation"): TableLabels(
        "The copulas' correlations",
        "Le correlazioni delle copule",
        {
            "pair": _l("Pair", "Coppia", T),
            "gaussian": _l(
                "Gaussian copula",
                "Copula gaussiana",
                C,
                "By maximum likelihood on the normal scores of the ranks.",
                "Di massima verosimiglianza sui punteggi normali dei ranghi.",
            ),
            "se_gaussian": _l(
                "Standard error, Gaussian (understated)",
                "Errore standard, gaussiana (sottostimato)",
                N,
                "Treats the ranks as known: the true uncertainty is larger.",
                "Tratta i ranghi come noti: l'incertezza vera è più grande.",
            ),
            "t": _l(
                "t copula",
                "Copula t",
                C,
                "From Kendall's tau, as sin(pi tau / 2).",
                "Dal tau di Kendall, come sin(pi tau / 2).",
            ),
        },
    ),
    ("risk_report", "copula_tail"): TableLabels(
        "Falling together: each pair's tails",
        "Cadere insieme: le code di ogni coppia",
        {
            "pair": _l("Pair", "Coppia", T),
            "kendall_tau": _l(
                "Kendall's tau",
                "Tau di Kendall",
                C,
                "A correlation of ranks: how much more often the pair moves the same way than "
                "the opposite way.",
                "Una correlazione dei ranghi: quanto più spesso la coppia si muove nello stesso "
                "verso che in versi opposti.",
            ),
            "first_below": _l(
                "Periods with the first in its worst q",
                "Periodi con il primo nel suo peggior q",
                K,
            ),
            "joint_events": _l(
                "Periods with both in their worst q",
                "Periodi con entrambi nel loro peggior q",
                K,
                "The events behind the counted joint crash: few events, an uncertain share.",
                "Gli eventi dietro il crollo congiunto contato: pochi eventi, una quota incerta.",
            ),
            "joint_crash_counted": _l(
                "Joint crash, counted",
                "Crollo congiunto, contato",
                P,
                "Of the periods when the first was in its worst q, the share when the second "
                "was too.",
                "Dei periodi in cui il primo era nel suo peggior q, la quota in cui lo era anche "
                "il secondo.",
            ),
            "joint_crash_gaussian": _l(
                "Joint crash, Gaussian copula",
                "Crollo congiunto, copula gaussiana",
                P,
                "What the correlation alone implies; below the counted one, the gap is the tail "
                "risk it misses.",
                "Ciò che implica la sola correlazione; sotto quello contato, lo scarto è il "
                "rischio di coda che le sfugge.",
            ),
            "joint_crash_t": _l("Joint crash, t copula", "Crollo congiunto, copula t", P),
            "joint_crash_clayton": _l(
                "Joint crash, Clayton copula", "Crollo congiunto, copula di Clayton", P
            ),
            "tail_dependence_gaussian": _l(
                "Tail dependence \N{GREEK SMALL LETTER LAMDA}, Gaussian",
                "Dipendenza nelle code \N{GREEK SMALL LETTER LAMDA}, gaussiana",
                P,
                "Zero at any correlation below 1: in the extreme, the assets crash apart.",
                "Zero a ogni correlazione sotto 1: all'estremo, gli attivi crollano separati.",
            ),
            "tail_dependence_t": _l(
                "Tail dependence \N{GREEK SMALL LETTER LAMDA}, t",
                "Dipendenza nelle code \N{GREEK SMALL LETTER LAMDA}, t",
                P,
                "The limit of the joint crash as q goes to 0, in both tails.",
                "Il limite del crollo congiunto quando q va a 0, in entrambe le code.",
            ),
            "tail_dependence_clayton": _l(
                "Tail dependence \N{GREEK SMALL LETTER LAMDA}, Clayton (lower tail)",
                "Dipendenza nelle code \N{GREEK SMALL LETTER LAMDA}, Clayton (coda bassa)",
                P,
                "The limit of the joint crash as q goes to 0; none in the upper tail.",
                "Il limite del crollo congiunto quando q va a 0; nessuna nella coda alta.",
            ),
        },
    ),
    ("risk_report", "regime_fit"): _REGIME_FIT,
    ("risk_report", "regime_moments"): _REGIME_MOMENTS,
    ("risk_report", "regime_correlations"): _REGIME_CORRELATIONS,
    ("risk_report", "regime_transition"): _REGIME_TRANSITION,
    ("risk_report", "regime_probabilities"): _REGIME_PROBABILITIES,
    ("risk_report", "regime_comparison"): _REGIME_COMPARISON,
    ("risk_report", "garch_volatility"): TableLabels(
        "GARCH volatility through time",
        "Volatilità GARCH nel tempo",
        {
            "volatility_annual": _l("Volatility a year", "Volatilità annua", P),
        },
    ),
    ("risk_report", "evt_mean_excess"): TableLabels(
        "Mean excess over the threshold",
        "Eccesso medio sopra la soglia",
        {
            "threshold_quantile": _l("Threshold quantile", "Quantile della soglia", P),
            "threshold": _l("Threshold (a loss)", "Soglia (una perdita)", P),
            "exceedances": _l("Losses above the threshold", "Perdite sopra la soglia", K),
            "mean_excess": _l(
                "Mean excess",
                "Eccesso medio",
                P,
                "Rising roughly in a line above a good threshold for a fat tail; flat for an "
                "exponential one.",
                "Cresce circa in linea retta sopra una buona soglia per una coda grassa; piatto "
                "per una esponenziale.",
            ),
        },
    ),
    ("risk_report", "var_backtest"): TableLabels("VaR backtest", "Verifica del VaR"),
    ("risk_report", "coverage"): TableLabels(
        "What each price file gave",
        "Cosa ha dato ogni file di prezzi",
        {
            "rows": _l("Rows in the file", "Righe nel file", K),
            "rows_used": _l(
                "Days used",
                "Giorni usati",
                K,
                "The days every file holds, with an ECB rate when converting: the same for all.",
                "I giorni presenti in tutti i file, con un cambio BCE se si converte: gli stessi "
                "per tutti.",
            ),
            "repeated_prices": _l(
                "Prices equal to the day before",
                "Prezzi uguali al giorno prima",
                K,
                "Often a closed day on which the file repeats the last price.",
                "Spesso un giorno di chiusura in cui il file ripete l'ultimo prezzo.",
            ),
            "repeated_dropped": _l("Those days dropped", "Quei giorni tolti", B),
            "weekend_rows": _l("Rows on a weekend", "Righe nel fine settimana", K),
            "longest_gap_days": _l("Longest gap, in days", "Intervallo più lungo, in giorni", K),
            "price_type": _l("Kind of price", "Tipo di prezzo", T),
            "converted": _l("Converted at the ECB rate", "Convertito al cambio BCE", B),
        },
    ),
    ("risk_report", "traffic_light"): TableLabels(
        "Basel zones of the VaR",
        "Zone di Basilea del VaR",
        {
            "period": _l(
                "Forecasts counted",
                "Previsioni contate",
                T,
                "all: every forecast of the backtest; latest_250: the last 250, as Basel counts.",
                "all: tutte le previsioni della verifica; latest_250: le ultime 250, come le "
                "conta Basilea.",
            ),
            "forecasts": _l("Forecasts", "Previsioni", K),
            "exceedances": _l("Losses beyond the VaR", "Perdite oltre il VaR", K),
            "expected": _l("Expected number of them", "Numero atteso", N),
            "cumulative_probability": _l(
                "Chance of this many or fewer",
                "Probabilità di averne tante o meno",
                P,
                "If the VaR is right. Amber starts at 95 %, red at 99.99 %.",
                "Se il VaR è giusto. L'ambra inizia al 95 %, il rosso al 99,99 %.",
            ),
            "zone": _l(
                "Zone",
                "Zona",
                T,
                "green: as many losses beyond the VaR as a right model gives; amber: more than "
                "expected; red: too many for a right model.",
                "green (verde): tante perdite oltre il VaR quante ne dà un modello giusto; amber "
                "(ambra): più del previsto; red (rosso): troppe per un modello giusto.",
            ),
            "amber_from": _l("Amber from", "Ambra da", K),
            "red_from": _l("Red from", "Rosso da", K),
        },
    ),
    ("risk_report", "es_backtest"): TableLabels(
        "Expected-shortfall backtest",
        "Verifica dell'expected shortfall",
        {
            "test": _l(
                "Test",
                "Test",
                T,
                "z1: are the losses beyond the VaR as large as the ES says? z2: are they as many "
                "and as large as forecast?",
                "z1: le perdite oltre il VaR sono grandi quanto dice l'ES? z2: sono tante e "
                "grandi quanto previsto?",
            ),
            "statistic": _l(
                "Statistic",
                "Statistica",
                N,
                "About 0 when the forecasts are right; below 0, the ES was too small.",
                "Circa 0 se le previsioni sono giuste; sotto 0, l'ES era troppo piccolo.",
            ),
            "pvalue": _l(
                "p-value",
                "p-value",
                PV,
                "Small: the ES was too small. Large: not shown to be wrong, which is not the same "
                "as right.",
                "Piccolo: l'ES era troppo piccolo. Grande: non risulta sbagliato, che non vuol "
                "dire giusto.",
            ),
            "forecasts": _l("Forecasts", "Previsioni", K),
            "exceedances": _l("Losses beyond the VaR", "Perdite oltre il VaR", K),
            "expected": _l("Expected number of them", "Numero atteso", N),
            "draws": _l(
                "Simulated histories used",
                "Storie simulate usate",
                K,
                "z1 leaves out the histories with no loss beyond the VaR.",
                "z1 esclude le storie senza perdite oltre il VaR.",
            ),
        },
    ),
    ("risk_report", "contributions"): TableLabels("Contributions to risk", "Contributi al rischio"),
    ("risk_report", "covariance"): TableLabels("Covariance", "Covarianza", others=N),
    ("scenario_analysis", "scenarios"): TableLabels("Scenarios", "Scenari"),
    ("scenario_analysis", "positions"): TableLabels(
        "Position by position", "Posizione per posizione"
    ),
    ("portfolio_report", "check_findings"): TableLabels(
        "Health check",
        "Controlli di salute",
        {
            "observed": _l("Observed", "Osservato", N),
        },
    ),
    ("portfolio_report", "exposures"): TableLabels("Exposures", "Esposizioni"),
    ("portfolio_report", "twr"): TableLabels(
        "Time-weighted return",
        "Rendimento TWR",
        {
            "drawdown": _l("Fall from the peak", "Caduta dal massimo", P),
        },
    ),
    ("portfolio_report", "value"): TableLabels("Value", "Valore"),
    ("portfolio_report", "block_mapping"): TableLabels(
        "Your holdings in building blocks",
        "Le tue posizioni in mattoni",
        {
            "value": _l("Value", "Valore", M),
            "share": _l("Share of the holding", "Quota della posizione", P),
            "block_weight": _l("Weight in the block", "Peso nel mattone", P),
        },
    ),
    ("portfolio_report", "block_weights"): TableLabels(
        "Weights by building block",
        "Pesi per mattone",
        {"value": _l("Value", "Valore", M)},
    ),
    ("portfolio_report", "block_unmapped"): TableLabels(
        "Holdings not mapped",
        "Posizioni non mappate",
        {
            "status": _l(
                "Status",
                "Stato",
                T,
                "not_mapped: held, with no mapping; not_held: mapped, not held on the date.",
                "not_mapped: posseduta, senza mappatura; not_held: mappata, non posseduta alla "
                "data.",
            ),
            "value": _l("Value", "Valore", M),
        },
    ),
    ("portfolio_report", "block_suggestions"): TableLabels(
        "Suggested mappings",
        "Mappature suggerite",
        {
            "benchmark": _l("Benchmark", "Benchmark", T),
            "suggestion": _l(
                "Suggestion",
                "Suggerimento",
                T,
                "From the asset class and the benchmark; shown, never applied.",
                "Dalla classe di attivo e dal benchmark; mostrato, mai applicato.",
            ),
            "reason": _l("Reason", "Motivo", T),
            "typed": _l("Your mapping", "La tua mappatura", T),
            "agrees": _l("Agrees", "Concorda", T),
        },
    ),
    ("portfolio_report", "block_left_out"): TableLabels(
        "What the blocks leave out",
        "Cosa i mattoni non vedono",
        {"item": _l("Item", "Voce", T), "detail": _l("Detail", "Dettaglio", T)},
    ),
}
"""(kind, table) -> its title and the columns that differ from :data:`COMMON`."""
TABLES = {**TABLES, ("study_protection", "rolls"): TABLES[("history_lab", "rolls")]}

_PERCENTILE = re.compile(r"^(?P<name>.+)_p(?P<q>5|25|50|75|95)$")
_UPPER = re.compile(r"^P(?P<q>5|25|50|75|95)$")
_INSIDE = re.compile(r"^inside_(?P<band>\d+)$")
_BIN = re.compile(r"^bin_(?P<bin>\d+)$")
_WEIGHT = re.compile(r"^weight_(?P<block>.+)$")
_VALUE = re.compile(r"^value_(?P<ccy>[A-Z]{3})$")
_AFTER = re.compile(r"^after_(?P<days>\d+)_days$")  # 22.10c: the what-if tables
_POINTS = re.compile(r"^volatility_(?P<way>plus|minus)_(?P<points>[\d.]+)$")
_SERIES = {
    "real": ("real", "reale", M), "nominal": ("nominal", "nominale", M),
    "after_tax": ("after taxes", "dopo le tasse", M), "difference": ("difference", "differenza", M),
}  # fmt: skip


def _rule(column: str) -> Label | None:
    """Return the label of a column named by a rule (percentiles, bands, bins, weights)."""
    if match := _UPPER.match(column):
        q = match["q"]
        return _l(f"{q}th percentile", f"{q}° percentile", M)
    if match := _PERCENTILE.match(column):
        name, q = match["name"], match["q"]
        en, it, unit = _SERIES.get(name, (name, name, M))
        return _l(f"{en}, {q}th percentile", f"{it}, {q}° percentile", unit)
    if match := _INSIDE.match(column):
        b = match["band"]
        return _l(f"Inside the {b}% band", f"Dentro la banda del {b} %", B)
    if match := _BIN.match(column):
        n = match["bin"]
        return _l(f"Tenth {n}", f"Decimo {n}", K)
    if match := _WEIGHT.match(column):
        block = match["block"]
        en = _block_name(block, "en") or block
        it = _block_name(block, "it") or block
        return _l(f"Weight: {en}", f"Peso: {it}", P)
    if match := _AFTER.match(column):
        days = int(match["days"])
        if days == 0:
            return _l("Today", "Oggi", M)
        return _l(f"After {days} day{'' if days == 1 else 's'}",
                  f"Dopo {days} giorn{'o' if days == 1 else 'i'}", M)  # fmt: skip
    if column == "volatility_unchanged":
        return _l("Volatility as it is", "Volatilità com'è", M)
    if match := _POINTS.match(column):
        sign = "+" if match["way"] == "plus" else "\N{MINUS SIGN}"
        points = match["points"]
        return _l(f"Volatility {sign}{points} points",
                  f"Volatilità {sign}{points.replace('.', ',')} punti", M)  # fmt: skip
    if match := _VALUE.match(column):
        return _l(f"Value ({match['ccy']})", f"Valore ({match['ccy']})", M)
    return None


def column_label(kind: str, table: str, column: str) -> Label | None:
    """Return the label of a column of a kind's table, or ``None`` if it is not declared."""
    spec = TABLES.get((kind, table))
    if spec is not None and column in spec.columns:
        return spec.columns[column]
    if spec is not None and spec.named and spec.others is not None:
        return _l(column, column, spec.others)
    if column in COMMON and not (spec is not None and spec.others is not None
                                 and column in CATALOGUE):  # fmt: skip
        return COMMON[column]
    if (rule := _rule(column)) is not None:
        return rule
    if spec is not None and spec.others is not None:
        en = _block_name(column, "en") or column
        it = _block_name(column, "it") or column
        return _l(en, it, spec.others)
    return None


def table_title(kind: str, table: str, language: str) -> str | None:
    """Return a table's title in ``language``, or ``None`` if it is not declared."""
    spec = TABLES.get((kind, table))
    if spec is None:
        return None
    return spec.it if language == "it" else spec.en


SCALARS: Mapping[str, Label] = {
    "trials": _l("Trials counted", "Prove contate", K),
    "best_strategy": _l("Best strategy", "Strategia migliore", T),
    "best_net_return": _l(
        "Best strategy's return after costs", "Rendimento della migliore dopo i costi", P
    ),
    "best_gross_return": _l(
        "Best strategy's return before costs", "Rendimento della migliore prima dei costi", P
    ),
    "best_max_drawdown": _l("Best strategy's deepest fall", "Caduta massima della migliore", P),
    "deflated_probability": _l(
        "Probability it beats luck",
        "Probabilità che superi la fortuna",
        P,
        "Deflated Sharpe ratio of the best strategy; 95% is the usual bar.",
        "Deflated Sharpe ratio della strategia migliore; la soglia abituale è il 95 %.",
    ),
    "benchmark_net_return": _l(
        "Benchmark's return after costs", "Rendimento del benchmark dopo i costi", P
    ),
    "protection_first_roll": _l("First roll of the options", "Primo rinnovo delle opzioni", T),
    "roll_periods": _l("Roll periods", "Periodi di rinnovo", K),
    "break_even_ratio": _l("Break-even volatility ratio", "Rapporto di volatilità di pareggio", R),
    "drawdown_avoided_per_return_given_up": _l(
        "Deepest fall avoided per point of return given up a year",
        "Caduta massima evitata per punto di rendimento annuo ceduto",
        R,
    ),
    "protected_max_drawdown": _l("Deepest fall, protected", "Caduta massima, con protezione", P),
    "unprotected_max_drawdown": _l(
        "Deepest fall, unprotected", "Caduta massima, senza protezione", P
    ),
    "protection_return_difference": _l(
        "What protection did to the return a year",
        "Effetto della protezione sul rendimento annuo",
        P,
    ),
    "contracts": _l("Contracts valued", "Contratti valutati", K),
    "options": _l("Options held", "Opzioni tenute", N),
    "cost": _l("Cost today", "Costo oggi", M),
    "fees": _l("Fees", "Commissioni", M),
    "days_to_horizon": _l("Days to the first expiry", "Giorni alla prima scadenza", K),
    "checks_passed": _l("Checks within their tolerance", "Controlli entro la tolleranza", K),
    "checks_failed": _l("Checks outside their tolerance", "Controlli fuori tolleranza", K),
    "quotes": _l("Quotes", "Quotazioni", K),
    "quotes_used": _l("Quotes in the fit", "Quotazioni nell'adattamento", K),
    "expiries": _l("Expiries fitted", "Scadenze adattate", K),
    "local_volatility_refused": _l(
        "Grid points where local volatility is not defined",
        "Punti della griglia dove la volatilità locale non è definita",
        K,
    ),
    "heston_rmse_points": _l(
        "Heston's error (volatility points)", "Errore di Heston (punti di volatilità)", N
    ),
    "heston_condition_number": _l("Heston's condition number", "Numero di condizione di Heston", N),
    "heston_largest_gap": _l(
        "Largest gap, Heston less local volatility",
        "Scarto più grande, Heston meno volatilità locale",
        M,
    ),
    "premium": _l(
        "Premium",
        "Premio",
        M,
        "Black-Scholes at the implied volatility.",
        "Black-Scholes alla volatilità implicita.",
    ),
    "world_value": _l(
        "The world's value of the option",
        "Valore dell'opzione nel mondo simulato",
        M,
        "Black-Scholes at the world's volatility, or Heston by COS.",
        "Black-Scholes alla volatilità del mondo, o Heston con COS.",
    ),
    "vega": _l("Vega (per 1.00 of volatility)", "Vega (per 1,00 di volatilità)", M),
    "finest_every_days": _l(
        "Finest rebalancing (days)", "Ribilanciamento più frequente (giorni)", K
    ),
    "finest_sd_pnl": _l(
        "Standard deviation of the P&L, finest rebalancing",
        "Deviazione standard del P&L, ribilanciamento più frequente",
        M,
    ),
    "finest_mean_cost": _l(
        "Mean cost, finest rebalancing", "Costo medio, ribilanciamento più frequente", M
    ),
    "configurations_tried": _l("Configurations tried", "Configurazioni provate", K),
    "dsr_best_variant": _l("Best variant", "Variante migliore", T),
    "dsr_probability": _l("Deflated Sharpe: probability", "Sharpe deflazionato: probabilità", P),
    "dsr_trials": _l("Variants tried", "Varianti provate", K),
    "in_sample_alpha_rejections_holm": _l(
        "Alphas significant in sample (Holm)", "Alfa significativi in campione (Holm)", K
    ),
    "out_of_sample_rejections_holm": _l(
        "Significant out of sample (Holm)", "Significativi fuori campione (Holm)", K
    ),
    "better_than_1n_holm": _l("Better than 1/N (Holm)", "Migliori di 1/N (Holm)", K),
    "worse_than_1n_holm": _l("Worse than 1/N (Holm)", "Peggiori di 1/N (Holm)", K),
    "robust_better_holm": _l(
        "Robust versions better (Holm)", "Versioni robuste migliori (Holm)", K
    ),
    "composite_post_publication_mean": _l(
        "Composite after publication, a month", "Composito dopo la pubblicazione, mensile", P
    ),
    "decay_post_sample": _l("Decay after the sample", "Calo dopo il campione", P),
    "decay_post_publication": _l("Decay after publication", "Calo dopo la pubblicazione", P),
    "excluded_for_gaps": _l("Predictors left out for gaps", "Predittori esclusi per buchi", K),
    "romano_wolf_thin_draws": _l(
        "Romano-Wolf: draws too thin", "Romano-Wolf: estrazioni troppo povere", K
    ),
    "category_wald_f": _l("Equal decay by category: F", "Calo uguale per categoria: F", R),
    "category_wald_p": _l(
        "Equal decay by category: p-value", "Calo uguale per categoria: p-value", PV
    ),
    "p_post_publication": _l("p-value after publication", "p-value dopo la pubblicazione", PV),
    "predictors": _l("Predictors", "Predittori", K),
    "annual_turnover": _l("Turnover a year", "Rotazione annua", P),
    "costs_paid": _l("Costs paid", "Costi pagati", M),
    "taxes_paid": _l("Taxes paid", "Tasse pagate", M),
    "flow_costs": _l("Costs on contributions and withdrawals", "Costi su versamenti e prelievi", M),
    "flow_taxes": _l("Taxes on withdrawals", "Tasse sui prelievi", M),
    "net_annualised_return": _l(
        "Annualised return after costs", "Rendimento annualizzato dopo i costi", P
    ),
    "net_annualised_volatility": _l(
        "Annualised volatility after costs", "Volatilità annualizzata dopo i costi", P
    ),
    "net_max_drawdown": _l("Deepest fall after costs", "Caduta massima dopo i costi", P),
    "net_total_return": _l("Total return after costs", "Rendimento totale dopo i costi", P),
    "net_real_annualised_return": _l(
        "Real annualised return after costs", "Rendimento reale annualizzato dopo i costi", P
    ),
    "net_real_max_drawdown": _l(
        "Deepest real fall after costs", "Caduta reale massima dopo i costi", P
    ),
    "gross_annualised_return": _l(
        "Annualised return before costs", "Rendimento annualizzato prima dei costi", P
    ),
    "gross_annualised_volatility": _l(
        "Annualised volatility before costs", "Volatilità annualizzata prima dei costi", P
    ),
    "gross_max_drawdown": _l("Deepest fall before costs", "Caduta massima prima dei costi", P),
    "gross_total_return": _l("Total return before costs", "Rendimento totale prima dei costi", P),
    "money_weighted_return": COMMON["money_weighted_return"],
    "money_weighted_real_return": COMMON["money_weighted_real_return"],
    "first_month": COMMON["first_month"],
    "last_month": COMMON["last_month"],
    "first_year": COMMON["first_year"],
    "last_year": COMMON["last_year"],
    "months": COMMON["months"],
    "cross_sectional_r_squared": _l(
        "Cross-sectional R-squared",
        "R quadro cross-section",
        R,
        "How much of the spread in mean returns the factors' betas explain; it flatters with few "
        "portfolios lined up on one characteristic.",
        "Quanta parte delle differenze tra i rendimenti medi spiegano le beta dei fattori; "
        "lusinga con pochi portafogli allineati su una caratteristica.",
    ),
    "mean_absolute_pricing_error": _l(
        "Mean absolute pricing error a month", "Errore di prezzo assoluto medio al mese", P
    ),
    "shanken_c": _l(
        "Shanken's c",
        "c di Shanken",
        R,
        "The squared premia over the factors' variance: how much the estimated betas widen the "
        "errors.",
        "I premi al quadrato sulla varianza dei fattori: quanto le beta stimate allargano gli "
        "errori.",
    ),
    "test_portfolios": _l("Test portfolios", "Portafogli di prova", K),
    "skipped_months": _l(
        "Months left out",
        "Mesi esclusi",
        K,
        "Months with too few portfolios or characteristics that do not vary.",
        "Mesi con troppi pochi portafogli o caratteristiche che non variano.",
    ),
    "mean_portfolios": _l("Portfolios a month, on average", "Portafogli al mese, in media", N),
    "mean_r_squared": _l(
        "Mean cross-sectional R-squared",
        "R quadro cross-section medio",
        R,
        "The mean of the monthly regressions' R-squared.",
        "La media degli R quadro delle regressioni mensili.",
    ),
    "log_size_premium": _l(
        "Size premium a month",
        "Premio della dimensione al mese",
        N,
        "In decimals (0.001 is 0.1 % a month): the extra monthly return for one unit more of "
        "log size; negative if small portfolios earned more.",
        "In decimali (0,001 è lo 0,1 % al mese): il rendimento mensile in più per un'unità in "
        "più di logaritmo della dimensione; negativo se i portafogli piccoli hanno reso di più.",
    ),
    "log_size_tvalue": _l("t of the size premium", "t del premio della dimensione", R),
    "grs": _l(
        "GRS statistic",
        "Statistica GRS",
        N,
        "Gibbons, Ross and Shanken's F that every time-series intercept is zero.",
        "La F di Gibbons, Ross e Shanken che tutte le intercette nel tempo siano zero.",
    ),
    "grs_pvalue": _l("GRS p-value", "p-value GRS", PV),
    "fm_chi2_pvalue": _l(
        "Pricing errors' chi-squared p-value (Fama-MacBeth)",
        "p-value del chi quadro degli errori (Fama-MacBeth)",
        PV,
    ),
    "fm_chi2_shanken_pvalue": _l(
        "Pricing errors' chi-squared p-value (Shanken)",
        "p-value del chi quadro degli errori (Shanken)",
        PV,
    ),
    "years": COMMON["years"],
    "depleted_on": COMMON["depleted_on"],
    "method": COMMON["method"],
    "paths": _l("Simulated paths", "Percorsi simulati", K),
    "periods": _l("Periods simulated", "Periodi simulati", K),
    "origins": COMMON["origins"],
    "tests_in_run": COMMON["tests_in_run"],
    "shocks": _l("Shocks", "Shock", K),
    "unshocked_block_cases": _l("Blocks left unshocked", "Mattoni non colpiti", K),
    "window_periods": _l("Periods in the window", "Periodi nella finestra", K),
    "p_goal": COMMON["p_goal"],
    "p_goal_se": COMMON["p_goal_se"],
    "p_depleted": COMMON["p_depleted"],
    "terminal_mean_real": _l("Mean final wealth, real", "Patrimonio finale medio, reale", M),
    "scenarios_run": _l("Scenarios run", "Scenari eseguiti", K),
    "active_constraints": _l("Constraints at their limit", "Vincoli al limite", T),
    "effective_number_of_bets": COMMON["effective_bets"],
    "mean_return_annual": _l("Mean return a year", "Rendimento medio annuo", P),
    "volatility_annual": _l("Volatility a year", "Volatilità annua", P),
    "garch_next_volatility_annual": _l(
        "GARCH volatility, next period, a year",
        "Volatilità GARCH del prossimo periodo, annua",
        P,
    ),
    "dcc_next_volatility_annual": _l(
        "DCC portfolio volatility, next period, a year",
        "Volatilità DCC del portafoglio, prossimo periodo, annua",
        P,
        "From each asset's GARCH volatility and the DCC correlations.",
        "Dalla volatilità GARCH di ogni attivo e dalle correlazioni DCC.",
    ),
    "copula_joint_crash_counted": _l(
        "Joint crash of the closest pair, counted",
        "Crollo congiunto della coppia più legata, contato",
        P,
        "The pair with the highest Kendall's tau: of the periods when one was in its worst q, "
        "the share when the other was too.",
        "La coppia con il tau di Kendall più alto: dei periodi in cui uno era nel suo peggior "
        "q, la quota in cui lo era anche l'altro.",
    ),
    "regime_turbulent_probability": _l(
        "Probability of the most turbulent regime, latest period",
        "Probabilità del regime più turbolento, ultimo periodo",
        P,
        "Filtered: from the periods up to the last one, with the parameters of the whole sample.",
        "Filtrata: dai periodi fino all'ultimo, con i parametri di tutto il campione.",
    ),
    "regime_bic_gain": _l(
        "BIC gain of the regimes over one",
        "Guadagno di BIC dei regimi su uno solo",
        N,
        "Positive: the regimes fit better even after weighing their extra parameters, in sample.",
        "Positivo: i regimi si adattano meglio anche pesando i loro parametri in più, nel "
        "campione.",
    ),
    "copula_joint_crash_gaussian": _l(
        "The same, by a Gaussian copula",
        "Lo stesso, secondo una copula gaussiana",
        P,
        "What the correlation alone implies: the gap from the counted one is the tail risk it "
        "misses.",
        "Ciò che implica la sola correlazione: lo scarto da quello contato è il rischio di coda "
        "che le sfugge.",
    ),
    "backtest_exceedances": _l("Losses beyond the VaR", "Perdite oltre il VaR", K),
    "backtest_expected": _l("Expected number of them", "Numero atteso", N),
    "kupiec_pvalue": _l("Kupiec p-value", "p-value di Kupiec", PV),
    "independence_pvalue": _l("Independence p-value", "p-value di indipendenza", PV),
    "conditional_coverage_pvalue": _l(
        "Conditional coverage p-value", "p-value di copertura condizionata", PV
    ),
    "common_days": _l(
        "Days every price file holds",
        "Giorni presenti in tutti i file di prezzi",
        K,
        "Before the ECB rates; the returns are built on these days only.",
        "Prima dei cambi BCE; i rendimenti si costruiscono solo su questi giorni.",
    ),
    "es_z1_pvalue": _l(
        "ES test Z1, p-value",
        "Test Z1 dell'ES, p-value",
        PV,
        "Small: the losses beyond the VaR were larger than the expected shortfall said.",
        "Piccolo: le perdite oltre il VaR erano più grandi di quanto dicesse l'expected shortfall.",
    ),
    "es_z2_pvalue": _l(
        "ES test Z2, p-value",
        "Test Z2 dell'ES, p-value",
        PV,
        "Small: the losses beyond the VaR were too many, too large, or both.",
        "Piccolo: le perdite oltre il VaR erano troppe, troppo grandi, o entrambe le cose.",
    ),
    "critical_findings": _l("Critical findings", "Problemi critici", K),
    "end_value": _l("Value at the end", "Valore alla fine", M),
    "twr_total": _l("Time-weighted return", "Rendimento TWR", P),
    "unexplained_weight": _l("Weight not explained", "Peso non spiegato", P),
    "lookthrough_funds": _l("Funds looked through", "Fondi analizzati in trasparenza", K),
    "block_mapped_share": _l("Share mapped to blocks", "Quota mappata sui mattoni", P),
    "block_fund_ter": _l(
        "Fund costs (TER), weighted",
        "Costi dei fondi (TER), ponderati",
        P,
        "The value-weighted TER as a share of the whole portfolio; cash counts at zero.",
        "Il TER ponderato per il valore, sull'intero portafoglio; la liquidità conta zero.",
    ),
}
"""Scalar name -> label; a candidate's ``<name>_p_goal``, ``<name>_p_depleted`` and
``<name>_reverse_distance`` by rule."""

_CANDIDATE_SCALAR = re.compile(r"^(?P<name>.+)_(?P<what>p_goal|p_depleted|reverse_distance)$")
_HYPOTHESIS_SCALAR = re.compile(r"^(?P<h>H\d+)_(?P<scenario>[a-z]+)_supported$")


def scalar_label(name: str) -> Label | None:
    """Return the label of a scalar, or ``None`` if it is not declared."""
    if name in SCALARS:
        return SCALARS[name]
    if match := _HYPOTHESIS_SCALAR.match(name):
        h, scenario = match["h"], match["scenario"]
        return _l(f"{h} supported ({scenario})", f"{h} confermata ({scenario})", B)
    if match := _CANDIDATE_SCALAR.match(name):
        base = COMMON[match["what"]]
        return _l(
            f"{match['name']}: {base.en.lower()}", f"{match['name']}: {base.it.lower()}", base.unit
        )
    return None


_DECIMALS = {Unit.PERCENT: 1, Unit.INDEX: 3, Unit.RATIO: 2, Unit.CORRELATION: 2}
_MONEY_CENTS_BELOW = 1000.0  # small amounts (a trade's cost) keep their cents


def format_value(value: object, unit: Unit, language: str) -> str:
    """Write a value in its unit and language; text and missing values as they are."""
    if value is None:
        return ""
    lang = Language.IT if language == "it" else Language.EN
    style = style_for(lang)
    if unit is Unit.BOOL or isinstance(value, bool) or type(value).__name__ == "bool_":
        yes = str(value).strip().lower() in ("true", "1")
        if str(value).strip().lower() not in ("true", "false", "1", "0"):
            return str(value)
        return ("Sì" if yes else "No") if lang is Language.IT else ("Yes" if yes else "No")
    if unit is Unit.BLOCK:
        return _block_name(str(value), language) or str(value)
    if unit is Unit.SETTING:
        setting = _VARIED.get(str(value)) or _WORDS.get(str(value))
        return str(value) if setting is None else setting.it if language == "it" else setting.en
    if unit is Unit.TEXT and isinstance(value, float) and value.is_integer():
        return str(int(value))  # a year written as 1995.0
    if unit is Unit.TEXT or not isinstance(value, numbers.Real):
        return str(value)
    number = float(value)
    if math.isnan(number):
        return "—"
    if math.isinf(number):
        return "∞" if number > 0 else "-∞"
    if unit is Unit.PERCENT:
        return format_percent(number, _DECIMALS[unit], style=style)
    if unit is Unit.MONEY:
        cents = 2 if abs(number) < _MONEY_CENTS_BELOW else 0
        return format_number(number, cents, style=style)
    if unit in _DECIMALS:
        return format_number(number, _DECIMALS[unit], style=style)
    if unit in (Unit.COUNT, Unit.YEARS, Unit.PERIODS) and number.is_integer():
        return format_number(number, 0, style=style)
    if unit is Unit.PVALUE:
        return format_number(number, 3, style=style)
    return format_significant(number, 4, style=style)


@dataclass(frozen=True)
class Note:
    """One point of a kind's notice, in both languages."""

    en: str
    it: str


ADVICE_NOTE = Note(
    "Research analytics, not investment advice.",
    "Analisi a scopo di ricerca, non consulenza finanziaria.",
)

_BLOCKS = Note(
    "Building blocks are index proxies or models, not funds: no fund costs, taxes or tracking "
    "error.",
    "I mattoni sono indici o modelli, non fondi: niente costi dei fondi, tasse o errore di "
    "replica.",
)
_SURVIVORS = Note(
    "The histories are those of markets that survived and kept records.",
    "Le storie sono quelle dei mercati sopravvissuti e documentati.",
)
_STUDY = Note(
    "A published study reproduced on public data; each table says whether it is in-sample or "
    "out-of-sample.",
    "Uno studio pubblicato riprodotto su dati pubblici; ogni tabella dice se è in campione o "
    "fuori campione.",
)

KIND_NOTES: Mapping[str, tuple[Note, ...]] = {
    "portfolio_report": (
        Note(
            "Your portfolio as recorded: returns, costs, composition and health checks.",
            "Il tuo portafoglio come registrato: rendimenti, costi, composizione e controlli.",
        ),
        Note(
            "Time-weighted and money-weighted returns are shown apart, never mixed.",
            "I rendimenti ponderati per il tempo e per il denaro sono separati, mai mescolati.",
        ),
    ),
    "risk_report": (
        Note(
            "Risk estimated from past returns under the stated model.",
            "Rischio stimato dai rendimenti passati con il modello dichiarato.",
        ),
        Note(
            "Future losses can be larger than any of these numbers.",
            "Le perdite future possono essere maggiori di questi numeri.",
        ),
    ),
    "scenario_analysis": (
        Note(
            "What-if stress tests on today's weights.", 'Prove di stress "e se" sui pesi di oggi.'
        ),
        Note(
            "They are not forecasts, and not probabilities of loss.",
            "Non sono previsioni, né probabilità di perdita.",
        ),
    ),
    "projection": (
        Note(
            "Scenarios from the stated assumptions, not a forecast.",
            "Scenari dalle ipotesi dichiarate, non una previsione.",
        ),
        Note(
            "The outcome is a distribution: no single path is expected.",
            "L'esito è una distribuzione: nessun percorso singolo è quello atteso.",
        ),
    ),
    "optimisation": (
        Note(
            "In-sample weights: what this method does with these estimates.",
            "Pesi in campione: cosa fa questo metodo con queste stime.",
        ),
        Note(
            "Not a forecast and not a recommendation.",
            "Non è una previsione né una raccomandazione.",
        ),
    ),
    "backtest": (
        Note(
            "One historical path, with the stated costs, lag and taxes.",
            "Un solo percorso storico, con i costi, il ritardo e le tasse dichiarati.",
        ),
        Note("Past results are not a forecast.", "I risultati passati non sono una previsione."),
    ),
    "backtest_lab": (
        Note(
            "One historical path per strategy, with the stated costs, fees, lag and taxes.",
            "Un solo percorso storico per strategia, con i costi, le commissioni, il ritardo e le "
            "tasse dichiarati.",
        ),
        Note(
            "The best of several looks better than it is: the luck table says by how much.",
            "La migliore tra tante sembra migliore di quanto sia: la tabella della fortuna dice "
            "di quanto.",
        ),
        Note(
            "Numbers typed by you may have been chosen after seeing the same history: in sample.",
            "I numeri scritti da te possono essere stati scelti dopo aver visto la stessa storia: "
            "in campione.",
        ),
        Note("Past results are not a forecast.", "I risultati passati non sono una previsione."),
    ),
    "asset_history": (
        Note(
            "How each building block behaved in the data, in your currency.",
            "Come si è comportato ogni mattone nei dati, nella tua valuta.",
        ),
        _BLOCKS,
    ),
    "history_lab": (
        Note(
            "One historical path of a fixed allocation, before and after costs and taxes.",
            "Un solo percorso storico di un'allocazione fissa, prima e dopo costi e tasse.",
        ),
        Note(
            "Rolling windows, episodes and start dates overlap: they describe the past and are "
            "not probabilities.",
            "Finestre, episodi e date di inizio si sovrappongono: descrivono il passato, non "
            "sono probabilità.",
        ),
        _BLOCKS,
        _SURVIVORS,
    ),
    "future_lab": (
        Note(
            "A distribution under the stated assumptions, not a forecast.",
            "Una distribuzione sotto le ipotesi dichiarate, non una previsione.",
        ),
        Note(
            "Every candidate runs on the same simulated paths: differences come from the weights.",
            "Tutti i candidati sugli stessi percorsi simulati: le differenze vengono dai pesi.",
        ),
        Note(
            "Probabilities carry their Monte Carlo standard errors.",
            "Le probabilità hanno il loro errore standard Monte Carlo.",
        ),
    ),
    "model_check": (
        Note(
            "Each method was calibrated only on data before each origin and compared with what "
            "came next.",
            "Ogni metodo è stato calibrato solo sui dati prima di ogni origine e confrontato con "
            "ciò che è venuto dopo.",
        ),
        Note(
            "Tests use the non-overlapping origins only: few origins mean little power, and "
            "'not rejected' is not 'well calibrated'.",
            "I test usano solo le origini che non si sovrappongono: poche origini, poca forza; "
            "'non respinto' non vuol dire 'ben calibrato'.",
        ),
        _SURVIVORS,
    ),
    "option_pricing": (
        Note(
            "Model values of European options on stated inputs: not quotes, not forecasts.",
            "Valori di modello di opzioni europee su dati indicati: non quotazioni, non "
            "previsioni.",
        ),
        Note(
            "Every value is checked a second way; the checks table shows each difference.",
            "Ogni valore è controllato in un secondo modo; la tabella dei controlli mostra ogni "
            "differenza.",
        ),
    ),
    "options_lab": (
        Note(
            "Model values on the inputs you typed: not quotes, not forecasts.",
            "Valori di modello sui dati che hai scritto: non quotazioni, non previsioni.",
        ),
        Note(
            "Results are read on the first expiry: the value then less the cost today. Interest "
            "on the cost, the underlying's dividends, spreads, margins and taxes are left out.",
            "I risultati si leggono alla prima scadenza: il valore di allora meno il costo di "
            "oggi. Restano fuori gli interessi sul costo, i dividendi del sottostante, gli "
            "spread, i margini e le tasse.",
        ),
        Note(
            "Every result is checked a second way; the checks table shows each difference.",
            "Ogni risultato è controllato in un secondo modo; la tabella dei controlli mostra "
            "ogni differenza.",
        ),
    ),
    "hedging_lab": (
        Note(
            "Delta hedging simulated in a stated world: a model, not a trading result.",
            "Copertura delta simulata in un mondo indicato: un modello, non un risultato di "
            "trading.",
        ),
        Note(
            "With the drift equal to the rate, the mean P&L without costs must be the premium "
            "less the world's value: the checks table tests it in every hedge.",
            "Con la deriva uguale al tasso, il P&L medio senza costi deve essere il premio meno "
            "il valore nel mondo: la tabella dei controlli lo verifica in ogni copertura.",
        ),
    ),
    "vol_surface": (
        Note(
            "A surface fitted to quotes and the model values under it: synthetic quotes are "
            "labelled so, imported ones stay local; not quotes, not forecasts.",
            "Una superficie adattata alle quotazioni e i valori di modello che ne derivano: le "
            "quotazioni sintetiche sono indicate come tali, quelle importate restano locali; non "
            "quotazioni, non previsioni.",
        ),
        Note(
            "A surface with static arbitrage is reported, not repaired: local volatility is "
            "refused where it is not defined, with the reason.",
            "Una superficie con arbitraggio statico è segnalata, non riparata: la volatilità "
            "locale è rifiutata dove non è definita, con il motivo.",
        ),
    ),
    "shock_lab": (
        Note(
            "Stated what-ifs, applied at once with the weights held: not probabilities, not "
            "forecasts.",
            "Ipotesi dichiarate, applicate in un colpo con i pesi fermi: non probabilità, non "
            "previsioni.",
        ),
        Note(
            "Every block a shock does not touch is listed as unshocked.",
            "Ogni mattone che uno shock non tocca è elencato come non colpito.",
        ),
    ),
    "construction_lab": (
        Note(
            "Every number is estimated on the stated window: in-sample.",
            "Ogni numero è stimato sulla finestra dichiarata: in campione.",
        ),
        Note(
            "A constructed portfolio is a starting point, not a recommendation: optimisers "
            "magnify estimation error.",
            "Un portafoglio costruito è un punto di partenza, non una raccomandazione: gli "
            "ottimizzatori ingigantiscono l'errore di stima.",
        ),
        Note(
            "The stability table shows how much of each weight is the window's noise.",
            "La tabella di stabilità mostra quanto di ogni peso è rumore della finestra.",
        ),
    ),
    "fama_macbeth_characteristics": (
        Note(
            "One regression a month on the portfolios present that month, on characteristics "
            "known the stated lag before: every number is in sample, per month.",
            "Una regressione al mese sui portafogli presenti quel mese, su caratteristiche note "
            "al ritardo indicato: ogni numero è in campione, al mese.",
        ),
        Note(
            "The characteristics are observed, not estimated: no Shanken correction applies.",
            "Le caratteristiche sono osservate, non stimate: la correzione di Shanken non si "
            "applica.",
        ),
        Note(
            "Firm size moves with past returns, so its premium mixes size with reversal.",
            "La dimensione si muove con i rendimenti passati, quindi il suo premio mescola "
            "dimensione e inversione.",
        ),
    ),
    "fama_macbeth": (
        Note(
            "Full-sample betas and premia: every number is in sample, per month, not annualised.",
            "Beta e premi sull'intero campione: ogni numero è in campione, al mese, non "
            "annualizzato.",
        ),
        Note(
            "Shanken's errors allow for the estimated betas but assume iid errors; neither set "
            "corrects the pull of the premia towards zero.",
            "Gli errori di Shanken tengono conto delle beta stimate ma presuppongono errori iid; "
            "nessuno dei due corregge lo spostamento dei premi verso zero.",
        ),
        Note(
            "A factor whose betas barely differ can look priced by accident.",
            "Un fattore le cui beta quasi non differiscono può sembrare remunerato per caso.",
        ),
        Note(
            "The joint tests reject when the pricing errors are not all zero, not when they are "
            "large; GRS's F is exact only for normal errors.",
            "I test congiunti rifiutano quando gli errori di prezzo non sono tutti zero, non "
            "quando sono grandi; la F di GRS è esatta solo con errori normali.",
        ),
    ),
    "study_volatility_managed": (_STUDY,),
    "study_one_over_n": (_STUDY,),
    "study_factor_zoo": (_STUDY,),
    "study_rebalancing": (_STUDY,),
    "study_protection": (
        _STUDY,
        Note(
            "The options are hypothetical, priced by a stated rule, not by quotes.",
            "Le opzioni sono ipotetiche, prezzate con una regola dichiarata, non con quotazioni.",
        ),
    ),
}
"""Kind -> the points of its notice that hold for every run; the run's full notice stays too."""


def kind_notes(kind: str, language: str) -> tuple[str, ...]:
    """Return a kind's notice as short points in ``language``, the not-advice line last.

    A kind without declared points gets the not-advice line alone.
    """
    notes = (*KIND_NOTES.get(kind, ()), ADVICE_NOTE)
    return tuple(n.it if language == "it" else n.en for n in notes)
