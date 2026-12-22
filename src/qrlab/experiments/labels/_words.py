"""The words every label uses: the units, what a label is, and the common glossary."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum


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
    NAME = "name"  # a name given by the user or a config, shown in words (classico_60_40)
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
NM = Unit.NAME
BLK = Unit.BLOCK

COMMON: Mapping[str, Label] = {
    "": _l("", "", T),
    "Unnamed: 0": _l("", "", T),
    "date": _l("Date", "Data", T),
    "block": _l("Building block", "Mattone", BLK),
    "asset": _l("Asset", "Attivo", T),
    "asset_class": _l("Asset class", "Classe di attivo", T),
    "candidate": _l("Candidate", "Candidato", NM),
    "portfolio": _l("Portfolio", "Portafoglio", NM),
    "method": _l("Method", "Metodo", T),
    "shock": _l("Shock", "Shock", NM),
    "scenario": _l("Scenario", "Scenario", NM),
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
    "name": _l("Name", "Nome", NM),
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
    "score_difference": _l(
        "Score difference",
        "Differenza di punteggio",
        N,
        "The tested method's band score minus the other's: below zero, its bands are better.",
        "Il punteggio delle bande del metodo provato meno quello dell'altro: sotto zero, le sue "
        "bande sono migliori.",
    ),
    "score_difference_median": _l(
        "Score difference (median country)", "Differenza di punteggio (paese mediano)", N
    ),
    "mean_interval_score": _l("Mean band score", "Punteggio medio della banda", N),
    "observed_against": _l("Observed, other method", "Osservata, altro metodo", P),
    "against": _l("Compared with", "Confrontato con", T),
    "countries": _l("Countries", "Paesi", K),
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
