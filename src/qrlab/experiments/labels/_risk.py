"""The tables of the risk report."""

from __future__ import annotations

from collections.abc import Mapping

from qrlab.experiments.labels._words import (
    _COPULA_FIT,
    _REGIME_COMPARISON,
    _REGIME_CORRELATIONS,
    _REGIME_FIT,
    _REGIME_MOMENTS,
    _REGIME_PROBABILITIES,
    _REGIME_TRANSITION,
    PER,
    PV,
    B,
    C,
    K,
    N,
    P,
    T,
    TableLabels,
    _l,
)

_RISK_REPORT: Mapping[tuple[str, str], TableLabels] = {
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
}

# The portfolio report writes three of the same tables (design note 20.4).
TABLES: Mapping[tuple[str, str], TableLabels] = {
    **_RISK_REPORT,
    **{
        ("portfolio_report", name): _RISK_REPORT["risk_report", name]
        for name in ("var_backtest", "traffic_light", "es_backtest")
    },
}
