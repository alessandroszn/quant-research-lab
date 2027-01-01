"""The label of every scalar."""

from __future__ import annotations

from collections.abc import Mapping

from qrlab.experiments.labels import _account
from qrlab.experiments.labels._words import (
    COMMON,
    NM,
    PV,
    K,
    Label,
    M,
    N,
    P,
    R,
    T,
    _l,
)

SCALARS: Mapping[str, Label] = {
    **_account.SCALARS,
    "trials": _l("Trials counted", "Prove contate", K),
    "best_strategy": _l("Best strategy", "Strategia migliore", NM),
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
    **{
        f"fall_{i}": _l(f"Fall {i} begins", f"Inizia la caduta {i}", T) for i in range(1, 6)
    },  # 22.22: the kind economy's
    "averages": _l("Averages tested", "Medie provate", K),
    "significant_averages": _l(
        "Averages that are more than luck",
        "Medie che sono più che fortuna",
        K,
        "After the correction for how many are tested together.",
        "Dopo la correzione per quante se ne provano insieme.",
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
    "mixing_weights": _l("Mixing weights tried", "Pesi del miscuglio provati", K),
    "mixing_refused": _l(
        "Weights that miss the surface",
        "Pesi che mancano la superficie",
        K,
        "They give no value: their error on the surface's own options is above the limit.",
        "Non danno valori: il loro errore sulle opzioni della superficie supera il limite.",
    ),
    "mixing_largest_error": _l(
        "Largest error on the surface (volatility points)",
        "Errore più grande sulla superficie (punti di volatilità)",
        N,
        "Over every weight, on the surface's own options.",
        "Su tutti i pesi, sulle opzioni della superficie.",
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
    "reference_every_days": _l(
        "Fixed dates compared with (days)", "Date fisse di confronto (giorni)", K
    ),
    "reference_mean_cost": _l("Mean cost of those dates", "Costo medio di quelle date", M),
    "reference_sd_pnl": _l(
        "Standard deviation of the P&L on those dates",
        "Deviazione standard del P&L in quelle date",
        M,
    ),
    "narrowest_hedger": _l(
        "Narrowest hedge at that cost",
        "Copertura più stretta a quel costo",
        T,
        "The hedge with the smallest standard deviation among those that cost no more.",
        "La copertura con la deviazione standard minore tra quelle che non costano di più.",
    ),
    "narrowest_detail": _l("Its setting", "La sua impostazione", T),
    "narrowest_mean_cost": _l("Its mean cost", "Il suo costo medio", M),
    "narrowest_sd_pnl": _l(
        "Its standard deviation of the P&L", "La sua deviazione standard del P&L", M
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
    "volatility_period": _l("Volatility a period", "Volatilità a periodo", P),
    "var_historical": _l("Value at risk, historical", "Value at risk, storico", P),
    "es_historical": _l("Expected shortfall, historical", "Expected shortfall, storico", P),
    # the portfolio against its benchmark (the words of the report)
    "compared_total": _l(
        "Portfolio return over the benchmark's periods",
        "Rendimento del portafoglio nei periodi del benchmark",
        P,
    ),
    "benchmark_total": _l(
        "Benchmark return over these periods", "Rendimento del benchmark in questi periodi", P
    ),
    "active_total": _l("Return above the benchmark", "Rendimento oltre il benchmark", P),
    "tracking_error": _l("Tracking error", "Tracking error", P),
    "information_ratio": _l("Information ratio", "Information ratio", R),
    "beta": _l("Beta", "Beta", R),
    "beta_se": _l("Standard error of beta", "Errore standard del beta", R),
    "alpha_annual": _l("Alpha (annualised)", "Alpha (annualizzato)", P),
    "alpha_annual_se": _l("Standard error of alpha", "Errore standard dell'alpha", P),
    "r_squared": _l("R squared", "R quadro", R),
    "up_capture": _l("Up capture", "Cattura dei rialzi", R),
    "down_capture": _l("Down capture", "Cattura dei ribassi", R),
    "up_months": _l("Months the benchmark rose", "Mesi in cui il benchmark è salito", K),
    "down_months": _l("Months the benchmark fell", "Mesi in cui il benchmark è sceso", K),
    # its projection
    "projection_p_goal_se": COMMON["p_goal_se"],
    "projection_terminal_mean_real": _l(
        "Mean final wealth, real", "Patrimonio finale medio, reale", M
    ),
    "projection_annual_cost": _l("Yearly cost assumed", "Costo annuo ipotizzato", P),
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
    "p_value": _l("p-value", "p-value", PV),
    "score_difference": _l("Score difference", "Differenza di punteggio", N),
    "independent_origins": _l("Separate dates", "Date separate", K),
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
    "mwr": _l(
        "Money-weighted return, a year",
        "Rendimento MWR, all'anno",
        P,
        "It depends on when money was paid in and taken out; it is never compared here.",
        "Dipende da quando hai versato e prelevato; qui non si confronta mai con altro.",
    ),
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
