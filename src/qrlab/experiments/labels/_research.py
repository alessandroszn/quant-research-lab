"""The tables of the published studies and of the asset-pricing tests."""

from __future__ import annotations

from collections.abc import Mapping

from qrlab.experiments.labels._words import (
    IDX,
    NM,
    PV,
    B,
    K,
    Label,
    M,
    N,
    P,
    R,
    T,
    TableLabels,
    Unit,
    _l,
)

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
    "strategy": _l("Strategy", "Strategia", NM),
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
            "strategy": _l("Strategy", "Strategia", NM),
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
            "strategy": _l("Strategy", "Strategia", NM),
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
        {"const": _l("Constant", "Costante", P)}
        | {name: _l(name, name, P) for name in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")},
    ),
    ("fama_macbeth", "cumulative"): TableLabels(
        "Cross-sectional coefficients, summed over time",
        "Coefficienti cross-section, sommati nel tempo",
        {"const": _l("Constant", "Costante", P)}
        | {name: _l(name, name, P) for name in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")},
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
            "const": _l("Constant", "Costante", N),
            "log_size": _l("Log of size", "Logaritmo della dimensione", N),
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
        {
            "const": _l("Constant", "Costante", N),
            "log_size": _l("Log of size", "Logaritmo della dimensione", N),
        },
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
}
