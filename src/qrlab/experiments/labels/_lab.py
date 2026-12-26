"""The tables of the lab: histories, futures, shocks, construction and strategies."""

from __future__ import annotations

from collections.abc import Mapping

from qrlab.experiments.labels._account import ACCOUNT, EXPOSURE
from qrlab.experiments.labels._words import (
    _COPULA_FIT,
    _GRID_COLUMNS,
    _REGIME_COMPARISON,
    _REGIME_CORRELATIONS,
    _REGIME_FIT,
    _REGIME_MOMENTS,
    _REGIME_PROBABILITIES,
    _REGIME_TRANSITION,
    COMMON,
    IDX,
    NM,
    PER,
    PV,
    B,
    C,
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

_DATE: Mapping[str, Label] = {"date": COMMON["date"]}
_STRATEGY = _l("Strategy", "Strategia", NM)
_PROBLEM = _l("Why it has no figures", "Perché non ha numeri", T)

TABLES: Mapping[tuple[str, str], TableLabels] = {
    ("future_lab", "assumptions"): TableLabels("Assumptions", "Ipotesi"),
    ("future_lab", "candidates"): TableLabels("Candidates' outcomes", "Esiti dei candidati"),
    ("future_lab", "correlation"): TableLabels(
        "Correlations",
        "Correlazioni",
        {"inflation": _l("Inflation", "Inflazione", C)},
        others=C,
    ),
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
            **EXPOSURE,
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
            "sleeve": _l("Sleeve", "Sleeve", NM),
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
    ("asset_history", "coverage"): TableLabels(
        "Blocks and sources",
        "Mattoni e fonti",
        {"own_from": _l("Your file from", "Il tuo file dal", T)},
    ),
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
    ("model_check_panel", "test"): TableLabels("The one test", "L'unico test"),
    ("model_check_panel", "dates"): TableLabels("Date by date", "Data per data"),
    ("model_check_panel", "coverage"): TableLabels(
        "Coverage of the bands", "Copertura delle bande"
    ),
    ("model_check_panel", "origins"): TableLabels("Every origin", "Ogni origine"),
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
    ("backtest_lab", "summary"): TableLabels(
        "The strategies side by side",
        "Le strategie a confronto",
        {
            **ACCOUNT,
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
}
