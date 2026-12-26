"""The tables of the owner's portfolio, of a backtest and of an optimisation."""

from __future__ import annotations

from collections.abc import Mapping

from qrlab.experiments.labels._words import (
    B,
    M,
    N,
    P,
    T,
    TableLabels,
    _l,
)

TABLES: Mapping[tuple[str, str], TableLabels] = {
    ("backtest", "values"): TableLabels("Values", "Valori"),
    ("backtest", "weights"): TableLabels("Weights", "Pesi", others=P),
    ("backtest", "trades"): TableLabels("Trades", "Operazioni"),
    ("optimisation", "weights"): TableLabels("Weights", "Pesi"),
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
    ("portfolio_report", "risk_returns"): TableLabels(
        "Returns used for the risk numbers", "Rendimenti usati per il rischio", others=P
    ),
    ("portfolio_report", "return_sources"): TableLabels(
        "Where the returns come from",
        "Da dove vengono i rendimenti",
        {"income_included": _l("Income included", "Proventi inclusi", B)},
    ),
    ("portfolio_report", "risk_contributions"): TableLabels(
        "Who carries the risk",
        "Chi porta il rischio",
        {"share": _l("Share of the volatility", "Quota della volatilità", P)},
    ),
    ("portfolio_report", "var_es"): TableLabels(
        "VaR and expected shortfall", "VaR ed expected shortfall"
    ),
    ("portfolio_report", "scenarios"): TableLabels("Stress scenarios", "Scenari di stress"),
    ("portfolio_report", "benchmark"): TableLabels(
        "Against the benchmark",
        "Contro il benchmark",
        {
            "period_end": _l("End of the period", "Fine del periodo", T),
            "portfolio": _l("Portfolio", "Portafoglio", P),
            "benchmark": _l("Benchmark", "Benchmark", P),
            "active": _l("Difference", "Differenza", P),
        },
    ),
    ("portfolio_report", "benchmark_weights"): TableLabels(
        "Weights of the benchmark at each rebalancing",
        "Pesi del benchmark a ogni ribilanciamento",
        {
            "before": _l("Before", "Prima", P),
            "after": _l("After", "Dopo", P),
        },
    ),
    ("portfolio_report", "fan_real"): TableLabels(
        "Wealth over time, real", "Patrimonio nel tempo, reale"
    ),
    ("portfolio_report", "terminal"): TableLabels(
        "Final wealth", "Patrimonio finale", {"nominal": _l("Nominal", "Nominale", M)}
    ),
    ("portfolio_report", "sensitivity"): TableLabels("Sensitivity", "Sensibilità"),
}
