"""The registered experiment kinds."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from qrlab.experiments.kinds import (
    asset_history,
    backtest,
    backtest_lab,
    construction_lab,
    economy,
    explain_lab,
    explain_portfolio,
    factor_premia,
    fama_macbeth,
    fama_macbeth_characteristics,
    future_lab,
    hedging_lab,
    history_lab,
    model_check,
    model_check_panel,
    optimisation,
    option_pricing,
    options_lab,
    portfolio_report,
    projection,
    risk_report,
    scenario_analysis,
    shock_lab,
    study_factor_zoo,
    study_one_over_n,
    study_protection,
    study_rebalancing,
    study_volatility_managed,
    vol_surface,
)
from qrlab.experiments.registry import ExperimentKind

__all__ = ["KINDS"]

KINDS: Mapping[str, ExperimentKind] = MappingProxyType(
    {
        kind.name: kind
        for kind in (
            portfolio_report.KIND,
            backtest.KIND,
            projection.KIND,
            risk_report.KIND,
            scenario_analysis.KIND,
            optimisation.KIND,
            study_volatility_managed.KIND,
            study_one_over_n.KIND,
            study_factor_zoo.KIND,
            study_rebalancing.KIND,
            study_protection.KIND,
            asset_history.KIND,
            history_lab.KIND,
            future_lab.KIND,
            model_check.KIND,
            model_check_panel.KIND,
            construction_lab.KIND,
            backtest_lab.KIND,
            explain_lab.KIND,
            explain_portfolio.KIND,
            shock_lab.KIND,
            economy.KIND,
            factor_premia.KIND,
            option_pricing.KIND,
            options_lab.KIND,
            vol_surface.KIND,
            hedging_lab.KIND,
            fama_macbeth.KIND,
            fama_macbeth_characteristics.KIND,
        )
    }
)
"""Every registered kind by name."""
