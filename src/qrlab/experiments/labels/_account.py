"""The tables a run adds for an account's own choices: loans, currency hedges, swaps, taxes.

They are written only when a config asks for them, so no example shows them all; design note 22.17
found them without words. The tax tables have the words of the portfolio report's own.
"""

from __future__ import annotations

from collections.abc import Mapping

from qrlab.experiments.labels._words import BLK, NM, K, Label, M, N, P, R, T, TableLabels, _l
from qrlab.reporting.formatting import Language
from qrlab.reporting.labels import LABELS

__all__ = ["ACCOUNT", "EXPOSURE", "SCALARS", "TABLES"]


def _said(key: str, unit: str) -> Label:
    """Return the report's words for ``key``: one translation, not two."""
    return _l(LABELS[Language.EN][key], LABELS[Language.IT][key], _UNITS[unit])


_UNITS = {"money": M, "percent": P, "text": T, "count": K, "number": N}


def _tax(title: str, **columns: str) -> TableLabels:
    """Return a tax table's words; a column is given as ``label_key:unit``."""
    return TableLabels(
        LABELS[Language.EN][title],
        LABELS[Language.IT][title],
        {name: _said(*spec.split(":")) for name, spec in columns.items()},
    )


ACCOUNT: Mapping[str, Label] = {
    "borrow_fees_paid": _l("Borrowing fees paid", "Commissioni di prestito pagate", M),
    "interest_paid": _l("Interest paid", "Interessi pagati", M),
    "interest_earned": _l("Interest earned", "Interessi ricevuti", M),
    "mean_exposure": _l(
        "Average exposure",
        "Esposizione media",
        P,
        "What is held long plus what is sold short, over the account's value.",
        "Ciò che si possiede più ciò che si è venduto allo scoperto, sul valore del conto.",
    ),
    "largest_exposure": _l("Largest exposure", "Esposizione massima", P),
    "margin_call": _l("First margin call", "Prima richiesta di margine", T),
    "gross_margin_call": _l(
        "First margin call, before costs", "Prima richiesta di margine, prima dei costi", T
    ),
    "wiped_out": _l("Account wiped out", "Conto azzerato", T),
    "owed": _l("Still owed", "Debito rimasto", M),
}
"""An account with loans or short sales (design note 22.7)."""
EXPOSURE: Mapping[str, Label] = {
    "exposure": _l("Exposure", "Esposizione", P),
    "cash_weight": _l("Weight of the cash", "Peso della liquidità", P),
}
"""The same account through time."""
_LOAN = TableLabels(
    "With higher or lower borrowing fees",
    "Con commissioni di prestito più alte o più basse",
    {
        "multiplier": _l("Times the fee", "Volte la commissione", R),
        "fee": _l("Fee a year", "Commissione annua", P),
        "strategy": _l("Strategy", "Strategia", NM),
        "borrow_fees_paid": ACCOUNT["borrow_fees_paid"],
        "margin_call": ACCOUNT["margin_call"],
    },
)
_HEDGING = TableLabels(
    "Currency hedging",
    "Copertura della valuta",
    {
        "block": _l("Building block", "Mattone", BLK),
        "forward_premium": _l(
            "Forward premium, a year",
            "Premio a termine, l'anno",
            P,
            "What the difference between the two interest rates gives or takes.",
            "Quanto dà o toglie la differenza tra i due tassi d'interesse.",
        ),
        "hedge_result": _l("Result of the hedge, a year", "Risultato della copertura, l'anno", P),
        "cost": _l("Cost of the hedge, a year", "Costo della copertura, l'anno", P),
        "unhedged_return": _l("Return a year, unhedged", "Rendimento annuo, senza copertura", P),
        "hedged_return": _l("Return a year, hedged", "Rendimento annuo, con copertura", P),
        "unhedged_volatility": _l(
            "Volatility a year, unhedged", "Volatilità annua, senza copertura", P
        ),
        "hedged_volatility": _l("Volatility a year, hedged", "Volatilità annua, con copertura", P),
    },
)
_YEARS = _l("Years", "Anni", K)

TABLES: Mapping[tuple[str, str], TableLabels] = {
    ("backtest_lab", "borrow_sensitivity"): _LOAN,
    ("history_lab", "borrow_sensitivity"): _LOAN,
    ("backtest_lab", "hedging"): _HEDGING,
    ("history_lab", "hedging"): _HEDGING,
    ("shock_lab", "swaps"): TableLabels(
        "The swaps",
        "Gli swap",
        {
            "swap": _l("Swap", "Swap", NM),
            "curve": _l("Curve", "Curva", T),
            "day": _l("Day of the rates", "Giorno dei tassi", T),
            "side": _l("Side", "Verso", T),
            "maturity": _YEARS,
            "payments_per_year": _l("Payments a year", "Pagamenti l'anno", K),
            "notional": _l(
                "Notional",
                "Nozionale",
                P,
                "As a share of the portfolio's value.",
                "Come quota del valore del portafoglio.",
            ),
            "par_rate": _l("Par rate", "Tasso alla pari", P),
            "fixed_rate": _l("Fixed rate", "Tasso fisso", P),
            "annuity": _l(
                "Annuity",
                "Rendita",
                N,
                "Today's value of 1 a year until the end.",
                "Il valore di oggi di 1 l'anno fino alla fine.",
            ),
            "value": _l("Value, share of the portfolio", "Valore, quota del portafoglio", P),
            "dv01_per_10000": _l(
                "Value of 0.01 % for each 10,000", "Valore dello 0,01 % ogni 10.000", M
            ),
            "candidates": _l("Portfolios", "Portafogli", T),
        },
    ),
    ("shock_lab", "curve_check"): TableLabels(
        "The two euro curves compared",
        "Le due curve in euro a confronto",
        {
            "maturity": _YEARS,
            "eiopa_day": _l("EIOPA's day", "Giorno dell'EIOPA", T),
            "ecb_day": _l("The ECB's day", "Giorno della BCE", T),
            "eiopa_par_rate": _l("EIOPA: par rate", "EIOPA: tasso alla pari", P),
            "ecb_aaa_par_rate": _l("ECB AAA: par rate", "BCE AAA: tasso alla pari", P),
            "difference": _l("Difference", "Differenza", P),
        },
    ),
    ("portfolio_report", "risk_free"): TableLabels(
        "Above the risk-free rate",
        "Oltre il tasso privo di rischio",
        {
            "period_end": _l("End of the period", "Fine del periodo", T),
            "twr": _l("Portfolio", "Portafoglio", P),
            "risk_free": _l("Risk-free rate", "Tasso privo di rischio", P),
            "excess": _l("Excess return", "Rendimento in eccesso", P),
        },
    ),
    ("portfolio_report", "tax_events"): _tax(
        "tax_events",
        isin="holding:text", category="tax_category:text", result="tax_result:money",
        public_share="tax_public_share:percent", base="tax_base:money",
        losses_used="tax_offset:money", tax_due="tax_due:money",
        tax_withheld="tax_withheld:money", difference="tax_difference:money",
    ),
    ("portfolio_report", "tax_lots"): _tax(
        "tax_lots",
        isin="holding:text", acquired="lots_acquired:text", units="lots_units:number",
        cost="lots_cost:money", proceeds="lots_proceeds:money", gain="lots_gain:money",
    ),
    ("portfolio_report", "losses_balance"): _tax(
        "tax_losses",
        year="tax_year:text", losses="tax_amount:money", used="tax_used:money",
        expired="tax_expired:money", remaining="tax_remaining:money",
        usable_until="tax_usable_until:text",
    ),
    ("portfolio_report", "custom_losses"): _tax(
        "tax_losses",
        year="tax_year:text", losses="tax_amount:money", used="tax_used:money",
        expired="tax_expired:money", remaining="tax_remaining:money",
        usable_until="tax_usable_until:text",
    ),
    ("portfolio_report", "wealth_tax_items"): _tax(
        "tax_wealth_items",
        year="tax_year:text", account="tax_account:text", tax="tax_kind:text",
        holding="holding:text", period_end="tax_period_end:text", value="value:money",
        days="tax_days:count", rate="tax_rate:percent", amount="tax_wealth_amount:money",
    ),
    ("portfolio_report", "wealth_tax_years"): _tax(
        "tax_wealth_years",
        year="tax_year:text", stamp_duty="tax_wealth_stamp_duty:money",
        ivafe="tax_wealth_ivafe:money", ivafe_payable="tax_ivafe_payable:money",
    ),
    ("portfolio_report", "ch_years"): _tax(
        "ch_years",
        year="tax_year:text", gains="ch_gains:money", income="ch_income:money",
        income_tax="ch_income_tax:money", withholding_refundable="ch_refundable:money",
        wealth="ch_wealth:money", wealth_tax="ch_wealth_tax:money",
        safe_haven="ch_safe_haven:text",
    ),
    ("portfolio_report", "ch_safe_haven"): _tax(
        "ch_safe_haven",
        year="tax_year:text", criterion="ch_criterion:text", value="value:money",
        limit="ch_limit:money", detail="ch_detail:text", result="ch_result:text",
    ),
    ("portfolio_report", "ch_income"): _tax(
        "ch_income_items",
        isin="holding:text", kind="ch_income_kind:text", units="ch_units:number",
        per_unit="ch_per_unit:number", gross="ch_gross:money", withheld="tax_withheld:money",
        refundable="ch_refundable:money",
    ),
    ("portfolio_report", "custom_years"): _tax(
        "custom_years",
        year="tax_year:text", result="custom_result:money", exempt="custom_exempt_amount:money",
        taxable_gains="custom_taxable_gains:money", taxable_losses="custom_taxable_losses:money",
        losses_used="custom_losses_used:money", allowance_used="custom_allowance_used:money",
        taxable="custom_taxable:money", gains_tax="custom_gains_tax:money",
        income="ch_income:money", income_tax="ch_income_tax:money",
        withheld="tax_withheld:money", wealth="ch_wealth:money",
        wealth_tax="ch_wealth_tax:money",
    ),
}  # fmt: skip

SCALARS: Mapping[str, Label] = {
    **ACCOUNT,
    "risk_free_total": _l("Risk-free return", "Rendimento privo di rischio", P),
    "sharpe_ratio": _l("Sharpe ratio, a year", "Indice di Sharpe, annuo", R),
    "sharpe_ratio_se": _l(
        "Standard error of the Sharpe ratio", "Errore standard dell'indice di Sharpe", R
    ),
    "tax_due": _said("tax_due", "money"),
    "tax_withheld": _said("tax_withheld", "money"),
    "losses_remaining": _said("tax_losses_remaining", "money"),
    "stamp_duty_last_year": _l("Stamp duty, latest year", "Imposta di bollo, ultimo anno", M),
    "ivafe_last_year": _l("IVAFE, latest year", "IVAFE, ultimo anno", M),
    "gains_realised": _said("ch_gains", "money"),
    "gains_tax_estimate": _l("Gains tax (estimate)", "Imposta sugli utili (stima)", M),
    "safe_haven_met": _l(
        "Circular 36: safe haven met (1 = yes)", "Circolare 36: porto sicuro rispettato (1 = sì)", K
    ),
    "income_taxable": _said("ch_income", "money"),
    "income_tax_estimate": _said("ch_income_tax", "money"),
    "withholding_refundable": _said("ch_refundable", "money"),
    "wealth": _said("ch_wealth", "money"),
    "wealth_tax_estimate": _said("ch_wealth_tax", "money"),
}
