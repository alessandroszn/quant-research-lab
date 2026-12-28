"""Portfolio accounting and performance.

Transactions are replayed into positions, cash per currency and an average cost basis; the
ledger is valued in the base currency with dated prices and FX rates; performance is measured
as a **time-weighted return** (the investments) and a **money-weighted return** (the investor's
experience), always labelled and never mixed. See ``docs/design/2.1-portfolio.md``.

Modules:

- ``transactions``: :class:`Transaction` and :class:`TransactionKind`.
- ``ledger``: :func:`replay` into a :class:`LedgerHistory`.
- ``valuation``: :func:`value_portfolio`, :class:`PriceSeries`, :class:`EcbConverter`, and the
  holes in the prices (:func:`price_holes`, :func:`days_without_prices`,
  :func:`has_recent_prices`).
- ``performance``: TWR, MWR (XIRR), P&L decomposition, contribution, currency effect.
- ``contributions``: what each holding added to the return, by period and month (22.19b).
- ``composite``: a benchmark of several components, with stated weights (design note 20.3).
- ``broker_import``: broker exports through an explicit :class:`BrokerMapping`.
- ``native``: the native qrlab transactions file, read without a mapping (phase 8.8).
"""

from qrlab.portfolio.broker_import import (
    BrokerImport,
    BrokerMapping,
    load_broker_mapping,
    parse_broker_csv,
)
from qrlab.portfolio.composite import (
    CompositePath,
    Rebalancing,
    WeightChange,
    check_component_weights,
    composite_level,
    weights_held,
    weights_in_force,
)
from qrlab.portfolio.contributions import (
    COSTS,
    Contributions,
    holding_returns,
    monthly_contributions,
    period_contributions,
)
from qrlab.portfolio.ledger import (
    CashMovement,
    Cost,
    ExternalFlow,
    Income,
    LedgerHistory,
    LedgerState,
    Position,
    RealisedGain,
    ToBase,
    TradeCharge,
    TransferGain,
    check_transactions,
    replay,
)
from qrlab.portfolio.native import (
    NATIVE_COLUMNS,
    NATIVE_MAPPING,
    kind_columns,
    parse_native_csv,
    write_native_csv,
)
from qrlab.portfolio.performance import (
    CurrencyEffect,
    FlowTiming,
    PnlBreakdown,
    TwrResult,
    XirrResult,
    contribution_by_position,
    currency_effect,
    external_flows_by_date,
    money_weighted_return,
    pnl_breakdown,
    time_weighted_returns,
    xirr,
)
from qrlab.portfolio.transactions import Transaction, TransactionKind
from qrlab.portfolio.valuation import (
    EcbConverter,
    PriceSeries,
    Valuation,
    days_without_prices,
    has_recent_prices,
    price_holes,
    value_portfolio,
)

__all__ = [
    "COSTS",
    "NATIVE_COLUMNS",
    "NATIVE_MAPPING",
    "BrokerImport",
    "BrokerMapping",
    "CashMovement",
    "CompositePath",
    "Contributions",
    "Cost",
    "CurrencyEffect",
    "EcbConverter",
    "ExternalFlow",
    "FlowTiming",
    "Income",
    "LedgerHistory",
    "LedgerState",
    "PnlBreakdown",
    "Position",
    "PriceSeries",
    "RealisedGain",
    "Rebalancing",
    "ToBase",
    "TradeCharge",
    "Transaction",
    "TransactionKind",
    "TransferGain",
    "TwrResult",
    "Valuation",
    "WeightChange",
    "XirrResult",
    "check_component_weights",
    "check_transactions",
    "composite_level",
    "contribution_by_position",
    "currency_effect",
    "days_without_prices",
    "external_flows_by_date",
    "has_recent_prices",
    "holding_returns",
    "kind_columns",
    "load_broker_mapping",
    "money_weighted_return",
    "monthly_contributions",
    "parse_broker_csv",
    "parse_native_csv",
    "period_contributions",
    "pnl_breakdown",
    "price_holes",
    "replay",
    "time_weighted_returns",
    "value_portfolio",
    "weights_held",
    "weights_in_force",
    "write_native_csv",
    "xirr",
]
