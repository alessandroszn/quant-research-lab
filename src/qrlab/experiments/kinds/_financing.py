"""A margin account in the lab's kinds (step 22.7): settings, the engine's terms, tables.

``[parameters.financing]`` turns a portfolio of fixed weights into a margin account: the
weights may be negative (shorts) and add up to anything, the rest being the account's cash,
which earns or pays the return of a chosen cash block with a credit and a debit spread; shorts
pay a borrowing fee; an initial margin bounds the weights' gross exposure and a maintenance
margin closes everything when the equity falls below its share of the exposure
(:class:`~qrlab.backtest.Financing`, design note ``docs/design/22.7-short-positions.md``).

No free history of borrowing fees exists: the fee is the owner's assumption, so every run with
a short also reruns the net ledger with the fees multiplied by 0, 1, 2 and 4 (or the owner's own
multipliers): :func:`sensitivity_table`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrlab.backtest import BacktestResult, Financing
from qrlab.blocks import NATIVE
from qrlab.blocks.catalogue import block
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import number, table, text
from qrlab.experiments.schema import Field, FieldKind
from qrlab.metrics import annualised_geometric_return, annualised_volatility, max_drawdown
from qrlab.metrics.errors import UndefinedMetricError

__all__ = [
    "FIELD",
    "KEY",
    "NOTICE",
    "SENSITIVITY",
    "FinancingSpec",
    "cash_frequency",
    "check_signed_weights",
    "financing",
    "has_short",
    "parse_financing",
    "path_columns",
    "scalars",
    "sensitivity_table",
]

KEY = "financing"
SENSITIVITY = (0.0, 1.0, 2.0, 4.0)
"""The multipliers of the borrowing fees shown by default."""
NOTICE = (
    "A margin account: negative weights are short positions and whatever the weights leave out "
    "is the account's cash, which earns the cash block's return less the credit spread, or pays "
    "it plus the debit spread. Shorts pay the stated borrowing fee, an assumption: no free "
    "history of borrowing fees exists, and the fee is held constant, so borrow_sensitivity "
    "shows the results at other fees. The margin is checked at period ends only, so a fall "
    "within a period that a broker would have called is missed; a short of a total-return "
    "block pays its dividends, as a short seller does. Interest and fees are neither taxed nor "
    "deducted. A levered account can lose more than its capital: owed shows the debt."
)


@dataclass(frozen=True)
class FinancingSpec:
    """The financing table as given: rates are yearly, the fees' multipliers listed."""

    cash: str
    credit_spread: float
    debit_spread: float
    initial_margin: float
    maintenance_margin: float
    fee: float
    by_block: Mapping[str, float]
    sensitivity: tuple[float, ...]


def _rate(parent: Mapping[str, object], key: str, where: str) -> float:
    value = number(parent, key)
    if not 0.0 <= value < 1.0:
        raise ValidationError(f"{where}.{key} must be a yearly rate in [0, 1), got {value:g}")
    return value


def parse_financing(parameters: Mapping[str, object], *, currency: str) -> FinancingSpec | None:
    """Return the financing table, or ``None`` when there is none."""
    if KEY not in parameters:
        return None
    spec = table(
        parameters, KEY,
        required={"cash", "credit_spread", "debit_spread", "initial_margin",
                  "maintenance_margin", "borrow_fee"},
        optional=set(),
    )  # fmt: skip
    cash = text(spec, "cash")
    chosen = block(cash)
    if chosen.asset_class != "cash":
        raise ValidationError(f"financing.cash: {cash} is not a cash block")
    if currency != NATIVE and chosen.currency != currency:
        raise ValidationError(
            f"financing.cash: {cash} is in {chosen.currency} and the portfolio in {currency}: "
            "the account's cash earns a rate of the portfolio's currency"
        )
    initial = number(spec, "initial_margin")
    maintenance = number(spec, "maintenance_margin")
    if not 0.0 < initial <= 1.0:
        raise ValidationError(f"financing.initial_margin must be in (0, 1], got {initial:g}")
    if not 0.0 < maintenance <= initial:
        raise ValidationError(
            f"financing.maintenance_margin must be in (0, initial_margin], got {maintenance:g}"
        )
    fee = table(spec, "borrow_fee", required={"rate"}, optional={"by_block", "sensitivity"})
    rate = _rate(fee, "rate", "financing.borrow_fee")
    by_block: dict[str, float] = {}
    if "by_block" in fee:
        value = fee["by_block"]
        if not isinstance(value, dict) or not value:
            raise ValidationError("financing.borrow_fee.by_block must be a table: block = rate")
        by_block = {str(k): _rate(value, k, "financing.borrow_fee.by_block") for k in value}
    multipliers: tuple[float, ...] = SENSITIVITY
    if "sensitivity" in fee:
        listed = fee["sensitivity"]
        if (
            not isinstance(listed, list)
            or not listed
            or not all(type(m) in (int, float) and math.isfinite(m) and m >= 0 for m in listed)
            or len(set(listed)) != len(listed)
        ):
            raise ValidationError(
                "financing.borrow_fee.sensitivity must be a list of distinct numbers >= 0"
            )
        multipliers = tuple(sorted(float(m) for m in listed))
    highest = max([rate, *by_block.values()]) * max(multipliers)
    if highest >= 1.0:
        raise ValidationError(
            f"financing.borrow_fee: the largest multiplier makes a fee of {highest:g} a year; "
            "a fee must stay below 1"
        )
    return FinancingSpec(
        cash=cash,
        credit_spread=_rate(spec, "credit_spread", KEY),
        debit_spread=_rate(spec, "debit_spread", KEY),
        initial_margin=initial,
        maintenance_margin=maintenance,
        fee=rate,
        by_block=by_block,
        sensitivity=multipliers,
    )


def check_signed_weights(
    weights: Mapping[str, float], spec: FinancingSpec, *, where: str = "weights"
) -> None:
    """Refuse weights beyond the initial margin, and fees for blocks with no weight."""
    gross = sum(abs(w) for w in weights.values())
    most = 1.0 / spec.initial_margin
    if gross > most + 1e-9:
        raise ValidationError(
            f"{where}: gross exposure {gross:g} breaks the initial margin "
            f"{spec.initial_margin:g}: it may be at most {most:g}"
        )
    unknown = sorted(set(spec.by_block) - set(weights))
    if unknown:
        raise ValidationError(f"financing.borrow_fee.by_block: no weight for {unknown}")


def cash_frequency(spec: FinancingSpec) -> Frequency:
    """Return the frequency of the account's cash block."""
    return block(spec.cash).frequency


def has_short(weights: Mapping[str, float]) -> bool:
    """Return whether any weight is negative."""
    return any(w < 0 for w in weights.values())


def financing(
    spec: FinancingSpec,
    cash_returns: pd.Series,
    assets: Sequence[str],
    periods_per_year: int,
    *,
    multiplier: float = 1.0,
) -> Financing:
    """Return the engine's terms, the fees multiplied by ``multiplier``."""
    fees = pd.Series({a: spec.by_block.get(a, spec.fee) * multiplier for a in assets}, dtype=float)
    return Financing(
        cash_returns=cash_returns,
        credit_spread=spec.credit_spread,
        debit_spread=spec.debit_spread,
        borrow_fees=fees,
        initial_margin=spec.initial_margin,
        maintenance_margin=spec.maintenance_margin,
        periods_per_year=periods_per_year,
    )


def scalars(result: BacktestResult, label: Callable[[pd.Timestamp], str]) -> dict[str, float | str]:
    """Return the account's figures: fees, interest, exposure, margin calls and the debt."""
    record = result.financing
    assert record is not None
    living = record.exposure.dropna()
    return {
        "borrow_fees_paid": record.borrow_fees_paid,
        "interest_paid": record.interest_paid,
        "interest_earned": record.interest_earned,
        "mean_exposure": float(living.mean()) if len(living) else math.nan,
        "largest_exposure": float(living.max()) if len(living) else math.nan,
        "margin_call": "never"
        if record.margin_call is None
        else label(pd.Timestamp(record.margin_call)),
        "gross_margin_call": "never"
        if record.gross_margin_call is None
        else label(pd.Timestamp(record.gross_margin_call)),
        "wiped_out": "yes" if record.wiped_out else "no",
        "owed": record.owed,
    }


def _figures(result: BacktestResult, periods_per_year: int) -> dict[str, float]:
    returns = result.net_returns.dropna()
    try:
        volatility = annualised_volatility(returns, periods_per_year=periods_per_year)
    except UndefinedMetricError:
        volatility = math.nan
    return {
        "annualised_return": annualised_geometric_return(
            returns, periods_per_year=periods_per_year
        ),
        "annualised_volatility": volatility,
        "max_drawdown": max_drawdown(returns),
        "final_value": float(result.net_values.iloc[-1]),
    }


def sensitivity_table(
    run: Callable[[float], BacktestResult],
    spec: FinancingSpec,
    periods_per_year: int,
    label: Callable[[pd.Timestamp], str],
) -> pd.DataFrame:
    """Return the net results with the borrowing fees multiplied by each of the multipliers."""
    rows = []
    for multiplier in spec.sensitivity:
        result = run(multiplier)
        record = result.financing
        assert record is not None
        rows.append(
            {
                "multiplier": multiplier,
                "fee": spec.fee * multiplier,
                **_figures(result, periods_per_year),
                "borrow_fees_paid": record.borrow_fees_paid,
                "margin_call": "never"
                if record.margin_call is None
                else label(pd.Timestamp(record.margin_call)),
            }
        )
    return pd.DataFrame(rows).set_index("multiplier")


def path_columns(result: BacktestResult) -> dict[str, np.ndarray]:
    """Return the account's exposure and cash weight at each period's close."""
    record = result.financing
    assert record is not None
    return {
        "exposure": record.exposure.to_numpy(dtype=np.float64),
        "cash_weight": record.cash.to_numpy(dtype=np.float64),
    }


def _rate_field(key: str, en: str, it: str) -> Field:
    return s.number(key, en, it, minimum=0.0, maximum=1.0, open_maximum=True, unit="fraction")


FIELD = s.table(
    KEY,
    "Optional: a margin account. Weights may then be negative (shorts) and add up to anything; "
    "the rest is the account's cash.",
    "Facoltativo: un conto con margine. I pesi possono allora essere negativi (vendite allo "
    "scoperto) e avere qualunque somma; il resto è la liquidità del conto.",
    (
        s.text(
            "cash",
            "The cash block whose return the account's cash earns or pays, in the portfolio's "
            "currency (e.g. euro_cash).",
            "Il blocco di liquidità di cui la liquidità del conto riceve o paga il rendimento, "
            "nella valuta del portafoglio (per esempio euro_cash).",
        ),
        _rate_field(
            "credit_spread",
            "A year: positive cash earns the cash block's return less this.",
            "All'anno: la liquidità positiva rende quanto il blocco di liquidità meno questo.",
        ),
        _rate_field(
            "debit_spread",
            "A year: negative cash (a loan) pays the cash block's return plus this.",
            "All'anno: la liquidità negativa (un prestito) paga il blocco di liquidità più questo.",
        ),
        s.number(
            "initial_margin",
            "The weights' gross exposure (longs and shorts) is at most 1 / this.",
            "L'esposizione lorda dei pesi (lunghi e corti) è al massimo 1 / questo.",
            minimum=0.0,
            maximum=1.0,
            open_minimum=True,
            unit="fraction",
        ),
        s.number(
            "maintenance_margin",
            "A margin call closes everything when the equity falls below this share of the "
            "exposure; at most the initial margin.",
            "Una chiamata di margine chiude tutto quando il patrimonio scende sotto questa quota "
            "dell'esposizione; al massimo il margine iniziale.",
            minimum=0.0,
            maximum=1.0,
            open_minimum=True,
            unit="fraction",
        ),
        s.table(
            "borrow_fee",
            "The yearly fee of borrowing what is sold short: an assumption.",
            "Il costo annuo del prestito dei titoli venduti allo scoperto: un'ipotesi.",
            (
                _rate_field(
                    "rate", "A year, for every short.", "All'anno, per ogni posizione corta."
                ),
                s.mapping(
                    "by_block",
                    "Optional: a fee of its own for some blocks.",
                    "Facoltativo: un costo proprio per alcuni blocchi.",
                    FieldKind.TEXT,
                    _rate_field("fee", "A year.", "All'anno."),
                    required=False,
                ),
                s.listing(
                    "sensitivity",
                    "Optional: the multipliers of the fees shown in borrow_sensitivity; absent: "
                    "0, 1, 2 and 4.",
                    "Facoltativo: i moltiplicatori dei costi mostrati in borrow_sensitivity; se "
                    "assente: 0, 1, 2 e 4.",
                    s.number("multiplier", "A multiplier.", "Un moltiplicatore.", minimum=0.0),
                    required=False,
                ),
            ),
        ),
    ),
    required=False,
)
