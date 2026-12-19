"""The market an option is valued in, as the option kinds' configs write it (17.1b, 22.10c).

``rates`` and ``dividends`` mean the same thing in ``option_pricing`` and ``options_lab``: one
reader and one description for both.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from qrlab.core.errors import ValidationError
from qrlab.derivatives import CashDividends, DayCount, DividendYield, FlatRate, ZeroCurve
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import choice, day, number

__all__ = ["DAY_COUNTS", "DIVIDENDS", "RATES", "day_count", "parse_dividends", "parse_rates"]

DAY_COUNTS = {d.value: d for d in DayCount}
"""The day counts a config can name."""


def day_count(parameters: Mapping[str, object]) -> DayCount:
    """Read ``day_count``."""
    return DAY_COUNTS[choice(parameters, "day_count", set(DAY_COUNTS))]


def parse_rates(value: object) -> FlatRate | ZeroCurve:
    """Read ``rates``: one flat rate, or a curve typed by maturity."""
    if not isinstance(value, dict):
        raise ValidationError("rates must be a table with a type")
    kind = choice(value, "type", {"flat", "curve"})
    if kind == "flat":
        require_keys(value, required={"type", "rate"}, optional=set(), where="rates")
        return FlatRate(number(value, "rate"))
    require_keys(
        value,
        required={"type", "maturities", "rates", "below_first"},
        optional=set(),
        where="rates",
    )
    maturities, rates = value["maturities"], value["rates"]
    if not all(
        isinstance(v, list) and all(type(x) in (int, float) for x in v) for v in (maturities, rates)
    ):
        raise ValidationError("rates: maturities and rates must be lists of numbers")
    assert isinstance(maturities, list)
    assert isinstance(rates, list)
    below: Literal["refuse", "flat"] = (
        "flat" if choice(value, "below_first", {"refuse", "flat"}) == "flat" else "refuse"
    )
    return ZeroCurve(
        tuple(float(m) for m in maturities), tuple(float(r) for r in rates), below_first=below
    )


def parse_dividends(parameters: Mapping[str, object]) -> DividendYield | CashDividends | None:
    """Read the optional ``dividends``: a continuous yield, or cash amounts on dates."""
    if "dividends" not in parameters:
        return None
    value = parameters["dividends"]
    if not isinstance(value, dict):
        raise ValidationError("dividends must be a table with a type")
    kind = choice(value, "type", {"yield", "cash"})
    if kind == "yield":
        require_keys(value, required={"type", "rate"}, optional=set(), where="dividends")
        return DividendYield(number(value, "rate"))
    require_keys(value, required={"type", "payments"}, optional=set(), where="dividends")
    payments = value["payments"]
    if not isinstance(payments, list) or not all(isinstance(p, dict) for p in payments):
        raise ValidationError("dividends: payments must be a list of tables {date, amount}")
    out = []
    for payment in payments:
        require_keys(payment, required={"date", "amount"}, optional=set(), where="a payment")
        out.append((day(payment, "date"), number(payment, "amount")))
    return CashDividends(tuple(out))


_RATE = s.number(
    "rate",
    "The continuously compounded rate a year.",
    "Il tasso a capitalizzazione continua all'anno.",
    unit="fraction",
)
RATES = s.variant(
    "rates",
    "The zero rates: one flat rate, or a curve typed by maturity.",
    "I tassi zero: un tasso unico, o una curva per scadenza.",
    "type",
    {
        "flat": (_RATE,),
        "curve": (
            s.listing(
                "maturities",
                "Maturities in years, increasing.",
                "Scadenze in anni, crescenti.",
                s.number("years", "A maturity.", "Una scadenza.", unit="years"),
            ),
            s.listing(
                "rates",
                "One continuously compounded zero rate per maturity.",
                "Un tasso zero a capitalizzazione continua per scadenza.",
                s.number("rate", "A zero rate.", "Un tasso zero.", unit="fraction"),
            ),
            s.choice(
                "below_first",
                "Below the first maturity: refuse, or hold the first rate flat.",
                "Sotto la prima scadenza: rifiuta, o usa il primo tasso costante.",
                ("flat", "refuse"),
            ),
        ),
    },
)
"""The zero rates."""

DIVIDENDS = s.variant(
    "dividends",
    "Optional: a continuous yield, or cash amounts on dates (escrowed).",
    "Facoltativo: un rendimento continuo, o importi in date (modello escrowed).",
    "type",
    {
        "yield": (_RATE,),
        "cash": (
            s.records(
                "payments",
                "One dividend per date.",
                "Un dividendo per data.",
                (
                    s.day("date", "The payment date.", "La data di pagamento."),
                    s.number(
                        "amount",
                        "The amount.",
                        "L'importo.",
                        minimum=0.0,
                        unit="currency units",
                    ),
                ),
            ),
        ),
    },
    required=False,
)
"""The underlying's dividends, if any."""
