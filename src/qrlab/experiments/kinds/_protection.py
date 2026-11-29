"""Protected sleeves in the Portfolio Lab's kinds (design note 17.7, step 17.7b).

A sleeve is a **derived block**: a building block held with puts or a collar rolled on it,
computed here with :mod:`qrlab.derivatives.protection` and handed to the lab as one more column
of returns, so the lab (which may not import ``derivatives``) treats it like any block. Up to
three per run, each a table of ``[parameters.protection]``:

- ``strategy``: ``put``, ``collar`` (with ``call_strike``) or ``zero_cost_collar``;
- ``volatility``: the at-the-money rule, ``constant`` (``value``), ``realised`` (``window``
  months and ``ratio``, history only) or ``assumed`` (``ratio`` times the block's annual
  volatility in the run's assumptions, future only);
- ``skew``, ``spread_points`` and ``roll_every`` (months);
- ``rate``: ``fixed`` (``value``), or ``euro_cash``: the euro cash block's return in the month
  ending at the date, as a continuous annual rate (never the month that follows).

The schema has no field that is a number or a word, so the note's ``call_strike = "zero_cost"``
is the strategy ``zero_cost_collar``, and the note's ``rate = "euro_cash"`` the table
``rate = { source = "euro_cash" }``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives.protection import (
    Sleeve,
    Strategy,
    cash_rate,
    protected_returns,
    trailing_volatility,
)
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import choice, number, text, whole
from qrlab.experiments.schema import Field, FieldKind

__all__ = [
    "CASH",
    "MAX_SLEEVES",
    "MONTHS",
    "SENSITIVITY",
    "SleeveSpec",
    "cost_rows",
    "first_date",
    "history_inputs",
    "notice",
    "parse_protection",
    "protection_field",
    "rolls_frame",
    "sensitivity_scale",
    "sleeve",
]

MAX_SLEEVES = 3
CASH = "euro_cash"
MONTHS = 12
_SHIFT = 0.2  # the ratio's shift in protection_sensitivity
_STRATEGIES = {"put": "put", "collar": "collar", "zero_cost_collar": "collar"}


@dataclass(frozen=True)
class SleeveSpec:
    """One sleeve of ``[parameters.protection]``.

    ``level`` is the volatility of the ``constant`` rule, or the ratio of ``realised`` and
    ``assumed``; ``rate`` is ``None`` for the euro cash block.
    """

    name: str
    block: str
    strategy: Strategy
    rule: str
    level: float
    window: int | None
    rate: float | None


def parse_protection(
    parameters: Mapping[str, object], *, columns: Sequence[str], rules: tuple[str, ...]
) -> tuple[SleeveSpec, ...]:
    """Read ``protection``: up to three sleeves, each on one of ``columns``."""
    if "protection" not in parameters:
        return ()
    value = parameters["protection"]
    if not isinstance(value, dict) or not value:
        raise ValidationError("protection must be a table: name = { block = ..., ... }")
    if len(value) > MAX_SLEEVES:
        raise ValidationError(f"at most {MAX_SLEEVES} protected sleeves, got {len(value)}")
    specs = []
    for name, spec in value.items():
        try:
            specs.append(_sleeve_spec(str(name), spec, columns, rules))
        except ValidationError as exc:
            raise ValidationError(f"protection.{name}: {exc}") from None
    return tuple(specs)


def _sleeve_spec(
    name: str, spec: object, columns: Sequence[str], rules: tuple[str, ...]
) -> SleeveSpec:
    if name in columns:
        raise ValidationError("a sleeve's name must differ from every block's")
    if not isinstance(spec, dict):
        raise ValidationError("must be a table")
    kind = choice(spec, "strategy", set(_STRATEGIES))
    keys = {"block", "strategy", "put_strike", "roll_every", "volatility", "skew",
            "spread_points", "rate"}  # fmt: skip
    require_keys(spec, required=keys | ({"call_strike"} if kind == "collar" else set()),
                 optional=set(), where="the sleeve")  # fmt: skip
    block = text(spec, "block")
    if block not in columns:
        raise ValidationError(f"block {block!r} is not among the blocks {list(columns)}")
    call: float | str | None = None
    if kind == "collar":
        call = number(spec, "call_strike")
    elif kind == "zero_cost_collar":
        call = "zero_cost"
    spread = number(spec, "spread_points")
    strategy = Strategy(_STRATEGIES[kind], number(spec, "put_strike"), call,
                        whole(spec, "roll_every", minimum=1), number(spec, "skew"),
                        spread / 100.0)  # fmt: skip
    rule, level, window = _volatility(spec["volatility"], rules)
    return SleeveSpec(name, block, strategy, rule, level, window, _rate(spec["rate"]))


def _volatility(value: object, rules: tuple[str, ...]) -> tuple[str, float, int | None]:
    if not isinstance(value, dict):
        raise ValidationError("volatility must be a table with a rule")
    rule = choice(value, "rule", set(rules))
    if rule == "constant":
        require_keys(value, required={"rule", "value"}, optional=set(), where="volatility")
        level = number(value, "value")
        if level <= 0:
            raise ValidationError(f"volatility.value must be above 0, got {level}")
        return rule, level, None
    window = None
    if rule == "realised":
        require_keys(value, required={"rule", "window", "ratio"}, optional=set(),
                     where="volatility")  # fmt: skip
        window = whole(value, "window", minimum=2)
    else:
        require_keys(value, required={"rule", "ratio"}, optional=set(), where="volatility")
    ratio = number(value, "ratio")
    if ratio <= 0:
        raise ValidationError(f"volatility.ratio must be above 0, got {ratio}")
    return rule, ratio, window


def _rate(value: object) -> float | None:
    if not isinstance(value, dict):
        raise ValidationError("rate must be a table with a source")
    source = choice(value, "source", {"fixed", CASH})
    if source == CASH:
        require_keys(value, required={"source"}, optional=set(), where="rate")
        return None
    require_keys(value, required={"source", "value"}, optional=set(), where="rate")
    return number(value, "value")


def history_inputs(
    spec: SleeveSpec, returns: np.ndarray, cash: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return a sleeve's rates and unscaled volatilities at the ``n + 1`` dates of its history.

    ``cash`` is the euro cash block's return in the month ending at each date (``NaN`` where
    there is none). A date the rule cannot price yet is ``NaN``.
    """
    dates = len(returns) + 1
    if spec.rule == "constant":
        vol = np.full(dates, spec.level)
    else:
        assert spec.window is not None
        vol = trailing_volatility(returns, window=spec.window, periods_per_year=MONTHS)
        vol = spec.level * vol
    if spec.rate is not None:
        rates = np.full(dates, spec.rate)
    else:
        assert cash is not None
        rates = np.full(dates, np.nan)
        known = np.isfinite(cash)
        rates[known] = cash_rate(cash[known], periods_per_year=MONTHS)
    return rates, vol


def first_date(inputs: Sequence[tuple[np.ndarray, np.ndarray]], dates: int) -> int:
    """Return the first date at which every sleeve has a rate and a volatility.

    Raises
    ------
    ValidationError
        No such date before the last one: the data end before the first roll.
    """
    ready = np.ones(dates, dtype=bool)
    for rates, vol in inputs:
        ready &= np.isfinite(rates) & np.isfinite(vol)
    found = np.nonzero(ready[:-1])[0]
    if not len(found):
        raise ValidationError(
            "the data end before the sleeves can be priced: their volatility window and rate "
            "need months before the first roll"
        )
    first = int(found[0])
    if not ready[first:].all():
        raise ValidationError("a sleeve's rate or volatility has a gap after its first roll")
    return first


def sleeve(
    spec: SleeveSpec,
    returns: np.ndarray,
    rates: np.ndarray,
    vol: np.ndarray,
    *,
    scale: float = 1.0,
    skew: bool = True,
) -> Sleeve:
    """Return the sleeve on ``returns`` with the volatility scaled and the skew kept or dropped."""
    strategy = spec.strategy if skew else replace(spec.strategy, skew=0.0)
    return protected_returns(returns, rates=rates, volatility=scale * vol, strategy=strategy,
                             periods_per_year=MONTHS)  # fmt: skip


SENSITIVITY = (
    ("base", "as stated"),
    ("ratio_down", "the volatility ratio 0.2 lower (a constant volatility counts as a ratio of 1)"),
    ("ratio_up", "the volatility ratio 0.2 higher (a constant volatility counts as a ratio of 1)"),
    ("no_skew", "no skew: every strike at the at-the-money volatility"),
)
"""The pricing changes of ``protection_sensitivity``: key and description."""


def sensitivity_scale(spec: SleeveSpec, key: str) -> float | None:
    """Return the factor on a sleeve's volatility for a change, or ``None`` if it cannot apply.

    The ratio shifted by 0.2 over the ratio; a constant rule counts as a ratio of 1. A ratio
    at or below 0.2 cannot be lowered by 0.2.
    """
    ratio = 1.0 if spec.rule == "constant" else spec.level
    if key == "ratio_down":
        return None if ratio <= _SHIFT else (ratio - _SHIFT) / ratio
    if key == "ratio_up":
        return (ratio + _SHIFT) / ratio
    return 1.0


def rolls_frame(name: str, result: Sleeve, labels: Sequence[str]) -> pd.DataFrame:
    """Return one row per roll of a sleeve along one series; ``labels`` names the dates."""
    rows = []
    for j, t in enumerate(result.roll_dates):
        rows.append({
            "sleeve": name,
            "date": labels[int(t)],
            "put_strike": float(result.put_strike[j]),
            "call_strike": float(result.call_strike[j]),
            "put_volatility": float(result.put_volatility[j]),
            "call_volatility": float(result.call_volatility[j]),
            "rate": float(result.rate[j]),
            "put_ask": float(result.put_ask[j]),
            "put_mid": float(result.put_mid[j]),
            "call_bid": float(result.call_bid[j]),
            "call_mid": float(result.call_mid[j]),
            "premium": float(result.premium[j]),
            "spread_paid": float(result.spread_paid[j]),
            "put_payoff": float(result.put_payoff[j]),
            "call_payoff": float(result.call_payoff[j]),
            "expired": bool(np.isfinite(result.put_payoff[j])),
        })  # fmt: skip
    return pd.DataFrame(rows)


def cost_rows(name: str, result: Sleeve, roll_every: int) -> dict[str, float]:
    """Return a sleeve's cost a year, as shares of its value: premiums, payoffs and spread."""
    a_year = MONTHS / roll_every
    expired = np.isfinite(result.put_payoff)
    payoff = result.put_payoff - np.nan_to_num(result.call_payoff)
    return {
        f"{name}_premiums_a_year": float(np.mean(result.premium)) * a_year,
        f"{name}_payoffs_a_year": float(np.mean(payoff[expired])) * a_year
        if expired.any()
        else math.nan,
        f"{name}_spread_a_year": float(np.mean(result.spread_paid)) * a_year,
        f"{name}_share_paid_off": float(np.mean(result.put_payoff[expired] > 0))
        if expired.any()
        else math.nan,
    }


def notice(*, history: bool) -> str:
    """Return the notice of a run with protection."""
    moves = (
        "as protection_sensitivity shows"
        if history
        else "so state it as an assumption and change it to see how far the answer moves"
    )
    return (
        "A protected sleeve holds a hypothetical option on the block's total-return value: "
        "listed index options are on price indices, and a block converted to another currency "
        "has no listed option. Its premiums come from a stated pricing rule, not from quotes, "
        f"and the result moves with that rule, {moves}."
    )


def _common(rules: tuple[str, ...]) -> tuple[Field, ...]:
    variants: dict[str, tuple[Field, ...]] = {
        "constant": (
            s.number(
                "value",
                "The at-the-money volatility, a year.",
                "La volatilità at-the-money, annua.",
                minimum=0.0,
                open_minimum=True,
                unit="fraction",
            ),
        ),
        "realised": (
            s.integer(
                "window",
                "Months of the block's trailing realised volatility.",
                "Mesi della volatilità realizzata passata del blocco.",
                minimum=2,
                unit="months",
            ),
            s.number(
                "ratio",
                "The ratio times the realised volatility (above 1: options "
                "priced above what followed).",
                "Il rapporto per la volatilità realizzata "
                "(sopra 1: opzioni prezzate sopra quella che è seguita).",
                minimum=0.0,
                open_minimum=True,
            ),
        ),
        "assumed": (
            s.number(
                "ratio",
                "The ratio times the block's assumed annual volatility.",
                "Il rapporto per la volatilità annua ipotizzata del blocco.",
                minimum=0.0,
                open_minimum=True,
            ),
        ),
    }
    return (
        s.text("block", "The block the sleeve holds.", "Il blocco che la sleeve detiene."),
        s.number(
            "put_strike",
            "The put's strike, a share of the value at the roll.",
            "Lo strike della put, una quota del valore al rinnovo.",
            minimum=0.0,
            open_minimum=True,
            unit="fraction",
        ),
        s.integer(
            "roll_every",
            "Months between rolls, also the options' term.",
            "Mesi tra i rinnovi, anche la scadenza delle opzioni.",
            minimum=1,
            unit="months",
        ),
        s.variant(
            "volatility",
            "The at-the-money volatility's rule.",
            "La regola della volatilità at-the-money.",
            "rule",
            {rule: variants[rule] for rule in rules},
        ),
        s.number(
            "skew",
            "The smile's slope: sigma(K) = sigma_atm - skew ln(K/F).",
            "La pendenza dello smile: sigma(K) = sigma_atm - skew ln(K/F).",
            minimum=0.0,
        ),
        s.number(
            "spread_points",
            "The bid-ask width in volatility points.",
            "L'ampiezza denaro-lettera in punti di volatilità.",
            minimum=0.0,
            unit="volatility points",
        ),
        s.variant(
            "rate",
            "The options' rate: fixed, or the euro cash block's last month.",
            "Il tasso delle opzioni: fisso, o l'ultimo mese della liquidità in euro.",
            "source",
            {
                "fixed": (
                    s.number(
                        "value",
                        "A continuous annual rate.",
                        "Un tasso annuo continuo.",
                        unit="fraction",
                    ),
                ),
                CASH: (),
            },
        ),
    )


def protection_field(rules: tuple[str, ...]) -> Field:
    """Return the schema of ``protection`` with the volatility rules a kind allows."""
    common = _common(rules)
    call = s.number(
        "call_strike",
        "The call's strike, a share at least the put's.",
        "Lo strike della call, una quota almeno pari a quella della put.",
        minimum=0.0,
        open_minimum=True,
        unit="fraction",
    )
    return s.mapping(
        "protection",
        "Optional: up to three protected sleeves by name, each a block with puts or a collar "
        "rolled on it; weights and candidates may hold them like blocks.",
        "Facoltativo: fino a tre sleeve protette per nome, ognuna un blocco con put o un collar "
        "rinnovati; pesi e candidati le possono detenere come blocchi.",
        FieldKind.TEXT,
        s.variant(
            "sleeve",
            "A protected sleeve, by strategy.",
            "Una sleeve protetta, per strategia.",
            "strategy",
            {"put": common, "collar": (*common, call), "zero_cost_collar": common},
        ),
        required=False,
    )
