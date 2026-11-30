"""Positions in ``option_pricing``: the run's contracts combined (design note 17.7c).

``[parameters.position]`` holds a quantity of the underlying and ``legs``, each a contract of
the run with its quantity (bought when positive, sold when negative). Every leg is a European
call or put on the same expiry, valued by the closed forms of Black-Scholes or Black-76. The
run then writes two more tables:

- ``position``: per spot (the profiles' spots and every strike), the position's value today,
  its payoff and profit at expiry, and its delta, gamma, vega and theta;
- ``position_summary``: at the run's spot, the cost and the Greeks; at expiry, the largest
  gain and loss and the break-evens, exact (:func:`qrlab.derivatives.expiry_profile`).

Profit is at face value: the payoff less the cost today, not carried at the rate, without the
underlying's dividends. Two checks join the run's checks: the position against its legs'
profiles, and, for a call bought and a put sold in equal number at one strike, the synthetic
forward (worth the forward gap, with gamma and vega zero).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    ExerciseStyle,
    ExpiryProfile,
    Leg,
    Market,
    OptionContract,
    OptionType,
    OptionValue,
    expiry_profile,
    payoff_at_expiry,
)
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import number
from qrlab.experiments.schema import Field, FieldKind

__all__ = [
    "FIELD",
    "NOTICE",
    "TOLERANCE",
    "Position",
    "check_rows",
    "parse_position",
    "position_spots",
    "position_tables",
    "summary_frame",
]

TOLERANCE = 1e-12
"""Relative tolerance of the position's checks: the same numbers summed by two routes."""

NOTICE = (
    "The position sums its legs and the underlying; its profit at expiry is at face value, the "
    "payoff less the cost today, not carried at the rate and without the underlying's dividends."
)

_FACE_VALUE = "at face value: the payoff at expiry less the cost today"

Valuer = Callable[[OptionContract, Market], OptionValue]
"""Value a contract in a market (the run's model)."""


@dataclass(frozen=True)
class Position:
    """The underlying's quantity and the legs, by contract name, in the config's order."""

    underlying: float
    legs: tuple[tuple[str, float], ...]


def parse_position(
    parameters: Mapping[str, object],
    contracts: Mapping[str, OptionContract],
    *,
    closed_form: bool,
    futures: bool,
) -> Position | None:
    """Read ``position``; ``closed_form`` says whether the run is valued by the closed forms."""
    if "position" not in parameters:
        return None
    value = parameters["position"]
    if not isinstance(value, dict):
        raise ValidationError("position must be a table with underlying and legs")
    require_keys(value, required={"underlying", "legs"}, optional=set(), where="position")
    if not closed_form:
        raise ValidationError(
            "a position is valued by the closed forms of black_scholes and black76 only; leave "
            "out method and the heston model"
        )
    underlying = number(value, "underlying")  # refuses inf and nan
    if futures and underlying != 0.0:
        raise ValidationError(
            "with black76 the underlying is a futures price, which a position cannot hold: "
            "set position.underlying = 0 and hold options only"
        )
    legs = value["legs"]
    if not isinstance(legs, dict) or not legs:
        raise ValidationError("position.legs must hold at least one leg: contract = quantity")
    out = []
    expiries = set()
    for name in legs:
        if name not in contracts:
            raise ValidationError(f"position.legs: {name!r} is not a contract of the run")
        contract = contracts[name]
        if (
            contract.style is not ExerciseStyle.EUROPEAN
            or contract.payoff is not None
            or contract.barrier is not None
        ):
            raise ValidationError(f"position.legs: {name} must be a European call or put")
        quantity = number(legs, name)
        if not math.isfinite(quantity) or quantity == 0.0:
            raise ValidationError(f"position.legs: {name} needs a non-zero quantity")
        expiries.add(contract.expiry)
        out.append((str(name), quantity))
    if len(expiries) > 1:
        raise ValidationError(
            "position.legs must share the same expiry: a payoff at expiry needs one"
        )
    return Position(underlying, tuple(out))


def _legs(position: Position, contracts: Mapping[str, OptionContract]) -> list[Leg]:
    return [Leg(contracts[n].option_type, contracts[n].strike, q) for n, q in position.legs]


def position_spots(grid: np.ndarray, legs: list[Leg]) -> np.ndarray:
    """Return the profiles' spots and every strike, sorted, each once."""
    return np.unique(np.concatenate([grid, [leg.strike for leg in legs]]))


def _measures(
    position: Position,
    contracts: Mapping[str, OptionContract],
    market: Market,
    value: Valuer,
) -> dict[str, float]:
    """Return the position's value and Greeks in ``market``."""
    out = {
        "value": position.underlying * market.spot,
        "delta": position.underlying,
        "gamma": 0.0,
        "vega": 0.0,
        "theta": 0.0,
        "theta_per_day": 0.0,
    }
    for name, quantity in position.legs:
        leg = value(contracts[name], market)
        out["value"] += quantity * leg.price
        out["delta"] += quantity * leg.delta
        out["gamma"] += quantity * leg.gamma
        out["vega"] += quantity * leg.vega
        out["theta"] += quantity * leg.theta
        out["theta_per_day"] += quantity * leg.theta_per_day
    return out


def position_tables(
    position: Position,
    contracts: Mapping[str, OptionContract],
    market: Market,
    value: Valuer,
    grid: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the ``position`` and ``position_summary`` tables."""
    legs = _legs(position, contracts)
    spots = position_spots(grid, legs)
    now = _measures(position, contracts, market, value)
    cost = now["value"]
    payoff = payoff_at_expiry(legs, position.underlying, spots)
    rows = []
    for spot, paid in zip(spots, payoff, strict=True):
        at = _measures(position, contracts, replace(market, spot=float(spot)), value)
        rows.append({
            "spot": float(spot), "value": at["value"], "payoff_at_expiry": float(paid),
            "profit_at_expiry": float(paid) - cost, "delta": at["delta"], "gamma": at["gamma"],
            "vega": at["vega"], "theta": at["theta"],
        })  # fmt: skip
    table = pd.DataFrame(rows).set_index("spot")
    return table, summary_frame(now, expiry_profile(legs, position.underlying, cost))


def summary_frame(now: Mapping[str, float], profile: ExpiryProfile) -> pd.DataFrame:
    """Return ``position_summary``: the measures at the spot, then the profile at expiry."""
    rows: list[tuple[str, float, str]] = [
        ("cost", now["value"], "the position's value today, at the run's spot"),
        ("delta", now["delta"], "at the run's spot"),
        ("gamma", now["gamma"], "at the run's spot"),
        ("vega", now["vega"], "per 1.00 of volatility, at the run's spot"),
        ("theta", now["theta"], "per year, at the run's spot"),
        ("theta_per_day", now["theta_per_day"], "per calendar day of the day count"),
        _bound("max_gain", profile.max_gain, "the gain is unbounded: the payoff rises without "
               "limit beyond the last strike"),
        _bound("max_loss", profile.max_loss, "the loss is unbounded: the payoff falls without "
               "limit beyond the last strike"),
    ]  # fmt: skip
    for number_, root in enumerate(profile.break_evens, start=1):
        note = f"the profit is zero here, {_FACE_VALUE}"
        for a, b in profile.zero_pieces:
            if root in (a, b):
                end = "on" if math.isinf(b) else f"to {b:g}"
                note = f"the profit is zero from {a:g} {end}, {_FACE_VALUE}"
        rows.append((f"break_even_{number_}", root, note))
    frame = pd.DataFrame(rows, columns=["measure", "value", "note"]).set_index("measure")
    return frame


def _bound(measure: str, value: float | None, unbounded: str) -> tuple[str, float, str]:
    if value is None:
        return measure, math.nan, unbounded
    return measure, value, f"over every price at expiry, {_FACE_VALUE}"


def check_rows(
    position: Position,
    contracts: Mapping[str, OptionContract],
    table: pd.DataFrame,
    profiles: pd.DataFrame,
    forward_gap: Callable[[OptionContract], float],
    values: Mapping[str, OptionValue],
    row: Callable[..., dict[str, object]],
) -> list[dict[str, object]]:
    """Return the position's checks: against its legs' profiles, and the synthetic forward.

    ``row(check, contract, ours, other, scale)`` builds a check row with the run's rule;
    ``forward_gap`` gives c - p by parity for a call's strike and expiry.
    """
    out = []
    grid = profiles.index.unique()
    for column in ("value", "delta", "gamma", "vega"):
        total = np.zeros(len(grid))
        for name, quantity in position.legs:
            own = profiles[profiles["contract"] == name]
            total += quantity * own.loc[grid, column].to_numpy(dtype=np.float64)
        if column == "value":
            total += position.underlying * grid.to_numpy(dtype=np.float64)
        elif column == "delta":
            total += position.underlying
        ours = table.loc[grid, column].to_numpy(dtype=np.float64)
        worst = int(np.argmax(np.abs(ours - total)))
        scale = max(float(np.max(np.abs(total))), 1.0)
        out.append(row("position", f"{column} over the profiles' spots", float(ours[worst]),
                       float(total[worst]), scale))  # fmt: skip
    out += _forward_rows(position, contracts, forward_gap, values, row)
    return out


def _forward_rows(
    position: Position,
    contracts: Mapping[str, OptionContract],
    forward_gap: Callable[[OptionContract], float],
    values: Mapping[str, OptionValue],
    row: Callable[..., dict[str, object]],
) -> list[dict[str, object]]:
    """Return the identity rows of each call and put held in opposite, equal numbers."""
    out = []
    for call, a in position.legs:
        if contracts[call].option_type is not OptionType.CALL:
            continue
        for put, b in position.legs:
            same = contracts[put].strike == contracts[call].strike
            if contracts[put].option_type is not OptionType.PUT or not same or b != -a:
                continue
            pair = f"{call} - {put}"
            c, p = values[call], values[put]
            strike = contracts[call].strike
            out.append(row("forward", f"value of {pair}", a * (c.price - p.price),
                           a * forward_gap(contracts[call]), abs(a) * strike))  # fmt: skip
            out.append(row("forward", f"gamma of {pair}", a * (c.gamma - p.gamma), 0.0,
                           abs(a) * c.gamma))  # fmt: skip
            out.append(row("forward", f"vega of {pair}", a * (c.vega - p.vega), 0.0,
                           abs(a) * c.vega))  # fmt: skip
    return out


FIELD: Field = s.table(
    "position",
    "Optional: the run's contracts combined: units of the underlying and a quantity per "
    "contract (above 0 bought, below 0 sold), one expiry, closed forms only.",
    "Facoltativo: i contratti della run combinati: unità del sottostante e una quantità per "
    "contratto (sopra 0 comprato, sotto 0 venduto), una scadenza, solo formule chiuse.",
    (
        s.number(
            "underlying",
            "Units of the underlying held; 0 for none (always 0 with black76).",
            "Unità del sottostante detenute; 0 per nessuna (sempre 0 con black76).",
            unit="units",
        ),
        s.mapping(
            "legs",
            "Contract name -> quantity.",
            "Nome del contratto -> quantità.",
            FieldKind.TEXT,
            s.number("quantity", "The quantity held.", "La quantità detenuta.", unit="units"),
        ),
    ),
    required=False,
)
"""The schema's ``position`` table."""
