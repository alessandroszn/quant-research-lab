"""Starting values for new analyses, chosen once in the app's settings (design note 22.10d).

A starting value replaces a key of a new analysis's ``[parameters]`` **only where the example it
is copied from already has that key**; it never adds one. The keys are listed here by hand, per
kind, so that a value lands only where it means the same thing: the currency of an option is
its underlying's, so the option kinds are not listed. :func:`apply_starting_values` returns the
new parameters and every change, so that the app can show what it set (it is never applied in
silence) and the owner can put each value back.

The result still goes through the kind's schema and reader before it is written: a currency
that the chosen blocks are not published in, for instance, is refused there.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from qrlab.core.errors import ValidationError

__all__ = [
    "KEYS",
    "STARTING_VALUES",
    "Change",
    "apply_starting_values",
    "check_starting_values",
    "starting_name",
    "turned_on",
]

STARTING_VALUES = (
    "currency",
    "capital_gains_tax",
    "proportional_cost",
    "initial_value",
    "window_start",
    "window_end",
)
"""The starting values, in the order the settings page shows them."""

_Paths = tuple[tuple[str, ...], ...]

KEYS: Mapping[str, Mapping[str, _Paths]] = {
    "currency": dict.fromkeys(
        (
            "asset_history",
            "backtest",
            "backtest_lab",
            "construction_lab",
            "economy",
            "future_lab",
            "history_lab",
            "model_check",
            "scenario_analysis",
            "shock_lab",
        ),
        (("currency",),),
    )
    | {"projection": (("plan", "currency"),)},
    "capital_gains_tax": {
        "backtest": (("capital_gains_tax",),),
        "backtest_lab": (("capital_gains_tax",),),
        "history_lab": (("capital_gains_tax",),),
        "future_lab": (("plan", "capital_gains_tax"),),
        "projection": (("plan", "capital_gains_tax"),),
    },
    "proportional_cost": {
        "backtest": (("costs", "proportional"),),
        "backtest_lab": (("costs", "proportional"),),
        "history_lab": (("costs", "proportional"),),
    },
    "initial_value": {
        "backtest": (("initial_value",),),
        "backtest_lab": (("initial_value",),),
        "history_lab": (("initial_value",),),
        "study_rebalancing": (("initial_value",),),
        "future_lab": (("plan", "initial_wealth"),),
        "projection": (("plan", "initial_wealth"),),
        "scenario_analysis": (("value",),),
        "shock_lab": (("value",),),
    },
    "window_start": {
        "asset_history": (("start",),),
        "backtest_lab": (("start",),),
        "explain_lab": (("start",),),
        "history_lab": (("start",),),
        "construction_lab": (("window_start",),),
        "future_lab": (("assumptions", "window_start"),),
        "shock_lab": (("history", "window_start"),),
    },
    "window_end": {
        "asset_history": (("end",),),
        "backtest_lab": (("end",),),
        "explain_lab": (("end",),),
        "history_lab": (("end",),),
        "construction_lab": (("window_end",),),
        "future_lab": (("assumptions", "window_end"),),
        "shock_lab": (("history", "window_end"),),
    },
}
"""Per starting value and kind, the keys it fills (a path through nested tables)."""

_QUESTIONS: Mapping[str, Mapping[tuple[str, ...], object]] = {
    "factors": {
        ("parameters", "factors"): {
            "region": "developed",
            "shares": ["market", "size", "value", "profitability", "investment", "momentum"],
            "hac_lags": 6,
        },
    },
    "difference": {
        ("parameters", "difference"): {"block_length": 6, "hac_lags": 6, "resamples": 4999},
        ("experiment", "seed"): 1,
    },
}

TURNED_ON: Mapping[tuple[str, tuple[str, ...]], Mapping[tuple[str, ...], object]] = {
    (kind, ("parameters", question)): written
    for kind in ("explain_lab", "explain_portfolio")
    for question, written in _QUESTIONS.items()
}
"""An optional part a form turns on -> what it starts from: the examples' own numbers, written
where the user sees and can change them (design note 22.19). Other parts start empty."""

_NAMES = {
    "currency": ("Currency", "Valuta"),
    "capital_gains_tax": ("Tax on gains", "Tassa sulle plusvalenze"),
    "proportional_cost": ("Cost per trade", "Costo per operazione"),
    "initial_value": ("Starting sum", "Somma iniziale"),
    "window_start": ("History from", "Storia dal"),
    "window_end": ("History to", "Storia al"),
}
_CURRENCY = re.compile(r"[A-Z]{3}")


@dataclass(frozen=True)
class Change:
    """One key a starting value changed: which value, where, from what, to what."""

    value: str
    path: tuple[str, ...]
    old: object
    new: object


def turned_on(kind: str, path: tuple[str, ...]) -> dict[tuple[str, ...], object]:
    """Return the settings a form writes when it turns the part at ``path`` on; often none."""
    return copy.deepcopy(dict(TURNED_ON.get((kind, path), {})))


def starting_name(value: str, language: str) -> str:
    """Return a starting value's name in ``en`` or ``it``."""
    en, it = _NAMES[value]
    return it if language == "it" else en


def check_starting_values(values: Mapping[str, object]) -> None:
    """Refuse an unknown name, or a value of the wrong type or range (``ValidationError``)."""
    unknown = sorted(set(values) - set(STARTING_VALUES))
    if unknown:
        raise ValidationError(f"unknown starting value {unknown[0]!r}")
    for name, value in values.items():
        if name == "currency":
            if not (isinstance(value, str) and _CURRENCY.fullmatch(value)):
                raise ValidationError(f"currency must be three capital letters, got {value!r}")
        elif name in ("capital_gains_tax", "proportional_cost"):
            if not (_real(value) and 0.0 <= float(value) < 1.0):  # type: ignore[arg-type]
                raise ValidationError(f"{name} must be between 0 and 1, got {value!r}")
        elif name == "initial_value":
            if not (_real(value) and float(value) > 0.0):  # type: ignore[arg-type]
                raise ValidationError(f"initial_value must be above zero, got {value!r}")
        elif not isinstance(value, date):
            raise ValidationError(f"{name} must be a date, got {value!r}")
    start, end = values.get("window_start"), values.get("window_end")
    if isinstance(start, date) and isinstance(end, date) and start > end:
        raise ValidationError("window_start must not be after window_end")


def _real(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def apply_starting_values(
    kind: str, parameters: Mapping[str, Any], values: Mapping[str, object]
) -> tuple[dict[str, Any], tuple[Change, ...]]:
    """Return ``parameters`` with the starting values in the keys they already have.

    Parameters
    ----------
    kind
        The kind of the new analysis.
    parameters
        The ``[parameters]`` table it is copied from; not changed.
    values
        Starting values by name (:data:`STARTING_VALUES`); a name left out changes nothing.

    Returns
    -------
    tuple
        The new parameters and the changes, in the order of :data:`STARTING_VALUES` and of
        the keys. A value equal to the example's is no change.

    Raises
    ------
    ValidationError
        For an unknown name or a value of the wrong type or range.
    """
    check_starting_values(values)
    out = copy.deepcopy(dict(parameters))
    changes = []
    for name in STARTING_VALUES:
        if name not in values:
            continue
        new = values[name]
        for path in KEYS[name].get(kind, ()):
            holder: Any = out
            for key in path[:-1]:
                holder = holder.get(key) if isinstance(holder, dict) else None
            if not isinstance(holder, dict) or path[-1] not in holder:
                continue
            old = holder[path[-1]]
            if old == new:
                continue
            holder[path[-1]] = new
            changes.append(Change(name, path, old, new))
    return out, tuple(changes)
