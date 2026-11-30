"""The options explorer's strategies, as ordinary configs (design note 17.7c).

The *Options* screen's explorer lets the owner pick a strategy and move its inputs. Each
strategy here is a **preset**: its legs (type, strike as a whole percentage of the spot, and
quantity) and the units of the underlying it holds. :func:`strategy_config` turns a preset and
the inputs into an ``option_pricing`` config with a ``[parameters.position]`` table, which the
runner runs like any other, so what the explorer draws and what a kept analysis records come
from the same config.

The dates are only a clock: the valuation date is fixed (:data:`VALUATION_DATE`) and the
expiry is that date plus the days left, under ACT/365F, so the time is exactly days / 365.
Values are Black-Scholes-Merton's closed forms on a spot with a continuous dividend yield.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import tomli_w

from qrlab.core.errors import ValidationError
from qrlab.experiments.labels import Unit

__all__ = [
    "GREEKS",
    "MEASURES",
    "PRESETS",
    "VALUATION_DATE",
    "Preset",
    "PresetLeg",
    "default_strikes",
    "measure_label",
    "strategy_config",
    "strategy_text",
]

VALUATION_DATE = date(2026, 1, 1)
"""The explorer's valuation date: the clock's zero, not a market date."""

_UNDERLYING = "An underlying (explorer)"


@dataclass(frozen=True)
class PresetLeg:
    """One option of a preset: ``call`` or ``put``, its strike in % of the spot, its quantity."""

    option_type: str
    percent: int
    quantity: float


@dataclass(frozen=True)
class Preset:
    """A strategy: its name in English and Italian, its legs and the underlying it holds."""

    en: str
    it: str
    legs: tuple[PresetLeg, ...]
    underlying: float = 0.0


def _leg(option_type: str, percent: int, quantity: float = 1.0) -> PresetLeg:
    return PresetLeg(option_type, percent, quantity)


PRESETS: Mapping[str, Preset] = {
    "long_call": Preset("Long call", "Call comprata", (_leg("call", 100),)),
    "long_put": Preset("Long put", "Put comprata", (_leg("put", 100),)),
    "covered_call": Preset("Covered call", "Covered call", (_leg("call", 110, -1.0),), 1.0),
    "protective_put": Preset("Protective put", "Put protettiva", (_leg("put", 90),), 1.0),
    "collar": Preset("Collar", "Collar", (_leg("put", 90), _leg("call", 110, -1.0)), 1.0),
    "bull_call_spread": Preset("Bull call spread", "Bull call spread",
                               (_leg("call", 95), _leg("call", 105, -1.0))),
    "bear_put_spread": Preset("Bear put spread", "Bear put spread",
                              (_leg("put", 105), _leg("put", 95, -1.0))),
    "long_straddle": Preset("Long straddle", "Straddle comprato",
                            (_leg("call", 100), _leg("put", 100))),
    "long_strangle": Preset("Long strangle", "Strangle comprato",
                            (_leg("put", 90), _leg("call", 110))),
    "long_butterfly": Preset("Long butterfly", "Butterfly comprata",
                             (_leg("call", 90), _leg("call", 100, -2.0), _leg("call", 110))),
}  # fmt: skip
"""The explorer's strategies, in the order the screen lists them."""


GREEKS = ("delta", "gamma", "vega", "theta")
"""The Greeks the explorer draws across the spot, one at a time."""

MEASURES: Mapping[str, tuple[str, str, Unit]] = {
    "cost": ("Cost today", "Costo oggi", Unit.MONEY),
    "delta": ("Delta", "Delta", Unit.NUMBER),
    "gamma": ("Gamma", "Gamma", Unit.NUMBER),
    "vega": ("Vega (per 1.00 of volatility)", "Vega (per 1,00 di volatilità)", Unit.MONEY),
    "theta": ("Theta, a year", "Theta, annuo", Unit.MONEY),
    "theta_per_day": ("Theta, a day", "Theta, al giorno", Unit.MONEY),
    "max_gain": ("Largest gain at expiry", "Guadagno massimo a scadenza", Unit.MONEY),
    "max_loss": ("Largest loss at expiry", "Perdita massima a scadenza", Unit.MONEY),
}
"""The rows of ``position_summary``: their words and units; break-evens are numbered."""


def measure_label(measure: str, language: str) -> tuple[str, Unit]:
    """Return a ``position_summary`` row's words in ``language`` and its unit."""
    if measure.startswith("break_even_"):
        number = measure.removeprefix("break_even_")
        words = f"Pareggio {number}" if language == "it" else f"Break-even {number}"
        return words, Unit.MONEY
    en, it, unit = MEASURES[measure]
    return (it if language == "it" else en), unit


def _preset(name: str) -> Preset:
    if name not in PRESETS:
        raise ValidationError(f"unknown strategy {name!r}; choose from {list(PRESETS)}")
    return PRESETS[name]


def _positive(value: float, what: str) -> float:
    if not (math.isfinite(value) and value > 0.0):
        raise ValidationError(f"the {what} must be above 0 and finite, got {value}")
    return float(value)


def _finite(value: float, what: str) -> float:
    if not math.isfinite(value):
        raise ValidationError(f"the {what} must be a finite number, got {value}")
    return float(value)


def default_strikes(preset: str, spot: float) -> tuple[float, ...]:
    """Return a preset's strikes for ``spot``: its percentages of the spot, in leg order."""
    spot = _positive(spot, "spot")
    return tuple(spot * leg.percent / 100.0 for leg in _preset(preset).legs)


def strategy_config(
    preset: str,
    *,
    spot: float,
    volatility: float,
    rate: float,
    dividend_yield: float,
    days: int,
    output: str,
    strikes: Sequence[float] | None = None,
    sell: bool = False,
) -> dict[str, object]:
    """Return the ``option_pricing`` config of a strategy, as tables.

    Parameters
    ----------
    preset
        A key of :data:`PRESETS`.
    spot, volatility, rate, dividend_yield
        The spot, the volatility a year, the continuously compounded rate and dividend yield.
    days
        Calendar days to expiry, at least 1.
    output
        The config's output directory, written as given.
    strikes
        One strike per leg, in the preset's order; the preset's percentages of the spot when
        ``None``.
    sell
        Sell the strategy: every quantity, the underlying's too, changes sign.

    Returns
    -------
    dict
        ``[experiment]``, ``[inputs]``, ``[parameters]`` and ``[output]``, ready for
        :func:`strategy_text`.
    """
    chosen = _preset(preset)
    spot = _positive(spot, "spot")
    volatility = _positive(volatility, "volatility")
    rate = _finite(rate, "rate")
    dividend_yield = _finite(dividend_yield, "dividend yield")
    if type(days) is not int or days < 1:
        raise ValidationError(
            f"the days to expiry must be a whole number of at least 1, got {days}"
        )
    given = default_strikes(preset, spot) if strikes is None else tuple(strikes)
    if len(given) != len(chosen.legs):
        raise ValidationError(
            f"{preset} needs {len(chosen.legs)} strikes, one per leg, got {len(given)}"
        )
    expiry = VALUATION_DATE + timedelta(days=days)
    sign = -1.0 if sell else 1.0
    contracts: list[dict[str, object]] = []
    legs: dict[str, float] = {}
    for number, (leg, strike) in enumerate(zip(chosen.legs, given, strict=True), start=1):
        name = f"{leg.option_type}_{number}"
        value = _positive(float(strike), "strike")
        contracts.append({"name": name, "type": leg.option_type, "strike": value,
                          "expiry": expiry})  # fmt: skip
        legs[name] = sign * leg.quantity
    parameters: dict[str, object] = {
        "model": "black_scholes",
        "underlying": _UNDERLYING,
        "currency": "EUR",
        "valuation_date": VALUATION_DATE,
        "spot": spot,
        "volatility": volatility,
        "day_count": "ACT/365F",
        "rates": {"type": "flat", "rate": rate},
    }
    if dividend_yield != 0.0:
        parameters["dividends"] = {"type": "yield", "rate": dividend_yield}
    parameters["contracts"] = contracts
    parameters["position"] = {"underlying": sign * chosen.underlying + 0.0, "legs": legs}
    return {
        "experiment": {
            "name": f"explorer-{preset.replace('_', '-')}",
            "kind": "option_pricing",
            "hypothesis": "descriptive",
        },
        "inputs": {},
        "parameters": parameters,
        "output": {"directory": output},
    }


def strategy_text(config: Mapping[str, object]) -> str:
    """Return a strategy's config as TOML text."""
    return tomli_w.dumps(dict(config))
