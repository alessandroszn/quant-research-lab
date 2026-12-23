"""The Basel zones and the ES tests of a VaR backtest (design notes 19.1 and 20.4).

Shared by ``risk_report`` and ``portfolio_report``: the optional ``expected_shortfall`` table,
its schema, and the frames ``traffic_light`` and ``es_backtest``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from qrlab.experiments.kinds import _fields as f
from qrlab.experiments.kinds._params import table, whole
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.risk.es_backtest import MIN_DRAWS, EsBacktest, es_backtest
from qrlab.risk.var_backtest import BASEL_CONFIDENCE, TrafficLight, traffic_light

__all__ = [
    "ES_FIELD",
    "MIN_TAIL",
    "ZONE_DAYS",
    "EsTests",
    "basel_zones",
    "es_frame",
    "parse_es_tests",
    "run_es_tests",
    "short_tail",
    "tail_count",
    "without_z1_pvalue",
    "zone_frame",
]

ZONE_DAYS = 250
"""Basel's backtest looks at the latest 250 days: they get a zone of their own."""

MIN_TAIL = 10
"""Fewer returns in a historical tail than this leave Z1 without a p-value (design note 20.4)."""

ES_FIELD = f.table(
    "expected_shortfall",
    "Also test the expected shortfall of the same forecasts, with Acerbi and "
    "Székely's Z1 and Z2 (optional).",
    "Verifica anche l'expected shortfall delle stesse previsioni, con Z1 e Z2 "
    "di Acerbi e Székely (facoltativa).",
    (
        f.integer(
            "draws",
            "Simulated histories behind each p-value (at least 999, e.g. 10000).",
            "Storie simulate dietro ogni p-value (almeno 999, ad esempio 10000).",
            minimum=MIN_DRAWS,
        ),
        f.integer(
            "seed",
            "The seed of the draws: the same seed gives the same p-values.",
            "Il seme delle estrazioni: lo stesso seme dà gli stessi p-value.",
            minimum=0,
        ),
    ),
    required=False,
)


@dataclass(frozen=True)
class EsTests:
    """``expected_shortfall``: the simulated histories behind each p-value, and their seed."""

    draws: int
    seed: int


def parse_es_tests(backtest: Mapping[str, object]) -> EsTests | None:
    """Read the optional ``expected_shortfall`` of a backtest table."""
    if "expected_shortfall" not in backtest:
        return None
    tests = table(backtest, "expected_shortfall", required={"draws", "seed"}, optional=set())
    return EsTests(whole(tests, "draws", minimum=MIN_DRAWS), whole(tests, "seed", minimum=0))


def _periods(hits: pd.Series) -> dict[str, pd.Series]:
    """Return all the forecasts and, with more than 250, the latest 250."""
    periods = {"all": hits}
    if len(hits) > ZONE_DAYS:
        periods[f"latest_{ZONE_DAYS}"] = hits.iloc[-ZONE_DAYS:]
    return periods


def basel_zones(hits: pd.Series, confidence: float) -> dict[str, TrafficLight | str]:
    """Return the Basel zone of each period, or the reason why it has none."""
    zones: dict[str, TrafficLight | str] = {}
    for name, part in _periods(hits).items():
        try:
            zones[name] = traffic_light(int(part.sum()), len(part), confidence=confidence)
        except UndefinedMetricError as exc:  # too few forecasts: reported, not run
            zones[name] = str(exc)
    return zones


def zone_frame(hits: pd.Series, confidence: float) -> pd.DataFrame:
    """Return the table ``traffic_light``: one row for each period of :func:`basel_zones`."""
    zones = basel_zones(hits, confidence)
    rows = {}
    for name, part in _periods(hits).items():
        n, light = len(part), zones[name]
        row = {"forecasts": n, "exceedances": int(part.sum()), "expected": n * (1.0 - confidence)}
        if isinstance(light, str):
            rows[name] = {**row, "cumulative_probability": math.nan, "zone": "",
                          "amber_from": None, "red_from": None, "note": light}  # fmt: skip
            continue
        note = f"Basel sets these zones at confidence {BASEL_CONFIDENCE}, not {confidence}"
        rows[name] = {
            **row,
            "cumulative_probability": light.cumulative_probability,
            "zone": light.zone,
            "amber_from": light.amber_from,
            "red_from": light.red_from,
            "note": "" if light.basel else note,
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "period"
    return frame.astype({"amber_from": "Int64", "red_from": "Int64"})


def run_es_tests(
    tests: EsTests, realised: pd.Series, laws: pd.Series, confidence: float
) -> EsBacktest:
    """Run Z1 and Z2 on a backtest's own forecasts, with the stated draws and seed."""
    rng = np.random.default_rng(tests.seed)
    return es_backtest(realised, laws, confidence=confidence, draws=tests.draws, rng=rng)


def es_frame(test: EsBacktest) -> pd.DataFrame:
    """Return the table ``es_backtest``: one row for Z1 and one for Z2."""
    note = "; ".join(test.notes)
    return pd.DataFrame(
        {
            "statistic": [test.z1, test.z2],
            "pvalue": [test.z1_pvalue, test.z2_pvalue],
            "forecasts": test.n,
            "exceedances": test.exceedances,
            "expected": test.expected,
            "draws": [test.draws - test.draws_without_exceedance, test.draws],
            # a note with a Z2 is about Z1 alone
            "note": [note, note if math.isnan(test.z2) else ""],
        },
        index=pd.Index(["z1", "z2"], name="test"),
    )


def tail_count(window: int, confidence: float) -> float:
    """Return how many returns of a window lie in the tail: 60 at 95 % give 3."""
    return round(window * (1.0 - confidence), 10)


def short_tail(model: str, window: int, confidence: float) -> float | None:
    """Return the returns in a historical tail when they are fewer than :data:`MIN_TAIL`.

    The historical ES is their average, too small when they are few, and Z1 then rejects a
    right model far more often than its level. The other models do not average a few returns.
    """
    count = tail_count(window, confidence)
    return count if model == "historical" and count < MIN_TAIL else None


def without_z1_pvalue(test: EsBacktest, count: float) -> EsBacktest:
    """Return ``test`` with the reason in place of Z1's p-value, if it has one."""
    if math.isnan(test.z1_pvalue):
        return test
    note = f"not reliable: {count:g} returns in the tail"
    return replace(test, z1_pvalue=math.nan, notes=(*test.notes, note))
