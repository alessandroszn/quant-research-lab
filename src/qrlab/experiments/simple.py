"""The quick pages' four questions on a lab project (design note 22.9).

The app's quick pages edit the same ``.qrlab`` project as the Lab screen and runs it with the
same runner. This module holds what it needs from the library:

- **Starting portfolios** (:data:`STARTING_MIXES`): six invented examples, not advice.
- **The analyses behind the questions** (:func:`prepare_project`): the project's own tables
  where it has them, the standard ones below where it does not. The history and the simulated
  futures always use every month the project's blocks share (:func:`shared_window`), so that
  portfolios are compared over the same months; the caller shows the period and the blocks
  that shorten it (:func:`limiting_blocks`).

The standard analyses are stated, never hidden (:func:`assumptions`): yearly rebalancing,
0.1 % of each trade as cost, 26 % tax on realised gains and, for the future, 2,000 paths made
of 12-month pieces of the shared history (a stationary bootstrap), 0.2 % a year of costs and
0.2 % a year of wealth tax.

What the runs wrote is turned into answers by :mod:`qrlab.experiments.simple_answers`.
"""

from __future__ import annotations

import copy
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from qrlab.blocks import NO_EURO_HISTORY, block, block_returns, needed_datasets
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.store import RawStore
from qrlab.experiments.answers import SentenceWriter
from qrlab.experiments.guided import block_facts, workspace_inputs
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.lab_projects import LAB_FOLDER, LabProject, lab_statuses
from qrlab.experiments.labels import Unit
from qrlab.experiments.runner import LEDGER

__all__ = [
    "DEFAULT_GOAL",
    "MAX_SIDE_BY_SIDE",
    "SIMPLE_ANALYSES",
    "STANDARD_SHOCKS",
    "STARTING_MIXES",
    "Goal",
    "SharedWindow",
    "StandardShock",
    "StartingMix",
    "assumptions",
    "limiting_blocks",
    "missing_data",
    "portfolios_tried",
    "prepare_project",
    "project_goal",
    "runs_to_do",
    "safe_name",
    "set_goal",
    "shared_window",
    "starting_project",
]

SIMPLE_ANALYSES = ("history", "shocks", "future")
"""The project's analyses behind the four questions; the others are left as they are."""
MAX_SIDE_BY_SIDE = 4
"""Portfolios compared side by side on the Compare page."""


# ------------------------------------------------------------------------------ portfolios
@dataclass(frozen=True)
class StartingMix:
    """An invented portfolio to start from: an example, not advice."""

    en: str
    it: str
    weights: Mapping[str, float]

    def name(self, language: str) -> str:
        """Return the mix's name in ``language``."""
        return self.it if language == "it" else self.en


STARTING_MIXES = (
    StartingMix("Cash", "Monetario", {"euro_cash": 1.0}),
    StartingMix(
        "Cautious", "Prudente", {"developed_equity": 0.3, "euro_gov_10y": 0.4, "euro_cash": 0.3}
    ),
    StartingMix("Balanced", "Bilanciato", {"developed_equity": 0.6, "euro_gov_10y": 0.4}),
    StartingMix("Growth", "Crescita", {"developed_equity": 0.8, "euro_gov_10y": 0.2}),
    StartingMix("All shares", "Tutto azioni", {"developed_equity": 0.85, "emerging_equity": 0.15}),
    StartingMix(
        "All seasons",
        "Tutte le stagioni",
        {
            "developed_equity": 0.3,
            "euro_gov_20y": 0.4,
            "euro_gov_5y": 0.15,
            "gold_implied": 0.15,
        },
    ),
)
"""Six invented examples, weights only (three are the example project's): change them freely."""


def safe_name(text: str) -> str:
    """Return ``text`` as a portfolio's name in a project: ASCII letters, digits, ``-``, ``_``.

    Raises
    ------
    ValidationError
        When nothing is left of it.
    """
    split = unicodedata.normalize("NFD", text)
    plain = "".join(c for c in split if not unicodedata.combining(c))
    name = re.sub(r"[^A-Za-z0-9_]+", "-", plain).strip("-_")
    if not name:
        raise ValidationError(f"a name needs at least a letter or a digit: {text!r}")
    return name


# ------------------------------------------------------------------------------ the goal
@dataclass(frozen=True)
class Goal:
    """A savings goal in today's money: the amount, what is there now, the saving, the years."""

    amount: float
    today: float
    monthly: float
    years: int

    def __post_init__(self) -> None:
        """Refuse a goal no plan can have."""
        if not self.amount > 0:
            raise ValidationError("the goal must be above zero")
        if not (self.today > 0 and self.monthly >= 0):
            raise ValidationError("a plan needs money to start from, and no negative saving")
        if not 1 <= self.years <= 60:
            raise ValidationError("the years must be between 1 and 60")


DEFAULT_GOAL = Goal(200_000, 50_000, 500, 20)
"""Example values, shown until the owner types their own."""


def _flows(goal: Goal) -> list[dict[str, object]]:
    if goal.monthly == 0:
        return []
    last = goal.years * 12 - 1
    return [
        {"kind": "contribution", "amount": goal.monthly, "first": 0, "last": last, "indexed": True}
    ]


def project_goal(content: Mapping[str, Any]) -> Goal | None:
    """Return the goal of a project's future analysis; :data:`DEFAULT_GOAL` without one.

    ``None`` when the plan is not one amount saved every month from the first to the last (a
    withdrawal, a change of amount): the quick pages then leave it as it is.
    """
    table = content.get("analyses", {}).get("future")
    if table is None:
        return DEFAULT_GOAL
    try:
        plan, flows = table["plan"], table["flows"]
        monthly = flows[0]["amount"] if flows else 0
        goal = Goal(table["goal_real"], plan["initial_wealth"], monthly, plan["horizon_years"])
    except (KeyError, IndexError, TypeError, ValidationError):
        return None
    return goal if list(flows) == _flows(goal) else None


# ------------------------------------------------------------------------------ the window
@dataclass(frozen=True)
class SharedWindow:
    """The months a project's blocks all have."""

    start: date
    end: date
    months: int


def shared_window(
    blocks: Sequence[str],
    workspace: Path,
    *,
    currency: str,
    real: bool,
    euro_before_1999: str = NO_EURO_HISTORY,
) -> SharedWindow:
    """Return the months ``blocks`` share in the workspace's stored data.

    ``euro_before_1999`` says what stands for the euro before 1999, as in a run.

    Raises
    ------
    QrlabError
        When a dataset is missing or the blocks share no month.
    """
    store = RawStore(Path(workspace).resolve() / "data")
    euro = euro_before_1999
    needed = needed_datasets(list(blocks), currency=currency, real=real, euro_before_1999=euro)
    data = {d: b.load(store.latest(b.source_of(d), d).path, d) for d in needed}
    history = block_returns(list(blocks), data, currency=currency, real=real, euro_before_1999=euro)
    index = pd.DatetimeIndex(history.returns.index)
    return SharedWindow(index[0].date(), index[-1].date(), len(index))


def limiting_blocks(blocks: Sequence[str], start: date) -> tuple[str, ...]:
    """Return the blocks that make a shared history begin as late as ``start``.

    They are the ones the catalogue says begin last, when the others begin earlier. Nothing
    when the start has another cause (the euro's exchange rates begin in 1999), or when every block
    begins together.
    """
    first = {f.id: pd.Period(f.first_month, "M") for f in block_facts() if f.id in set(blocks)}
    last = max(first.values())
    if min(first.values()) == last or last < pd.Period(start, "M") - 1:
        return ()  # a return needs the month before: a history starts one month after its data
    return tuple(name for name in blocks if first[name] == last)


def missing_data(content: Mapping[str, Any], workspace: Path) -> tuple[str, ...]:
    """Return the datasets the four questions need and the workspace has not stored.

    The shocks need none, and the future needs what the history does (both use inflation).
    """
    portfolio = content["portfolio"]
    parameters = {
        "blocks": portfolio["blocks"],
        "currency": portfolio["currency"],
        "real": True,
        "protection": content.get("protection", {}),
        "euro_before_1999": portfolio.get("euro_before_1999", NO_EURO_HISTORY),
    }
    return workspace_inputs("history_lab", parameters, Path(workspace)).missing


# ------------------------------------------------------------------------------ the project
@dataclass(frozen=True)
class StandardShock:
    """One of the standard what-if cases: its table in the project and its words."""

    table: Mapping[str, object]
    en: str
    it: str


STANDARD_SHOCKS: Mapping[str, StandardShock] = {
    "equities_down": StandardShock(
        {"equity": -0.30}, "Shares fall 30%", "Le azioni perdono il 30 %"
    ),
    "rates_up": StandardShock(
        {"rates_bp": 200}, "Interest rates rise 2 points", "I tassi salgono di 2 punti"
    ),
    "dollar_down": StandardShock(
        {"currencies": {"USD": -0.10}}, "The dollar falls 10%", "Il dollaro perde il 10 %"
    ),
    "all_together": StandardShock(
        {"equity": -0.30, "rates_bp": 200, "currencies": {"USD": -0.10}, "inflation": 0.08},
        "All together, with inflation at 8%",
        "Tutto insieme, con l'inflazione all'8 %",
    ),
}
"""The what-if cases of a new project (the example project's)."""

_HISTORY: Mapping[str, object] = {
    "capital_gains_tax": 0.26,
    "initial_value": 10000,
    "horizons": [1, 3, 5, 10],
    "policy": {"type": "calendar", "every": 12},
    "costs": {"proportional": 0.001, "fixed": 0.0},
}
_FUTURE: Mapping[str, object] = {
    "paths": 2000,
    "percentiles": [5, 25, 50, 75, 95],
    "early_periods": 60,
    "sensitivity": True,
    "assumptions": {
        "method": "bootstrap",
        "mean_block_length": 12,
        "estimation_uncertainty": True,  # by the rule of design note 22.14
    },
    "plan": {
        "flow_timing": "start",
        "rebalance_every": 12,
        "annual_cost": 0.002,
        "capital_gains_tax": 0.26,
        "wealth_tax": 0.002,
    },
}


def set_goal(content: Mapping[str, Any], goal: Goal) -> dict[str, Any]:
    """Return the project with ``goal`` in its future analysis, which it must have.

    The early years cannot outlast the plan. The standard number comes back when the plan grows
    again, so the same goal always gives the same project; another number set by hand is kept.
    """
    out: dict[str, Any] = copy.deepcopy(dict(content))
    future = out["analyses"]["future"]
    future["goal_real"], future["flows"] = goal.amount, _flows(goal)
    early, standard = future["early_periods"], int(str(_FUTURE["early_periods"]))
    years = future["plan"].get("horizon_years", goal.years)  # a new analysis has none yet
    if early == min(standard, years * 12):
        early = standard
    future["plan"]["initial_wealth"] = goal.today
    future["plan"]["horizon_years"] = goal.years
    future["early_periods"] = min(early, goal.years * 12)
    return out


def starting_project(title: str, name: str, weights: Mapping[str, float]) -> dict[str, Any]:
    """Return the project ``title`` with one portfolio, in euro and after inflation.

    It has no analysis yet: :func:`prepare_project` adds them.
    """
    return {
        "project": {"format": 2, "name": title, "seed": 1},
        "portfolio": {"blocks": list(weights), "currency": "EUR", "real": True},
        "candidates": {name: dict(weights)},
        "analyses": {},
    }


def prepare_project(
    content: Mapping[str, Any], goal: Goal | None, workspace: Path
) -> tuple[dict[str, Any], SharedWindow]:
    """Return the project ready for the four questions, and the months it uses.

    - Blocks no portfolio holds leave the project, and weights of zero leave the portfolios.
    - Each of :data:`SIMPLE_ANALYSES` the project lacks gets the standard table.
    - The history and the future use the months every block shares. A future analysis with
      ``typed`` assumptions reads no history and keeps them.
    - ``goal`` is written to the future analysis; ``None`` keeps the plan it has.

    Every other key stays as it is, and ``content`` is not changed.

    Raises
    ------
    QrlabError
        For annual blocks, when a dataset is missing, or when the blocks share no month.
    """
    out: dict[str, Any] = copy.deepcopy(dict(content))
    portfolio, candidates = out["portfolio"], out["candidates"]
    sleeves = out.get("protection", {})
    for name, weights in candidates.items():
        candidates[name] = {k: v for k, v in weights.items() if v != 0}
    held = {k for weights in candidates.values() for k in weights}
    held |= {sleeves[k]["block"] for k in held if k in sleeves}
    portfolio["blocks"] = [x for x in portfolio["blocks"] if x in held]
    annual = [x for x in portfolio["blocks"] if block(x).frequency is Frequency.ANNUAL]
    if annual:
        raise ValidationError(f"annual series need the Portfolio Lab page: {', '.join(annual)}")
    window = shared_window(
        portfolio["blocks"],
        workspace,
        currency=portfolio["currency"],
        real=portfolio["real"],
        euro_before_1999=portfolio.get("euro_before_1999", NO_EURO_HISTORY),
    )
    analyses = out["analyses"]
    history = analyses.setdefault("history", copy.deepcopy(dict(_HISTORY)))
    history["start"], history["end"] = window.start, window.end
    cases = {name: copy.deepcopy(dict(s.table)) for name, s in STANDARD_SHOCKS.items()}
    analyses.setdefault("shocks", {"value": 10000, "shocks": cases})
    if "future" not in analyses:
        analyses["future"] = copy.deepcopy(dict(_FUTURE))
        goal = DEFAULT_GOAL if goal is None else goal
    if goal is not None:
        out = set_goal(out, goal)
    future = out["analyses"]["future"]
    future["start"] = window.end
    if future["assumptions"]["method"] != "typed":
        future["assumptions"]["window_start"] = window.start
        future["assumptions"]["window_end"] = window.end
    return out, window


def runs_to_do(project: LabProject, workspace: Path) -> list[str]:
    """Return the runs behind the four questions whose result is not the current one."""
    return [
        run
        for run, status in lab_statuses(project, workspace).items()
        if status != "current" and run.split("-", 1)[0] in SIMPLE_ANALYSES
    ]


def portfolios_tried(project: LabProject, workspace: Path) -> int:
    """Return how many different histories were ever run for this project.

    The count is the records' own: distinct configurations in the project's ledger. Choosing
    the best of many portfolios tried makes its past look better than it is.
    """
    path = Path(workspace) / "results" / LAB_FOLDER / project.id / LEDGER
    if not path.is_file():
        return 0
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    prefix = f"{project.id}-history-"
    return len({e["config_sha256"] for e in entries if str(e["name"]).startswith(prefix)})


# ------------------------------------------------------------------------------ assumptions
def assumptions(content: Mapping[str, Any], language: str) -> tuple[str, ...]:
    """Return what the analyses of a project assume, as short sentences with its own values.

    A project without one of the analyses says nothing of it.
    """
    it = language == "it"
    w = SentenceWriter("it" if it else "en")
    analyses = content.get("analyses", {})
    lines = []
    history, future = analyses.get("history"), analyses.get("future")
    if history is not None:
        cost = w(history["costs"]["proportional"], Unit.PERCENT)
        tax = w(history["capital_gains_tax"], Unit.PERCENT)
        if history["policy"].get("type") == "calendar":
            every = history["policy"]["every"]
            lines.append(
                f"I pesi tornano a quelli scelti ogni {every} mesi."
                if it
                else f"The weights go back to the chosen ones every {every} months."
            )
        lines.append(
            f"Passato: {cost} di costo su ogni scambio, {tax} di tassa sui guadagni realizzati."
            if it
            else f"Past: {cost} of each trade as cost, {tax} tax on realised gains."
        )
    if future is not None:
        plan = future["plan"]
        cost, stamp, tax = (
            w(plan[key], Unit.PERCENT) for key in ("annual_cost", "wealth_tax", "capital_gains_tax")
        )
        lines.append(
            f"Futuro: {cost} l'anno di costi dei fondi, {stamp} l'anno di bollo, {tax} di tassa "
            "sui guadagni; il risparmio mensile cresce con l'inflazione."
            if it
            else f"Future: {cost} a year of fund costs, {stamp} a year of wealth tax, {tax} tax on "
            "gains; the monthly saving grows with inflation."
        )
    lines.append(
        "Gli indici non sono fondi: un ETF vero ha un costo e può scostarsi dal suo indice."
        if it
        else "Indexes are not funds: a real ETF has a cost and can drift from its index."
    )
    return tuple(lines)
