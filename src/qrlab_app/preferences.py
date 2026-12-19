"""The app's own settings: appearance, numbers, charts, runs and folders (design note 22.10d).

They change how the app looks and works, never a result. The values are kept by
:class:`qrlab_app.viewmodels.SettingsViewModel`; :func:`use` makes them the ones the tables and
charts read. Starting values for new analyses are the library's
(:mod:`qrlab.experiments.starting_values`): :func:`starting_line` says which ones a new analysis
took, so they are never applied in silence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import date

from qrlab.experiments.starting_values import Change, starting_name
from qrlab_app import display
from qrlab_app.display import cell_text, date_text
from qrlab_app.strings import tr

__all__ = [
    "CHART_HEIGHTS",
    "CHOICES",
    "COLOUR_SETS",
    "Preferences",
    "current",
    "starting_line",
    "use",
    "value_text",
]


COLOUR_SETS: dict[str, tuple[str, ...]] = {
    # Okabe and Ito: told apart with every common colour blindness (the app's colours so far).
    "safe": ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442"),
    # Tableau 10: brighter, for slides.
    "bright": (
        "#4E79A7",
        "#F28E2B",
        "#E15759",
        "#76B7B2",
        "#59A14F",
        "#EDC948",
        "#B07AA1",
        "#FF9DA7",
        "#9C755F",
        "#BAB0AC",
    ),
    # Paul Tol's muted set: softer, also safe with colour blindness.
    "soft": (
        "#332288",
        "#88CCEE",
        "#44AA99",
        "#117733",
        "#999933",
        "#DDCC77",
        "#CC6677",
        "#882255",
        "#AA4499",
    ),
}
"""The colours of the lines of a chart, by name."""
CHART_HEIGHTS = {"small": 240, "normal": 320, "tall": 440}
"""The least height of a chart, in pixels, by name."""


@dataclass(frozen=True)
class Preferences:
    """The app's settings; the defaults are the app as it was before them."""

    theme: str = "system"
    text_points: int = 10
    density: str = "normal"
    digits: int = 6
    chart_colours: str = "safe"
    chart_height: str = "normal"
    parallel_runs: int = 1
    report_folder: str = ""


CHOICES: dict[str, tuple[object, ...]] = {
    "theme": ("system", "light", "dark"),
    "text_points": tuple(range(9, 15)),
    "density": ("compact", "normal", "roomy"),
    "digits": tuple(range(3, 11)),
    "chart_colours": tuple(COLOUR_SETS),
    "chart_height": tuple(CHART_HEIGHTS),
    "parallel_runs": tuple(range(1, 5)),
}
"""The values each setting may take; ``report_folder`` is any folder, or none."""

NAMES = tuple(f.name for f in fields(Preferences))
_CURRENT = [Preferences()]


def use(preferences: Preferences) -> None:
    """Make ``preferences`` the ones in use: digits in tables, chart colours and height."""
    _CURRENT[0] = preferences
    display.set_significant_digits(preferences.digits)


def current() -> Preferences:
    """Return the preferences in use."""
    return _CURRENT[0]


def value_text(name: str, value: object, language: str) -> str:
    """Return a starting value as the settings page and the new analysis's line show it."""
    if isinstance(value, date):
        return date_text(value, language)
    if name in ("capital_gains_tax", "proportional_cost") and isinstance(value, int | float):
        return f"{cell_text(float(value) * 100.0, language)} %"
    if isinstance(value, int | float):
        return cell_text(float(value), language)
    return str(value)


def starting_line(changes: Sequence[Change], language: str) -> str:
    """Return the line a new analysis shows for the starting values it took, or ``""``."""
    if not changes:
        return ""
    seen: dict[str, object] = {}
    for change in changes:
        seen.setdefault(change.value, change.new)
    items = " · ".join(
        f"{starting_name(name, language)} {value_text(name, value, language)}"
        for name, value in seen.items()
    )
    return tr("start.line", language, items=items)
