"""The app's own settings: appearance, numbers, charts, runs and folders (design note 22.10d).

They change how the app looks and works, never a result. The values are kept by
:class:`qrlab_app.viewmodels.SettingsViewModel`; :func:`use` makes them the ones the tables and
charts read. This module is imported before the start window is shown, so it imports nothing slow
(design note 22.13).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

__all__ = [
    "CHART_HEIGHTS",
    "CHOICES",
    "COLOUR_SETS",
    "Preferences",
    "current",
    "use",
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
    ready_runs: str = "on"
    report_folder: str = ""


CHOICES: dict[str, tuple[object, ...]] = {
    "theme": ("system", "light", "dark"),
    "text_points": tuple(range(9, 15)),
    "density": ("compact", "normal", "roomy"),
    "digits": tuple(range(3, 11)),
    "chart_colours": tuple(COLOUR_SETS),
    "chart_height": tuple(CHART_HEIGHTS),
    "parallel_runs": tuple(range(1, 5)),
    "ready_runs": ("on", "off"),
}
"""The values each setting may take; ``report_folder`` is any folder, or none."""

NAMES = tuple(f.name for f in fields(Preferences))
_CURRENT = [Preferences()]


def use(preferences: Preferences) -> None:
    """Make ``preferences`` the ones in use: digits in tables, chart colours and height."""
    from qrlab_app import display  # here: it imports the library's reporting, which is slow

    _CURRENT[0] = preferences
    display.set_significant_digits(preferences.digits)


def current() -> Preferences:
    """Return the preferences in use."""
    return _CURRENT[0]
