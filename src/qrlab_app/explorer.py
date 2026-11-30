"""The options explorer's state, without Qt (design note 17.7c).

The *Explore* tab of the *Options* screen keeps a strategy's inputs here
(:class:`ExplorerInputs`). Each change is run as the library's strategy config
(:func:`qrlab.experiments.explorer.strategy_config`) by the runner's own ``run_experiment``,
in the app's process, into the session's folder (:class:`ExplorerSession`), and the two
position tables the run wrote are read back. Nothing here computes a number: the charts and the
readout copy the tables' cells, and *Keep as an analysis* writes the same config into the
workspace, so a recorded run gives the tables the explorer drew.

An explorer run lasts a fraction of a second: it is not queued, not in *Activity*, and leaves
nothing in the workspace. The session's folder is removed when the session closes.
"""

from __future__ import annotations

import atexit
import math
import shutil
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from qrlab.experiments import run_experiment
from qrlab.experiments.explorer import (
    GREEKS,
    default_strikes,
    measure_label,
    strategy_config,
    strategy_text,
)
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.labels import column_label, format_value
from qrlab_app.charts import ChartModel
from qrlab_app.viewmodels import AppError, ExperimentViewModel

__all__ = [
    "ExplorerInputs",
    "ExplorerResult",
    "ExplorerSession",
    "greek_chart",
    "keep",
    "readout",
    "run_inputs",
    "value_chart",
]

_KIND = "option_pricing"
_CONFIG = "explorer.toml"
_OUT = "out"
_UNBOUNDED = {"en": "unbounded", "it": "illimitato"}


@dataclass(frozen=True)
class ExplorerInputs:
    """What the explorer's controls hold: a preset, its strikes and the market."""

    preset: str = "collar"
    spot: float = 100.0
    strikes: tuple[float, ...] = (90.0, 110.0)
    volatility: float = 0.20
    rate: float = 0.02
    dividend_yield: float = 0.0
    days: int = 365
    sell: bool = False

    def with_preset(self, preset: str) -> ExplorerInputs:
        """Return the inputs with another preset and its own strikes at the current spot."""
        return replace(self, preset=preset, strikes=default_strikes(preset, self.spot))

    def config(self, output: str) -> dict[str, object]:
        """Return the library's strategy config for these inputs."""
        return strategy_config(
            self.preset,
            spot=self.spot,
            volatility=self.volatility,
            rate=self.rate,
            dividend_yield=self.dividend_yield,
            days=self.days,
            strikes=self.strikes,
            sell=self.sell,
            output=output,
        )


@dataclass(frozen=True)
class ExplorerResult:
    """A run's two tables, or why there are none (the library's message)."""

    inputs: ExplorerInputs
    position: pd.DataFrame | None
    summary: pd.DataFrame | None
    error: str | None


def run_inputs(inputs: ExplorerInputs, folder: Path) -> ExplorerResult:
    """Run the inputs' config into ``folder`` and read the position tables back.

    The config is ``folder/explorer.toml`` and the outputs ``folder/out``, replaced each time.
    A config the library refuses, or a run that fails, gives its message and no tables.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        text = strategy_text(inputs.config((folder / _OUT).as_posix()))
        path = folder / _CONFIG
        path.write_text(text, encoding="utf-8", newline="\n")
        result = run_experiment(path, kinds=KINDS, overwrite=True)
    except Exception as exc:  # the library's refusal, said as it is
        return ExplorerResult(inputs, None, None, str(exc))
    if not result.succeeded:
        return ExplorerResult(inputs, None, None, str(result.record.get("error")))
    out = result.output_dir
    position = pd.read_csv(out / "position.csv", index_col="spot")
    summary = pd.read_csv(out / "position_summary.csv", index_col="measure",
                          keep_default_na=False, na_values=[""])  # fmt: skip
    return ExplorerResult(inputs, position, summary, None)


def keep(inputs: ExplorerInputs, screen: ExperimentViewModel, name: str) -> Path:
    """Write the inputs' config into the workspace as ``configs/<name>.toml`` and select it.

    Raises
    ------
    AppError
        When the name is taken, or with the library's message when it refuses the inputs.
    """
    try:
        config = inputs.config(f"../results/{name}")
    except Exception as exc:  # the library's refusal, said as it is
        raise AppError("explore.problem", message=str(exc)) from exc
    return screen.new_from_config(name, config)


def _label(column: str, language: str) -> str:
    label = column_label(_KIND, "position", column)
    assert label is not None  # the labels declare every column of the table
    return str(label.it if language == "it" else label.en)


def _chart(result: ExplorerResult, columns: tuple[str, ...], language: str) -> ChartModel | None:
    frame = result.position
    if frame is None or frame.empty:
        return None
    names = {c: _label(c, language) for c in columns}
    return ChartModel.from_wide(frame, columns, names, x_name=_label("spot", language))


def value_chart(result: ExplorerResult, language: str) -> ChartModel | None:
    """Return the chart of the value today and the payoff at expiry across the spot."""
    return _chart(result, ("value", "payoff_at_expiry"), language)


def greek_chart(result: ExplorerResult, greek: str, language: str) -> ChartModel | None:
    """Return the chart of one Greek across the spot; ``greek`` is one of ``GREEKS``."""
    if greek not in GREEKS:
        raise KeyError(f"unknown Greek {greek!r}; choose from {list(GREEKS)}")
    return _chart(result, (greek,), language)


def readout(result: ExplorerResult, language: str) -> list[tuple[str, str, str]]:
    """Return each summary row as (words, value as written, the table's note).

    An empty value is an unbounded side: it is written as such, never as a number.
    """
    if result.summary is None:
        return []
    out = []
    for measure, row in result.summary.iterrows():
        words, unit = measure_label(str(measure), language)
        value = float(row["value"])
        text = _UNBOUNDED[language] if math.isnan(value) else format_value(value, unit, language)
        out.append((words, text, str(row["note"])))
    return out


class ExplorerSession:
    """The folder the explorer's runs write into, made when first needed, removed at the end."""

    def __init__(self, parent: Path | None = None) -> None:
        """Make the folder under ``parent`` (the system's temporary folder by default)."""
        self.parent = parent
        self.folder: Path | None = None

    def run(self, inputs: ExplorerInputs) -> ExplorerResult:
        """Run ``inputs`` in the session's folder."""
        if self.folder is None:
            self.folder = Path(tempfile.mkdtemp(prefix="qrlab-explorer-", dir=self.parent))
            atexit.register(shutil.rmtree, self.folder, ignore_errors=True)
        return run_inputs(inputs, self.folder)

    def close(self) -> None:
        """Remove the session's folder and everything the runs wrote there."""
        if self.folder is not None:
            shutil.rmtree(self.folder, ignore_errors=True)
            self.folder = None
