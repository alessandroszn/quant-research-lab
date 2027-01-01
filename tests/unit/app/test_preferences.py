"""The app's own settings and the starting values of new analyses (design note 22.10d)."""

from __future__ import annotations

import tomllib
from datetime import date
from pathlib import Path

import pytest

from qrlab.experiments.kinds import KINDS
from qrlab_app import chart_widgets, display, preferences
from qrlab_app.display import cell_text
from qrlab_app.preferences import Preferences
from qrlab_app.runs import Outcome, RunQueue
from qrlab_app.starting_words import starting_line
from qrlab_app.theme import LIGHT, stylesheet
from qrlab_app.viewmodels import (
    AppError,
    ExperimentViewModel,
    SettingsViewModel,
    WorkspaceViewModel,
)

ROOT = Path(__file__).parents[3]


class MemoryStore:
    """Settings kept in a dict."""

    def __init__(self, values: dict[str, str] | None = None) -> None:
        self.entries = dict(values or {})

    def get(self, key: str) -> str | None:
        return self.entries.get(key)

    def set(self, key: str, value: str) -> None:
        self.entries[key] = value


def _settings(values: dict[str, str] | None = None) -> SettingsViewModel:
    return SettingsViewModel(MemoryStore(values), system_language="it_IT")


@pytest.fixture(autouse=True)
def _defaults() -> object:
    """Every test starts and ends with the default preferences in use."""
    preferences.use(Preferences())
    yield
    preferences.use(Preferences())


# ------------------------------------------------------------------------------ stored
def test_the_defaults_are_todays_app() -> None:
    found = _settings().preferences()
    assert found == Preferences()
    assert (found.theme, found.text_points, found.digits, found.parallel_runs) == (
        "system", 10, 6, 1,
    )  # fmt: skip


def test_each_setting_is_stored_and_read_back() -> None:
    settings = _settings()
    for name, value in (("theme", "dark"), ("text_points", 12), ("density", "roomy"),
                        ("digits", 4), ("chart_colours", "bright"), ("chart_height", "tall"),
                        ("parallel_runs", 3), ("ready_runs", "off"),
                        ("report_folder", "C:/reports")):  # fmt: skip
        settings.set_preference(name, value)
    again = SettingsViewModel(settings.store, system_language="it_IT").preferences()
    assert again == Preferences("dark", 12, "roomy", 4, "bright", "tall", 3, "off", "C:/reports")


@pytest.mark.parametrize(
    ("name", "value"),
    [("theme", "blue"), ("text_points", 30), ("digits", 2), ("parallel_runs", 0),
     ("density", 1), ("colour", "red")],
)  # fmt: skip
def test_a_wrong_setting_is_refused(name: str, value: object) -> None:
    with pytest.raises(AppError):
        _settings().set_preference(name, value)


def test_a_stored_value_that_cannot_be_read_falls_back() -> None:
    found = _settings({"pref_digits": "many", "pref_theme": "pink", "pref_text_points": "12"})
    assert found.preferences() == Preferences(text_points=12)


def test_starting_values_are_stored_typed_and_cleared() -> None:
    settings = _settings()
    settings.set_starting_value("currency", "USD")
    settings.set_starting_value("proportional_cost", 0.001)
    settings.set_starting_value("window_start", date(2005, 1, 1))
    again = SettingsViewModel(settings.store, system_language="it_IT")
    assert again.starting_values() == {
        "currency": "USD", "proportional_cost": 0.001, "window_start": date(2005, 1, 1),
    }  # fmt: skip
    again.set_starting_value("currency", None)
    assert "currency" not in again.starting_values()
    with pytest.raises(AppError):
        again.set_starting_value("capital_gains_tax", 1.5)
    with pytest.raises(AppError):
        again.set_starting_value("window_end", date(2000, 1, 1))  # before the start


# ------------------------------------------------------------------------------ applied
def test_the_digits_change_every_table_number() -> None:
    assert cell_text(3.14159265, "en") == "3.14159"
    preferences.use(Preferences(digits=3))
    assert display.significant_digits() == 3
    assert cell_text(3.14159265, "en") == "3.14"
    assert cell_text(1234.5678, "it") == "1.230"  # 1,230 to three digits


def test_the_chart_colours_and_height() -> None:
    preferences.use(Preferences(chart_colours="bright", chart_height="tall"))
    assert chart_widgets.series_colours() == chart_widgets.COLOUR_SETS["bright"]
    assert chart_widgets.chart_height() > chart_widgets.CHART_HEIGHTS["normal"]
    preferences.use(Preferences())
    assert chart_widgets.series_colours() == chart_widgets.COLOURS


def test_text_size_and_density_reach_the_style() -> None:
    small = stylesheet(LIGHT, points=9, density="compact")
    large = stylesheet(LIGHT, points=13, density="roomy")
    assert "font-size: 9pt" in small
    assert "font-size: 13pt" in large
    assert small != stylesheet(LIGHT, points=9) != large


class _Handle:
    def __init__(self) -> None:
        self.outcome: Outcome | None = None

    def poll(self) -> Outcome | None:
        return self.outcome

    def cancel(self) -> None:  # pragma: no cover - not used here
        pass


def _configs(tmp_path: Path, count: int) -> list[Path]:
    text = (ROOT / "configs/experiments/example_options_lab.toml").read_text(encoding="utf-8")
    paths = []
    for k in range(count):
        path = tmp_path / f"c{k}.toml"
        path.write_text(text.replace("../../results/example-options-lab", f"out{k}"),
                        encoding="utf-8")  # fmt: skip
        paths.append(path)
    return paths


@pytest.mark.parametrize(("limit", "running"), [(1, 1), (2, 2), (4, 3)])
def test_runs_at_the_same_time(tmp_path: Path, limit: int, running: int) -> None:
    handles: list[_Handle] = []

    def start(config: Path) -> _Handle:
        handles.append(_Handle())
        return handles[-1]

    queue = RunQueue(start, limit=limit)
    for path in _configs(tmp_path, 3):
        queue.add(path)
    queue.step()
    assert sum(e.state == "running" for e in queue.entries) == running
    assert [queue.position(e) for e in queue.entries] == [1, 2, 3]
    handles[0].outcome = Outcome(result=None, exit_code=1, error=None)
    queue.step()
    assert sum(e.state == "running" for e in queue.entries) == min(limit, 2)


# ------------------------------------------------------------------------------ new analyses
def _model(tmp_path: Path) -> ExperimentViewModel:
    workspace = WorkspaceViewModel()
    root = tmp_path / "ws"
    (root / "configs").mkdir(parents=True)
    (root / "results").mkdir()
    (root / "data").mkdir()
    workspace.open(root)
    return ExperimentViewModel(workspace, kinds=KINDS, kind_names=["construction_lab"])


def test_a_new_analysis_takes_the_starting_values_and_says_so(tmp_path: Path) -> None:
    model = _model(tmp_path)
    example = ROOT / "configs/experiments/example_construction_lab.toml"
    starting = {"currency": "USD", "window_start": date(2016, 1, 1), "proportional_cost": 0.002}
    path = model.new_from_example("mine", example, starting=starting)
    written = tomllib.loads(path.read_text(encoding="utf-8"))["parameters"]
    assert (written["currency"], written["window_start"]) == ("USD", date(2016, 1, 1))
    assert "costs" not in written
    assert [c.value for c in model.starting_changes] == ["currency", "window_start"]
    assert starting_line(model.starting_changes, "it") == (
        "Dalle impostazioni: Valuta USD · Storia dal 01/01/2016. "
        "«Torna al valore dell'esempio» li annulla."
    )
    assert starting_line(model.starting_changes, "en").startswith(
        "From Settings: Currency USD · History from 2016-01-01."
    )
    assert starting_line((), "en") == ""


def test_a_starting_value_the_analysis_refuses_writes_nothing(tmp_path: Path) -> None:
    model = _model(tmp_path)
    example = ROOT / "configs/experiments/example_construction_lab.toml"
    with pytest.raises(AppError):
        model.new_from_example("mine", example, starting={"window_start": date(2030, 1, 1)})
    assert not (tmp_path / "ws/configs/mine.toml").exists()


def test_without_starting_values_the_example_is_copied_as_it_is(tmp_path: Path) -> None:
    model = _model(tmp_path)
    example = ROOT / "configs/experiments/example_construction_lab.toml"
    path = model.new_from_example("plain", example)
    written = tomllib.loads(path.read_text(encoding="utf-8"))["parameters"]
    original = tomllib.loads(example.read_text(encoding="utf-8"))["parameters"]
    assert written == original
    assert model.starting_changes == ()
