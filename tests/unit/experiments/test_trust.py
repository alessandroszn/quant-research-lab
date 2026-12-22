"""What the check says of a project's projection, and the check a project starts with (22.14)."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import tomli_w

from qrlab.core.errors import ValidationError
from qrlab.experiments import trust as module
from qrlab.experiments.lab_projects import LabProject, read_project
from qrlab.experiments.trust import starting_check, trust, with_estimation_error
from qrlab.lab import origins, separate_dates

ASSUMED = {
    "method": "bootstrap", "mean_block_length": 12, "estimation_uncertainty": True,
    "window_start": date(2004, 10, 1), "window_end": date(2026, 10, 31),
}  # fmt: skip
METHOD = {"method": "bootstrap", "mean_block_length": 12, "estimation_uncertainty": True}
STUDENT = {"method": "estimated", "engine": "student_t", "dof": 5}


def _content(
    methods: Mapping[str, object] | None = None, *, assumed: Mapping[str, object] = ASSUMED,
    years: int = 20, window: int = 3, block: str = "developed_equity",
) -> dict[str, Any]:  # fmt: skip
    content: dict[str, Any] = {
        "project": {"format": 2, "name": "mine", "seed": 7},
        "portfolio": {"blocks": [block], "currency": "EUR", "real": True},
        "candidates": {"calm": {block: 1.0}, "bold": {block: 1.0}},
        "analyses": {
            "future": {"assumptions": dict(assumed), "plan": {"horizon_years": years}},
        },
    }
    if methods is not None:
        content["analyses"]["check"] = {
            "window_years": window, "horizons_years": [1], "origin_every": 1, "bands": [80, 90],
            "paths": 1000, "methods": dict(methods),
        }  # fmt: skip
    return content


def _project(root: Path, content: Mapping[str, Any]) -> LabProject:
    path = root / "lab" / "mine.qrlab"
    path.parent.mkdir(exist_ok=True)
    path.write_text(tomli_w.dumps(content), encoding="utf-8")
    return read_project(path)


def _coverage(root: Path, name: str, *rows: tuple[str, int, float, float, int]) -> None:
    folder = root / "results" / "lab" / "mine" / f"check-{name}"
    folder.mkdir(parents=True, exist_ok=True)
    columns = ["method", "horizon_years", "band", "observed", "independent_origins"]
    pd.DataFrame(rows, columns=columns).to_csv(folder / "coverage.csv")
    (folder / "record.json").write_text(json.dumps({}), encoding="utf-8")


@pytest.fixture
def statuses(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    found = {"check-calm": "current", "check-bold": "current"}
    monkeypatch.setattr(module, "lab_statuses", lambda project, workspace: found)
    return found


def test_separate_dates_by_hand_and_against_the_origins() -> None:
    # 265 months, a window of 36 and one of embargo: 228 left, 19 years or no 20 years.
    assert separate_dates(265, window=36, horizon=12) == 19
    assert separate_dates(265, window=36, horizon=240) == 0
    assert separate_dates(30, window=36, horizon=12) == 0
    index = pd.date_range("2001-01-31", periods=100, freq="ME")
    found = origins(index, window=24, expanding=False, step=12, horizon=12)
    assert separate_dates(100, window=24, horizon=12) == len(found) == 6
    with pytest.raises(ValidationError, match="at least 1"):
        separate_dates(10, window=0, horizon=1)


def test_the_check_starts_from_the_projection() -> None:
    table = starting_check(_content())
    assert table is not None
    assert table["methods"] == {"projection": METHOD}
    # 265 months: 264 - 120 leave 144, twelve years; the ten years after them hold 10 dates.
    assert table["window_years"] == 12
    assert separate_dates(265, window=144, horizon=12) == 10
    assert (table["horizons_years"], table["bands"]) == ([1], [50, 80, 90])
    short = ASSUMED | {"window_start": date(2020, 1, 1), "window_end": date(2024, 12, 31)}
    table = starting_check(_content(assumed=short))
    assert table is not None
    assert table["window_years"] == 2  # 60 months hold no ten dates: two of them instead
    yearly = ASSUMED | {"window_start": date(1901, 1, 1), "window_end": date(1950, 12, 31)}
    table = starting_check(_content(assumed=yearly, block="jst_equity_ita"))
    assert table is not None
    assert table["window_years"] == 39  # 50 years, one of embargo, ten dates


def test_no_check_to_start_from() -> None:
    tiny = ASSUMED | {"window_start": date(2024, 1, 1), "window_end": date(2024, 12, 31)}
    assert starting_check(_content(assumed=tiny)) is None
    assert starting_check(_content(assumed={"method": "typed"})) is None
    empty = _content()
    empty["analyses"] = {}
    assert starting_check(empty) is None


def test_new_assumptions_count_the_estimates_error() -> None:
    given = {"method": "bootstrap", "mean_block_length": 6}
    kept = copy.deepcopy(given)
    assert with_estimation_error(given) == given | {"estimation_uncertainty": True}
    assert given == kept
    off = {"method": "estimated", "estimation_uncertainty": False}
    assert with_estimation_error(off) == off
    assert with_estimation_error({"method": "regimes"}) == {"method": "regimes"}


def test_the_same_method(tmp_path: Path, statuses: dict[str, str]) -> None:
    project = _project(tmp_path, _content({"other": STUDENT, "projection": METHOD}))
    _coverage(tmp_path, "calm", ("other", 1, 90.0, 0.5, 19), ("projection", 1, 80.0, 0.6, 19),
              ("projection", 1, 90.0, 0.779, 19))  # fmt: skip
    en, it = trust(project, tmp_path, ["calm"])
    assert en == (
        "In the past the 90% bands held 77.9% of the outcomes 1 year ahead (19 separate dates). "
        "The check learned from 3 years at a time, the projection from 22 years. At 20 years ahead "
        "nothing was checked: this history holds no separate date."
    )
    assert it == (
        "In passato le bande al 90 % hanno contenuto il 77,9 % dei risultati a 1 anno (19 date "
        "separate). La verifica ha imparato da 3 anni alla volta, la previsione da 22 anni. A 20 "
        "anni di distanza non è stato verificato nulla: questa storia non contiene nessuna data "
        "separata."
    )


def test_another_method_several_portfolios_and_an_old_check(
    tmp_path: Path, statuses: dict[str, str]
) -> None:
    project = _project(tmp_path, _content({"estimated": STUDENT}, years=5))
    statuses["check-bold"] = "stale"
    _coverage(tmp_path, "calm", ("estimated", 1, 90.0, 0.72, 19))
    _coverage(tmp_path, "bold", ("estimated", 1, 90.0, 0.775, 24))
    en, it = trust(project, tmp_path, ["calm", "bold"])
    assert "Calm 72.0%, Bold 77.5% (at least 19 separate dates)" in en
    assert "Calm 72,0 %, Bold 77,5 % (almeno 19 date separate)" in it
    assert "The project changed after this check." in en
    assert "judges another method" in en
    assert "un altro metodo" in it
    assert "At 5 years ahead nothing was checked: this history holds 3 separate dates." in en


def test_the_projections_own_horizon_is_preferred(tmp_path: Path, statuses: dict[str, str]) -> None:
    project = _project(tmp_path, _content({"projection": METHOD}, years=3))
    _coverage(tmp_path, "calm", ("projection", 1, 80.0, 0.7, 19), ("projection", 3, 80.0, 0.6, 6))
    en, _ = trust(project, tmp_path, ["calm"])
    assert en.startswith("In the past the 80% bands held 60.0% of the outcomes 3 years ahead")
    assert "nothing was checked" not in en


def test_a_setting_left_out_is_off(tmp_path: Path, statuses: dict[str, str]) -> None:
    plain = {"method": "bootstrap", "mean_block_length": 12}
    off = ASSUMED | {"estimation_uncertainty": False}
    project = _project(tmp_path, _content({"plain": plain}, assumed=off))
    _coverage(tmp_path, "calm", ("plain", 1, 90.0, 0.8, 1))
    en, it = trust(project, tmp_path, ["calm"])
    assert "another method" not in en
    assert "(1 separate date)" in en
    assert "(1 data separata)" in it


def test_typed_assumptions_have_no_window(tmp_path: Path, statuses: dict[str, str]) -> None:
    typed = {"method": "typed", "engine": "normal", "means": {"developed_equity": 0.05},
             "volatilities": {"developed_equity": 0.15}, "correlation": [[1.0]],
             "inflation": 0.02}  # fmt: skip
    project = _project(tmp_path, _content({"typed": typed}, assumed=typed))
    _coverage(tmp_path, "calm", ("typed", 1, 90.0, 0.8, 19))
    en, _ = trust(project, tmp_path, ["calm"])
    assert en == (
        "In the past the 90% bands held 80.0% of the outcomes 1 year ahead (19 separate dates)."
    )


def test_nothing_to_say_and_nothing_checked(tmp_path: Path, statuses: dict[str, str]) -> None:
    without = _content()
    without["analyses"] = {"shocks": {}}
    assert trust(_project(tmp_path, without), tmp_path, ["calm"]) == ("", "")
    en, it = trust(_project(tmp_path, _content()), tmp_path, ["calm"])
    assert "add the analysis" in en
    assert "aggiungi l'analisi" in it
    project = _project(tmp_path, _content({"projection": METHOD}))
    statuses["check-calm"] = "failed"
    _coverage(tmp_path, "bold", ("projection", 1, 90.0, float("nan"), 0))
    en, it = trust(project, tmp_path, ["calm", "bold"])
    assert "has not been checked against the past yet" in en
    assert "non è ancora stata verificata" in it
