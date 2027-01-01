"""Kind ``economy`` end to end on its examples, and its refusals (design note 22.22, D)."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.data.store import RawStore
from qrlab.experiments import run_experiment
from qrlab.experiments.answers import answer
from qrlab.experiments.dataset_names import dataset_name
from qrlab.experiments.examples import create_example_workspace
from qrlab.experiments.guided import stored_inputs
from qrlab.experiments.headlines import chart_plan, headlines
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _economy_files as ef
from qrlab.experiments.labels._economy import INDICATORS, LINES

NOW = datetime(2026, 12, 31, tzinfo=UTC)
ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
SERIES = {"indicator": "house_prices", "lines": ["IT", "DE"]}
MIX = {
    "blocks": ["developed_equity", "euro_gov_10y"],
    "weights": {"developed_equity": 0.6, "euro_gov_10y": 0.4},
    "currency": "EUR",
}


def _run(tmp: Path, name: str, replace: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Run an example; return its tables, read back, with its record and notice."""
    text = (CONFIGS / name).read_text(encoding="utf-8").replace('"../../', f'"{ROOT.as_posix()}/')
    given = tomllib.loads(text)["output"]["directory"]
    out = tmp / "out"
    text = text.replace(f'"{given}"', f'"{out.as_posix()}"')
    for old, new in (replace or {}).items():
        assert old in text, old
        text = text.replace(old, new)
    config = tmp / name
    config.write_text(text, encoding="utf-8")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    tables = {p.stem: pd.read_csv(p) for p in out.glob("*.csv")}
    assert {o["tag"] for n, o in record["outputs"].items() if n.endswith(".csv")} == {"descriptive"}
    return {**tables, "out": out, "record": record,
            "notice": (out / "NOTICE.txt").read_text(encoding="utf-8")}  # fmt: skip


def test_an_index_starts_at_100_and_the_falls_are_marked(tmp_path: Path) -> None:
    run = _run(tmp_path, "example_economy.toml")
    levels = run["levels"].set_index("date")
    assert levels.iloc[0].tolist() == pytest.approx([100.0] * 4)
    italy = levels["IT"]
    summary = run["summary"].set_index("line").loc["IT"]
    assert summary["change_1y"] == pytest.approx(italy.iloc[-1] / italy.iloc[-5] - 1.0)
    assert summary["change_5y"] == pytest.approx(italy.iloc[-1] / italy.iloc[-21] - 1.0)
    assert summary["below_highest"] == pytest.approx(italy.iloc[-1] / italy.max() - 1.0)
    falls = run["falls"]
    assert falls["depth"].is_monotonic_increasing  # the deepest first
    assert len(run["around_falls"]) == len(falls) * 4
    # The value at the start is the last quarter on or before the month the fall began.
    began = str(falls["began"].iloc[0])
    at = italy[italy.index.str[:7] <= began]
    row = run["around_falls"].iloc[0]
    assert row["line"] == "IT"
    assert row["change_before"] == pytest.approx(at.iloc[-1] / at.iloc[-5] - 1.0)
    assert row["higher_than"] == pytest.approx((at.iloc[:-1] < at.iloc[-1]).mean())
    marked = {k: v["value"] for k, v in run["record"]["scalars"].items()}
    assert [v[:7] for v in marked.values()] == falls["began"].tolist()
    assert "Every line is 100 at 2005-03" in run["notice"]
    assert "nothing is tested" in run["notice"]
    said = answer(run["out"])
    assert said is not None
    assert said.it.startswith("Prezzi delle case, variazione nell'ultimo anno: Italia ")
    assert "Quando è iniziata la caduta peggiore del portafoglio" in said.it
    assert headlines(run["out"])[0].en == "Italy: change in a year"
    plan = chart_plan("economy", run["levels"].set_index("date"), run["record"])
    assert plan is not None
    assert plan.table == "levels"
    assert [value for _, value in plan.references] == list(marked.values())
    assert len({reference.it for reference, _ in plan.references}) == 1  # one entry in the legend


def test_a_share_is_shown_as_it_is_and_needs_no_portfolio(tmp_path: Path) -> None:
    run = _run(
        tmp_path,
        "example_economy_debts.toml",
        {"[parameters.series]": "start = 2010-01-01\nend = 2020-12-31\n[parameters.series]"},
    )
    assert "levels" not in run
    assert "falls" not in run
    shares = run["shares"].set_index("date")
    assert (shares.index[0], shares.index[-1]) == ("2010-03-31", "2020-12-31")
    italy = shares["IT"]
    row = run["summary"].set_index("line").loc["IT"]
    assert row["latest_share"] == pytest.approx(italy.iloc[-1])
    assert row["difference_1y"] == pytest.approx(italy.iloc[-1] - italy.iloc[-5])  # points
    said = answer(run["out"])
    assert said is not None
    assert said.en.startswith("Public debt, over GDP, last value: Italy ")
    plan = chart_plan("economy", shares, run["record"])
    assert plan is not None
    assert plan.table == "shares"
    assert plan.references == ()


def test_a_daily_index_is_the_average_of_whole_months(tmp_path: Path) -> None:
    run = _run(tmp_path, "example_economy_stress.toml")
    shares = run["shares"].set_index("date")
    text = (ROOT / "examples/data/blocks/ciss.csv").read_text(encoding="utf-8").splitlines()
    days = [line.split(",") for line in text if line.startswith("CISS.D.IT.")]
    march = [float(value) for _, _, day, value in days if day.startswith("2020-03")]
    assert shares.loc["2020-03-31", "IT"] == pytest.approx(sum(march) / len(march))
    assert days[-1][2].startswith("2022-01")  # a month begun, left out
    assert shares.index[-1] == "2021-12-31"
    assert "average of the month's days" in run["notice"]


def test_the_history_starts_with_the_first_value_shown(tmp_path: Path) -> None:
    run = _run(tmp_path, "example_economy.toml",
               {"falls = 3": "falls = 1\nstart = 2018-01-01"})  # fmt: skip
    assert "The portfolio's months are 2018-04 to 2021-12." in run["notice"]
    assert len(run["falls"]) == 1
    # The past a fall is compared with is the whole one, not only what is shown.
    assert run["around_falls"]["change_before"].notna().all()


@pytest.mark.parametrize(
    ("parameters", "words"),
    [
        ({}, "series"),
        ({"series": {**SERIES, "indicator": "homes"}}, "indicator"),
        ({"series": {**SERIES, "lines": []}}, "at least one"),
        ({"series": {**SERIES, "lines": ["IT", "XX"]}}, r"house_prices has no \['XX'\]"),
        ({"series": {**SERIES, "lines": ["IT", "IT"]}}, "listed twice"),
        ({"series": {**SERIES, "lines": list(ef.INDICATORS["house_prices"].lines[:9])}}, "most 8"),
        ({"series": SERIES, "falls": 3}, "go with a portfolio"),
        ({"series": SERIES, "blocks": ["euro_cash"]}, "missing"),
        ({"series": SERIES, **MIX, "falls": 6}, "at most 5"),
        ({"series": SERIES, **MIX, "currency": "native"}, "one currency"),
        ({"series": SERIES, **MIX, "weights": {"developed_equity": 0.6}}, "add up to 1"),
    ],
)
def test_wrong_settings_are_refused(parameters: dict[str, object], words: str) -> None:
    with pytest.raises(ValidationError, match=words):
        KINDS["economy"].parse(parameters)


def test_dates_in_the_wrong_order_and_missing_files_are_refused() -> None:
    kind = KINDS["economy"]
    days = tomllib.loads("start = 2020-01-01\nend = 2019-01-01")
    with pytest.raises(ValidationError, match="must not be after"):
        kind.parse({"series": SERIES, **days})
    assert kind.check_inputs is not None
    with pytest.raises(ValidationError, match="house_prices needs"):
        kind.check_inputs(kind.parse({"series": SERIES}), frozenset({"bis_credit"}))
    with pytest.raises(ValidationError, match="kf_developed"):
        kind.check_inputs(kind.parse({"series": SERIES, **MIX}), frozenset({"bis_houses"}))


def test_the_files_are_found_in_the_store(tmp_path: Path) -> None:
    store = RawStore(create_example_workspace(ROOT, tmp_path / "ws", now=NOW) / "data")
    alone = stored_inputs("economy", {"series": SERIES}, store)
    assert set(alone.found) == {"bis_houses"}
    both = stored_inputs("economy", {"series": SERIES, **MIX}, store)
    assert set(both.found) == {"bis_houses", "kf_developed", "ecb_fx", "yc_9y", "yc_10y"}
    offices = {"indicator": "commercial_prices", "lines": ["IT"]}
    assert stored_inputs("economy", {"series": offices}, store).missing == ("WS_CPP",)
    assert stored_inputs("economy", {}, store).found == {}
    assert stored_inputs("economy", {"series": SERIES, **MIX, "blocks": ["nope"]}, store).problem


def test_every_indicator_and_line_has_a_name_in_both_languages() -> None:
    assert set(INDICATORS) == set(ef.INDICATORS)
    lines = {line for spec in ef.INDICATORS.values() for line in spec.lines}
    assert lines == set(LINES)
    for spec in ef.INDICATORS.values():
        assert len(set(spec.lines)) == len(spec.lines)
        for language in ("en", "it"):
            assert dataset_name(spec.dataset, language) != spec.dataset
