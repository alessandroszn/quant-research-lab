"""The quick pages' questions on a lab project (design note 22.9), on the synthetic data."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import tomli_w

from qrlab.core.errors import QrlabError, ValidationError
from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.lab_projects import (
    LabProject,
    lab_statuses,
    project_configs,
    read_project,
    write_project_configs,
)
from qrlab.experiments.labels import Unit, format_value
from qrlab.experiments.runner import run_experiment
from qrlab.experiments.simple import (
    DEFAULT_GOAL,
    SIMPLE_ANALYSES,
    STARTING_MIXES,
    Goal,
    assumptions,
    limiting_blocks,
    missing_data,
    portfolios_tried,
    prepare_project,
    project_goal,
    runs_to_do,
    safe_name,
    set_goal,
    shared_window,
    starting_project,
)
from qrlab.experiments.simple_answers import (
    QUESTIONS,
    SimpleAnswer,
    SimpleNumber,
    month_text,
    side_by_side,
    simple_answers,
)
from qrlab.experiments.workspace import create_workspace

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "examples" / "lab" / "example-portfolio-lab.qrlab"
BLOCK_FILES = ROOT / "examples" / "data" / "blocks"
FILES = {
    "Developed_3_Factors": "Developed_3_Factors_CSV.zip",
    "eurofxref-hist": "eurofxref-hist.zip",
    "eonia": "eonia.csv",
    "estr": "estr.csv",
    "hicp_euro_area": "hicp_euro_area.csv",
    "yc_aaa_spot_9y": "yc_aaa_spot_9y.csv",
    "yc_aaa_spot_10y": "yc_aaa_spot_10y.csv",
}
WHEN = datetime(2026, 12, 17, 12, tzinfo=UTC)
GOAL = Goal(60_000, 20_000, 200, 10)


def _content(weights: dict[str, dict[str, float]] | None = None) -> dict[str, Any]:
    """Return a project as the quick pages start one: portfolios and nothing else."""
    return {
        "project": {"format": 2, "name": "mine", "seed": 7},
        "portfolio": {
            "blocks": ["developed_equity", "euro_gov_10y", "euro_cash"],
            "currency": "EUR",
            "real": True,
        },
        "candidates": weights
        or {
            "balanced": {"developed_equity": 0.6, "euro_gov_10y": 0.4, "euro_cash": 0.0},
            "growth": {"developed_equity": 0.8, "euro_gov_10y": 0.2},
        },
        "analyses": {},
    }


def _workspace(root: Path, *, skip: str = "") -> Path:
    create_workspace(root)
    (root / "lab").mkdir()
    store = RawStore(root / "data")
    for dataset, name in FILES.items():
        if dataset == skip:
            continue
        content = (BLOCK_FILES / name).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        store.put(content, Provenance(b.source_of(dataset), dataset, f"file:{dataset}", WHEN,
                                      digest, len(content), "synthetic example data"))  # fmt: skip
    return root


def _save(root: Path, content: dict[str, Any]) -> LabProject:
    path = root / "lab" / "mine.qrlab"
    path.write_text(tomli_w.dumps(content), encoding="utf-8")
    return read_project(path)


def _run(root: Path, project: LabProject, names: list[str]) -> None:
    for path in write_project_configs(project, root):
        if path.stem in names:
            assert run_experiment(path, kinds=KINDS, overwrite=True).succeeded, path.stem


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a workspace whose simple project was run once."""
    root = _workspace(tmp_path_factory.mktemp("simple") / "ws")
    content, _ = prepare_project(_content(), GOAL, root)
    project = _save(root, content)
    _run(root, project, runs_to_do(project, root))
    return root


@pytest.fixture
def copy_of_ran(ran: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(ran, tmp_path / "ws"))


def _answers(root: Path, name: str = "balanced") -> dict[str, SimpleAnswer]:
    project = read_project(root / "lab" / "mine.qrlab")
    return {a.question: a for a in simple_answers(project, root, name)}


# ------------------------------------------------------------------------- starting mixes
def test_the_starting_mixes_add_up_and_have_names_a_project_accepts() -> None:
    assert [m.en for m in STARTING_MIXES] == [
        "Cash", "Cautious", "Balanced", "Growth", "All shares", "All seasons"
    ]  # fmt: skip
    for mix in STARTING_MIXES:
        assert math.isclose(sum(mix.weights.values()), 1.0, abs_tol=1e-12)
        for name in (mix.en, mix.it):  # nothing but its spaces changes in the project
            assert safe_name(name) == name.replace(" ", "-")


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Il mio portafoglio", "Il-mio-portafoglio"),
        ("  Più azioni (80/20) ", "Piu-azioni-80-20"),
        ("a_b", "a_b"),
        ("60/40", "60-40"),
    ],
)
def test_a_name_as_the_project_keeps_it(text: str, name: str) -> None:
    assert safe_name(text) == name


@pytest.mark.parametrize("text", ["", "  ", "€ !"])
def test_a_name_of_nothing_is_refused(text: str) -> None:
    with pytest.raises(ValidationError, match="at least a letter or a digit"):
        safe_name(text)


# ------------------------------------------------------------------------------- the goal
@pytest.mark.parametrize(
    "values",
    [(0, 1, 1, 1), (1, 0, 1, 1), (1, -1, 1, 1), (1, 1, -1, 1), (1, 1, 1, 0), (1, 1, 1, 61),
     (math.nan, 1, 1, 1)],
)  # fmt: skip
def test_a_goal_no_plan_can_have(values: tuple[float, float, float, int]) -> None:
    with pytest.raises(ValidationError):
        Goal(*values)


def test_the_goal_of_a_project() -> None:
    assert project_goal(_content()) == DEFAULT_GOAL
    example = tomllib.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert project_goal(example) == Goal(200_000, 50_000, 500, 20)


@pytest.mark.parametrize("change", ["withdrawal", "two flows", "shorter", "not indexed"])
def test_a_plan_of_another_shape_is_left_alone(change: str, ran: Path) -> None:
    content = tomllib.loads((ran / "lab" / "mine.qrlab").read_text(encoding="utf-8"))
    flows = content["analyses"]["future"]["flows"]
    if change == "withdrawal":
        flows[0]["kind"] = "withdrawal"
    elif change == "two flows":
        flows.append(dict(flows[0]))
    elif change == "shorter":
        flows[0]["last"] = 11
    else:
        flows[0]["indexed"] = False
    assert project_goal(content) is None
    out, _ = prepare_project(content, None, ran)
    assert out["analyses"]["future"]["flows"] == flows


# ------------------------------------------------------------------------- the same months
def test_the_shared_months(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws")
    blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]
    alone = [shared_window([x], root, currency="EUR", real=True) for x in blocks]
    both = shared_window(blocks, root, currency="EUR", real=True)
    assert both.start == max(w.start for w in alone)
    assert both.end == min(w.end for w in alone)
    assert both.months == len(pd.period_range(both.start, both.end, freq="M"))


def test_the_block_that_shortens_the_history() -> None:
    """Shares begin in 1990, euro bonds in September 2004 (first return in October)."""
    late = date(2004, 10, 31)
    assert limiting_blocks(["developed_equity", "euro_gov_10y"], late) == ("euro_gov_10y",)
    both = ["euro_gov_5y", "developed_equity", "euro_gov_10y"]
    assert limiting_blocks(both, late) == ("euro_gov_5y", "euro_gov_10y")
    assert limiting_blocks(["euro_gov_10y"], late) == ()  # nothing else would be longer
    # The exchange rates, not a block, make this history begin in 1999.
    assert limiting_blocks(["developed_equity", "us_equity"], date(1999, 2, 28)) == ()


def test_the_missing_data(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws", skip="yc_aaa_spot_9y")
    assert missing_data(_content(), root) == ("yc_aaa_spot_9y",)
    only_shares = starting_project("Lab", "mine", {"developed_equity": 1.0})
    assert missing_data(only_shares, root) == ()


def test_a_new_project_is_one_the_library_reads(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws")
    content = starting_project("I miei", "Prudente", STARTING_MIXES[1].weights)
    content, _ = prepare_project(content, project_goal(content), root)
    project = _save(root, content)
    assert list(project.candidates) == ["Prudente"]
    assert project_goal(content) == DEFAULT_GOAL
    assert runs_to_do(project, root) == ["history-Prudente", "future", "shocks"]


def test_a_missing_dataset_is_an_error_that_names_it(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws", skip="yc_aaa_spot_9y")
    with pytest.raises(QrlabError, match="yc_aaa_spot_9y"):
        prepare_project(_content(), GOAL, root)


# ---------------------------------------------------------------------- the prepared project
def test_prepare_fills_the_three_analyses_and_changes_nothing_else(ran: Path) -> None:
    before = _content()
    given = copy.deepcopy(before)
    out, window = prepare_project(before, GOAL, ran)
    assert before == given  # never changed in place
    assert tuple(out["analyses"]) == SIMPLE_ANALYSES
    assert out["portfolio"]["blocks"] == ["developed_equity", "euro_gov_10y"]  # no cash held
    assert out["candidates"]["balanced"] == {"developed_equity": 0.6, "euro_gov_10y": 0.4}
    assert out["project"] == before["project"]
    history, future = out["analyses"]["history"], out["analyses"]["future"]
    assert (history["start"], history["end"]) == (window.start, window.end)
    assumed = future["assumptions"]
    assert (assumed["window_start"], assumed["window_end"]) == (window.start, window.end)
    assert future["start"] == window.end
    assert future["goal_real"] == 60_000
    assert future["flows"] == [
        {"kind": "contribution", "amount": 200, "first": 0, "last": 119, "indexed": True}
    ]
    assert project_goal(out) == GOAL
    again, _ = prepare_project(out, project_goal(out), ran)
    assert again == out


def test_a_goal_changed_and_changed_back_gives_the_same_project(ran: Path) -> None:
    """Regression: a short plan shortened the early years for good (2026-12-17)."""
    long, _ = prepare_project(_content(), Goal(60_000, 10_000, 200, 10), ran)
    given = copy.deepcopy(long)
    short = set_goal(long, Goal(60_000, 10_000, 200, 2))
    assert long == given  # never changed in place
    assert long["analyses"]["future"]["early_periods"] == 60
    assert short["analyses"]["future"]["early_periods"] == 24
    assert set_goal(short, Goal(60_000, 10_000, 200, 10)) == long
    long["analyses"]["future"]["early_periods"] = 36  # set on another page: kept
    assert (
        set_goal(long, Goal(60_000, 10_000, 200, 15))["analyses"]["future"]["early_periods"] == 36
    )


@pytest.mark.parametrize(
    ("value", "currency", "english", "italian"),
    [
        (28154.49, "EUR", "€28,154", "28.154 €"),
        (-1800.0, "USD", "-$1,800", "-1.800 $"),
        (725.4, "CHF", "725 CHF", "725 CHF"),
    ],
)
def test_money_is_shown_in_whole_units(
    value: float, currency: str, english: str, italian: str
) -> None:
    number = SimpleNumber("x", "x", value, Unit.MONEY, "", "", currency)
    assert (number.shown("en"), number.shown("it")) == (english, italian)


def test_prepare_keeps_what_was_set_in_the_advanced_mode(ran: Path) -> None:
    content, _ = prepare_project(_content(), GOAL, ran)
    content["analyses"]["history"]["capital_gains_tax"] = 0.125
    content["analyses"]["shocks"]["shocks"] = {"mine": {"equity": -0.5}}
    content["analyses"]["future"]["paths"] = 500
    content["analyses"]["check"] = {"left": "as it is"}
    content["sources"] = {"growth": {"left": "as it is"}}
    out, _ = prepare_project(content, GOAL, ran)
    assert out == content


def test_typed_assumptions_read_no_history_and_stay(ran: Path) -> None:
    content, _ = prepare_project(_content(), GOAL, ran)
    typed = {"method": "typed", "means": {"developed_equity": 0.05, "euro_gov_10y": 0.02}}
    content["analyses"]["future"]["assumptions"] = typed
    out, _ = prepare_project(content, GOAL, ran)
    assert out["analyses"]["future"]["assumptions"] == typed


def test_a_monthly_saving_of_zero_and_a_short_plan(ran: Path) -> None:
    goal = Goal(21_000, 20_000, 0, 2)
    out, _ = prepare_project(_content(), goal, ran)
    assert out["analyses"]["future"]["flows"] == []
    assert out["analyses"]["future"]["early_periods"] == 24  # no longer than the plan
    assert project_goal(out) == goal


def test_annual_series_are_for_the_advanced_mode(ran: Path) -> None:
    content = _content({"a": {"jst_equity_ita": 1.0}})
    content["portfolio"] = {"blocks": ["jst_equity_ita"], "currency": "native", "real": False}
    with pytest.raises(ValidationError, match="Portfolio Lab page: jst_equity_ita"):
        prepare_project(content, GOAL, ran)


# ------------------------------------------------------------------------------- the runs
def test_only_what_changed_is_to_do(copy_of_ran: Path) -> None:
    root = copy_of_ran
    project = read_project(root / "lab" / "mine.qrlab")
    assert runs_to_do(project, root) == []
    assert set(lab_statuses(project, root).values()) == {"current"}
    content = tomllib.loads(project.path.read_text(encoding="utf-8"))
    changed, _ = prepare_project(content, Goal(70_000, 20_000, 200, 10), root)
    assert runs_to_do(_save(root, changed), root) == ["future"]
    changed["candidates"]["growth"] = {"developed_equity": 0.9, "euro_gov_10y": 0.1}
    assert set(runs_to_do(_save(root, changed), root)) == {"history-growth", "future", "shocks"}


def test_the_portfolios_tried_are_the_ledgers_distinct_histories(copy_of_ran: Path) -> None:
    root = copy_of_ran
    project = read_project(root / "lab" / "mine.qrlab")
    assert portfolios_tried(project, root) == 2
    _run(root, project, ["history-balanced", "future"])  # the same again: not a new one
    assert portfolios_tried(project, root) == 2
    content = tomllib.loads(project.path.read_text(encoding="utf-8"))
    content["candidates"]["balanced"] = {"developed_equity": 0.5, "euro_gov_10y": 0.5}
    project = _save(root, content)
    _run(root, project, ["history-balanced"])
    assert portfolios_tried(project, root) == 3


def test_nothing_tried_yet(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws")
    content, _ = prepare_project(_content(), GOAL, root)
    project = _save(root, content)
    assert portfolios_tried(project, root) == 0
    answers = simple_answers(project, root, "balanced")
    assert [a.question for a in answers] == list(QUESTIONS)
    assert {a.status for a in answers} == {"not run"}
    assert all(not a.numbers and a.frame is None and not a.bars for a in answers)


# ---------------------------------------------------------------------------- the answers
def _csv(root: Path, run: str, table: str) -> pd.DataFrame:
    return pd.read_csv(root / "results" / "lab" / "mine" / run / f"{table}.csv")


def _values(answer: SimpleAnswer) -> list[float]:
    return [n.value for n in answer.numbers]


def test_how_did_it_do(ran: Path) -> None:
    answer = _answers(ran)["past"]
    assert answer.status == "current"
    summary = _csv(ran, "history-balanced", "summary").set_index("ledger").loc["net_real"]
    rolling = _csv(ran, "history-balanced", "rolling").set_index("horizon_years")
    assert _values(answer) == [
        summary["annualised_return"], summary["max_drawdown"], rolling.loc[1, "worst"],
    ]  # fmt: skip
    assert "after inflation" in answer.numbers[0].note("en")
    assert "oltre l'inflazione" in answer.numbers[0].note("it")
    path = _csv(ran, "history-balanced", "path")
    assert answer.frame is not None
    assert list(answer.frame.columns) == ["net_real"]
    assert list(answer.frame["net_real"]) == list(path["net_real"])
    assert f"€{summary['final_value']:,.0f}" in answer.text("en")
    assert "€10,000 would have become" in answer.text("en")
    assert "10.000 € sarebbero diventati" in answer.text("it")
    assert "one history only" in answer.caution("en")


def test_how_much_could_i_lose(ran: Path) -> None:
    answer = _answers(ran)["loss"]
    rolling = _csv(ran, "history-balanced", "rolling")
    enough = rolling[rolling["windows"] > 0]
    assert len(enough) < len(rolling)  # ten years do not fit in the synthetic data: left out
    assert _values(answer) == list(enough["worst"])
    falls = _csv(ran, "history-balanced", "drawdowns")["depth"]
    assert [x.value for x in answer.bars] == sorted(falls)[:5]  # the deepest first
    assert "not probabilities" in answer.caution("en")


def test_and_if_markets_crash(ran: Path) -> None:
    answer = _answers(ran, "growth")["crash"]
    table = _csv(ran, "shocks", "shocks")
    rows = table[table["candidate"] == "growth"]
    assert _values(answer) == list(rows["nominal_return"])
    assert answer.numbers[0].value == pytest.approx(-0.30 * 0.8)  # 80 % in shares fall 30 %
    assert answer.numbers[0].text("it") == "Le azioni perdono il 30 %"
    assert "-€2,400 on €10,000" in answer.numbers[0].note("en")
    assert "-2.400 € su 10.000 €" in answer.numbers[0].note("it")
    worst = min(rows["nominal_return"])
    assert f"{worst:.1%}" in answer.text("en")


def test_will_i_reach_my_goal(ran: Path) -> None:
    answer = _answers(ran)["goal"]
    row = _csv(ran, "future", "candidates").set_index("candidate").loc["balanced"]
    assert _values(answer) == [row["p_goal"], row["real_p5"], row["real_p50"], row["real_p95"]]
    changes = _csv(ran, "future", "sensitivity")
    lower = changes[(changes["candidate"] == "balanced") & (changes["change"] == "mean_down")]
    assert format_value(lower["p_goal"].iloc[0], Unit.PERCENT, "en") in answer.text("en")
    assert "Nothing checks this projection yet" in answer.caution("en")  # 22.14
    assert "€60,000 in today's money after 10 years" in answer.text("en")
    assert answer.frame is not None
    assert answer.plan is not None
    assert all(str(c).startswith("balanced_p") for c in answer.frame.columns)
    assert answer.plan.lines == ("balanced_p50",)
    assert "not a forecast" in answer.caution("en")


def test_every_text_is_there_in_both_languages(ran: Path) -> None:
    for answer in _answers(ran).values():
        for language in ("en", "it"):
            assert answer.text(language)
            assert answer.caution(language)
            assert answer.chart_title(language)
            assert all(n.text(language) and n.note(language) for n in answer.numbers)
            assert all(x.text(language) for x in answer.bars)
        assert answer.text("en") != answer.text("it")


def test_a_changed_portfolio_keeps_its_numbers_marked_as_old(copy_of_ran: Path) -> None:
    root = copy_of_ran
    content = tomllib.loads((root / "lab" / "mine.qrlab").read_text(encoding="utf-8"))
    content["candidates"]["balanced"] = {"developed_equity": 0.5, "euro_gov_10y": 0.5}
    _save(root, content)
    answers = _answers(root)
    assert {a.status for a in answers.values()} == {"stale"}
    assert all(a.numbers for a in answers.values())
    assert _answers(root, "growth")["past"].status == "current"


def _rewrite(root: Path, run: str, table: str, frame: pd.DataFrame) -> None:
    frame.to_csv(root / "results" / "lab" / "mine" / run / f"{table}.csv", index=False)


def test_the_deepest_fall_is_not_the_first_one(copy_of_ran: Path) -> None:
    """The run lists falls by date: the first version of this code quoted the earliest one."""
    falls = pd.DataFrame(
        [
            (1, "start of the data", "2009-02", "2010-02", -0.117, 16, 28),
            (2, "2021-08", "2023-10", "not recovered", -0.216, 26, None),
        ],
        columns=["drawdown", "peak", "trough", "recovery", "depth", "periods_to_trough",
                 "periods_to_recovery"],
    )  # fmt: skip
    _rewrite(copy_of_ran, "history-balanced", "drawdowns", falls)
    answer = _answers(copy_of_ran)["loss"]
    assert [x.value for x in answer.bars] == [-0.216, -0.117]
    assert answer.bars[0].text("en") == "Aug 2021 to Oct 2023: not back to its high yet"
    assert answer.bars[1].text("en") == (
        "start of the data to Feb 2009: back to its high after 28 months"
    )
    assert answer.bars[1].text("it").startswith("inizio dei dati - feb 2009")
    assert answer.text("en").startswith("The deepest fall was -21.6% (Aug 2021 to Oct 2023")


def test_no_deep_fall_and_no_loss(copy_of_ran: Path) -> None:
    falls = _csv(copy_of_ran, "history-balanced", "drawdowns").iloc[:0]
    _rewrite(copy_of_ran, "history-balanced", "drawdowns", falls)
    rolling = _csv(copy_of_ran, "history-balanced", "rolling")
    rolling.loc[0, "share_below_zero"] = 0.0
    _rewrite(copy_of_ran, "history-balanced", "rolling", rolling)
    answer = _answers(copy_of_ran)["loss"]
    assert answer.text("en") == "It never fell by more than 10%."  # and nothing about 5 years
    assert answer.text("it") == "Non è mai sceso di oltre il 10 %."
    assert answer.numbers[0].note("en") == "none of these periods lost money"


def test_a_run_that_leaves_the_portfolio_out(copy_of_ran: Path) -> None:
    for run, table in (("shocks", "shocks"), ("future", "candidates")):
        frame = _csv(copy_of_ran, run, table)
        _rewrite(copy_of_ran, run, table, frame[frame["candidate"] != "balanced"])
    answers = _answers(copy_of_ran)
    assert answers["crash"].status == "not applicable"
    assert answers["goal"].status == "not applicable"
    assert answers["past"].status == "current"


def test_a_shock_with_another_size_is_not_called_by_the_standard_words(copy_of_ran: Path) -> None:
    record_path = copy_of_ran / "results" / "lab" / "mine" / "shocks" / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["config"]["content"]["parameters"]["shocks"]["equities_down"] = {"equity": -0.5}
    record_path.write_text(json.dumps(record), encoding="utf-8")
    answer = _answers(copy_of_ran)["crash"]
    assert answer.numbers[0].text("it") == "Equities down"
    assert answer.numbers[1].text("it") == "I tassi salgono di 2 punti"


@pytest.mark.parametrize(
    ("assumed", "words"),
    [
        ({"method": "typed"}, "typed assumptions"),
        ({"method": "estimated", "window_start": "2015-01-31", "window_end": "2021-12-31"},
         "its assumptions come from the past from Jan 2015 to Dec 2021"),
    ],
)  # fmt: skip
def test_the_model_is_named_by_its_assumptions(
    copy_of_ran: Path, assumed: dict[str, str], words: str
) -> None:
    folder = copy_of_ran / "results" / "lab" / "mine" / "future"
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    record["config"]["content"]["parameters"]["assumptions"] = assumed
    del record["outputs"]["sensitivity.csv"]
    (folder / "record.json").write_text(json.dumps(record), encoding="utf-8")
    answer = _answers(copy_of_ran)["goal"]
    assert words in answer.caution("en")
    assert "1 point a year lower" not in answer.text("en")  # no such table: not said


def test_nominal_results_say_so(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws")
    content = _content({"balanced": {"developed_equity": 0.6, "euro_gov_10y": 0.4}})
    content["portfolio"]["real"] = False
    content, _ = prepare_project(content, GOAL, root)
    project = _save(root, content)
    _run(root, project, ["history-balanced"])
    answer = _answers(root)["past"]
    summary = _csv(root, "history-balanced", "summary").set_index("ledger").loc["net_nominal"]
    assert answer.numbers[0].value == summary["annualised_return"]
    assert "inflation not taken off" in answer.numbers[0].note("en")
    assert " money" not in answer.text("en")


def test_months_in_words() -> None:
    assert month_text("2007-10", "en") == "Oct 2007"
    assert month_text("2007-10-31", "it") == "ott 2007"
    assert month_text(date(2020, 1, 31), "it") == "gen 2020"
    assert month_text("1995", "en") == "1995"
    assert month_text("2007-13", "en") == "2007-13"
    assert month_text("start of the data", "en") == "start of the data"


# ------------------------------------------------------------------------- side by side
def test_side_by_side_copies_the_answers(ran: Path) -> None:
    project = read_project(ran / "lab" / "mine.qrlab")
    found = side_by_side(project, ran, ["growth", "balanced"])
    assert found.names == ("growth", "balanced")
    assert found.to_run == ()
    for row in found.rows:
        for name, cell in zip(found.names, row.cells, strict=True):
            assert cell == _answers(ran, name)[row.question].numbers[row.number]
    assert [r.question for r in found.rows] == ["past"] * 3 + ["crash"] * 4 + ["goal"] * 4
    assert found.frame is not None
    assert list(found.frame.columns) == ["growth", "balanced"]
    path = _csv(ran, "history-growth", "path")["net_real"]
    assert list(found.frame["growth"]) == list(path)


def test_histories_of_different_lengths_share_their_months(copy_of_ran: Path) -> None:
    root = copy_of_ran
    project = read_project(root / "lab" / "mine.qrlab")
    before = side_by_side(project, root, ["growth", "balanced"])
    assert before.same_dates
    assert before.frame is not None
    assert before.chart_title("en") == _answers(root)["past"].chart_title("en")
    # Growth loses its last month: the chart stops there, the numbers stay each history's own.
    path = root / "results" / "lab" / "mine" / "history-growth" / "path.csv"
    rows = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(rows[:-1]), encoding="utf-8")
    after = side_by_side(project, root, ["growth", "balanced"])
    assert not after.same_dates
    assert after.rows == before.rows
    assert after.frame is not None
    pd.testing.assert_frame_equal(after.frame, before.frame.iloc[:-1], check_freq=False)
    # One that starts later grew from another month's sum: no common chart.
    path.write_text("".join([rows[0], *rows[2:]]), encoding="utf-8")
    assert side_by_side(project, root, ["growth", "balanced"]).frame is None


def test_side_by_side_with_one_not_run_yet(copy_of_ran: Path) -> None:
    root = copy_of_ran
    content = tomllib.loads((root / "lab" / "mine.qrlab").read_text(encoding="utf-8"))
    content["candidates"]["shares"] = {"developed_equity": 1.0}
    found = side_by_side(_save(root, content), root, ["balanced", "shares"])
    assert found.to_run == ("balanced", "shares")  # the shocks and the future are of the project
    assert found.frame is None
    assert all(r.cells[0] is not None and r.label == r.cells[0] for r in found.rows)
    assert all(r.cells[1] is None for r in found.rows)


def test_side_by_side_of_nothing(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws")
    content, _ = prepare_project(_content(), GOAL, root)
    found = side_by_side(_save(root, content), root, ["balanced", "growth"])
    assert found.rows == ()
    assert found.frame is None
    assert found.to_run == ("balanced", "growth")


# ------------------------------------------------------------------------ same as the CLI
def test_the_configs_are_the_projects_own(ran: Path) -> None:
    """The quick pages have no run of its own: the configs are those of `qrlab lab`."""
    project = read_project(ran / "lab" / "mine.qrlab")
    names = {Path(name).stem for name in project_configs(project, ran)}
    assert names == {"history-balanced", "history-growth", "shocks", "future"}


def test_the_assumptions_are_the_projects_own_values(ran: Path) -> None:
    content, _ = prepare_project(_content(), GOAL, ran)
    content["analyses"]["history"]["capital_gains_tax"] = 0.125
    english = " ".join(assumptions(content, "en"))
    assert "12.5% tax on realised gains" in english
    assert "every 12 months" in english
    assert "0.2% a year of fund costs" in english
    italian = assumptions(content, "it")
    assert len(italian) == len(assumptions(content, "en")) == 4
    content["analyses"]["history"]["policy"] = {"type": "none"}
    assert len(assumptions(content, "it")) == 3
    assert len(assumptions(_content(), "it")) == 1  # only what holds without any analysis


def test_the_shared_months_with_an_older_euro(tmp_path: Path) -> None:
    """Design note 22.16: the choice reaches the files asked for and the shared months."""
    root = _workspace(tmp_path)
    content = _content()
    content["portfolio"]["euro_before_1999"] = "ecu"
    assert set(missing_data(content, root)) == {"WS_XRU", "WS_LONG_CPI"}
    with pytest.raises(QrlabError, match="WS_"):
        shared_window(["developed_equity"], root, currency="EUR", real=True, euro_before_1999="ecu")
