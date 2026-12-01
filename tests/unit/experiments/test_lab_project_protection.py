"""Protected sleeves in a Portfolio Lab project (design note 17.7c, step 17.7d).

The expected configs are the note's example 5, written here by hand; the runs they stand for
are checked against direct runs of those hand-written configs, byte for byte. The comparison's
new rows are checked cell by cell against the files they name.
"""

from __future__ import annotations

import dataclasses
import hashlib
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from qrlab.cli import OK, main
from qrlab.core.errors import ValidationError
from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments import run_experiment
from qrlab.experiments.guided import stored_inputs
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.lab_cards import NOT_APPLICABLE, lab_questions
from qrlab.experiments.lab_projects import (
    FORMAT,
    PROTECTION_FORMAT,
    kind_protection,
    lab_comparison,
    lab_periods,
    project_configs,
    project_missing,
    project_workspace,
    read_project,
    write_comparison,
    write_project_configs,
)
from qrlab.experiments.workspace import create_workspace

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "examples" / "lab" / "example-protection.qrlab"
SHIPPED = ROOT / "examples" / "lab" / "example-portfolio-lab.qrlab"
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
INPUT_FILES = {
    "kf_developed": "Developed_3_Factors_CSV.zip",
    "ecb_fx": "eurofxref-hist.zip",
    "eonia": "eonia.csv",
    "estr": "estr.csv",
    "hicp": "hicp_euro_area.csv",
    "yc_9y": "yc_aaa_spot_9y.csv",
    "yc_10y": "yc_aaa_spot_10y.csv",
}
WHEN = datetime(2026, 11, 30, 12, tzinfo=UTC)
REASON = "holds a protected sleeve, which this analysis does not model"
SLEEVE = {
    "block": "developed_equity",
    "strategy": "put",
    "put_strike": 0.9,
    "roll_every": 3,
    "skew": 0.15,
    "spread_points": 1.0,
    "rate": {"source": "euro_cash"},
}


def _workspace(root: Path, text: str | None = None, *, skip: str = "") -> Path:
    """Build a workspace with the example data stored and the project in lab/."""
    create_workspace(root)
    store = RawStore(root / "data")
    for dataset, name in FILES.items():
        if dataset == skip:
            continue
        content = (BLOCK_FILES / name).read_bytes()
        store.put(content, Provenance(
            source=b.source_of(dataset), dataset=dataset, url=f"file:{dataset}",
            retrieved_at=WHEN, sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content), terms="synthetic example data",
        ))  # fmt: skip
    (root / "lab").mkdir()
    project = root / "lab" / EXAMPLE.name
    project.write_text(text or EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    return project


def _edit(text: str | None = None, **replace: str) -> str:
    text = EXAMPLE.read_text(encoding="utf-8") if text is None else text
    for old, new in replace.items():
        assert old in text, old
        text = text.replace(old, new)
    return text


def _shipped_analyses() -> str:
    """Return the shipped example's check, shocks and construction tables, as text."""
    text = SHIPPED.read_text(encoding="utf-8")
    return "\n" + text[text.index("[analyses.check]") :]


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the example protection project after running it from the command line."""
    root = tmp_path_factory.mktemp("protected")
    project = _workspace(root)
    assert main(["lab", str(project)]) == OK
    return project


# ------------------------------------------------------------------------------ the file
def test_read_the_example() -> None:
    project = read_project(EXAMPLE)
    assert FORMAT == PROTECTION_FORMAT == 3
    assert list(project.protection) == ["equity_put90"]
    assert project.protection["equity_put90"] == {
        **SLEEVE, "volatility": {"rule": "scaled", "ratio": 1.2, "window": 36}
    }  # fmt: skip
    assert project.candidates["balanced_protected"] == {"equity_put90": 0.6, "euro_gov_10y": 0.4}
    assert list(project.analyses) == ["history", "future"]
    assert read_project(SHIPPED).protection == {}  # a project without sleeves


SECOND = (
    '[protection.second]\nblock = "euro_gov_10y"\nstrategy = "put"\nput_strike = 0.9\n'
    'roll_every = 3\nvolatility = { rule = "constant", value = 0.1 }\nskew = 0.0\n'
    'spread_points = 1.0\nrate = { source = "fixed", value = 0.02 }\n'
)


@pytest.mark.parametrize(
    ("replace", "message"),
    [
        ({"format = 3": "format = 4"}, "written in format 4; this program reads format 3"),
        ({"format = 3": "format = 2"}, r"\[protection\] needs format 3 in \[project\]"),
        ({"[candidates]": SECOND + SECOND.replace("second", "third")
          + SECOND.replace("second", "fourth") + "[candidates]"},
         "at most 3 protected sleeves, got 4"),
        ({"[protection.equity_put90]": '[protection."equity put"]',
          "equity_put90 = 0.6": '"equity put" = 0.6'},
         "a sleeve's name may use letters, digits, - and _ only"),
        ({"[protection.equity_put90]": "[protection.us_equity]",
          "equity_put90 = 0.6": "us_equity = 0.6"},
         r"\[protection.us_equity\]: a sleeve's name must differ from every building block's"),
        ({"[protection.equity_put90]": "[protection.balanced]",
          "balanced_protected = { equity_put90 = 0.6": "balanced_protected = { balanced = 0.6"},
         r"\[protection.balanced\]: a sleeve's name must differ from every candidate's"),
        ({'block = "developed_equity"\nstrategy': 'block = "us_equity"\nstrategy'},
         r"protection.equity_put90: block 'us_equity' is not among the blocks"),
        ({'rule = "scaled", ratio = 1.2, window = 36':
          'rule = "realised", ratio = 1.2, window = 36'},
         r"\[protection.equity_put90\] volatility: a project's rule is constant or scaled, got "
         "'realised'"),
        ({'rule = "scaled", ratio = 1.2, window = 36': 'rule = "scaled", ratio = 1.2'},
         r"protection.equity_put90: .*window"),
        ({'rule = "scaled", ratio = 1.2, window = 36': 'rule = "scaled", ratio = 0, window = 36'},
         r"protection.equity_put90: volatility.ratio must be above 0"),
        ({'currency = "EUR"': 'currency = "USD"'},
         r"\[protection.equity_put90\] a rate from the euro cash block prices options in euros: "
         'set currency = "EUR"'),
        ({'blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]':
          'blocks = ["developed_equity", "euro_gov_10y"]'},
         r"\[protection.equity_put90\] a rate from the euro cash block needs 'euro_cash' among "
         r"the blocks when the future analysis is chosen"),
        ({"initial_value = 10000": "initial_value = 10000\nprotection = {}"},
         r"\[analyses.history\] protection: the project's \[protection\] sets it for every "
         "analysis"),
        ({"balanced_protected = { equity_put90 = 0.6": "balanced_protected = { equity_put50 = 0.6"},
         r"candidate balanced_protected: weights for blocks not chosen: \['equity_put50'\]"),
    ],
)  # fmt: skip
def test_refusals(tmp_path: Path, replace: dict[str, str], message: str) -> None:
    path = tmp_path / "p.qrlab"
    path.write_text(_edit(**replace), encoding="utf-8")
    with pytest.raises(ValidationError, match=message):
        read_project(path)


def test_the_protection_table_itself(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    start, end = text.index("[protection.equity_put90]"), text.index("[candidates]")
    path = tmp_path / "p.qrlab"
    for table, message in (
        ("protection = 3\n", r"\[protection\] must be a table of sleeves"),
        ("protection = {}\n", r"\[protection\] must be a table of sleeves"),
        ("protection = { equity_put90 = 3 }\n", r"protection.equity_put90: must be a table"),
    ):
        path.write_text(table + text[:start] + text[end:], encoding="utf-8")
        with pytest.raises(ValidationError, match=message):
            read_project(path)


def test_a_cash_rate_without_the_future_needs_no_cash_block(tmp_path: Path) -> None:
    text = _edit(**{'blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]':
                    'blocks = ["developed_equity", "euro_gov_10y"]'})  # fmt: skip
    text = text[: text.index("[analyses.future]")]
    path = tmp_path / "p.qrlab"
    path.write_text(text, encoding="utf-8")
    assert list(read_project(path).analyses) == ["history"]


def test_kind_protection_maps_the_rule() -> None:
    scaled = {**SLEEVE, "volatility": {"rule": "scaled", "ratio": 1.2, "window": 36}}
    assert kind_protection(scaled, "history") == {
        **SLEEVE, "volatility": {"rule": "realised", "window": 36, "ratio": 1.2}
    }  # fmt: skip
    assert kind_protection(scaled, "future") == {
        **SLEEVE, "volatility": {"rule": "assumed", "ratio": 1.2}
    }  # fmt: skip
    constant = {**SLEEVE, "volatility": {"rule": "constant", "value": 0.18}}
    assert kind_protection(constant, "history") == constant
    assert kind_protection(constant, "future") == constant
    assert list(kind_protection(scaled, "history")) == list(scaled)  # the keys' order kept


# --------------------------------------------------------------------------- the configs
HISTORY = {
    "capital_gains_tax": 0.26,
    "initial_value": 10000,
    "horizons": [1, 3, 5],
    "policy": {"type": "calendar", "every": 12},
    "costs": {"proportional": 0.001, "fixed": 0.0},
}


def test_the_configs_example_5(tmp_path: Path) -> None:
    project = read_project(_workspace(tmp_path / "ws"))
    workspace = project_workspace(project)
    texts = {k: tomllib.loads(v) for k, v in project_configs(project, workspace).items()}
    assert list(texts) == [
        "history-balanced.toml", "history-balanced_protected.toml", "future.toml"
    ]  # fmt: skip
    protected = texts["history-balanced_protected.toml"]
    assert protected["parameters"] == {
        "blocks": ["developed_equity", "euro_gov_10y"],
        "currency": "EUR",
        "real": True,
        "weights": {"equity_put90": 0.6, "euro_gov_10y": 0.4},
        **HISTORY,
        "protection": {"equity_put90": {
            **SLEEVE, "volatility": {"rule": "realised", "window": 36, "ratio": 1.2},
        }},
    }  # fmt: skip
    assert set(protected["inputs"]) == {"kf_developed", "ecb_fx", "eonia", "estr", "hicp",
                                        "yc_9y", "yc_10y"}  # fmt: skip
    balanced = texts["history-balanced.toml"]
    assert "protection" not in balanced["parameters"]
    assert balanced["parameters"]["weights"] == {"developed_equity": 0.6, "euro_gov_10y": 0.4}
    assert "eonia" not in balanced["inputs"]  # no sleeve, no cash: no euro cash data
    future = texts["future.toml"]["parameters"]
    assert future["blocks"] == ["developed_equity", "euro_gov_10y", "euro_cash"]
    assert future["candidates"] == {
        "balanced": {"developed_equity": 0.6, "euro_gov_10y": 0.4},
        "balanced_protected": {"equity_put90": 0.6, "euro_gov_10y": 0.4},
    }
    assert future["protection"] == {
        "equity_put90": {**SLEEVE, "volatility": {"rule": "assumed", "ratio": 1.2}}
    }
    written = write_project_configs(project, workspace)  # every config validates
    assert [p.name for p in written] == list(texts)


def test_only_the_sleeves_a_candidate_holds(tmp_path: Path) -> None:
    second = SECOND.replace("[protection.second]", "[protection.bonds_put]")
    text = _edit(**{
        "[candidates]": second + "[candidates]",
        "balanced_protected = { equity_put90 = 0.6, euro_gov_10y = 0.4 }":
            "balanced_protected = { equity_put90 = 0.6, euro_gov_10y = 0.4 }\n"
            "bonds = { developed_equity = 0.6, bonds_put = 0.4 }",
    })  # fmt: skip
    project = read_project(_workspace(tmp_path / "ws", text))
    texts = {k: tomllib.loads(v) for k, v in project_configs(project, tmp_path / "ws").items()}
    bonds = texts["history-bonds.toml"]["parameters"]
    assert bonds["blocks"] == ["developed_equity", "euro_gov_10y"]  # its sleeve's block, at 0
    assert list(bonds["protection"]) == ["bonds_put"]
    assert "eonia" not in texts["history-bonds.toml"]["inputs"]  # a fixed rate
    assert list(texts["future.toml"]["parameters"]["protection"]) == ["equity_put90", "bonds_put"]
    # a sleeve no candidate holds is in no config
    unheld = _edit(**{"[candidates]": second + "[candidates]"})
    project = read_project(_workspace(tmp_path / "ws2", unheld))
    texts = {k: tomllib.loads(v) for k, v in project_configs(project, tmp_path / "ws2").items()}
    assert list(texts["future.toml"]["parameters"]["protection"]) == ["equity_put90"]
    assert "protection" not in texts["history-balanced.toml"]["parameters"]


def test_no_sleeve_in_check_shocks_and_construction(tmp_path: Path) -> None:
    project = read_project(_workspace(tmp_path / "ws", _edit() + _shipped_analyses()))
    workspace = project_workspace(project)
    texts = {k: tomllib.loads(v) for k, v in project_configs(project, workspace).items()}
    assert list(texts) == [
        "history-balanced.toml", "history-balanced_protected.toml", "future.toml",
        "check-balanced.toml", "shocks.toml", "construction.toml",
    ]  # fmt: skip
    for name in ("shocks.toml", "construction.toml"):
        parameters = texts[name]["parameters"]
        assert list(parameters["candidates"]) == ["balanced"], name
        assert "protection" not in parameters
    assert [p.name for p in write_project_configs(project, workspace)] == list(texts)
    comparison, _ = lab_comparison(project, workspace)
    left = comparison[comparison["status"] == "not applicable"]
    assert left[["candidate", "analysis"]].to_numpy().tolist() == [
        ["balanced_protected", "check"],
        ["balanced_protected", "shocks"],
        ["balanced_protected", "construction"],
    ]
    assert set(left["row"]) == {REASON}
    assert left["value"].isna().all()
    assert set(left["run"]) == {""}
    assert set(comparison[comparison["candidate"] == "balanced"]["status"]) == {"not run"}
    # The order of the rows: each analysis's own, in the project's order.
    assert list(dict.fromkeys(comparison["analysis"])) == [
        "history", "future", "check", "shocks", "construction"
    ]  # fmt: skip


def test_no_candidate_left_writes_no_config(tmp_path: Path) -> None:
    text = _edit(**{"balanced = { developed_equity = 0.6, euro_gov_10y = 0.4 }\n": ""})
    project = read_project(_workspace(tmp_path / "ws", text + _shipped_analyses()))
    workspace = project_workspace(project)
    assert list(project_configs(project, workspace)) == [
        "history-balanced_protected.toml", "future.toml"
    ]  # fmt: skip
    comparison, _ = lab_comparison(project, workspace)
    for analysis in ("check", "shocks", "construction"):
        rows = comparison[comparison["analysis"] == analysis]
        assert rows["status"].tolist() == ["not applicable"], analysis
        assert rows["candidate"].tolist() == ["balanced_protected"]


def test_the_euro_cash_data_are_found_and_missed(tmp_path: Path) -> None:
    # stored_inputs adds EONIA and €STR for a history sleeve priced at the euro cash rate
    project = read_project(_workspace(tmp_path / "ws", skip="eonia"))
    workspace = project_workspace(project)
    history = dataclasses.replace(project, analyses={"history": project.analyses["history"]})
    assert project_missing(history, workspace) == ("eonia",)
    with pytest.raises(ValidationError, match="no stored eonia, needed by history"):
        project_configs(history, workspace)
    store = RawStore(tmp_path / "ws" / "data")
    plain = {"blocks": ["developed_equity"], "currency": "EUR", "real": False}
    sleeve = {**SLEEVE, "volatility": {"rule": "realised", "window": 36, "ratio": 1.2}}
    cash = stored_inputs("history_lab", {**plain, "protection": {"s": sleeve}}, store)
    assert cash.missing == ("eonia",)
    assert set(cash.found) == {"kf_developed", "ecb_fx", "estr"}
    fixed = {**sleeve, "rate": {"source": "fixed", "value": 0.02}}
    assert set(stored_inputs("history_lab", {**plain, "protection": {"s": fixed}}, store).found
               ) == {"kf_developed", "ecb_fx"}  # fmt: skip
    for odd in (3, {"s": 3}, {"s": {**sleeve, "rate": 3}}):  # the kind says what is wrong
        found = stored_inputs("history_lab", {**plain, "protection": odd}, store)
        assert set(found.found) == {"kf_developed", "ecb_fx"}
    # the future lab's cash block brings them already; other kinds ignore the table
    assert "eonia" not in stored_inputs("future_lab", {**plain, "protection": {"s": sleeve}},
                                        store).found  # fmt: skip


# ----------------------------------------------------------------------------- the runs
def _hand_config(tmp: Path, kind: str, name: str, parameters: str, *, seed: str = "") -> Path:
    inputs = "\n".join(f'{k} = "{(BLOCK_FILES / v).as_posix()}"' for k, v in INPUT_FILES.items())
    text = (
        f'[experiment]\nname = "{name}"\nkind = "{kind}"\nhypothesis = "by hand"\n{seed}\n'
        f"[inputs]\n{inputs}\n\n{parameters}\n"
        f'[output]\ndirectory = "{(tmp / name).as_posix()}"\n'
    )
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


HAND_HISTORY = """[parameters]
blocks = ["developed_equity", "euro_gov_10y"]
currency = "EUR"
real = true
capital_gains_tax = 0.26
initial_value = 10000
horizons = [1, 3, 5]
policy = { type = "calendar", every = 12 }
costs = { proportional = 0.001, fixed = 0.0 }
weights = { equity_put90 = 0.6, euro_gov_10y = 0.4 }

[parameters.protection.equity_put90]
block = "developed_equity"
strategy = "put"
put_strike = 0.9
roll_every = 3
volatility = { rule = "realised", window = 36, ratio = 1.2 }
skew = 0.15
spread_points = 1.0
rate = { source = "euro_cash" }
"""
HAND_FUTURE = """[parameters]
blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]
currency = "EUR"
paths = 2000
start = 2026-12-31
goal_real = 200000
percentiles = [5, 25, 50, 75, 95]
early_periods = 60
flows = [{ kind = "contribution", amount = 500, first = 0, last = 239, indexed = true }]

[parameters.candidates]
balanced = { developed_equity = 0.6, euro_gov_10y = 0.4 }
balanced_protected = { equity_put90 = 0.6, euro_gov_10y = 0.4 }

[parameters.assumptions]
method = "estimated"
window_start = 2015-01-01
window_end = 2021-12-31
engine = "student_t"
dof = 5

[parameters.plan]
initial_wealth = 50000
flow_timing = "start"
rebalance_every = 12
annual_cost = 0.002
capital_gains_tax = 0.26
wealth_tax = 0.002
horizon_years = 20

[parameters.protection.equity_put90]
block = "developed_equity"
strategy = "put"
put_strike = 0.9
roll_every = 3
volatility = { rule = "assumed", ratio = 1.2 }
skew = 0.15
spread_points = 1.0
rate = { source = "euro_cash" }
"""


def _tables(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.name != "record.json"}


def test_the_runs_equal_hand_written_configs(ran: Path, tmp_path: Path) -> None:
    results = project_workspace(read_project(ran)) / "results" / "lab" / "example-protection"
    for kind, name, body, run, seed in (
        ("history_lab", "hand-history", HAND_HISTORY, "history-balanced_protected", ""),
        ("future_lab", "hand-future", HAND_FUTURE, "future", "seed = 20261130\n"),
    ):
        config = _hand_config(tmp_path, kind, name, body, seed=seed)
        result = run_experiment(config, kinds=KINDS, overwrite=False)
        assert result.succeeded, result.record["error"]
        hand, project = _tables(tmp_path / name), _tables(results / run)
        assert list(hand) == list(project), run
        for file in hand:
            assert hand[file] == project[file], (run, file)


def test_the_comparison_copies_the_new_cells(ran: Path) -> None:
    project = read_project(ran)
    workspace = project_workspace(project)
    results = workspace / "results" / "lab" / "example-protection"
    comparison = pd.read_csv(results / "comparison.csv", keep_default_na=False)
    assert set(comparison["status"]) == {"current"}
    counts = comparison.groupby(["analysis", "candidate"], sort=False).size().to_dict()
    assert counts == {("history", "balanced"): 7, ("history", "balanced_protected"): 7 + 4,
                      ("future", "balanced"): 5, ("future", "balanced_protected"): 5}  # fmt: skip
    for row in comparison.itertuples():
        frame = pd.read_csv(results / str(row.run) / str(row.file), keep_default_na=False,
                            dtype=str)  # fmt: skip
        for part in filter(None, str(row.row).split(", ")):
            key, value = part.split("=", 1)
            frame = frame[frame[key] == value]
        if str(row.file) in ("candidates.csv", "drawdowns.csv"):
            frame = frame[frame["candidate"] == row.candidate]
        assert len(frame) == 1, row
        cell, shown = frame[str(row.measure)].iloc[0], str(row.value)
        assert (shown == cell == "") or float(shown) == float(cell), row  # "": the 5-year worst
    new = comparison[comparison["file"].isin(["protection.csv", "drawdowns.csv"])]
    assert new[["candidate", "measure", "row"]].to_numpy().tolist() == [
        ["balanced_protected", "without", "measure=annualised_return"],
        ["balanced_protected", "difference", "measure=annualised_return"],
        ["balanced_protected", "without", "measure=max_drawdown"],
        ["balanced_protected", "difference", "measure=max_drawdown"],
        ["balanced", "max_drawdown_p50", ""],
        ["balanced", "p_deeper_30", ""],
        ["balanced_protected", "max_drawdown_p50", ""],
        ["balanced_protected", "p_deeper_30", ""],
    ]


def test_the_periods_and_their_notice(ran: Path, tmp_path: Path) -> None:
    project = read_project(ran)
    workspace = project_workspace(project)
    results = workspace / "results" / "lab" / "example-protection"
    periods = pd.read_csv(results / "periods.csv", dtype=str)
    assert list(periods.columns) == ["candidate", "run", "first", "last", "periods"]
    for line in periods.itertuples():  # copied from each run's path
        path = pd.read_csv(results / str(line.run) / "path.csv", dtype=str)
        assert (line.first, line.last) == (path["date"].iloc[0], path["date"].iloc[-1])
        assert int(str(line.periods)) == len(path) - 1
    assert periods[["candidate", "first", "last"]].to_numpy().tolist() == [
        ["balanced", "2014-12-31", "2021-12-31"],
        ["balanced_protected", "2017-12-31", "2021-12-31"],
    ]  # balanced from the data's first month, the sleeve after its 36-month window
    pd.testing.assert_frame_equal(lab_periods(project, workspace).astype(str), periods)
    comparison = pd.read_csv(results / "comparison.csv", keep_default_na=False, na_values=[""])
    history = lab_questions(comparison, real=True, periods=periods)[0]
    assert history.notice("en") == (
        "The candidates' histories cover different periods (balanced from 2014-12-31, "
        "balanced_protected from 2017-12-31): set start in the history analysis to compare them "
        "over the same months."
    )
    assert history.notice("it") == (
        "Le storie dei candidati coprono periodi diversi (balanced dal 2014-12-31, "
        "balanced_protected dal 2017-12-31): imposta start nell'analisi storica per confrontarli "
        "sugli stessi mesi."
    )
    assert lab_questions(comparison, real=True)[0].notice("en") == ""  # no periods given
    ends = periods.assign(last=["2021-12-31", "2020-12-31"])
    assert lab_questions(comparison, real=True, periods=ends)[0].notice("en") == (
        "The candidates' histories cover different periods (balanced from 2014-12-31 to "
        "2021-12-31, balanced_protected from 2017-12-31 to 2020-12-31): set start and end in the "
        "history analysis to compare them over the same months."
    )
    assert "imposta start e end" in lab_questions(comparison, real=True, periods=ends)[0].notice(
        "it"
    )
    # With start where the sleeve's first roll is, the window reads the months before it:
    # both candidates run over the same months, and the notice is gone.
    copy = tmp_path / "ws"
    started = _edit(**{"initial_value = 10000": "initial_value = 10000\nstart = 2018-01-01"})
    file = _workspace(copy, started)
    one = dataclasses.replace(
        read_project(file), analyses={"history": read_project(file).analyses["history"]}
    )
    for config in write_project_configs(one, copy):
        assert main(["run", str(config)]) == OK
    same = lab_periods(one, copy)
    assert same[["candidate", "first", "last"]].to_numpy().tolist() == [
        ["balanced", "2017-12-31", "2021-12-31"],
        ["balanced_protected", "2017-12-31", "2021-12-31"],
    ]
    table, _ = lab_comparison(one, copy)
    assert lab_questions(table, real=True, periods=same)[0].notice("en") == ""
    # A second route: over the same months, the protected run's "without" is balanced's own
    # run (the sleeve replaced by its block), to the last bit.
    real = table[table["row"] == "ledger=net_real"].set_index(["candidate", "measure"])["value"]
    without = table[table["measure"] == "without"].set_index("row")["value"]
    assert without["measure=annualised_return"] == real["balanced", "annualised_return"]
    assert without["measure=max_drawdown"] == real["balanced", "max_drawdown"]


def test_periods_only_for_finished_history_runs(tmp_path: Path) -> None:
    project = read_project(_workspace(tmp_path / "ws"))
    assert lab_periods(project, tmp_path / "ws").empty
    written = write_comparison(project, tmp_path / "ws")
    assert [p.name for p in written] == ["comparison.csv"]
    folder = tmp_path / "ws" / "results" / "lab" / "example-protection"
    (folder / "periods.csv").write_text("old", encoding="utf-8")
    write_comparison(project, tmp_path / "ws")
    assert not (folder / "periods.csv").exists()


def test_the_cards(ran: Path) -> None:
    project = read_project(ran)
    workspace = project_workspace(project)
    results = workspace / "results" / "lab" / "example-protection"
    comparison = pd.read_csv(results / "comparison.csv", keep_default_na=False, na_values=[""])
    history, future = lab_questions(comparison, real=True)
    plain, protected = history.cards
    assert [v.en for v in plain.numbers] == [
        "Net annualised return, after inflation", "Deepest fall"
    ]  # fmt: skip
    assert [v.en for v in protected.numbers] == [
        "Net annualised return, after inflation", "Deepest fall",
        "Without protection: net annualised return, after inflation",
        "Without protection: deepest fall",
    ]  # fmt: skip
    assert protected.numbers[2].it == (
        "Senza protezione: rendimento annualizzato netto, al netto dell'inflazione"
    )
    without = comparison[(comparison["file"] == "protection.csv")
                         & (comparison["measure"] == "without")]  # fmt: skip
    assert [v.value for v in protected.numbers[2:]] == without["value"].tolist()
    assert [v.en for v in future.cards[0].numbers] == [
        "Chance of the goal", "Median final wealth, in today's money",
        "Median deepest fall, after inflation", "Chance of a fall beyond 30%",
    ]  # fmt: skip
    assert future.cards[1].numbers[3].it == "Probabilità di una caduta oltre il 30 %"


def test_a_not_applicable_card_gives_its_reason(tmp_path: Path) -> None:
    project = read_project(_workspace(tmp_path / "ws", _edit() + _shipped_analyses()))
    comparison, _ = lab_comparison(project, project_workspace(project))
    questions = {q.analysis: q for q in lab_questions(comparison, real=True)}
    card = questions["check"].cards[1]
    assert (card.candidate, card.status, card.numbers) == ("balanced_protected",
                                                          "not applicable", ())  # fmt: skip
    assert card.reason("en") == REASON == NOT_APPLICABLE[0]
    assert (
        card.reason("it")
        == ("detiene una sleeve protetta, che questa analisi non modella")
        == NOT_APPLICABLE[1]
    )
    assert questions["check"].cards[0].reason("en") == ""
    assert questions["shocks"].cards[1].status == "not applicable"
