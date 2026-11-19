"""Earlier runs kept, listed and compared (design note 14.6b, step R10).

The runner moves the outputs a run replaces into ``results/.history/<folder>/<finished>/``
and keeps the newest ones; two runs of one analysis are compared by their headline numbers
and by what changed between them. Every expected value below is worked out by hand.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments import (
    ExperimentKind,
    ExperimentOutput,
    RunContext,
    Tagged,
    require_keys,
    run_experiment,
)
from qrlab.experiments.history import (
    HISTORY,
    KEEP_EARLIER_RUNS,
    HeadlineChange,
    compare_runs,
    earlier_runs,
    format_difference,
    keep_earlier_run,
    run_stamp,
)
from qrlab.experiments.labels import Unit


def _parse(parameters: Mapping[str, object]) -> float:
    require_keys(parameters, required={"scale"}, optional={"fail"}, where="[parameters]")
    scale = float(parameters["scale"])  # type: ignore[arg-type]
    return -scale if parameters.get("fail") else scale


def _scale(context: RunContext) -> ExperimentOutput:
    scale = float(context.parameters)  # type: ignore[arg-type]
    if scale < 0:
        raise RuntimeError("the test kind was asked to fail")
    values = pd.read_csv(context.inputs["data"])["x"] * scale  # 1 + 2 + 3 = 6, times scale
    return ExperimentOutput(
        tables={"scaled": Tagged(values.to_frame(), "descriptive")},
        scalars={"total": Tagged(float(values.sum()), "in_sample")},
    )


KINDS = {"scale": ExperimentKind("scale", "Multiply", ("data",), False, ("scale",), _parse, _scale)}


def _write(tmp: Path, *, scale: str = "2.0", extra: str = "") -> Path:
    (tmp / "data.csv").write_text("x\n1\n2\n3\n", encoding="utf-8")
    config = tmp / "experiment.toml"
    config.write_text(
        f'[experiment]\nname = "demo"\nkind = "scale"\nhypothesis = "descriptive"\n\n'
        f'[inputs]\ndata = "data.csv"\n\n[parameters]\nscale = {scale}\n{extra}\n'
        f'[output]\ndirectory = "results/demo"\n',
        encoding="utf-8",
    )
    return config


# ------------------------------------------------------------------------------ the stamp
def test_the_stamp_is_the_finish_time_in_utc() -> None:
    assert run_stamp("2026-11-19T10:29:06.248267+00:00") == "20261119T102906248267Z"
    assert run_stamp("2026-11-19T11:29:06+01:00") == "20261119T102906000000Z"  # one hour east
    with pytest.raises(ValueError, match="time zone"):
        run_stamp("2026-11-19T10:29:06")  # a naive time cannot be ordered with the others


# ------------------------------------------------------------------------- kept by the runner
def _total(folder: Path) -> float:
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    return float(record["scalars"]["total"]["value"])


def test_the_runner_keeps_what_it_replaces(tmp_path: Path) -> None:
    out = tmp_path / "results" / "demo"
    assert earlier_runs(out) == []  # nothing run yet
    first = run_experiment(_write(tmp_path, scale="2.0"), kinds=KINDS, overwrite=False)
    assert earlier_runs(out) == []  # nothing replaced yet
    second = run_experiment(_write(tmp_path, scale="3.0"), kinds=KINDS, overwrite=True)
    run_experiment(_write(tmp_path, scale="4.0"), kinds=KINDS, overwrite=True)
    kept = earlier_runs(out)
    assert [_total(k.folder) for k in kept] == [18.0, 12.0]  # 3 x 6, then 2 x 6: newest first
    assert [k.finished for k in kept] == [second.record["finished"], first.record["finished"]]
    assert kept[0].folder == out.parent / HISTORY / "demo" / run_stamp(second.record["finished"])
    assert kept[0].status == "success"
    assert kept[0].config_sha256 == second.record["config"]["sha256"]
    assert _total(out) == 24.0  # the latest stays where it was
    assert not (out.parent / ".demo.old").exists()
    assert KEEP_EARLIER_RUNS == 20


def test_a_failed_run_is_kept_too(tmp_path: Path) -> None:
    run_experiment(_write(tmp_path, extra="fail = true"), kinds=KINDS, overwrite=False)
    run_experiment(_write(tmp_path), kinds=KINDS, overwrite=True)
    (kept,) = earlier_runs(tmp_path / "results" / "demo")
    assert kept.status == "failure"


def test_when_keeping_fails_the_run_still_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_experiment(_write(tmp_path), kinds=KINDS, overwrite=False)
    rename = Path.rename

    def locked(self: Path, target: Path) -> Path:
        if HISTORY in Path(target).parts:
            raise OSError("a file is open")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", locked)
    result = run_experiment(_write(tmp_path, scale="3.0"), kinds=KINDS, overwrite=True)
    assert result.succeeded
    assert earlier_runs(result.output_dir) == []  # deleted as before this step
    assert not (result.output_dir.parent / ".demo.old").exists()


def _fake_run(folder: Path, finished: str, status: str = "success") -> Path:
    folder.mkdir(parents=True)
    record = {"finished": finished, "status": status, "config": {"sha256": finished[:4]}}
    (folder / "record.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def test_only_the_newest_are_kept(tmp_path: Path) -> None:
    out = tmp_path / "results" / "demo"
    for day in (1, 2, 3):
        old = _fake_run(tmp_path / f"old{day}", f"2026-11-0{day}T10:00:00+00:00")
        assert keep_earlier_run(old, out, keep=2)
        assert not old.exists()  # moved, not copied
    assert [k.finished[:10] for k in earlier_runs(out)] == ["2026-11-03", "2026-11-02"]


def test_what_is_not_kept(tmp_path: Path) -> None:
    out = tmp_path / "results" / "demo"
    assert not keep_earlier_run(tmp_path / "missing", out, keep=2)
    no_record = tmp_path / "no_record"
    no_record.mkdir()
    assert not keep_earlier_run(no_record, out, keep=2)  # not a run: the caller deletes it
    unreadable = tmp_path / "unreadable"
    unreadable.mkdir()
    (unreadable / "record.json").write_text("{", encoding="utf-8")
    assert not keep_earlier_run(unreadable, out, keep=2)
    naive = _fake_run(tmp_path / "naive", "2026-11-01T10:00:00")
    assert not keep_earlier_run(naive, out, keep=2)
    twice = "2026-11-01T10:00:00+00:00"
    assert keep_earlier_run(_fake_run(tmp_path / "a", twice), out, keep=2)
    assert not keep_earlier_run(_fake_run(tmp_path / "b", twice), out, keep=2)  # same time
    assert len(earlier_runs(out)) == 1


def test_unreadable_kept_runs_are_skipped(tmp_path: Path) -> None:
    out = tmp_path / "results" / "demo"
    keep_earlier_run(_fake_run(tmp_path / "a", "2026-11-01T10:00:00+00:00"), out, keep=5)
    broken = out.parent / HISTORY / "demo" / "20261102T100000000000Z"
    broken.mkdir()
    (broken / "record.json").write_text("not json", encoding="utf-8")
    (out.parent / HISTORY / "demo" / "a_file.txt").write_text("x", encoding="utf-8")
    assert [k.finished for k in earlier_runs(out)] == ["2026-11-01T10:00:00+00:00"]


# ------------------------------------------------------------------------------ comparing
def _run(
    folder: Path,
    *,
    name: str = "plan",
    kind: str = "future_lab",
    scalars: dict[str, object] | None = None,
    parameters: dict[str, object] | None = None,
    inputs: dict[str, str] | None = None,
    seed: object = 1,
    code: dict[str, object] | None = None,
    status: str = "success",
    finished: str = "2026-11-19T10:00:00+00:00",
) -> Path:
    folder.mkdir(parents=True)
    record: dict[str, Any] = {
        "experiment": {"name": name, "kind": kind},
        "status": status,
        "outputs": {},
        "scalars": {k: {"value": v, "tag": "descriptive"} for k, v in (scalars or {}).items()},
        "config": {"content": {"parameters": parameters or {}}, "sha256": "x"},
        "inputs": {k: {"given": f"{k}.csv", "sha256": v} for k, v in (inputs or {}).items()},
        "seed": seed,
        "code": code or {"git_commit": "abc", "qrlab": "1.2.0"},
        "finished": finished,
    }
    (folder / "record.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def test_two_runs_compared(tmp_path: Path) -> None:
    a = _run(
        tmp_path / "a",
        scalars={"balanced_p_goal": 0.5, "cautious_p_goal": 0.2},
        parameters={"paths": 2000, "candidates": {"balanced": {"equity": 0.6}}, "same": 1},
        inputs={"returns": "aa", "gone": "cc"},
        finished="2026-11-18T17:02:00+00:00",
    )
    b = _run(
        tmp_path / "b",
        scalars={"balanced_p_goal": 0.53, "growth_p_goal": 0.6, "cautious_p_goal": 0.2},
        parameters={
            "paths": 5000,
            "candidates": {"balanced": {"equity": 0.5}},
            "same": 1,
            "new": True,
        },
        inputs={"returns": "bb", "added": "dd"},
        seed=2,
        code={"git_commit": "def", "qrlab": "1.2.0"},
    )
    found = compare_runs(a, b)
    assert (found.a, found.b) == (a, b)
    assert found.a_finished == "2026-11-18T17:02:00+00:00"
    assert found.b_finished == "2026-11-19T10:00:00+00:00"
    rows = [(h.en, h.a, h.b) for h in found.headlines]
    assert rows == [
        ("balanced: chance of the goal", 0.5, 0.53),
        ("cautious: chance of the goal", 0.2, 0.2),
        ("growth: chance of the goal", None, 0.6),  # only in B
    ]
    balanced, cautious, growth = found.headlines
    assert balanced.difference is not None
    assert math.isclose(balanced.difference, 0.03)  # 0.53 - 0.50
    assert balanced.difference_text("en") == "+3.0 pts"
    assert balanced.difference_text("it") == "+3,0 punti"
    assert cautious.difference_text("en") == "0.0 pts"
    assert growth.difference is None
    assert growth.difference_text("it") == ""
    assert balanced.text("it") == "balanced: probabilità dell'obiettivo"
    assert found.parameters == (
        ("candidates.balanced.equity", 0.6, 0.5),
        ("new", None, True),  # absent in A
        ("paths", 2000, 5000),
    )
    assert found.inputs == ("added", "gone", "returns")  # new, removed, changed data
    assert found.seed == (1, 2)
    assert found.code == ("git_commit",)
    assert found.answers[0] is not None
    assert found.answers[1] is not None
    assert found.answers[1].en.startswith("growth reaches the goal in 60.0%")
    assert not found.same_setup


def test_the_same_setup_twice(tmp_path: Path) -> None:
    a = _run(tmp_path / "a", scalars={"x_p_goal": 0.5}, parameters={"paths": 10},
             inputs={"r": "aa"})  # fmt: skip
    b = _run(tmp_path / "b", scalars={"x_p_goal": 0.5}, parameters={"paths": 10},
             inputs={"r": "aa"})  # fmt: skip
    found = compare_runs(a, b)
    assert found.parameters == ()
    assert found.inputs == ()
    assert found.seed is None
    assert found.code == ()
    assert found.same_setup


def test_other_units_and_text(tmp_path: Path) -> None:
    a = _run(tmp_path / "a", kind="portfolio_report", scalars={"twr_total": 0.03,
             "end_value": 15480.0, "critical_findings": 2.0})  # fmt: skip
    b = _run(tmp_path / "b", kind="portfolio_report", scalars={"twr_total": 0.025,
             "end_value": 15000.0, "critical_findings": 3.0})  # fmt: skip
    twr, end, critical = compare_runs(a, b).headlines
    assert twr.difference_text("en") == "-0.5 pts"  # 2.5% - 3.0%
    assert end.difference_text("en") == "-480.00"  # below 1,000, an amount keeps its cents
    assert end.difference_text("it") == "-480,00"
    assert critical.difference_text("en") == "+1"
    opt_a = _run(tmp_path / "c", kind="optimisation", scalars={"mean_return_annual": 0.03,
                 "volatility_annual": 0.01, "effective_number_of_bets": 1.37})  # fmt: skip
    opt_b = _run(tmp_path / "d", kind="optimisation", scalars={"mean_return_annual": 0.03,
                 "volatility_annual": 0.01, "effective_number_of_bets": 1.49})  # fmt: skip
    bets = compare_runs(opt_a, opt_b).headlines[-1]
    assert bets.difference_text("it") == "+0,12"


def test_differences_written_by_hand() -> None:
    assert format_difference(0.012, Unit.PERCENT, "it") == "+1,2 punti"
    assert format_difference(-0.0, Unit.PERCENT, "en") == "0.0 pts"
    assert format_difference(1234.5, Unit.MONEY, "en") == "+1,235"  # whole units above 1,000
    assert format_difference(0.0, Unit.COUNT, "en") == "0"
    same = HeadlineChange("Method", "Metodo", Unit.TEXT, "ridge", "ridge", None)
    assert same.difference_text("en") == "same"
    changed = HeadlineChange("Method", "Metodo", Unit.TEXT, "ridge", "lasso", None)
    assert changed.difference_text("it") == "cambiato"


def test_text_headlines_say_same_or_changed(tmp_path: Path) -> None:
    def shock(folder: Path, worst: str) -> Path:
        run = _run(folder, kind="scenario_analysis")
        frame = pd.DataFrame({"scenario": [worst], "portfolio_return": [-0.2]})
        frame.to_csv(folder / "scenarios.csv", index=False)
        record = json.loads((run / "record.json").read_text(encoding="utf-8"))
        record["outputs"] = {"scenarios.csv": {"tag": "descriptive"}}
        (run / "record.json").write_text(json.dumps(record), encoding="utf-8")
        return run

    a, b = shock(tmp_path / "a", "rates"), shock(tmp_path / "b", "equity")
    (row_a,) = compare_runs(a, a).headlines
    assert row_a.difference_text("en") == "0.0 pts"
    labels = [h.en for h in compare_runs(a, b).headlines]
    assert labels == ["Worst scenario (equity)", "Worst scenario (rates)"]  # B first, then A only


def test_what_cannot_be_compared(tmp_path: Path) -> None:
    a = _run(tmp_path / "a")
    with pytest.raises(ValidationError, match="different analyses"):
        compare_runs(a, _run(tmp_path / "b", name="other"))
    with pytest.raises(ValidationError, match="failed"):
        compare_runs(a, _run(tmp_path / "c", status="failure"))
    with pytest.raises(ValidationError, match="no record"):
        compare_runs(a, tmp_path / "missing")
