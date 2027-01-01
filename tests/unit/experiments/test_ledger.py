"""The ledger of configurations tried, with several runs at once (design note 22.22, A1)."""

from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path

import pytest

import qrlab.experiments.ledger as ledger_module
from qrlab.core.errors import ValidationError
from qrlab.experiments.ledger import (
    LEDGER,
    LedgerError,
    append_trial,
    configurations_tried,
    count_trials,
    read_ledger,
    repair_ledger,
)


def _add(folder: str, writer: int, lines: int) -> None:
    for number in range(lines):
        append_trial(Path(folder), name=f"run-{writer}", config_sha256=f"{writer}-{number}",
                     status="success", when="2026-12-31T10:00:00+00:00")  # fmt: skip
        count_trials(Path(folder), "run-0")  # a reader among the writers


def _record(folder: Path, name: str, sha: str, finished: str = "2026-12-31T09:00:00+00:00") -> None:
    folder.mkdir(parents=True)
    content = {"experiment": {"name": name}, "config": {"sha256": sha},
               "finished": finished, "status": "success"}  # fmt: skip
    (folder / "record.json").write_text(json.dumps(content), encoding="utf-8")


@pytest.mark.integration
def test_eight_writers_at_once_leave_200_whole_lines(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    writers = [context.Process(target=_add, args=(str(tmp_path), w, 25)) for w in range(8)]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join(120)
    assert [w.exitcode for w in writers] == [0] * 8
    entries = read_ledger(tmp_path)
    assert len(entries) == 200  # 8 writers x 25 lines
    assert {e["config_sha256"] for e in entries} == {
        f"{w}-{n}" for w in range(8) for n in range(25)
    }
    assert count_trials(tmp_path, "run-3") == 25


def test_a_cut_line_is_named_and_never_skipped(tmp_path: Path) -> None:
    _add(str(tmp_path), 0, 2)
    path = tmp_path / LEDGER
    with path.open("ab") as handle:
        handle.write(b'0"}\n')
    with pytest.raises(LedgerError, match=r"trials\.jsonl: line 3 cannot be read"):
        configurations_tried(tmp_path, "run-0", including="x")
    # An entry without its hash is no entry either.
    path.write_bytes(b'{"name": "a"}\n')
    with pytest.raises(LedgerError, match="line 1 cannot be read"):
        read_ledger(tmp_path)


def test_a_line_left_without_its_end_does_not_spoil_the_next(tmp_path: Path) -> None:
    (tmp_path / LEDGER).write_bytes(b'{"name": "run-0", "conf')  # its process was ended
    append_trial(tmp_path, name="run-0", config_sha256="a", status="success", when="t")
    lines = (tmp_path / LEDGER).read_bytes().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["config_sha256"] == "a"


def test_the_repair_keeps_the_old_file_and_puts_back_what_the_records_know(tmp_path: Path) -> None:
    _add(str(tmp_path), 0, 1)
    path = tmp_path / LEDGER
    with path.open("ab") as handle:
        handle.write(b'{"config_sha256": "lost\n\xff\n')
    damaged = path.read_bytes()
    _record(tmp_path / "demo", "run-0", "0-0")  # already in the ledger
    _record(tmp_path / ".history" / "demo" / "20261231T090000000000Z", "run-0", "lost")
    (tmp_path / "not-a-run").mkdir()
    (tmp_path / "not-a-run" / "record.json").write_text("[]", encoding="utf-8")
    done = repair_ledger(tmp_path)
    assert (done.kept, done.unreadable, done.restored) == (1, 2, 1)
    assert done.set_aside == tmp_path / "trials.damaged-1.jsonl"
    assert done.set_aside.read_bytes() == damaged
    assert [e["config_sha256"] for e in read_ledger(tmp_path)] == ["0-0", "lost"]
    with pytest.raises(ValidationError, match="nothing to repair"):
        repair_ledger(tmp_path)
    path.write_bytes(b"x\n")
    assert repair_ledger(tmp_path).set_aside.name == "trials.damaged-2.jsonl"


def test_no_ledger(tmp_path: Path) -> None:
    assert read_ledger(tmp_path) == []
    with pytest.raises(ValidationError, match=r"no trials\.jsonl"):
        repair_ledger(tmp_path)


def test_a_ledger_held_too_long_is_said(tmp_path: Path) -> None:
    path = tmp_path / LEDGER
    with ledger_module._locked(path) as first:
        assert os.fstat(first).st_size == 0
        with (
            pytest.raises(ValidationError, match=r"in use by another run for 0\.05 seconds"),
            ledger_module._locked(path, wait=0.05),
        ):
            pass  # pragma: no cover
    with ledger_module._locked(path, wait=0.05):  # released
        pass
