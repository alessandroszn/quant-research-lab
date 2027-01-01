"""Runs in real child processes (design note 12.2b): the same outputs, a real cancel."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qrlab.experiments import RunResult, run_experiment, staging_dir
from qrlab.experiments.kinds import KINDS
from qrlab_app.runs import CANCELLED, RUNNING, Outcome, ProcessHandle, ProcessStarter, RunQueue
from run_helpers import SLOW, slow_config

pytestmark = pytest.mark.integration

ROOT = Path(__file__).parents[3]
TIMEOUT = 180.0


def _wait(handle: ProcessHandle) -> Outcome:
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        outcome = handle.poll()
        if outcome is not None:
            return outcome
        time.sleep(0.1)
    raise AssertionError("the child process did not finish")  # pragma: no cover


def _projection(folder: Path, out: str) -> Path:
    text = (ROOT / "configs/experiments/example_projection.toml").read_text(encoding="utf-8")
    text = text.replace("paths = 5000", "paths = 50")
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{out}.toml"
    path.write_text(text[:start] + f'directory = "{out}"' + text[end + 1 :], encoding="utf-8")
    return path


def test_a_run_in_a_child_process_writes_what_it_writes_here(tmp_path: Path) -> None:
    here = run_experiment(_projection(tmp_path, "here"), kinds=KINDS, overwrite=False)
    outcome = _wait(ProcessStarter()(_projection(tmp_path, "child")))
    assert outcome.error is None
    assert isinstance(outcome.result, RunResult)
    child = outcome.result
    assert child.succeeded
    assert child.output_dir == tmp_path / "child"
    files = sorted(p.name for p in here.output_dir.iterdir() if p.name != "record.json")
    assert files == sorted(p.name for p in child.output_dir.iterdir() if p.name != "record.json")
    for name in files:
        assert (here.output_dir / name).read_bytes() == (child.output_dir / name).read_bytes()
    assert child.record["scalars"] == here.record["scalars"]
    assert child.record["outputs"] == here.record["outputs"]


def test_a_refused_config_and_a_process_that_dies(tmp_path: Path) -> None:
    refused = _wait(ProcessStarter()(tmp_path / "missing.toml"))
    assert refused.result is None
    assert refused.error is not None
    assert refused.error.startswith("ValidationError: config file")
    handle = ProcessStarter("run_helpers")(slow_config(tmp_path, 60))
    handle.process.kill()  # ended from outside, without a word
    died = _wait(handle)
    assert died.result is None
    assert died.exit_code is not None
    assert died.exit_code != 0


def test_cancelling_a_running_child_keeps_the_earlier_results(tmp_path: Path) -> None:
    config = slow_config(tmp_path, 0)
    earlier = run_experiment(config, kinds={"slow": SLOW}, overwrite=False)
    before = {p.name: p.read_bytes() for p in earlier.output_dir.iterdir()}
    config.write_text(config.read_text(encoding="utf-8").replace("= 0", "= 60"), "utf-8")
    queue = RunQueue(ProcessStarter("run_helpers"))
    entry = queue.add(config)
    queue.step()
    assert entry.state == RUNNING
    deadline = time.monotonic() + TIMEOUT
    while not staging_dir(entry.output_dir).exists():  # the child is inside the kind's run
        assert time.monotonic() < deadline
        assert queue.step() == []
        time.sleep(0.1)
    started = time.monotonic()
    queue.cancel(entry)
    assert time.monotonic() - started < 10  # ended at once, not after the 60 s
    assert entry.state == CANCELLED
    assert entry.note_text("en") == "Cancelled; the earlier results are unchanged."
    assert not staging_dir(entry.output_dir).exists()
    assert {p.name: p.read_bytes() for p in earlier.output_dir.iterdir()} == before
    ledger = (tmp_path / "out" / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ledger) == 1  # the cancelled run is not a trial


# --------------------------------------------------------------- a process that waits (22.22)
def _running(pid: int) -> bool:
    """Ask the system, since a process whose parent was killed is nobody's child here."""
    if os.name == "nt":
        command = ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"]
        return f'"{pid}"' in subprocess.run(command, capture_output=True, text=True).stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_ready_process_does_one_run_and_the_next_one_is_prepared(tmp_path: Path) -> None:
    here = run_experiment(_projection(tmp_path, "here"), kinds=KINDS, overwrite=False)
    starter = ProcessStarter()
    starter.set_ready(True)
    try:
        first = starter.waiting
        assert first is not None
        starter.set_ready(True)
        assert starter.waiting is first  # one waits, not two
        handle = starter(_projection(tmp_path, "ready"))
        assert handle is first
        assert starter.waiting is not None
        assert starter.waiting.process.pid != first.process.pid
        outcome = _wait(handle)
        assert outcome.result is not None
        assert outcome.result.record["outputs"] == here.record["outputs"]
        assert first.process.exitcode == 0
        refused = _wait(starter(tmp_path / "missing.toml"))
        assert refused.error is not None
        waiting = starter.waiting.process
        assert waiting.is_alive()
    finally:
        starter.set_ready(False)
    assert not waiting.is_alive()
    assert vars(starter)["waiting"] is None


def test_a_waiting_process_that_died_is_replaced(tmp_path: Path) -> None:
    starter = ProcessStarter("run_helpers")
    starter.set_ready(True)
    try:
        dead = starter.waiting
        assert dead is not None
        dead.process.kill()
        dead.process.join()
        assert not dead.begin(tmp_path / "x.toml")
        handle = starter(slow_config(tmp_path, 0))
        assert handle is not dead
        outcome = _wait(handle)
        assert outcome.result is not None
        assert outcome.result.succeeded
    finally:
        starter.close()


def test_cancelling_a_run_taken_by_the_ready_process(tmp_path: Path) -> None:
    starter = ProcessStarter("run_helpers")
    starter.set_ready(True)
    queue = RunQueue(starter)
    try:
        entry = queue.add(slow_config(tmp_path, 60))
        queue.step()
        assert isinstance(entry.handle, ProcessHandle)
        process = entry.handle.process
        queue.cancel(entry)  # perhaps while it still loads the libraries
        assert entry.state == CANCELLED
        assert not process.is_alive()
        assert starter.waiting is not None
        assert starter.waiting.process.is_alive()  # the next run's process is untouched
    finally:
        starter.close()


@pytest.mark.parametrize("seconds", [0, 8])  # while it loads the libraries, and once it waits
def test_no_process_is_left_when_the_app_is_killed(tmp_path: Path, seconds: int) -> None:
    script = tmp_path / "parent.py"
    script.write_text(
        "import sys, time\n"
        "from qrlab_app.runs import ProcessStarter\n"
        "if __name__ == '__main__':\n"
        "    starter = ProcessStarter()\n"
        "    starter.set_ready(True)\n"
        "    print(starter.waiting.process.pid, flush=True)\n"
        "    time.sleep(120)\n",
        encoding="utf-8",
    )
    command = [sys.executable, str(script)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as parent:
        try:
            assert parent.stdout is not None
            waiting = int(parent.stdout.readline())
            time.sleep(seconds)
            assert _running(waiting)
        finally:
            parent.kill()  # without a word, as when the app crashes
    deadline = time.monotonic() + 60
    while _running(waiting):  # it may still be loading the libraries
        assert time.monotonic() < deadline
        time.sleep(0.2)
