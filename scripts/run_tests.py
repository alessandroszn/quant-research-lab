"""Run the whole test suite over several processes, and prove that no test file was missed.

``uv run python scripts/run_tests.py`` runs the same tests as ``uv run pytest``: nothing is
left out, whatever its length. The test files are found first and spread over the processes; a
file known to be long is split into its tests. At the end every file found must have reported
its tests, and a split file as many as were collected from it: otherwise the script fails, as it
does when a test fails.

How long each test took is kept in ``.test-timings.json`` (git-ignored) and only decides who
runs what and when, never whether it runs. The next run starts the longest first.

    uv run python scripts/run_tests.py                       # every test
    uv run python scripts/run_tests.py tests/unit/app        # one folder
    uv run python scripts/run_tests.py -n 6                  # six processes
    uv run python scripts/run_tests.py --cov                 # and the lines never run, joined
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMINGS = ROOT / ".test-timings.json"
SPLIT_SECONDS = 20.0  # a file longer than this is split into parts of about this length
BATCH_SECONDS = 12.0  # short files go together: starting pytest costs a few seconds
UNKNOWN_SECONDS = 4.0  # a file never timed
PYTEST = (sys.executable, "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider")
"""``-P`` leaves the current folder off Python's path, as ``uv run pytest`` and GitHub do."""


@dataclass(frozen=True)
class Unit:
    """What one pytest process runs: whole files, or some tests of one file."""

    targets: tuple[str, ...]
    seconds: float


@dataclass(frozen=True)
class Outcome:
    """What a process reported: its exit code, its text and each test's file, name and time."""

    code: int
    text: str
    cases: tuple[tuple[str, str, float], ...]
    counts: Mapping[str, int]


def find_files(paths: Iterable[Path]) -> list[str]:
    """Return every test file under ``paths``, relative to the repository, each once."""
    found: set[str] = set()
    for path in paths:
        full = path if path.is_absolute() else ROOT / path
        files = [full] if full.is_file() else full.rglob("test_*.py")
        found |= {f.resolve().relative_to(ROOT).as_posix() for f in files}
    return sorted(found)


def collect(file: str) -> list[str]:
    """Return the identifiers of a file's tests, as pytest lists them."""
    listed = subprocess.run(
        [*PYTEST, "--collect-only", file], cwd=ROOT, capture_output=True, encoding="utf-8",
        errors="replace", env=_environment(), check=False,
    )  # fmt: skip
    ids = [line for line in listed.stdout.splitlines() if line.startswith(f"{file}::")]
    if listed.returncode or not ids:
        raise RuntimeError(f"cannot list the tests of {file}:\n{listed.stdout[-2000:]}")
    return ids


def plan(
    files: Sequence[str],
    timings: Mapping[str, Mapping[str, float]],
    collected: Mapping[str, Sequence[str]],
) -> list[Unit]:
    """Return the processes' work, the longest first; every file is in it.

    ``timings`` gives each file's tests (by identifier) and their seconds. ``collected`` gives
    the tests of the files to split: they are dealt out in parts of about the same length.
    """
    units: list[Unit] = []
    short: list[tuple[str, float]] = []
    for file in files:
        known = timings.get(file, {})
        if file not in collected:
            short.append((file, sum(known.values()) if known else UNKNOWN_SECONDS))
            continue
        usual = sum(known.values()) / max(len(known), 1)
        cost = {test: known.get(test, usual) for test in collected[file]}
        parts = max(2, min(len(cost), round(sum(cost.values()) / SPLIT_SECONDS)))
        dealt = _deal(cost, parts)
        units += [Unit(tuple(tests), seconds) for tests, seconds in dealt if tests]
    batch: list[str] = []
    length = 0.0
    for file, seconds in sorted(short, key=lambda f: -f[1]):
        if batch and length + seconds > BATCH_SECONDS:
            units.append(Unit(tuple(batch), length))
            batch, length = [], 0.0
        batch.append(file)
        length += seconds
    if batch:
        units.append(Unit(tuple(batch), length))
    return sorted(units, key=lambda u: -u.seconds)


def _deal(cost: Mapping[str, float], parts: int) -> list[tuple[list[str], float]]:
    """Deal tests into ``parts``: the longest first, each to the part with the least so far."""
    hands: list[tuple[list[str], float]] = [([], 0.0) for _ in range(parts)]
    for test, seconds in sorted(cost.items(), key=lambda t: (-t[1], t[0])):
        least = min(range(parts), key=lambda i: hands[i][1])
        tests, length = hands[least]
        hands[least] = ([*tests, test], length + seconds)
    return hands


def missed(
    files: Sequence[str],
    collected: Mapping[str, Sequence[str]],
    outcomes: Iterable[Outcome],
) -> list[str]:
    """Return what did not run: a file without any report, or a split one with tests missing."""
    ran = Counter(file for o in outcomes for file, _, _ in o.cases)
    problems = [f"{file}: no test reported" for file in files if not ran[file]]
    problems += [
        f"{file}: {ran[file]} tests reported, {len(tests)} collected"
        for file, tests in collected.items()
        if ran[file] and ran[file] != len(tests)
    ]
    return problems


def _environment() -> dict[str, str]:
    """Return the environment of a process: two threads for the linear algebra, not all."""
    return {**os.environ, "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2",
            "PYTHONIOENCODING": "utf-8"}  # fmt: skip


def read_report(path: Path) -> tuple[tuple[tuple[str, str, float], ...], dict[str, int]]:
    """Return a JUnit report's tests (file, identifier, seconds) and its counts."""
    cases = []
    counts: Counter[str] = Counter()
    for case in ET.parse(path).getroot().iter("testcase"):
        parts = case.attrib["classname"].split(".")
        file = next(
            (
                name
                for end in range(len(parts), 0, -1)
                if (ROOT / (name := "/".join(parts[:end]) + ".py")).is_file()
            ),
            "",
        )
        inner = parts[len(Path(file).with_suffix("").parts) :]
        identifier = "::".join([file, *inner, case.attrib["name"]])
        cases.append((file, identifier, float(case.attrib.get("time", 0.0))))
        kinds = {child.tag for child in case} & {"failure", "error", "skipped"}
        counts[next(iter(sorted(kinds)), "passed")] += 1
    return tuple(cases), dict(counts)


def run_unit(unit: Unit, folder: Path, number: int, *, cover: bool = False) -> Outcome:
    """Run one process's tests; its targets go through a file, as they can be many.

    With ``cover`` it also leaves a coverage file of its own, joined at the end.
    """
    extra = ["--cov", "--cov-report="] if cover else []
    data = {"COVERAGE_FILE": str(folder / f".coverage.{number}")} if cover else {}
    listing, report = folder / f"{number}.args", folder / f"{number}.xml"
    listing.write_text("\n".join(unit.targets), encoding="utf-8")
    done = subprocess.run(
        [*PYTEST, f"--junitxml={report}", f"--basetemp={folder / f't{number}'}",
         *extra, f"@{listing}"],
        cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
        env=_environment() | data, check=False,
    )  # fmt: skip
    cases, counts = read_report(report) if report.is_file() else ((), {})
    return Outcome(done.returncode, done.stdout + done.stderr, cases, counts)


def coverage_report(folder: Path) -> str:
    """Join the processes' coverage files; return the files with a line or branch never run."""
    here = {**_environment(), "COVERAGE_FILE": str(folder / ".coverage")}
    tool = [sys.executable, "-m", "coverage"]
    texts = []
    for command in (["combine", "-q", str(folder)], ["report", "--skip-covered"]):
        done = subprocess.run([*tool, *command], cwd=ROOT, capture_output=True, encoding="utf-8",
                              errors="replace", env=here, check=False)  # fmt: skip
        texts.append(done.stdout + done.stderr)
    return "".join(texts)


def _read_timings() -> dict[str, dict[str, float]]:
    try:
        saved = json.loads(TIMINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the tests; return 0 only when all ran and none failed."""
    parser = argparse.ArgumentParser(description="Run the test suite over several processes.")
    parser.add_argument("paths", nargs="*", type=Path, default=[Path("tests")])
    parser.add_argument("-n", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 6)))
    parser.add_argument("--cov", action="store_true", help="report the lines never run")
    options = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):  # a console may lack a failure's characters
        sys.stdout.reconfigure(errors="replace")
    started = time.monotonic()
    files = find_files(options.paths)
    if not files:
        print("no test files found")
        return 2
    timings = _read_timings()
    long = [f for f in files if sum(timings.get(f, {}).values()) > SPLIT_SECONDS]
    with ThreadPoolExecutor(options.n) as pool, tempfile.TemporaryDirectory() as scratch:
        collected = dict(zip(long, pool.map(collect, long), strict=True))
        units = plan(files, timings, collected)
        jobs = [
            pool.submit(run_unit, unit, Path(scratch), number, cover=options.cov)
            for number, unit in enumerate(units)
        ]
        outcomes = [job.result() for job in jobs]
        coverage = coverage_report(Path(scratch)) if options.cov else ""
    problems = missed(files, collected, outcomes)
    fresh: dict[str, dict[str, float]] = {}
    for file, test, seconds in (case for o in outcomes for case in o.cases):
        fresh.setdefault(file, {})[test] = round(seconds, 3)
    TIMINGS.write_text(json.dumps({**timings, **fresh}, indent=0), encoding="utf-8")
    total: Counter[str] = Counter()
    for outcome in outcomes:
        total.update(outcome.counts)
        if outcome.code:
            print(outcome.text)
    for problem in problems:
        print(f"MISSED {problem}")
    if coverage:
        print(coverage)
    words = ", ".join(f"{count} {kind}" for kind, count in sorted(total.items()))
    print(f"{words}; {len(files)} files, {len(units)} parts, {options.n} processes, "
          f"{time.monotonic() - started:.0f} s")  # fmt: skip
    return 1 if problems or any(o.code for o in outcomes) else 0


if __name__ == "__main__":
    raise SystemExit(main())
