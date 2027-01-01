"""The parallel test runner must never lose a test (design note 22.13, step c)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import run_tests
from run_tests import Outcome, Unit, missed, plan


def _outcome(*cases: tuple[str, str, float]) -> Outcome:
    return Outcome(0, "", cases, {"passed": len(cases)})


def test_every_file_is_planned_once_the_longest_first() -> None:
    files = ["a.py", "b.py", "c.py", "new.py"]
    timings = {"a.py": {"a.py::1": 30.0, "a.py::2": 10.0, "a.py::3": 10.0},
               "b.py": {"b.py::1": 11.0}, "c.py": {"c.py::1": 2.0}}  # fmt: skip
    units = plan(files, timings, {"a.py": ["a.py::1", "a.py::2", "a.py::3"]})
    # 50 s in parts of about 20 s: two parts, 30 | 10 + 10; b (11 s) fills a batch of 12 s,
    # then the new file (4 s by assumption) goes with c (2 s).
    assert units == [
        Unit(("a.py::1",), 30.0),
        Unit(("a.py::2", "a.py::3"), 20.0),
        Unit(("b.py",), 11.0),
        Unit(("new.py", "c.py"), 6.0),
    ]


def test_a_test_never_timed_is_in_the_plan() -> None:
    units = plan(["a.py"], {"a.py": {"a.py::1": 25.0}}, {"a.py": ["a.py::1", "a.py::2"]})
    assert sorted(t for u in units for t in u.targets) == ["a.py::1", "a.py::2"]


def test_what_did_not_run_is_reported() -> None:
    ran = [_outcome(("a.py", "a.py::1", 1.0)), _outcome(("b.py", "b.py::1", 1.0))]
    assert missed(["a.py", "b.py"], {}, ran) == []
    assert missed(["a.py", "b.py", "c.py"], {}, ran) == ["c.py: no test reported"]
    assert missed(["a.py", "b.py"], {"a.py": ["a.py::1", "a.py::2"]}, ran) == [
        "a.py: 1 tests reported, 2 collected"
    ]


def test_the_files_found_are_the_repositorys() -> None:
    root = run_tests.ROOT
    found = run_tests.find_files([Path("tests")])
    assert found == sorted(p.relative_to(root).as_posix() for p in root.glob("tests/**/test_*.py"))
    assert "tests/unit/scripts/test_run_tests.py" in found
    one = Path("tests/unit/test_package.py")
    assert run_tests.find_files([one, one]) == [one.as_posix()]


def test_a_real_run_and_a_failing_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "test_good.py").write_text(
        "import pytest\n@pytest.mark.parametrize('n', [1, 2])\ndef test_n(n): assert n\n"
        "class TestIn:\n    def test_c(self): pass\n", "utf-8")  # fmt: skip
    monkeypatch.setattr(run_tests, "ROOT", tmp_path)
    monkeypatch.setattr(run_tests, "TIMINGS", tmp_path / "timings.json")
    monkeypatch.setattr(run_tests, "SPLIT_SECONDS", -1.0)  # split every file already timed
    monkeypatch.setattr(run_tests, "plan", lambda f, t, c: [Unit(tuple(c.get(x, [x])), 1.0)
                                                            for x in f])  # fmt: skip
    assert run_tests.main([str(tmp_path), "-n", "2"]) == 0
    assert "3 passed; 1 files" in capsys.readouterr().out
    timed = json.loads((tmp_path / "timings.json").read_text("utf-8"))["test_good.py"]
    assert sorted(timed) == [
        "test_good.py::TestIn::test_c", "test_good.py::test_n[1]", "test_good.py::test_n[2]"
    ]  # fmt: skip
    (tmp_path / "test_bad.py").write_text("def test_no(): assert False\n", "utf-8")
    assert run_tests.main([str(tmp_path), "-n", "2"]) == 1
    assert "1 failure, 3 passed; 2 files" in capsys.readouterr().out
    (tmp_path / "test_bad.py").write_text("# no test here\n", "utf-8")
    monkeypatch.setattr(run_tests, "collect", lambda file: [])  # not split: run as a file
    assert run_tests.main([str(tmp_path / "test_bad.py")]) == 1
    assert "MISSED test_bad.py: no test reported" in capsys.readouterr().out


def test_nothing_to_run_and_a_file_that_cannot_be_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_tests, "ROOT", tmp_path)
    assert run_tests.main([str(tmp_path)]) == 2
    assert "no test files found" in capsys.readouterr().out
    (tmp_path / "test_broken.py").write_text("import a_module_that_is_not_there\n", "utf-8")
    with pytest.raises(RuntimeError, match=r"cannot list the tests of test_broken\.py"):
        run_tests.collect("test_broken.py")


def test_the_processes_coverage_is_joined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # One line of code_.py runs in no test: "return 2", line 4 (and the branch to it).
    (tmp_path / "code_.py").write_text("def f(x):\n    if x:\n        return 1\n    return 2\n")
    (tmp_path / "pyproject.toml").write_text(
        '[tool.coverage.run]\nsource = ["."]\nbranch = true\n'
        "[tool.coverage.report]\nshow_missing = true\n", "utf-8")  # fmt: skip
    for name in ("test_a.py", "test_b.py"):
        (tmp_path / name).write_text(
            "import sys\nsys.path.insert(0, '.')\nfrom code_ import f\n"
            "def test_f(): assert f(1) == 1\n",
            "utf-8",
        )
    monkeypatch.setattr(run_tests, "ROOT", tmp_path)
    monkeypatch.setattr(run_tests, "TIMINGS", tmp_path / "timings.json")
    assert run_tests.main([str(tmp_path), "--cov"]) == 0
    text = capsys.readouterr().out
    (line,) = [x for x in text.splitlines() if x.startswith("code_.py")]
    assert line.split()[-1] == "4"
    assert "2 passed; 2 files" in text


def test_the_current_folder_is_not_on_the_path() -> None:
    # ``python -m pytest`` adds it and ``uv run pytest``, which GitHub runs, does not: a test that
    # needed it passed here and failed there (2027-01-01).
    assert run_tests.PYTEST[1:4] == ("-P", "-m", "pytest")
