"""The benchmark of a portfolio's folder (design note 20.3, D): typed, checked and written."""

from __future__ import annotations

import hashlib
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from qrlab.core.errors import ValidationError
from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments.benchmark_files import (
    BENCHMARK_FILE,
    REBALANCING_CHOICES,
    BenchmarkTyped,
    benchmark_inputs,
    benchmark_total,
    check_benchmark,
    read_benchmark,
    write_benchmark,
)
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.workspace import config_template

MIX = BenchmarkTyped("60/40", "yearly", {"developed_equity": "60", "euro_cash": "40,0 %"})


def _store(root: Path, *datasets: tuple[str, str]) -> Path:
    store = RawStore(root / "data")
    for source, dataset in datasets:
        content = dataset.encode()
        store.put(content, Provenance(
            source=source, dataset=dataset, url="https://example.invalid",
            retrieved_at=datetime(2026, 1, 1, tzinfo=UTC), size_bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(), terms="none",
        ))  # fmt: skip
    return root


def test_written_and_read_back(tmp_path: Path) -> None:
    folder = tmp_path / "mine"
    assert read_benchmark(folder) == BenchmarkTyped()
    write_benchmark(folder, MIX)
    raw = tomllib.loads((folder / BENCHMARK_FILE).read_text(encoding="utf-8"))
    assert raw["weights"] == {"developed_equity": 0.6, "euro_cash": 0.4}
    assert (raw["source"], raw["rebalancing"]) == ("blocks", "yearly")
    assert read_benchmark(folder).weights == {"developed_equity": "60", "euro_cash": "40"}
    thirds = BenchmarkTyped("t", "never", {"us_equity": "33.33", "us_cash": "66.67"})
    write_benchmark(folder, thirds)
    assert read_benchmark(folder) == thirds
    write_benchmark(folder, BenchmarkTyped("t"))  # no blocks: no benchmark
    assert not (folder / BENCHMARK_FILE).exists()


@pytest.mark.parametrize(
    ("typed", "message"),
    [
        (BenchmarkTyped("", "yearly", {"us_equity": "100"}), "name"),
        (BenchmarkTyped("a", "weekly", {"us_equity": "100"}), "rebalancing"),
        (BenchmarkTyped("a", "yearly", {"us_equity": "99"}), "add up to 0.99"),
        (BenchmarkTyped("a", "yearly", {"us_equity": ""}), "the weight must be a number"),
        (BenchmarkTyped("a", "yearly", {"moon": "100"}), "moon"),
        (BenchmarkTyped("a", "yearly", {"jst_equity_ita": "100"}), "is annual"),
    ],
)
def test_problems_are_the_reports_own(tmp_path: Path, typed: BenchmarkTyped, message: str) -> None:
    assert message in str(check_benchmark(typed))
    with pytest.raises(ValidationError, match=message):
        write_benchmark(tmp_path, typed)
    assert not (tmp_path / BENCHMARK_FILE).exists()


def test_no_blocks_is_no_problem_and_the_total() -> None:
    assert check_benchmark(BenchmarkTyped()) is None
    assert check_benchmark(MIX) is None
    assert benchmark_total(MIX) == 100.0
    assert benchmark_total(BenchmarkTyped("a", "yearly", {"us_equity": "x"})) is None
    assert set(REBALANCING_CHOICES) == {"never", "monthly", "quarterly", "yearly"}


def test_a_file_the_form_cannot_show_is_refused(tmp_path: Path) -> None:
    """Saving would lose the dated changes, or the files."""
    path = tmp_path / BENCHMARK_FILE
    path.write_text('name = "Index"\n', encoding="utf-8")
    with pytest.raises(ValidationError, match="no changes"):
        read_benchmark(tmp_path)
    path.write_text(
        'name = "a"\nsource = "blocks"\nrebalancing = "yearly"\nweights = { us_equity = 1.0 }\n'
        "changes = [{ from = 2025-01-01, weights = { us_cash = 1.0 } }]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="no changes"):
        read_benchmark(tmp_path)


def test_the_stored_files_and_the_missing_ones(tmp_path: Path) -> None:
    estr, eonia, fx = ("ecb", "estr"), ("ecb", "eonia"), ("ecb", "eurofxref-hist")
    cash = BenchmarkTyped('Cash "euro"', "never", {"euro_cash": "100"})
    alone = benchmark_inputs(cash, _store(tmp_path / "a", estr))
    assert alone.missing == ("eonia",)
    assert set(alone.files) == {"estr"}  # no rates stored, and none needed in euros
    found = benchmark_inputs(cash, _store(tmp_path / "b", estr, eonia, fx))
    assert found.missing == ()
    assert set(found.files) == {"estr", "eonia", "ecb_fx"}  # for a report in another currency
    assert tomllib.loads(f"benchmark = {found.parameter}")["benchmark"] == {
        "name": 'Cash "euro"', "source": "blocks", "rebalancing": "never",
        "weights": {"euro_cash": 1.0},
    }  # fmt: skip


def test_a_new_config_with_a_filled_group() -> None:
    kind = KINDS["portfolio_report"]
    text = config_template(kind, groups={"benchmark_data": {"estr": "../data/x"}})
    assert '[inputs.benchmark_data]\nestr = "../data/x"\n' in text
    assert "# [inputs.extra_benchmark]  # optional" in text
    with pytest.raises(ValidationError, match="unknown input groups"):
        config_template(kind, groups={"moon": {"a": "b"}})
