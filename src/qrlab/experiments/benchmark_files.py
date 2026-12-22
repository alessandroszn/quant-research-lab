"""The benchmark of a portfolio's folder, made of building blocks (design note 20.3, D).

``portfolios/<name>/benchmark.toml`` holds what ``[parameters.benchmark]`` of the
``portfolio_report`` kind takes: ``name``, ``source = "blocks"``, ``rebalancing`` and
``weights``. Here it is handled as a person types it, with weights in per cent, and checked by the
kind's own parser. Benchmarks from files, or with ``changes``, are written in a config.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import tomli_w

from qrlab.blocks import needed_datasets
from qrlab.core.errors import QrlabError, ValidationError
from qrlab.data.ecb import FX_DATASET
from qrlab.data.errors import DataNotFoundError
from qrlab.data.store import RawStore
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds._portfolio_benchmark import BLOCKS, parse_benchmark
from qrlab.portfolio import Rebalancing

__all__ = [
    "BENCHMARK_FILE",
    "REBALANCING_CHOICES",
    "BenchmarkInputs",
    "BenchmarkTyped",
    "benchmark_inputs",
    "benchmark_total",
    "check_benchmark",
    "read_benchmark",
    "write_benchmark",
]

BENCHMARK_FILE = "benchmark.toml"
REBALANCING_CHOICES = tuple(r.value for r in Rebalancing)
"""Every rebalancing rule, as written in the file."""


@dataclass(frozen=True)
class BenchmarkTyped:
    """A benchmark as typed: its name, its rule and each block's weight in per cent, as text."""

    name: str = ""
    rebalancing: str = Rebalancing.YEARLY.value
    weights: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkInputs:
    """What a report config needs for a benchmark.

    ``parameter`` is the TOML value of ``benchmark``, ``files`` the newest stored file of each
    source by its input's name, and ``missing`` the datasets the workspace has not stored.
    """

    parameter: str
    files: Mapping[str, Path]
    missing: tuple[str, ...]


def _number(text: str, name: str) -> float:
    try:
        return float(text.replace("%", "").replace(",", ".").strip())
    except ValueError:
        raise ValidationError(f"{name}: the weight must be a number, not {text!r}") from None


def _table(typed: BenchmarkTyped) -> dict[str, object]:
    """Return the file's table, checked by the report's own parser."""
    table: dict[str, object] = {
        "name": typed.name.strip(),
        "source": BLOCKS,
        "rebalancing": typed.rebalancing,
        "weights": {name: _number(text, name) / 100 for name, text in typed.weights.items()},
    }
    parse_benchmark({"benchmark": table})
    return table


def benchmark_total(typed: BenchmarkTyped) -> float | None:
    """Return the sum of the weights in per cent, or ``None`` while one is not a number."""
    try:
        return round(sum(_number(text, name) for name, text in typed.weights.items()), 8)
    except ValidationError:
        return None


def check_benchmark(typed: BenchmarkTyped) -> str | None:
    """Return why the benchmark cannot be saved, or ``None``; without blocks there is none."""
    if not typed.weights:
        return None
    try:
        _table(typed)
    except QrlabError as exc:
        return str(exc)
    return None


def read_benchmark(folder: Path) -> BenchmarkTyped:
    """Return the folder's benchmark as typed (an empty one without the file).

    Raises
    ------
    ValidationError
        For a file the report would refuse, or one with files or dated changes: this form does
        not show them, and saving would lose them.
    """
    path = Path(folder) / BENCHMARK_FILE
    if not path.is_file():
        return BenchmarkTyped()
    spec = parse_benchmark({"benchmark": tomllib.loads(path.read_text(encoding="utf-8"))})
    composite = None if spec is None else spec.composite
    if spec is None or composite is None or composite.source != BLOCKS or composite.changes:
        raise ValidationError(
            f'{BENCHMARK_FILE} takes source = "blocks" and no changes; write the others in a config'
        )
    return BenchmarkTyped(
        spec.name,
        composite.rebalancing.value,
        {name: f"{round(100 * w, 8):.12g}" for name, w in composite.weights.items()},
    )


def write_benchmark(folder: Path, typed: BenchmarkTyped) -> None:
    """Check the benchmark, then write its file; without blocks the file is removed.

    Raises
    ------
    ValidationError
        When :func:`check_benchmark` finds a problem; nothing is written.
    """
    path = Path(folder) / BENCHMARK_FILE
    if not typed.weights:
        path.unlink(missing_ok=True)
        return
    try:
        table = _table(typed)
    except QrlabError as exc:
        raise ValidationError(f"benchmark: {exc}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(table), encoding="utf-8", newline="\n")


def benchmark_inputs(typed: BenchmarkTyped, workspace: Path) -> BenchmarkInputs:
    """Return the parameter and the workspace's stored files a report needs for a benchmark.

    The report's currency is chosen later, in the config: the files are those for euros, and the
    ECB's exchange rates are added whenever they are stored, for a report in another currency.
    """
    store = RawStore(Path(workspace) / "data")
    table = _table(typed)
    weights = {name: _number(text, name) / 100 for name, text in typed.weights.items()}
    files: dict[str, Path] = {}
    missing = []
    needed = needed_datasets(list(weights), currency="EUR", real=False)
    for dataset in sorted({*needed, FX_DATASET}):
        try:  # the blocks' loaders accept a file only under its own source
            files[b.INPUT_OF[dataset]] = store.latest(b.source_of(dataset), dataset).path
        except DataNotFoundError:
            if dataset in needed:
                missing.append(dataset)
    inline = ", ".join(f"{name} = {weight!r}" for name, weight in weights.items())
    parameter = (
        f'{{ name = {json.dumps(table["name"], ensure_ascii=False)}, source = "{BLOCKS}", '
        f'rebalancing = "{typed.rebalancing}", weights = {{ {inline} }} }}'
    )
    return BenchmarkInputs(parameter, files, tuple(missing))
