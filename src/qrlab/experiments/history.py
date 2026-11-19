"""Earlier runs: kept by the runner, listed and compared (design note 14.6b, step R10).

When a run replaces an output folder, the runner moves the earlier one, if it holds a record,
to ``results/.history/<folder>/<finished>/`` instead of deleting it. ``<finished>`` is the time
its own record says it finished, in UTC, so the folders sort by time. The newest
:data:`KEEP_EARLIER_RUNS` are kept per analysis. Keeping is best effort: if the move fails, the
earlier folder is deleted as before, and the new run is never put at risk.

Two runs of one analysis are compared by their headline numbers, matched by label and copied
from each run, and by what changed between them: the parameters, the input data, the seed and
the code. The differences B - A are the only numbers computed here, and they are labelled as
such (percentages in percentage points).
"""

from __future__ import annotations

import json
import math
import re
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qrlab.core.errors import ValidationError
from qrlab.experiments.answers import Answer, answer
from qrlab.experiments.headlines import headlines
from qrlab.experiments.labels import Unit, format_value
from qrlab.reporting.formatting import Language, format_number, style_for

__all__ = [
    "HISTORY",
    "KEEP_EARLIER_RUNS",
    "EarlierRun",
    "HeadlineChange",
    "RunComparison",
    "compare_runs",
    "earlier_runs",
    "format_difference",
    "keep_earlier_run",
    "run_stamp",
]

HISTORY = ".history"
"""The folder, next to the output folders, that holds the earlier runs."""

KEEP_EARLIER_RUNS = 20
"""How many earlier runs are kept per analysis (approved by the owner, 2026-11-19)."""

_RECORD = "record.json"
_STAMP = re.compile(r"\d{8}T\d{12}Z")


def run_stamp(finished: str) -> str:
    """Return a run's folder name in the history: its finish time in UTC, to the microsecond.

    Raises
    ------
    ValueError
        When ``finished`` is not an ISO time with a time zone.
    """
    moment = datetime.fromisoformat(finished)
    if moment.tzinfo is None:
        raise ValueError(f"{finished!r} has no time zone")
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def keep_earlier_run(old: Path, output_dir: Path, *, keep: int) -> bool:
    """Move the earlier outputs ``old`` of ``output_dir`` into the history; prune to ``keep``.

    Return whether they were kept. They are not when ``old`` holds no readable record with a
    finish time (it is not a run), when a run with the same finish time is already kept, or
    when the move fails; the caller then deletes ``old`` as before.
    """
    try:
        record = json.loads((Path(old) / _RECORD).read_text(encoding="utf-8"))
        stamp = run_stamp(str(record["finished"]))
        folder = _history_folder(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / stamp
        if target.exists():
            return False
        Path(old).rename(target)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    for stale in _stamped(folder)[keep:]:
        shutil.rmtree(stale, ignore_errors=True)
    return True


@dataclass(frozen=True)
class EarlierRun:
    """A kept run: its folder, when it finished, how it ended and its config's hash."""

    folder: Path
    finished: str
    status: str
    config_sha256: str


def earlier_runs(output_dir: Path) -> list[EarlierRun]:
    """Return the kept runs of ``output_dir``, newest first; unreadable ones are skipped."""
    out = []
    for folder in _stamped(_history_folder(output_dir)):
        try:
            record = json.loads((folder / _RECORD).read_text(encoding="utf-8"))
            out.append(
                EarlierRun(
                    folder,
                    str(record["finished"]),
                    str(record["status"]),
                    str(record["config"]["sha256"]),
                )
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def _history_folder(output_dir: Path) -> Path:
    return Path(output_dir).parent / HISTORY / Path(output_dir).name


def _stamped(folder: Path) -> list[Path]:
    """Return the run folders in ``folder``, newest first (their names sort by time)."""
    if not folder.is_dir():
        return []
    found = [p for p in folder.iterdir() if p.is_dir() and _STAMP.fullmatch(p.name)]
    return sorted(found, key=lambda p: p.name, reverse=True)


# ------------------------------------------------------------------------------ comparing
def format_difference(value: float, unit: Unit, language: str) -> str:
    """Write a difference B - A with its sign: percentages in points, the rest in their unit."""
    if unit is Unit.PERCENT:
        lang = Language.IT if language == "it" else Language.EN
        text = format_number(value * 100, 1, style=style_for(lang))
        text += " punti" if language == "it" else " pts"
    else:
        text = format_value(value, unit, language)
    zero = not any(c in "123456789" for c in text.split(" ")[0])
    return text if zero or text.startswith("-") else f"+{text}"


@dataclass(frozen=True)
class HeadlineChange:
    """One headline number in two runs; ``None`` on the side that does not have it."""

    en: str
    it: str
    unit: Unit
    a: object
    b: object
    difference: float | None  # B - A when both are numbers, else None

    def text(self, language: str) -> str:
        """Return the label in ``language``."""
        return self.it if language == "it" else self.en

    def difference_text(self, language: str) -> str:
        """Write the difference; for text, *same* or *changed*; nothing with a side missing."""
        if self.a is None or self.b is None:
            return ""
        if self.difference is not None:
            return format_difference(self.difference, self.unit, language)
        same = self.a == self.b
        if language == "it":
            return "uguale" if same else "cambiato"
        return "same" if same else "changed"


@dataclass(frozen=True)
class RunComparison:
    """Two runs of one analysis: their headline numbers and what changed between them."""

    a: Path
    b: Path
    a_finished: str
    b_finished: str
    headlines: tuple[HeadlineChange, ...]
    parameters: tuple[tuple[str, object, object], ...]  # dotted path, A, B (None: absent)
    inputs: tuple[str, ...]  # inputs whose data changed, or that only one run has
    seed: tuple[object, object] | None  # (A, B) when it changed
    code: tuple[str, ...]  # the parts of the code version that changed
    answers: tuple[Answer | None, Answer | None]

    @property
    def same_setup(self) -> bool:
        """Whether nothing changed: same parameters, data, seed and code."""
        return not (self.parameters or self.inputs or self.seed or self.code)


def compare_runs(a: Path, b: Path) -> RunComparison:
    """Compare two finished runs of one analysis.

    Raises
    ------
    ValidationError
        When a folder has no record, the runs are of different analyses, or one failed.
    """
    first, second = _record(a), _record(b)
    if first["experiment"]["name"] != second["experiment"]["name"]:
        raise ValidationError("these runs are of different analyses and cannot be compared")
    if first["status"] != "success" or second["status"] != "success":
        raise ValidationError("a failed run has no results to compare")
    parameters = tuple(
        (path, va, vb) for path, va, vb in _pairs(_params(first), _params(second)) if va != vb
    )
    inputs_a, inputs_b = _inputs(first), _inputs(second)
    inputs = tuple(
        name
        for name in sorted(set(inputs_a) | set(inputs_b))
        if inputs_a.get(name) != inputs_b.get(name)
    )
    code = tuple(
        path
        for path, va, vb in _pairs(_flat(first.get("code", {})), _flat(second.get("code", {})))
        if va != vb
    )
    seed = (
        None if first.get("seed") == second.get("seed") else (first.get("seed"), second.get("seed"))
    )
    return RunComparison(
        a=Path(a),
        b=Path(b),
        a_finished=str(first["finished"]),
        b_finished=str(second["finished"]),
        headlines=_headline_changes(Path(a), Path(b)),
        parameters=parameters,
        inputs=inputs,
        seed=seed,
        code=code,
        answers=(answer(Path(a)), answer(Path(b))),
    )


def _record(folder: Path) -> Mapping[str, Any]:
    path = Path(folder) / _RECORD
    if not path.is_file():
        raise ValidationError(f"{folder} has no record")
    record: Mapping[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record


def _params(record: Mapping[str, Any]) -> dict[str, object]:
    return _flat(record.get("config", {}).get("content", {}).get("parameters", {}))


def _inputs(record: Mapping[str, Any]) -> dict[str, object]:
    return {name: item.get("sha256") for name, item in record.get("inputs", {}).items()}


def _flat(node: object, prefix: str = "") -> dict[str, object]:
    """Flatten nested tables to dotted paths; lists and other values are leaves."""
    if not isinstance(node, Mapping):
        return {prefix: node}
    out: dict[str, object] = {}
    for key, value in node.items():
        out.update(_flat(value, f"{prefix}{key}" if not prefix else f"{prefix}.{key}"))
    return out


def _pairs(
    a: Mapping[str, object], b: Mapping[str, object]
) -> Iterator[tuple[str, object, object]]:
    for path in sorted(set(a) | set(b)):
        yield path, a.get(path), b.get(path)


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _headline_changes(a: Path, b: Path) -> tuple[HeadlineChange, ...]:
    """Match the two runs' headlines by label: B's order, then those only A has."""
    first = {h.en: h for h in headlines(a)}
    second = {h.en: h for h in headlines(b)}
    order = list(second) + [label for label in first if label not in second]
    rows = []
    for label in order:
        ha, hb = first.get(label), second.get(label)
        shown = hb if hb is not None else ha
        assert shown is not None  # the label comes from one of them
        va = None if ha is None else ha.value
        vb = None if hb is None else hb.value
        difference = None
        if _number(va) and _number(vb):
            difference = float(vb) - float(va)  # type: ignore[arg-type]
        rows.append(HeadlineChange(shown.en, shown.it, shown.unit, va, vb, difference))
    return tuple(rows)
