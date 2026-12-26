"""What the Activity page says about each run (design note 22.18, D). Qt-free.

The page shows what is running, and every recorded run under the day it ended: how it went, how long
it took and its answer in a sentence. Nothing here computes a result: the sentence is the library's
(:func:`qrlab.experiments.answers.answer`), read from the run's own files.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from qrlab.experiments.answers import answer
from qrlab.experiments.workspace import RunEntry
from qrlab_app.display import MISSING, date_text, local_day, readable_name
from qrlab_app.runs import ACTIVE, CANCELLED, FAILED, QueueEntry
from qrlab_app.screen_parts import kind_text
from qrlab_app.strings import tr

__all__ = [
    "USUAL_RUNS",
    "RunFilter",
    "by_day",
    "day_heading",
    "duration_text",
    "outcome_line",
    "run_seconds",
    "shown_now",
    "usual_seconds",
]

USUAL_RUNS = 3
"""How many successful runs of a kind it takes to say how long it usually lasts."""


def run_seconds(run: RunEntry) -> float | None:
    """Return how long a run took; ``None`` when its record does not say (or cannot be right)."""
    try:
        seconds = (
            datetime.fromisoformat(run.finished) - datetime.fromisoformat(run.started)
        ).total_seconds()
    except (ValueError, TypeError):  # no date, or one with a zone and one without
        return None
    return seconds if seconds >= 0 else None


def duration_text(seconds: float | None) -> str:
    """Return a duration in words: ``< 1 s``, ``48 s``, ``1 min 12 s``, ``1 h 3 min``."""
    if seconds is None:
        return MISSING
    if seconds < 1:
        return "< 1 s"
    whole = int(seconds)
    if whole < 60:
        return f"{whole} s"
    if whole < 3600:
        return f"{whole // 60} min {whole % 60} s"
    return f"{whole // 3600} h {whole % 3600 // 60} min"


def usual_seconds(runs: Sequence[RunEntry], kind: str) -> float | None:
    """Return the median duration of a kind's successful runs; ``None`` with fewer than three."""
    known = [
        seconds
        for run in runs
        if run.kind == kind and run.status == "success"
        and (seconds := run_seconds(run)) is not None
    ]  # fmt: skip
    return statistics.median(known) if len(known) >= USUAL_RUNS else None


def day_heading(day: date | None, today: date, language: str) -> str:
    """Return a group's title: *Today*, *Yesterday*, a date, or *Without a date*."""
    if day is None:
        return tr("activity.no_day", language)
    if day == today:
        return tr("activity.today", language)
    if day == today - timedelta(days=1):
        return tr("activity.yesterday", language)
    return date_text(day, language)


def by_day(runs: Sequence[RunEntry]) -> list[tuple[date | None, list[RunEntry]]]:
    """Return the runs under the local day they ended, in the order given."""
    groups: list[tuple[date | None, list[RunEntry]]] = []
    for run in runs:
        day = local_day(run.finished)
        if not groups or groups[-1][0] != day:
            groups.append((day, []))
        groups[-1][1].append(run)
    return groups


@dataclass(frozen=True)
class RunFilter:
    """What the user looks for: some words, a page and an outcome; empty means any."""

    words: str = ""
    page: str = ""  # a navigation key
    status: str = ""

    def fits(self, run: RunEntry, screens: Mapping[str, str], language: str) -> bool:
        """Return whether a run is one of those looked for; every word must be there."""
        if self.page and screens.get(run.kind) != self.page:
            return False
        if self.status and run.status != self.status:
            return False
        text = f"{readable_name(run.name)} {run.name} {kind_text(run.kind, screens, language)}"
        return all(word in text.casefold() for word in self.words.casefold().split())


def outcome_line(run: RunEntry, language: str) -> str:
    """Return a run's answer in a sentence, or why it failed; empty when neither is known."""
    if run.status != "success":
        lines = (run.error or "").strip().splitlines()
        return lines[0] if lines else ""
    try:
        found = answer(run.output_dir)
    except (OSError, ValueError, KeyError, TypeError, IndexError):  # its files changed or went
        return ""
    return "" if found is None else found.text(language)


def shown_now(entries: Sequence[QueueEntry]) -> list[QueueEntry]:
    """Return the session's runs to show on top: the active ones, and those that left no record.

    A run that was recorded, successful or not, is in the list below.
    """
    return [
        e for e in entries
        if e.state in ACTIVE or (e.state in (FAILED, CANCELLED) and e.result is None)
    ]  # fmt: skip
