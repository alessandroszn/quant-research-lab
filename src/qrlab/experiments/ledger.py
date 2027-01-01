"""The ledger of configurations tried: ``trials.jsonl``, one line per recorded run.

The number of configurations tried corrects the statistics of a best result (a deflated Sharpe
ratio), so a line is never lost in silence. Runs may end at the same time in separate processes
(the app allows four), so every reader and writer holds a lock on the file (design note 22.22):
the system releases it when a process ends, however it ends. A line cut in half, by an earlier
version or by a process ended while it wrote, is refused with its number; :func:`repair_ledger`
sets the damaged file aside and writes the ledger again.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from qrlab.core.errors import ValidationError

__all__ = [
    "LEDGER",
    "LedgerError",
    "LedgerRepair",
    "append_trial",
    "configurations_tried",
    "count_trials",
    "read_ledger",
    "repair_ledger",
]

LEDGER = "trials.jsonl"
_KEYS = ("name", "config_sha256", "time", "status")
_RECORD = "record.json"
_WAIT_SECONDS = 60.0
_LOCK_AT = 1 << 30  # far after the last byte: on Windows a locked byte cannot be read


class LedgerError(ValidationError):
    """The ledger of configurations tried has a line that cannot be read."""


@dataclass(frozen=True)
class LedgerRepair:
    """What :func:`repair_ledger` did: lines kept, unreadable, put back from the runs' records."""

    kept: int
    unreadable: int
    restored: int
    set_aside: Path


def _try_lock(handle: int) -> bool:
    """Take the lock of an open file, or return ``False`` when another process has it."""
    if sys.platform == "win32":
        import msvcrt

        os.lseek(handle, _LOCK_AT, os.SEEK_SET)
        try:
            msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    else:
        import fcntl

        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True


def _unlock(handle: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(handle, _LOCK_AT, os.SEEK_SET)
        msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def _locked(path: Path, *, wait: float = _WAIT_SECONDS) -> Iterator[int]:
    """Open the ledger, making it if needed, and hold its lock."""
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
    handle = os.open(path, flags, 0o666)
    try:
        until = time.monotonic() + wait
        while not _try_lock(handle):
            if time.monotonic() > until:
                raise ValidationError(f"{path} is in use by another run for {wait:g} seconds")
            time.sleep(0.01)
        try:
            yield handle
        finally:
            _unlock(handle)
    finally:
        os.close(handle)


def _content(handle: int) -> bytes:
    size = os.lseek(handle, 0, os.SEEK_END)
    os.lseek(handle, 0, os.SEEK_SET)
    parts = []
    while size > 0 and (part := os.read(handle, size)):
        parts.append(part)
        size -= len(part)
    return b"".join(parts)


def _write(handle: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(handle, view) :]


def _entry(line: bytes) -> dict[str, str] | None:
    """Return a line's entry, or ``None`` when it is not a whole one."""
    try:
        entry = json.loads(line.decode("utf-8"))
    except ValueError:  # not JSON, or not UTF-8
        return None
    if not isinstance(entry, dict) or any(not isinstance(entry.get(k), str) for k in _KEYS):
        return None
    return {k: entry[k] for k in _KEYS}


def _line(entry: Mapping[str, str]) -> bytes:
    return (json.dumps(dict(entry), sort_keys=True) + "\n").encode("utf-8")


def read_ledger(ledger_dir: Path) -> list[dict[str, str]]:
    """Return the ledger's entries in their order; none when there is no ledger yet.

    Raises
    ------
    LedgerError
        When a line cannot be read, naming the file and the line.
    """
    path = Path(ledger_dir) / LEDGER
    if not path.exists():
        return []
    with _locked(path) as handle:
        content = _content(handle)
    entries = []
    for number, line in enumerate(content.splitlines(), start=1):
        entry = _entry(line)
        if entry is None:
            raise LedgerError(
                f"{path}: line {number} cannot be read, so the configurations tried cannot be "
                "counted; repair the ledger"
            )
        entries.append(entry)
    return entries


def append_trial(ledger_dir: Path, *, name: str, config_sha256: str, status: str,
                 when: str) -> None:  # fmt: skip
    """Add one run to the ledger, waiting for any other run that is writing."""
    entry = {"name": name, "config_sha256": config_sha256, "time": when, "status": status}
    with _locked(Path(ledger_dir) / LEDGER) as handle:
        size = os.lseek(handle, 0, os.SEEK_END)
        start = b""
        if size:
            os.lseek(handle, size - 1, os.SEEK_SET)
            start = b"" if os.read(handle, 1) == b"\n" else b"\n"  # after a line cut short
        os.lseek(handle, 0, os.SEEK_END)
        _write(handle, start + _line(entry))


def count_trials(ledger_dir: Path, name: str) -> int:
    """Return the number of distinct config hashes run under ``name``."""
    return len(_hashes(ledger_dir, name))


def configurations_tried(ledger_dir: Path, name: str, *, including: str) -> int:
    """Return the distinct config hashes run under ``name``, counting ``including`` as well.

    A kind calls this during its run, before the runner records the run in the ledger, to use
    the number of configurations tried (this one included) in a deflated Sharpe ratio.
    """
    return len(_hashes(ledger_dir, name) | {including})


def _hashes(ledger_dir: Path, name: str) -> set[str]:
    return {e["config_sha256"] for e in read_ledger(ledger_dir) if e["name"] == name}


def repair_ledger(ledger_dir: Path) -> LedgerRepair:
    """Set a damaged ledger aside and write it again from its whole lines and the runs' records.

    The damaged file stays beside the new one as ``trials.damaged-<n>.jsonl``. The configurations
    that only a cut line named are put back when their run is still in the folder or in its
    history; a run deleted since then cannot be, so ``unreadable`` above ``restored`` means that
    the count may be short by the difference.

    Raises
    ------
    ValidationError
        When there is no ledger, or every line of it can be read.
    """
    folder = Path(ledger_dir)
    path = folder / LEDGER
    if not path.exists():
        raise ValidationError(f"no {LEDGER} in {folder}")
    with _locked(path) as handle:
        content = _content(handle)
        read = [_entry(line) for line in content.splitlines()]
        kept = [e for e in read if e is not None]
        unreadable = len(read) - len(kept)
        if not unreadable:
            raise ValidationError(f"{path}: every line can be read, nothing to repair")
        known = {(e["name"], e["config_sha256"]) for e in kept}
        restored = []
        for entry in _recorded(folder):
            if (key := (entry["name"], entry["config_sha256"])) not in known:
                known.add(key)
                restored.append(entry)
        number = 1
        while (aside := folder / f"trials.damaged-{number}.jsonl").exists():
            number += 1
        aside.write_bytes(content)
        os.lseek(handle, 0, os.SEEK_SET)
        os.truncate(handle, 0)
        _write(handle, b"".join(_line(e) for e in [*kept, *restored]))
    return LedgerRepair(len(kept), unreadable, len(restored), aside)


def _recorded(folder: Path) -> list[dict[str, str]]:
    """Return the entries of the runs whose records are in the folder or in its history."""
    found = []
    for pattern in (f"*/{_RECORD}", f".history/*/*/{_RECORD}"):
        for path in sorted(folder.glob(pattern)):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                entry = {
                    "name": str(record["experiment"]["name"]),
                    "config_sha256": str(record["config"]["sha256"]),
                    "time": str(record["finished"]),
                    "status": str(record["status"]),
                }
            except (OSError, ValueError, KeyError, TypeError):  # not a run's record
                continue
            found.append(entry)
    return sorted(found, key=lambda e: e["time"])
