"""Downloads in the background, one dataset at a time (design notes 14.6 and 14.6b, step R7b).

Qt-free. A :class:`DownloadJob` downloads its datasets in a thread of its own, through
:func:`qrlab.experiments.downloads.download_dataset`, so the window stays responsive; the
screen asks it for the datasets that ended since it last asked (:meth:`DownloadJob.poll`). A
download that fails (no network, a server down) is a result with its message, never a crash,
and the next dataset is still tried. Nothing is downloaded without the owner's click.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from qrlab.experiments.downloads import Fetcher, download_dataset

__all__ = ["DownloadJob", "DownloadResult"]


@dataclass(frozen=True)
class DownloadResult:
    """How one dataset's download ended: its stored file, or the message why it failed."""

    dataset: str
    path: Path | None
    error: str | None

    @property
    def ok(self) -> bool:
        """Whether the dataset is now in the store."""
        return self.error is None


class DownloadJob:
    """Download ``datasets`` into ``workspace`` in the background, in the order given."""

    def __init__(
        self,
        workspace: Path,
        datasets: Iterable[str],
        *,
        fetcher: Fetcher,
        now: Callable[[], datetime],
    ) -> None:
        """Prepare the job; :meth:`start` begins it."""
        self.workspace = Path(workspace)
        self.datasets = tuple(dict.fromkeys(datasets))
        self.results: list[DownloadResult] = []
        self._fetcher = fetcher
        self._now = now
        self._queue: queue.Queue[DownloadResult] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="qrlab-downloads", daemon=True)

    def start(self) -> DownloadJob:
        """Begin downloading; return the job."""
        self._thread.start()
        return self

    def _run(self) -> None:
        for dataset in self.datasets:
            try:
                path = download_dataset(
                    self.workspace, dataset, fetcher=self._fetcher, now=self._now
                )
                self._queue.put(DownloadResult(dataset, path, None))
            except Exception as exc:  # QrlabError or anything the network raises: said, not fatal
                self._queue.put(DownloadResult(dataset, None, str(exc)))

    def poll(self) -> list[DownloadResult]:
        """Return the datasets that ended since the last call, in order."""
        found = []
        while True:
            try:
                found.append(self._queue.get_nowait())
            except queue.Empty:
                break
        self.results += found
        return found

    @property
    def finished(self) -> bool:
        """Whether every dataset has ended and been collected by :meth:`poll`."""
        return not self._thread.is_alive() and self._queue.empty()

    def wait(self, timeout: float) -> None:
        """Wait for the downloads to end (tests and the command line; the screen polls)."""
        self._thread.join(timeout)
