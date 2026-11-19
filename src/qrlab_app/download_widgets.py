"""Following a background download from a screen (design note 14.6b, step R7b)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QTimer

from qrlab_app.downloads import DownloadJob, DownloadResult

__all__ = ["DOWNLOAD_POLL_MS", "DownloadRunner"]

DOWNLOAD_POLL_MS = 200
"""How often a screen asks its download job for news."""


class DownloadRunner:
    """Start a job and report each dataset as it ends, then the whole job, on the UI thread."""

    def __init__(
        self,
        on_result: Callable[[DownloadResult], None],
        on_done: Callable[[list[DownloadResult]], None],
    ) -> None:
        """Bind the callbacks; nothing runs until :meth:`start`."""
        self.on_result = on_result
        self.on_done = on_done
        self.job: DownloadJob | None = None
        self.timer = QTimer()
        self.timer.setInterval(DOWNLOAD_POLL_MS)
        self.timer.timeout.connect(self.tick)

    @property
    def running(self) -> bool:
        """Whether a job is under way."""
        return self.job is not None

    def start(self, job: DownloadJob) -> None:
        """Start ``job`` and follow it."""
        self.job = job.start()
        self.timer.start()

    def tick(self) -> None:
        """Report what ended; when everything has, stop and report the job."""
        job = self.job
        if job is None:
            return
        for result in job.poll():
            self.on_result(result)
        if job.finished:
            self.timer.stop()
            self.job = None
            self.on_done(job.results)
