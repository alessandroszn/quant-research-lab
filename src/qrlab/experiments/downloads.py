"""Downloads from inside the app, into a workspace's raw store (design notes 14.6 and 14.6b, R7b).

The app may not import :mod:`qrlab.data` (its layering test); this module is its way to the
library's downloads. It adds no source and no rule: the datasets are those ``qrlab fetch``
lists (:data:`qrlab.data.automated.AUTOMATED`, sources whose terms allow an automated download
for local research), each stored with its provenance by
:func:`qrlab.data.automated.fetch_dataset`, exactly as the command line does. Every other file
(the JST workbook, an issuer's file) is downloaded by hand and imported, as before.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path

from qrlab.data.automated import AUTOMATED, fetch_dataset
from qrlab.data.fetch import (
    DOWNLOAD_ATTEMPTS,
    FIRST_RETRY_DELAY_SECONDS,
    MAX_RETRY_DELAY_SECONDS,
    Fetcher,
    RetryingFetcher,
    UrlFetcher,
)
from qrlab.data.store import RawStore

__all__ = [
    "DOWNLOAD_TIMEOUT_SECONDS",
    "Fetcher",
    "download_dataset",
    "downloadable",
    "web_fetcher",
]

DOWNLOAD_TIMEOUT_SECONDS = 60.0
"""How long one download may wait for the server, as ``qrlab fetch``."""


def downloadable(datasets: Iterable[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split datasets into those qrlab downloads by itself and those downloaded by hand.

    Both keep the order given, without repeats.
    """
    unique = list(dict.fromkeys(datasets))
    return (
        tuple(d for d in unique if d in AUTOMATED),
        tuple(d for d in unique if d not in AUTOMATED),
    )


def web_fetcher() -> Fetcher:
    """Return the fetcher the app downloads with, as ``qrlab fetch``'s.

    HTTPS only, a timeout per attempt, and transient errors retried with the library's stated
    policy (design note 18.3); the final error lists every attempt.
    """
    return RetryingFetcher(
        UrlFetcher(timeout_seconds=DOWNLOAD_TIMEOUT_SECONDS),
        attempts=DOWNLOAD_ATTEMPTS,
        first_delay_seconds=FIRST_RETRY_DELAY_SECONDS,
        max_delay_seconds=MAX_RETRY_DELAY_SECONDS,
        sleep=time.sleep,
    )


def download_dataset(
    workspace: Path, dataset: str, *, fetcher: Fetcher, now: Callable[[], datetime]
) -> Path:
    """Download one dataset into the workspace's raw store (``data/``); return the stored file.

    An unchanged file is not stored twice. A dataset qrlab does not download is refused before
    any download, with the way to get it.

    Raises
    ------
    qrlab.core.errors.QrlabError
        A refused dataset, a failed download, a corrupt store or a clock behind the store.
    """
    return fetch_dataset(fetcher, RawStore(Path(workspace) / "data"), dataset, now=now).path
