"""Downloads from inside the app, into a workspace (design note 14.6b, step R7b). No network."""

from __future__ import annotations

import stat
from datetime import UTC, datetime
from pathlib import Path

import pytest

from qrlab.core.errors import QrlabError
from qrlab.data.errors import FetchError
from qrlab.data.fetch import (
    DOWNLOAD_ATTEMPTS,
    FIRST_RETRY_DELAY_SECONDS,
    MAX_RETRY_DELAY_SECONDS,
    RetryingFetcher,
    UrlFetcher,
)
from qrlab.experiments.downloads import (
    DOWNLOAD_TIMEOUT_SECONDS,
    download_dataset,
    downloadable,
    web_fetcher,
)
from qrlab.experiments.examples import create_example_workspace
from qrlab.experiments.lab_projects import project_missing, read_project

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 11, 19, 12, tzinfo=UTC)


class FakeFetcher:
    """Returns fixed bytes per URL; fails for URLs containing ``fail``."""

    def __init__(self, fail: str | None = None) -> None:
        self.urls: list[str] = []
        self.fail = fail

    def fetch(self, url: str) -> bytes:
        self.urls.append(url)
        if self.fail is not None and self.fail in url:
            raise FetchError(f"download of {url} failed: offline")
        return f"bytes of {url}".encode()


def test_what_qrlab_downloads_itself() -> None:
    auto, by_hand = downloadable(["eonia", "JSTdatasetR6", "eonia", "hicp_euro_area", "mine"])
    assert auto == ("eonia", "hicp_euro_area")  # in order, once
    assert by_hand == ("JSTdatasetR6", "mine")
    fetcher = web_fetcher()
    assert isinstance(fetcher, RetryingFetcher)  # transient errors retried (design note 18.3)
    assert isinstance(fetcher.inner, UrlFetcher)
    assert (fetcher.attempts, fetcher.first_delay_seconds, fetcher.max_delay_seconds) == (
        DOWNLOAD_ATTEMPTS,
        FIRST_RETRY_DELAY_SECONDS,
        MAX_RETRY_DELAY_SECONDS,
    )
    assert DOWNLOAD_TIMEOUT_SECONDS == 60.0  # as qrlab fetch


def test_a_download_lands_in_the_workspace_store(tmp_path: Path) -> None:
    fetcher = FakeFetcher()
    path = download_dataset(tmp_path, "eonia", fetcher=fetcher, now=lambda: NOW)
    assert path.is_relative_to(tmp_path / "data" / "raw" / "ecb" / "eonia")
    assert path.read_bytes().startswith(b"bytes of https://")
    again = download_dataset(tmp_path, "eonia", fetcher=fetcher, now=lambda: NOW)
    assert again == path  # unchanged: not stored twice
    with pytest.raises(QrlabError, match="download other files by hand"):
        download_dataset(tmp_path, "JSTdatasetR6", fetcher=fetcher, now=lambda: NOW)
    with pytest.raises(FetchError, match="offline"):
        download_dataset(tmp_path, "estr", fetcher=FakeFetcher(fail="ecb"), now=lambda: NOW)


def _remove(folder: Path) -> None:
    for stored in folder.iterdir():  # the store keeps its files read-only
        stored.chmod(stat.S_IWRITE | stat.S_IREAD)
        stored.unlink()
    folder.rmdir()


def test_everything_a_project_misses(tmp_path: Path) -> None:
    workspace = create_example_workspace(ROOT, tmp_path / "ws", now=NOW)
    project = read_project(workspace / "lab" / "example-portfolio-lab.qrlab")
    assert project_missing(project, workspace) == ()
    _remove(workspace / "data" / "raw" / "ecb" / "hicp_euro_area")
    _remove(workspace / "data" / "raw" / "ken_french" / "Developed_3_Factors")
    # Both, at once (project_configs stops at the first): inflation for the real runs, the
    # developed markets for the equity block.
    assert project_missing(project, workspace) == ("Developed_3_Factors", "hicp_euro_area")
