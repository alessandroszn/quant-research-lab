"""``qrlab fetch``: only Ken French and ECB datasets, no network in tests (design note 14.1)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

import qrlab.cli as cli
from qrlab.core.errors import ValidationError
from qrlab.data import bundesbank, ecb, ken_french
from qrlab.data.automated import AUTOMATED, fetch_dataset
from qrlab.data.errors import FetchError
from qrlab.data.store import RawStore

NOW = datetime(2026, 11, 17, 12, 0, tzinfo=UTC)


class FakeFetcher:
    """Returns fixed bytes per URL and records what was asked."""

    def __init__(self, fail: str | None = None) -> None:
        self.urls: list[str] = []
        self._fail = fail

    def fetch(self, url: str) -> bytes:
        self.urls.append(url)
        if self._fail is not None and self._fail in url:
            raise FetchError(f"download of {url} failed: offline")
        return f"bytes of {url}".encode()


def test_the_list_is_ken_french_the_ecb_and_the_bundesbank() -> None:
    assert set(AUTOMATED.values()) == {ken_french.SOURCE, ecb.SOURCE, bundesbank.SOURCE}
    assert set(AUTOMATED) == (
        set(ken_french.KEN_FRENCH_DATASETS)
        | set(ecb.ECB_SERIES)
        | {ecb.FX_DATASET}
        | set(bundesbank.BUNDESBANK_SERIES)
    )
    assert "bund_spot_30y" in AUTOMATED
    assert "Emerging_5_Factors" in AUTOMATED
    assert "yc_aaa_spot_30y" in AUTOMATED
    assert "eonia" in AUTOMATED


def test_each_source_is_downloaded_from_its_own_url(tmp_path: Path) -> None:
    fetcher = FakeFetcher()
    store = RawStore(tmp_path)
    kf = fetch_dataset(fetcher, store, "Developed_3_Factors", now=lambda: NOW)
    fx = fetch_dataset(fetcher, store, ecb.FX_DATASET, now=lambda: NOW)
    curve = fetch_dataset(fetcher, store, "yc_aaa_spot_10y", now=lambda: NOW)
    bund = fetch_dataset(fetcher, store, "bund_spot_10y", now=lambda: NOW)
    assert fetcher.urls == [
        ken_french.ken_french_url("Developed_3_Factors"),
        ecb.FX_URL,
        ecb.ecb_series_url("yc_aaa_spot_10y"),
        "https://api.statistiken.bundesbank.de/rest/data/BBSIS/"
        "M.I.ZST.ZI.EUR.S1311.B.A604.R10XX.R.A.A._Z._Z.A?format=csv&lang=en",
    ]
    assert bund.provenance.terms == bundesbank.TERMS
    assert bund.path.parent == tmp_path / "raw" / "bundesbank" / "bund_spot_10y"
    assert kf.provenance.terms == ken_french.TERMS
    assert fx.provenance.source == curve.provenance.source == ecb.SOURCE
    assert curve.path.parent == tmp_path / "raw" / "ecb" / "yc_aaa_spot_10y"


def test_other_files_are_refused_before_any_download(tmp_path: Path) -> None:
    fetcher = FakeFetcher()
    for name in ("signal_doc", "vanguard_holdings", "yc_aaa_spot_31y"):
        with pytest.raises(ValidationError, match=f"qrlab does not download '{name}'"):
            fetch_dataset(fetcher, RawStore(tmp_path), name, now=lambda: NOW)
    assert fetcher.urls == []


def test_the_command_downloads_into_the_raw_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fetcher = FakeFetcher()
    argv = ["fetch", "eonia", "estr", "eonia", "--data-dir", str(tmp_path)]
    assert cli.main(argv, fetcher=fetcher, now=lambda: NOW) == cli.OK
    assert fetcher.urls == [ecb.ecb_series_url("eonia"), ecb.ecb_series_url("estr")]  # once each
    out = capsys.readouterr().out
    assert "eonia: " in out
    assert "estr: " in out
    sidecars = sorted((tmp_path / "raw" / "ecb" / "eonia").glob("*.provenance.json"))
    assert len(sidecars) == 1
    provenance = json.loads(sidecars[0].read_text(encoding="utf-8"))
    assert provenance["retrieved_at"].startswith("2026-11-17T12:00:00")
    # The same bytes again: nothing new is stored.
    assert cli.main(argv, fetcher=FakeFetcher(), now=lambda: NOW) == cli.OK
    assert len(list((tmp_path / "raw" / "ecb" / "eonia").iterdir())) == 2


def test_the_command_refuses_and_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fetcher = FakeFetcher()
    assert cli.main(["fetch", "eonia", "issuer_nav", "--data-dir", str(tmp_path)],
                    fetcher=fetcher) == cli.CONFIG_ERROR  # fmt: skip
    assert "qrlab does not download ['issuer_nav']" in capsys.readouterr().err
    assert fetcher.urls == []  # nothing is downloaded when one name is wrong
    assert cli.main(["fetch", "eonia"], fetcher=fetcher) == cli.CONFIG_ERROR
    assert cli.main(["fetch", "--data-dir", str(tmp_path)], fetcher=fetcher) == cli.CONFIG_ERROR
    assert "name the datasets and the --data-dir" in capsys.readouterr().err
    failing = FakeFetcher(fail="EST")
    argv = ["fetch", "eonia", "estr", "hicp_euro_area", "--data-dir", str(tmp_path)]
    assert cli.main(argv, fetcher=failing, now=lambda: NOW) == cli.RUN_FAILED
    captured = capsys.readouterr()
    assert "eonia: " in captured.out  # the first file is kept
    assert "error: estr: download of" in captured.err
    assert len(failing.urls) == 2  # stops at the failure


def test_the_list_and_the_real_downloader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["fetch", "--list"]) == cli.OK
    listed = capsys.readouterr().out.splitlines()
    assert len(listed) == len(AUTOMATED)
    assert "eurofxref-hist  (ecb)" in listed

    made: list[float] = []

    class Offline(FakeFetcher):
        def __init__(self, *, timeout_seconds: float) -> None:
            super().__init__()
            made.append(timeout_seconds)

    monkeypatch.setattr(cli, "UrlFetcher", Offline)
    assert cli.main(["fetch", "estr", "--data-dir", str(tmp_path)]) == cli.OK
    assert made == [60.0]
    stored = next((tmp_path / "raw" / "ecb" / "estr").glob("*.provenance.json"))
    retrieved = json.loads(stored.read_text(encoding="utf-8"))["retrieved_at"]
    assert datetime.fromisoformat(retrieved).tzinfo is not None  # the real clock, in UTC


class Busy(FakeFetcher):
    """Answers HTTP 504 for the first ``busy`` requests, then the bytes (design note 18.3)."""

    def __init__(self, busy: int) -> None:
        super().__init__()
        self.busy = busy

    def fetch(self, url: str) -> bytes:
        self.urls.append(url)
        if len(self.urls) <= self.busy:
            raise FetchError(f"download of {url} failed: HTTP Error 504", transient=True)
        return b"bytes"


def test_the_command_retries_a_busy_server_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    slept: list[float] = []
    argv = ["fetch", "estr", "--data-dir", str(tmp_path)]
    busy = Busy(2)
    assert cli.main(argv, fetcher=busy, now=lambda: NOW, sleep=slept.append) == cli.OK
    assert (len(busy.urls), slept) == (3, [2.0, 4.0])
    captured = capsys.readouterr()
    retries = [line for line in captured.err.splitlines() if "retrying" in line]
    assert retries == [
        f"{busy.urls[0]}: attempt 1 of 3 failed (download of {busy.urls[0]} failed: "
        "HTTP Error 504); retrying in 2 s",
        f"{busy.urls[0]}: attempt 2 of 3 failed (download of {busy.urls[0]} failed: "
        "HTTP Error 504); retrying in 4 s",
    ]
    assert "estr: " in captured.out  # stored once, after the third attempt
    assert len(list((tmp_path / "raw" / "ecb" / "estr").glob("*.provenance.json"))) == 1

    slept.clear()
    always = Busy(99)
    assert cli.main(argv, fetcher=always, now=lambda: NOW, sleep=slept.append) == cli.RUN_FAILED
    assert (len(always.urls), slept) == (3, [2.0, 4.0])
    assert "failed after 3 attempts: 1: " in capsys.readouterr().err
