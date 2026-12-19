"""Downloads that retry transient errors (design note 18.3). No network: fakes only."""

from __future__ import annotations

import email.message
import http.client
import io
import json
import urllib.error
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from qrlab.core.errors import ValidationError
from qrlab.data.errors import FetchError
from qrlab.data.fetch import (
    DOWNLOAD_ATTEMPTS,
    FIRST_RETRY_DELAY_SECONDS,
    MAX_RETRY_DELAY_SECONDS,
    RetryingFetcher,
    UrlFetcher,
)
from qrlab.data.store import RawStore, download

URL = "https://example.org/a.csv"
NOW = datetime(2026, 12, 14, 12, tzinfo=UTC)


class Scripted:
    """Answers each call with the next item: bytes are returned, errors raised."""

    def __init__(self, answers: Iterable[bytes | FetchError]) -> None:
        self.answers = list(answers)
        self.calls = 0

    def fetch(self, url: str) -> bytes:
        answer = self.answers[self.calls]
        self.calls += 1
        if isinstance(answer, FetchError):
            raise answer
        return answer


def _busy(n: int = 504) -> FetchError:
    return FetchError(f"download of {URL} failed: HTTP Error {n}", transient=True)


def _gone() -> FetchError:
    return FetchError(f"download of {URL} failed: HTTP Error 404: Not Found")


def _retrying(
    inner: Scripted, slept: list[float], *, attempts: int = 3, first: float = 2.0, cap: float = 30.0
) -> RetryingFetcher:
    return RetryingFetcher(
        inner,
        attempts=attempts,
        first_delay_seconds=first,
        max_delay_seconds=cap,
        sleep=slept.append,
    )


# ---------------------------------------------------------------------------- the policy
def test_the_policy_in_one_place() -> None:
    assert (DOWNLOAD_ATTEMPTS, FIRST_RETRY_DELAY_SECONDS, MAX_RETRY_DELAY_SECONDS) == (3, 2.0, 30.0)


def test_a_success_at_once_does_not_wait() -> None:
    slept: list[float] = []
    inner = Scripted([b"data"])
    assert _retrying(inner, slept).fetch(URL) == b"data"
    assert (inner.calls, slept) == (1, [])


def test_two_busy_answers_then_the_file() -> None:
    slept: list[float] = []
    inner = Scripted([_busy(), _busy(), b"third"])
    assert _retrying(inner, slept).fetch(URL) == b"third"
    assert (inner.calls, slept) == (3, [2.0, 4.0])  # 2 s, then 2 * 2 s


def test_three_busy_answers_list_every_attempt() -> None:
    slept: list[float] = []
    inner = Scripted([_busy(504), _busy(503), _busy(502)])
    with pytest.raises(FetchError) as caught:
        _retrying(inner, slept).fetch(URL)
    assert (inner.calls, slept) == (3, [2.0, 4.0])
    message = str(caught.value)
    assert message.startswith(f"download of {URL} failed after 3 attempts: 1: ")
    assert message.index("Error 504") < message.index("Error 503") < message.index("Error 502")
    assert caught.value.transient


def test_a_lasting_error_is_not_retried() -> None:
    slept: list[float] = []
    gone = _gone()
    inner = Scripted([gone])
    with pytest.raises(FetchError) as caught:
        _retrying(inner, slept).fetch(URL)
    assert caught.value is gone  # the same error, unchanged
    assert (inner.calls, slept) == (1, [])
    slept.clear()
    inner = Scripted([_busy(), _gone()])
    with pytest.raises(FetchError, match="404"):
        _retrying(inner, slept).fetch(URL)
    assert (inner.calls, slept) == (2, [2.0])  # a lasting error after a busy one stops at once


def test_retry_after_is_honoured_up_to_the_cap() -> None:
    for after, expected in ((7.0, 7.0), (99.0, 30.0), (0.0, 0.0)):
        slept: list[float] = []
        busy = FetchError("HTTP Error 429", transient=True, retry_after=after)
        assert _retrying(Scripted([busy, b"ok"]), slept).fetch(URL) == b"ok"
        assert slept == [expected]


def test_the_delays_double_up_to_the_cap() -> None:
    slept: list[float] = []
    inner = Scripted([_busy()] * 4 + [b"fifth"])
    assert _retrying(inner, slept, attempts=5, first=2.0, cap=5.0).fetch(URL) == b"fifth"
    assert slept == [2.0, 4.0, 5.0, 5.0]


def test_one_attempt_means_no_retry() -> None:
    slept: list[float] = []
    with pytest.raises(FetchError, match="failed after 1 attempt: 1: "):
        _retrying(Scripted([_busy()]), slept, attempts=1).fetch(URL)
    assert slept == []


def test_each_retry_is_reported_before_the_wait() -> None:
    seen: list[tuple[str, int, str, float]] = []
    first, second = _busy(504), _busy(503)
    fetcher = RetryingFetcher(
        Scripted([first, second, b"ok"]),
        attempts=3,
        first_delay_seconds=2.0,
        max_delay_seconds=30.0,
        sleep=lambda seconds: None,
        on_retry=lambda url, attempt, error, delay: seen.append((url, attempt, str(error), delay)),
    )
    assert fetcher.fetch(URL) == b"ok"
    assert seen == [(URL, 1, str(first), 2.0), (URL, 2, str(second), 4.0)]
    assert (fetcher.attempts, fetcher.first_delay_seconds, fetcher.max_delay_seconds) == (3, 2, 30)


@pytest.mark.parametrize(
    ("attempts", "first", "cap", "message"),
    [
        (0, 2.0, 30.0, "attempts"),
        (3, -1.0, 30.0, "first_delay"),
        (3, float("nan"), 30.0, "first_delay"),
        (3, 2.0, float("inf"), "max_delay"),
        (3, 31.0, 30.0, "first_delay_seconds 31.0 exceeds max_delay_seconds"),
    ],
)
def test_the_policy_is_checked(attempts: int, first: float, cap: float, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        RetryingFetcher(
            Scripted([]),
            attempts=attempts,
            first_delay_seconds=first,
            max_delay_seconds=cap,
            sleep=lambda seconds: None,
        )


def test_the_store_keeps_only_the_attempt_that_succeeded(tmp_path: Path) -> None:
    slept: list[float] = []
    fetcher = _retrying(Scripted([_busy(), b"the file"]), slept)
    store = RawStore(tmp_path)
    stored = download(
        fetcher, store, url=URL, source="test_source", dataset="sample", terms="synthetic",
        now=lambda: NOW,
    )  # fmt: skip
    assert stored.path.read_bytes() == b"the file"
    assert stored.provenance.size_bytes == len(b"the file")
    files = sorted(p.name for p in (tmp_path / "raw" / "test_source" / "sample").iterdir())
    assert len(files) == 2  # one file and its provenance: nothing from the failed attempt
    sidecar = json.loads((stored.path.parent / files[1]).read_text(encoding="utf-8"))
    assert set(sidecar) == {
        "source", "dataset", "url", "retrieved_at", "sha256", "size_bytes", "terms",
    }  # fmt: skip  # the format is unchanged: no count of attempts


# ---------------------------------------------------------------------------- UrlFetcher
class _Response(io.BytesIO):
    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class _Truncated(_Response):
    def read(self, *args: Any) -> bytes:
        raise http.client.IncompleteRead(b"par", 10)


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(URL, code, "reason", headers, None)


def _failing(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> FetchError:
    def urlopen(request: Any, timeout: float) -> _Response:
        raise error

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(FetchError) as caught:
        UrlFetcher(timeout_seconds=1).fetch(URL)
    return caught.value


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (_http_error(429), True),
        (_http_error(502), True),
        (_http_error(503), True),
        (_http_error(504), True),
        (_http_error(400), False),
        (_http_error(403), False),
        (_http_error(404), False),
        (_http_error(410), False),
        (_http_error(500), False),  # usually a fault on the server, not a passing load
        (TimeoutError("timed out"), True),
        (urllib.error.URLError(TimeoutError("timed out")), True),
        (ConnectionResetError("reset"), True),
        (urllib.error.URLError(ConnectionResetError("reset")), True),
        (ConnectionAbortedError("aborted"), True),
        (urllib.error.URLError("[Errno 11001] getaddrinfo failed"), False),  # offline, wrong host
        (OSError("disk"), False),
    ],
)
def test_each_failure_says_whether_a_retry_can_help(
    monkeypatch: pytest.MonkeyPatch, error: BaseException, transient: bool
) -> None:
    caught = _failing(monkeypatch, error)
    assert caught.transient is transient
    assert str(caught).startswith(f"download of {URL} failed: ")
    assert caught.__cause__ is error


def test_retry_after_is_read_in_seconds_only(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _failing(monkeypatch, _http_error(503, "7")).retry_after == 7.0
    assert _failing(monkeypatch, _http_error(429, " 12 ")).retry_after == 12.0
    assert (
        _failing(monkeypatch, _http_error(503, "Wed, 21 Oct 2026 07:28:00 GMT")).retry_after is None
    )
    assert _failing(monkeypatch, _http_error(503, "-3")).retry_after is None
    assert _failing(monkeypatch, _http_error(503)).retry_after is None
    assert _failing(monkeypatch, _http_error(404, "7")).retry_after is None  # not a busy answer


def test_a_truncated_body_is_a_transient_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: _Truncated())
    with pytest.raises(FetchError, match="IncompleteRead") as caught:
        UrlFetcher(timeout_seconds=1).fetch(URL)
    assert caught.value.transient


def test_a_refused_url_is_not_transient() -> None:
    with pytest.raises(FetchError, match="https") as caught:
        UrlFetcher(timeout_seconds=1).fetch("http://example.org/a")
    assert not caught.value.transient
    assert caught.value.retry_after is None


class ScriptedPoster(Scripted):
    """Answers POSTs as :class:`Scripted` answers GETs, and records the bodies."""

    def __init__(self, answers: Iterable[bytes | FetchError]) -> None:
        super().__init__(answers)
        self.bodies: list[bytes] = []

    def post(self, url: str, body: bytes, *, content_type: str) -> bytes:
        self.bodies.append(body)
        return self.fetch(url)


def test_a_post_is_retried_like_a_download() -> None:
    inner = ScriptedPoster([_busy(), b"ok"])
    slept: list[float] = []
    assert _retrying(inner, slept).post(URL, b"{}", content_type="application/json") == b"ok"
    assert inner.bodies == [b"{}", b"{}"]
    assert slept == [2.0]


def test_a_fetcher_that_cannot_post_says_so() -> None:
    with pytest.raises(FetchError, match="cannot send a request with a body"):
        _retrying(Scripted([b"x"]), []).post(URL, b"{}", content_type="application/json")
