"""Downloading raw bytes. Kept separate from parsing so parsers stay pure and testable offline.

:class:`UrlFetcher` makes one attempt and says whether its failure is transient;
:class:`RetryingFetcher` retries those failures only, with stated delays (design note 18.3).
Both also send a request with a body (:class:`Poster`), for the one source that answers only to
POST, the Bureau of Labor Statistics (design note 22.2).
"""

from __future__ import annotations

import http.client
import importlib.metadata
import math
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from qrlab.core.errors import ValidationError
from qrlab.data.errors import FetchError

__all__ = [
    "DOWNLOAD_ATTEMPTS",
    "FIRST_RETRY_DELAY_SECONDS",
    "MAX_RETRY_DELAY_SECONDS",
    "Fetcher",
    "Poster",
    "RetryingFetcher",
    "UrlFetcher",
]

DOWNLOAD_ATTEMPTS = 3
"""Attempts in all for one file, by ``qrlab fetch`` and the app."""

FIRST_RETRY_DELAY_SECONDS = 2.0
"""The wait before the second attempt; it doubles before each later one."""

MAX_RETRY_DELAY_SECONDS = 30.0
"""The longest wait between two attempts, also for a server's ``Retry-After``."""

_BUSY = frozenset({429, 502, 503, 504})  # too many requests, bad gateway, unavailable, timeout
_DROPPED = (TimeoutError, ConnectionResetError, ConnectionAbortedError)


class Fetcher(Protocol):
    """Anything that returns the raw bytes found at a URL."""

    def fetch(self, url: str) -> bytes:
        """Return the bytes at ``url`` or raise :class:`~qrlab.data.errors.FetchError`."""
        ...


@runtime_checkable
class Poster(Protocol):
    """Anything that returns the raw bytes a URL answers to a request with a body."""

    def post(self, url: str, body: bytes, *, content_type: str) -> bytes:
        """Send ``body`` to ``url`` and return the answer, or raise ``FetchError``."""
        ...


class UrlFetcher:
    """Fetch over HTTPS with the standard library.

    One attempt with an explicit timeout; a failure raises a ``FetchError`` that says whether
    it is transient. Retrying is :class:`RetryingFetcher`'s job, stated and visible.

    Parameters
    ----------
    timeout_seconds
        Socket timeout for the request.
    """

    def __init__(self, *, timeout_seconds: float) -> None:
        if not (math.isfinite(timeout_seconds) and timeout_seconds > 0):
            raise ValidationError(f"timeout must be positive and finite, got {timeout_seconds}")
        self._timeout = timeout_seconds

    def fetch(self, url: str) -> bytes:
        """Download ``url``; only ``https://`` URLs are accepted."""
        if not url.startswith("https://"):
            raise FetchError(f"only https URLs are allowed, got {url!r}")
        request = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
        return self._send(request, url)

    def post(self, url: str, body: bytes, *, content_type: str) -> bytes:
        """Send ``body`` to ``url`` by POST; only ``https://`` URLs are accepted."""
        if not url.startswith("https://"):
            raise FetchError(f"only https URLs are allowed, got {url!r}")
        headers = {"User-Agent": _user_agent(), "Content-Type": content_type}
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        return self._send(request, url)

    def _send(self, request: urllib.request.Request, url: str) -> bytes:
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                content: bytes = response.read()
        except urllib.error.HTTPError as exc:
            busy = exc.code in _BUSY
            raise FetchError(
                f"download of {url} failed: {exc}",
                transient=busy,
                retry_after=_retry_after(exc) if busy else None,
            ) from exc
        except http.client.IncompleteRead as exc:  # the link dropped mid-file
            raise FetchError(f"download of {url} failed: {exc!r}", transient=True) from exc
        except (urllib.error.URLError, OSError) as exc:  # TimeoutError is an OSError
            raise FetchError(f"download of {url} failed: {exc}", transient=_dropped(exc)) from exc
        return content


class RetryingFetcher:
    """Retry another fetcher's transient failures; return or raise everything else at once.

    Parameters
    ----------
    inner
        The fetcher that makes each attempt.
    attempts
        Attempts in all, at least 1.
    first_delay_seconds
        The wait before the second attempt; it doubles before each later one.
    max_delay_seconds
        The longest wait, also for a server's ``Retry-After``; at least ``first_delay_seconds``.
    sleep
        Waits the given seconds: ``time.sleep`` in use, a recorder in tests.
    on_retry
        Called as ``on_retry(url, attempt, error, delay)`` before each wait, if given.

    Raises
    ------
    qrlab.core.errors.ValidationError
        If ``attempts`` is below 1 or a delay is negative, not finite, or out of order.
    """

    def __init__(
        self,
        inner: Fetcher,
        *,
        attempts: int,
        first_delay_seconds: float,
        max_delay_seconds: float,
        sleep: Callable[[float], None],
        on_retry: Callable[[str, int, FetchError, float], None] | None = None,
    ) -> None:
        if attempts < 1:
            raise ValidationError(f"attempts must be at least 1, got {attempts}")
        for name, value in (
            ("first_delay_seconds", first_delay_seconds),
            ("max_delay_seconds", max_delay_seconds),
        ):
            if not (math.isfinite(value) and value >= 0):
                raise ValidationError(f"{name} must be finite and not negative, got {value}")
        if first_delay_seconds > max_delay_seconds:
            raise ValidationError(
                f"first_delay_seconds {first_delay_seconds} exceeds max_delay_seconds "
                f"{max_delay_seconds}"
            )
        self._inner = inner
        self._attempts = attempts
        self._first = first_delay_seconds
        self._max = max_delay_seconds
        self._sleep = sleep
        self._on_retry = on_retry

    @property
    def inner(self) -> Fetcher:
        """The fetcher that makes each attempt."""
        return self._inner

    @property
    def attempts(self) -> int:
        """Attempts in all."""
        return self._attempts

    @property
    def first_delay_seconds(self) -> float:
        """The wait before the second attempt."""
        return self._first

    @property
    def max_delay_seconds(self) -> float:
        """The longest wait between two attempts."""
        return self._max

    def fetch(self, url: str) -> bytes:
        """Return the bytes of the first attempt that succeeds.

        Raises
        ------
        qrlab.data.errors.FetchError
            The inner error itself if it is not transient; after the last attempt, one error
            listing every attempt.
        """
        return self._retried(url, lambda: self._inner.fetch(url))

    def post(self, url: str, body: bytes, *, content_type: str) -> bytes:
        """Return the answer of the first POST that succeeds, retrying as :meth:`fetch` does.

        Raises
        ------
        qrlab.data.errors.FetchError
            When the inner fetcher cannot POST, or as :meth:`fetch`.
        """
        inner = self._inner
        if not isinstance(inner, Poster):
            raise FetchError(f"the fetcher cannot send a request with a body to {url}")
        return self._retried(url, lambda: inner.post(url, body, content_type=content_type))

    def _retried(self, url: str, attempt_once: Callable[[], bytes]) -> bytes:
        errors: list[FetchError] = []
        for attempt in range(1, self._attempts + 1):
            try:
                return attempt_once()
            except FetchError as exc:
                if not exc.transient:
                    raise
                errors.append(exc)
                if attempt < self._attempts:  # no wait after the last attempt
                    delay = self._delay(attempt, exc)
                    if self._on_retry is not None:
                        self._on_retry(url, attempt, exc, delay)
                    self._sleep(delay)
        listed = "; ".join(f"{n}: {e}" for n, e in enumerate(errors, start=1))
        noun = "attempt" if self._attempts == 1 else "attempts"
        raise FetchError(
            f"download of {url} failed after {self._attempts} {noun}: {listed}", transient=True
        ) from errors[-1]

    def _delay(self, attempt: int, error: FetchError) -> float:
        if error.retry_after is not None:
            return min(error.retry_after, self._max)
        return min(self._first * 2.0 ** (attempt - 1), self._max)


def _retry_after(error: urllib.error.HTTPError) -> float | None:
    """Return ``Retry-After`` in whole seconds; ``None`` if absent or an HTTP date."""
    value = error.headers.get("Retry-After") if error.headers else None  # None: no headers
    text = "" if value is None else str(value).strip()
    return float(text) if text.isascii() and text.isdigit() else None


def _dropped(error: BaseException) -> bool:
    """Tell whether a network error is a timeout or a dropped connection, direct or wrapped."""
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    return isinstance(reason, _DROPPED)


def _user_agent() -> str:
    # Read from package metadata: subpackages must not import the root ``qrlab`` package.
    try:
        version = importlib.metadata.version("quant-research-lab")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - uninstalled tree only
        version = "unknown"
    return f"qrlab/{version}"
