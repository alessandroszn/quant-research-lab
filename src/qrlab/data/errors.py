"""Errors specific to data access."""

from __future__ import annotations

from qrlab.core.errors import QrlabError, ValidationError

__all__ = ["DataNotFoundError", "FetchError", "IntegrityError", "ParseError"]


class DataNotFoundError(QrlabError, LookupError):
    """A requested dataset or vintage is not in the store."""


class FetchError(QrlabError):
    """A download failed or was refused (e.g. a non-HTTPS URL).

    Parameters
    ----------
    message
        What failed, with the URL.
    transient
        Whether another attempt may succeed: a busy or timed-out server, a dropped link
        (design note 18.3). False for a refusal, a wrong URL or an unreachable host.
    retry_after
        The seconds the server asked to wait (``Retry-After``), if it said.
    """

    def __init__(
        self, message: str, *, transient: bool = False, retry_after: float | None = None
    ) -> None:
        super().__init__(message)
        self._transient = transient
        self._retry_after = retry_after

    @property
    def transient(self) -> bool:
        """Whether another attempt may succeed."""
        return self._transient

    @property
    def retry_after(self) -> float | None:
        """The seconds the server asked to wait, or ``None``."""
        return self._retry_after


class IntegrityError(QrlabError):
    """Stored bytes do not match their recorded hash or size, or a file would be overwritten."""


class ParseError(ValidationError):
    """A source file does not have the expected format; nothing is guessed."""
