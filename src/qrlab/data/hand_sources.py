"""Sources whose files you download by hand and qrlab may read (design note 15.3).

Each record holds what was decided when the source's terms were read: the date of reading,
the decision and one line of terms. A price or holdings mapping names its source with
``source = "<key>"``; the runs then put the key and the line of terms in the file's
provenance, so every result says whose data it is and on what terms.

qrlab never downloads from these sources: you do, by hand, for your own analysis, and the files
are never redistributed. Sources whose terms forbid this use (justETF, Morningstar, Yahoo
Finance, Investing.com, SPDR's Italian website) and Xtrackers, whose stricter terms prevail, are
not listed, so no mapping can name them. They are recorded in ``docs/guides/data-sources.md``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import Enum
from types import MappingProxyType

from qrlab.core.errors import ValidationError

__all__ = ["HAND_SOURCES", "Decision", "HandSource", "hand_source"]

_KEY = re.compile(r"^[a-z][a-z0-9_]*$")


class Decision(Enum):
    """Why a source's files may be read."""

    ALLOWED = "allowed"  # its terms allow a download by hand for personal use
    OWNER_DECISION = "owner_decision"  # its terms do not say so; the owner decided to go ahead


@dataclass(frozen=True)
class HandSource:
    """A source of files downloaded by hand, with the decision taken on its terms.

    Parameters
    ----------
    key
        Identifier named by a mapping's ``source`` and recorded as ``Provenance.source``:
        lower-case letters, digits and underscores, starting with a letter.
    name
        The source's name, as in the data-sources guide.
    website
        The website the files come from (HTTPS).
    terms_read
        The date the terms were read in full.
    decision
        :class:`Decision`: allowed by the terms, or the owner's decision.
    terms
        One line recorded as ``Provenance.terms`` of every file read from this source.
    """

    key: str
    name: str
    website: str
    terms_read: date
    decision: Decision
    terms: str

    def __post_init__(self) -> None:
        """Check every field."""
        if not _KEY.match(self.key):
            raise ValidationError(f"source key must be lower-case identifier, got {self.key!r}")
        if not self.name.strip():
            raise ValidationError(f"{self.key}: empty name")
        if not self.website.startswith("https://"):
            raise ValidationError(f"{self.key}: website must be an https URL")
        if not isinstance(self.terms_read, date):
            raise ValidationError(f"{self.key}: terms_read must be a date")
        if not isinstance(self.decision, Decision):
            raise ValidationError(f"{self.key}: decision must be a Decision")
        if not self.terms.strip() or "\n" in self.terms:
            raise ValidationError(f"{self.key}: terms must be one non-empty line")


_BY_HAND = "downloaded by hand; never redistributed"
_SOURCES = (
    HandSource(
        key="vanguard",
        name="Vanguard (Europe)",
        website="https://www.ie.vanguard",
        terms_read=date(2026, 11, 15),
        decision=Decision.ALLOWED,
        terms=(
            "Vanguard Europe website, terms read 2026-11-15: personal, non-commercial use; "
            + _BY_HAND
        ),
    ),
    HandSource(
        key="ishares",
        name="iShares (BlackRock)",
        website="https://www.ishares.com/it",
        terms_read=date(2026, 12, 23),
        decision=Decision.OWNER_DECISION,
        terms=(
            "iShares Italian website, terms read 2026-12-23: the private investors' page allows "
            "private, non-commercial downloads, the entrance text wants BlackRock's prior "
            "approval for copies; used by the owner's decision of 2026-11-16; " + _BY_HAND
        ),
    ),
    HandSource(
        key="amundi",
        name="Amundi ETF",
        website="https://www.amundietf.it",
        terms_read=date(2026, 12, 23),
        decision=Decision.ALLOWED,
        terms=(
            "Amundi ETF website, terms of 2025-12-01 read 2026-12-23: strictly personal use; "
            + _BY_HAND
        ),
    ),
    HandSource(
        key="invesco",
        name="Invesco",
        website="https://www.invesco.com/it",
        terms_read=date(2026, 12, 23),
        decision=Decision.ALLOWED,
        terms=(
            "Invesco website, terms of 2022-06-29 read 2026-12-23: personal, informational "
            "use; " + _BY_HAND
        ),
    ),
    HandSource(
        key="euronext",
        name="Euronext (Borsa Italiana)",
        website="https://live.euronext.com",
        terms_read=date(2026, 12, 19),
        decision=Decision.ALLOWED,
        terms=(
            "Euronext website, terms of 2021-04-29 read 2026-12-19: one permanent copy for "
            "personal, non-commercial use, from live.euronext.com, not borsaitaliana.it; "
            + _BY_HAND
        ),
    ),
    HandSource(
        key="deutsche_boerse",
        name="Deutsche Börse (Xetra, Frankfurt)",
        website="https://live.deutsche-boerse.com",
        terms_read=date(2026, 11, 22),
        decision=Decision.ALLOWED,
        terms=(
            "Deutsche Börse website, terms read 2026-11-22: free licence for non-commercial "
            "use; " + _BY_HAND
        ),
    ),
)

HAND_SOURCES: Mapping[str, HandSource] = MappingProxyType({s.key: s for s in _SOURCES})
"""The sources of files downloaded by hand, by key (design note 15.3)."""


def hand_source(key: object) -> HandSource:
    """Return the source a mapping names, or raise naming the known ones.

    Parameters
    ----------
    key
        The mapping's ``source`` value.

    Returns
    -------
    HandSource
        The recorded source.
    """
    if not isinstance(key, str):
        raise ValidationError(f"source must be text, got {key!r}")
    if key not in HAND_SOURCES:
        known = ", ".join(sorted(HAND_SOURCES))
        raise ValidationError(
            f"unknown source {key!r}; the sources whose terms were read are: {known}"
        )
    return HAND_SOURCES[key]
