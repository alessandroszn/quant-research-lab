"""The library of named historical episodes (design note 14.2).

The episodes were fixed in the design note **before any portfolio result was seen**, so no
window is chosen with hindsight. Each is a window of whole calendar months, from the month of
its dated high to the month of its dated low, with the source of the dating; the dates were
checked against the cited sources on 2026-11-18. Monthly results use those months' returns;
annual results use the calendar years they span.

Two windows depart from the month-of-the-high rule, as the note's table states: the Japanese
high was on the last trading day of 1989, so the window starts in January 1990 (the month-end
value of December 1989 is the high itself); the wars and the 1970s inflation are calendar
years.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError

__all__ = ["EPISODES", "Episode", "episode"]


@dataclass(frozen=True)
class Episode:
    """A named window of whole months, with what it was and how it is dated."""

    name: str
    description: str
    first: str  # YYYY-MM
    last: str  # YYYY-MM
    dating: str

    def window(self, frequency: Frequency) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Return the first and last period ends of the window at ``frequency``."""
        first = pd.Timestamp(f"{self.first}-01")
        last = pd.Timestamp(f"{self.last}-01")
        if frequency is Frequency.ANNUAL:
            return first + pd.offsets.YearEnd(0), last + pd.offsets.YearEnd(0)
        if frequency is Frequency.MONTHLY:
            return first + pd.offsets.MonthEnd(0), last + pd.offsets.MonthEnd(0)
        raise ValidationError(f"episodes are monthly or annual, not {frequency.name}")


_ENTRIES = (
    Episode("crash_1929", "The Great Crash", "1929-09", "1932-07",
            "Dow Jones Industrial Average: closing high 3 Sep 1929, low 8 Jul 1932"),
    Episode("oil_1973", "Oil shock and stagflation", "1973-01", "1974-10",
            "S&P 500: high 11 Jan 1973, low 3 Oct 1974"),
    Episode("crash_1987", "Black Monday", "1987-08", "1987-12",
            "S&P 500: high 25 Aug 1987, low 4 Dec 1987"),
    Episode("dotcom_2000", "The dot-com bust", "2000-03", "2002-10",
            "S&P 500: closing high 24 Mar 2000, closing low 9 Oct 2002"),
    Episode("gfc_2007", "The global financial crisis", "2007-10", "2009-03",
            "S&P 500: closing high 9 Oct 2007, closing low 9 Mar 2009"),
    Episode("euro_2011", "The euro-area debt crisis", "2011-02", "2011-09",
            "STOXX Europe 600: 2011 closing high 17 Feb, closing low 22 Sep"),
    Episode("covid_2020", "The pandemic crash", "2020-02", "2020-03",
            "S&P 500: high 19 Feb 2020, low 23 Mar 2020"),
    Episode("rates_2022", "Equities and bonds down together", "2022-01", "2022-10",
            "S&P 500: record close 3 Jan 2022, low 12 Oct 2022"),
    Episode("war_1914", "The First World War", "1914-01", "1918-12",
            "calendar years of the war"),
    Episode("war_1939", "The Second World War", "1939-01", "1945-12",
            "calendar years of the war"),
    Episode("inflation_1973", "The 1970s inflation, to its peak and the peak of rates",
            "1973-01", "1981-12", "calendar years"),
    Episode("japan_1990", "Japan after the bubble", "1990-01", "2009-03",
            "Nikkei 225: closing high 29 Dec 1989, closing low 10 Mar 2009"),
)  # fmt: skip
EPISODES: Mapping[str, Episode] = MappingProxyType({e.name: e for e in _ENTRIES})
"""Every episode, by name, in chronological order of the event list above."""


def episode(name: str) -> Episode:
    """Return the episode ``name``, or raise naming the known ones."""
    if name not in EPISODES:
        raise ValidationError(f"unknown episode {name!r}; known: {sorted(EPISODES)}")
    return EPISODES[name]
