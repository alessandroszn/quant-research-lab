"""Recognise the holdings file of an issuer by its layout (design note 20.6).

The mappings of the issuers whose files qrlab reads are shipped inside the package, in the folder
``issuer_files`` next to this module: the same files as in ``configs/csv_mappings/``. A file is
recognised only when exactly one of them fits it: the header matches, every row is read and the
file states its date. The closest one is never picked.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from importlib.resources import files

import pandas as pd

from qrlab.core.errors import QrlabError, ValidationError
from qrlab.data.errors import ParseError
from qrlab.instruments.holdings import validated_holdings
from qrlab.instruments.io import (
    HoldingsCsvMapping,
    holdings_mapping_of,
    read_holdings_date,
    read_holdings_table,
)

__all__ = ["HoldingsLayout", "RecognisedHoldings", "holdings_layouts", "recognise_holdings"]


@dataclass(frozen=True)
class HoldingsLayout:
    """A shipped mapping: its file name without the ending, the mapping and the file's text."""

    key: str
    mapping: HoldingsCsvMapping
    text: str

    @property
    def issuer(self) -> str:
        """The issuer's name, as in the data-sources guide."""
        source = self.mapping.source
        return self.key if source is None else source.name


@dataclass(frozen=True)
class RecognisedHoldings:
    """A file that fits one layout: its date and its holdings, one row each."""

    layout: HoldingsLayout
    as_of: date
    holdings: pd.DataFrame


def holdings_layouts() -> tuple[HoldingsLayout, ...]:
    """Return the shipped layouts, sorted by key."""
    folder = files("qrlab.instruments") / "issuer_files"
    texts = {
        entry.name.removesuffix(".toml"): entry.read_text(encoding="utf-8")
        for entry in folder.iterdir()
        if entry.name.endswith(".toml")
    }
    return tuple(
        HoldingsLayout(key, holdings_mapping_of(text, f"{key}.toml"), text)
        for key, text in sorted(texts.items())
    )


def recognise_holdings(
    content: bytes, *, layouts: tuple[HoldingsLayout, ...] | None = None
) -> RecognisedHoldings:
    """Return the issuer's layout a holdings file fits, its date and its holdings.

    Parameters
    ----------
    content
        The file as downloaded.
    layouts
        The layouts to try; ``None`` for the shipped ones (:func:`holdings_layouts`).

    Raises
    ------
    ParseError
        When no layout fits, with the reason for each, or when more than one does.
    """
    found: list[RecognisedHoldings] = []
    refused: list[str] = []
    for layout in holdings_layouts() if layouts is None else layouts:
        try:
            found.append(_read(content, layout))
        except QrlabError as exc:
            refused.append(f"{layout.issuer}: {exc}")
    if len(found) > 1:
        names = ", ".join(f.layout.key for f in found)
        raise ParseError(f"the file fits more than one layout: {names}")
    if not found:
        raise ParseError("the file fits no known layout. " + "; ".join(refused))
    return found[0]


def _read(content: bytes, layout: HoldingsLayout) -> RecognisedHoldings:
    table, _ = read_holdings_table(content, layout.mapping)
    as_of = read_holdings_date(content, layout.mapping)
    if as_of is None:
        raise ValidationError(f"the mapping {layout.key} does not say where the date is")
    return RecognisedHoldings(layout, as_of, validated_holdings(table))
