"""The building blocks in groups, for a picker a person can read (design note 22.9).

The catalogue is one list of some one hundred and seventy blocks. A picker shows it in groups
with a title in plain words: shares of the world and its regions, of single countries, by size and
style in the US and by region, by US industry, government bonds in euro and of other countries,
company bonds, gold, cash, inflation and the annual series since 1870. Every block is in exactly
one group, in the catalogue's order. The easy version offers the short list it had before the
styles, sectors, further countries and currencies of design note 22.16.

A block matches a search when every word typed is somewhere in its name, its group's title,
its currency or its id, in either language, whatever the accents and capitals.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from qrlab.blocks.more_blocks import more_blocks
from qrlab.experiments.guided import BlockFact, block_facts

__all__ = ["BlockGroup", "block_groups", "matches"]

_REGIONS = frozenset({
    "developed_equity", "world_ex_us_equity", "north_america_equity", "europe_equity",
    "asia_pacific_equity", "emerging_equity",
})  # fmt: skip
_STYLES = frozenset({
    "us_small_equity", "us_large_value", "us_large_growth", "us_small_value", "us_small_growth",
    "us_low_volatility", "us_high_dividend", "us_quality", "us_momentum",
})  # fmt: skip
_EASY_COUNTRIES = frozenset(
    f"{country}_equity"
    for country in ("us", "japan", "italy", "germany", "france", "spain", "switzerland", "uk",
                    "canada", "australia")
)  # fmt: skip
_REGIONAL_STYLE = re.compile(
    r"(developed|europe|emerging)_(large_value|small_equity|quality|momentum)"
)


@dataclass(frozen=True)
class BlockGroup:
    """A titled group of blocks."""

    id: str
    en: str
    it: str
    blocks: tuple[BlockFact, ...]

    def title(self, language: str) -> str:
        """Return the group's title in ``language``."""
        return self.it if language == "it" else self.en


_LATER = frozenset(b.id for b in more_blocks())
_Rule = Callable[[BlockFact], bool]
# The first rule a block meets is its group.
_RULES: tuple[tuple[str, str, str, _Rule], ...] = (
    ("long", "Long history: one value a year since the 1870s",
     "Storia lunga: un valore l'anno dal 1870 circa", lambda f: f.id.startswith("jst_")),
    ("world", "Shares: world and regions", "Azioni: mondo e aree",
     lambda f: f.id in _REGIONS),
    ("styles", "US shares: size and style", "Azioni USA: dimensione e stile",
     lambda f: f.id in _STYLES),
    ("regional_styles", "Shares by region: size and style",
     "Azioni per area: dimensione e stile", lambda f: _REGIONAL_STYLE.fullmatch(f.id) is not None),
    ("industries", "US shares: industries", "Azioni USA: settori",
     lambda f: f.id.startswith(("us_industry_", "us_sector_"))),
    ("countries", "Shares: single countries", "Azioni: singoli Paesi",
     lambda f: f.asset_class == "equity"),
    ("euro_bonds", "Government bonds in euro", "Titoli di Stato in euro",
     lambda f: f.asset_class == "government_bond" and f.currency == "EUR"),
    ("other_bonds", "Government bonds in other currencies", "Titoli di Stato in altre valute",
     lambda f: f.asset_class == "government_bond"),
    ("credit", "Company bonds", "Obbligazioni aziendali",
     lambda f: f.asset_class == "credit"),
    ("linked", "Inflation-linked bonds", "Obbligazioni indicizzate all'inflazione",
     lambda f: f.asset_class == "inflation_linked"),
    ("gold", "Gold", "Oro", lambda f: f.asset_class == "gold"),
    ("cash", "Cash", "Liquidità", lambda f: f.asset_class == "cash"),
    ("other", "Inflation and other", "Inflazione e altro", lambda f: True),
)  # fmt: skip
_ORDER = ("world", "countries", "styles", "regional_styles", "industries", "euro_bonds",
          "other_bonds", "credit", "linked", "gold", "cash", "other", "long")  # fmt: skip


def _easy(key: str, fact: BlockFact) -> bool:
    """Whether the easy version offers a block: the list it had before design note 22.16."""
    return fact.id not in _LATER and (key != "countries" or fact.id in _EASY_COUNTRIES)


def block_groups(*, monthly: bool = False, easy: bool = False) -> tuple[BlockGroup, ...]:
    """Return the catalogue in groups; with ``monthly``, only what a monthly portfolio can hold.

    ``monthly`` leaves out the annual series, which cannot be mixed with monthly ones, and the
    inflation index, which nobody holds; ``easy`` keeps the easy version's short list.
    """
    found: dict[str, list[BlockFact]] = {key: [] for key in _ORDER}
    for fact in block_facts():
        key = next(key for key, _, _, rule in _RULES if rule(fact))
        if not easy or _easy(key, fact):
            found[key].append(fact)
    titles = {key: (en, it) for key, en, it, _ in _RULES}
    left_out = {"long", "other"} if monthly else set()
    return tuple(
        BlockGroup(key, *titles[key], tuple(found[key]))
        for key in _ORDER
        if found[key] and key not in left_out
    )


def matches(fact: BlockFact, group: BlockGroup, text: str) -> bool:
    """Whether ``fact`` answers a search for ``text`` (blank text: every block does)."""
    place = _plain(
        " ".join((fact.id, fact.name_en, fact.name_it, group.en, group.it, fact.currency))
    )
    return all(word in place for word in _plain(text).split())


def _plain(text: str) -> str:
    """Return ``text`` in lower case without accents."""
    split = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in split if not unicodedata.combining(c))
