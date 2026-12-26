"""The catalogue of analyses the user can try (design note 22.18, C). Qt-free.

The library says what each shipped analysis needs (:mod:`qrlab.experiments.catalogue`); this
view-model gives them their words and pages, filters them, and writes the copy that is run.
"""

from __future__ import annotations

import json
import re
import tomllib
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import tomli_w

from qrlab.experiments.catalogue import (
    CatalogueItem,
    ItemState,
    catalogue,
    copy_study,
    filled_in,
    item_state,
    newest_files,
)
from qrlab.experiments.config import load_config
from qrlab.experiments.starting_values import Change
from qrlab.experiments.workspace import list_raw_files
from qrlab_app.catalogue_texts import card
from qrlab_app.viewmodels import AppError, WorkspaceViewModel

__all__ = ["STUDIES", "CatalogueViewModel", "Entry", "Tried", "file_name"]

STUDIES = "studies"
"""The group of the study files, next to the pages."""

_LONGEST = 60  # characters: a file name still readable in a list


def file_name(question: str) -> str:
    """Return a card's question as a file name: plain letters, digits and underscores."""
    plain = unicodedata.normalize("NFKD", question.replace("%", " ")).encode("ascii", "ignore")
    words: list[str] = re.findall(r"[a-z0-9]+", plain.decode("ascii").lower())
    name = words[0]
    for word in words[1:]:
        if len(name) + 1 + len(word) > _LONGEST:
            break
        name = f"{name}_{word}"
    return name


@dataclass(frozen=True)
class Entry:
    """A card: an analysis, its group (a page's key, or the studies) and what it lacks."""

    item: CatalogueItem
    group: str
    state: ItemState | None  # None without a working folder


@dataclass(frozen=True)
class Tried:
    """A copy ready to run, or the one already there."""

    path: Path
    done: bool  # this very analysis has its result already
    window: tuple[date, date] | None = None
    changes: tuple[Change, ...] = ()


class CatalogueViewModel:
    """The shipped analyses, what each needs in the open folder, and the copies made of them."""

    def __init__(
        self,
        workspace: WorkspaceViewModel,
        *,
        examples_source: Callable[[], Path | None],
        screens: Sequence[tuple[str, tuple[str, ...]]],
        now: Callable[[], datetime],
    ) -> None:
        """Bind to the workspace; ``screens`` are the pages and their kinds, in order."""
        self.workspace = workspace
        self.now = now
        self._source = examples_source
        self._screens = tuple(screens)
        self._pages = {kind: key for key, kinds in screens for kind in kinds}
        self._items: tuple[CatalogueItem, ...] | None = None
        self.entries: list[Entry] = []

    @property
    def items(self) -> tuple[CatalogueItem, ...]:
        """Return the shipped analyses, in the pages' order, the studies last; read once."""
        if self._items is None:
            source = self._source()
            found = () if source is None else catalogue(source)
            place = {key: n for n, (key, _) in enumerate(self._screens)}
            place[STUDIES] = len(place)
            self._items = tuple(sorted(found, key=lambda i: place[self.group(i)]))
        return self._items

    @property
    def groups(self) -> list[str]:
        """Return the groups that hold an analysis, in order."""
        return list(dict.fromkeys(self.group(item) for item in self.items))

    def group(self, item: CatalogueItem) -> str:
        """Return an analysis's group: its page, or the studies."""
        return STUDIES if item.study else self._pages[item.kind]

    def refresh(self) -> list[Entry]:
        """Read again what the working folder has, and what each analysis lacks."""
        root = self.workspace.root
        newest = {} if root is None else newest_files(list_raw_files(root, now=self.now()))
        self.entries = [
            Entry(i, self.group(i), None if root is None else item_state(i, newest, root))
            for i in self.items
        ]
        return self.entries

    def fits(self, entry: Entry, language: str, *, words: str, group: str, status: str) -> bool:
        """Return whether a card is one of those looked for; empty means any."""
        if group and entry.group != group:
            return False
        if status and (entry.state is None or entry.state.status != status):
            return False
        text = " ".join((*card(entry.item.id, language), entry.item.id.replace("_", " ")))
        return all(word in _plain(text) for word in _plain(words).split())

    def prepare(
        self, item: CatalogueItem, language: str, *, starting: Mapping[str, object]
    ) -> Tried:
        """Copy an analysis into the folder, ready to run; nothing is overwritten.

        The copy is named after the card's question. The same analysis copied before is used
        again, with its result when it has one; another file with that name gives the new one a
        number.

        Raises
        ------
        AppError
            Without a folder, or when the analysis cannot be copied.
        """
        root = self.workspace.require()
        try:
            if item.study:
                path = copy_study(item, root)
                return Tried(path, _done(path))
            newest = newest_files(list_raw_files(root, now=self.now()))
            filled = filled_in(item, root, newest, starting=starting)
            base = file_name(card(item.id, language).question)
            path, new = _place(filled.config, root, base)
            if new:
                path.write_text(
                    tomli_w.dumps(_named(filled.config, path.stem)),
                    encoding="utf-8",
                    newline="\n",
                )
        except Exception as exc:  # the library's refusal or the disk's, in their own words
            raise AppError("catalogue.refused", error=str(exc)) from exc
        return Tried(path, not new and _done(path), filled.window, filled.changes)


def _plain(text: str) -> str:
    """Return ``text`` in small letters without accents, to be searched."""
    plain = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in plain if not unicodedata.combining(c))


def _named(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Return a config with its own name and output folder."""
    return {
        **config,
        "experiment": {**config["experiment"], "name": name},
        "output": {"directory": f"../results/{name}"},
    }


def _place(config: Mapping[str, Any], root: Path, base: str) -> tuple[Path, bool]:
    """Return where a copy goes, and whether it is a new file.

    The first name that is free, results included, or that holds the very same analysis.
    """
    number = 1
    while True:
        name = base if number == 1 else f"{base}_{number}"
        path = root / "configs" / f"{name}.toml"
        if not path.exists():
            if not (root / "results" / name).exists():
                return path, True
        elif _same(path, _named(config, name)):
            return path, False
        number += 1


def _same(path: Path, config: Mapping[str, Any]) -> bool:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8")) == dict(config)
    except (OSError, ValueError):  # a file being edited, or no text
        return False


def _done(path: Path) -> bool:
    """Whether an analysis has a result made with the settings it has now."""
    try:
        config = load_config(path)
        record = json.loads((config.output_dir / "record.json").read_text(encoding="utf-8"))
        return bool(record["status"] == "success" and record["config"]["sha256"] == config.hash)
    except (OSError, ValueError, KeyError, TypeError):  # never run, or not readable
        return False
