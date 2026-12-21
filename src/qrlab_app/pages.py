"""Pages built when they are first needed, and drawn again only on a change (design note 22.13)."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Generic, TypeVar, overload

__all__ = ["LazyPages", "workspace_stamp"]

T = TypeVar("T")
_WATCHED = (".toml", ".qrlab", "record.json")


class LazyPages(Sequence[T], Generic[T]):
    """A fixed list of pages, each built the first time it is asked for."""

    def __init__(self, count: int, build: Callable[[int], T]) -> None:
        """Prepare ``count`` pages; ``build`` makes the one at a position."""
        self._pages: list[T | None] = [None] * count
        self._build = build

    def __len__(self) -> int:
        """Return how many pages there are, built or not."""
        return len(self._pages)

    @overload
    def __getitem__(self, position: int) -> T: ...

    @overload
    def __getitem__(self, position: slice) -> list[T]: ...

    def __getitem__(self, position: int | slice) -> T | list[T]:
        """Return a page, building it now if nobody asked for it before."""
        if isinstance(position, slice):
            return [self[i] for i in range(len(self))[position]]
        index = range(len(self))[position]  # a negative or wrong position, as in a list
        page = self._pages[index]
        if page is None:
            page = self._pages[index] = self._build(index)
        return page

    def built(self) -> Iterator[T]:
        """Return the pages built so far, in order."""
        return (page for page in list(self._pages) if page is not None)


def workspace_stamp(root: Path) -> tuple[object, ...]:
    """Return what tells whether a page of ``root`` would show something else.

    The configs, the projects and the run records count by path, time and size; the raw store,
    which only grows, by the time of each dataset's folder. Two equal stamps mean that nothing
    the pages read has changed.
    """
    files: list[object] = [str(root)]
    for name in ("configs", "lab", "results"):
        _files(os.path.join(root, name), files)
    raw = os.path.join(root, "data", "raw")
    for source in _entries(raw):
        if source.is_dir():
            files.extend((d.path, os.stat(d.path).st_mtime_ns) for d in _entries(source.path))
    return tuple(files)


def _entries(folder: str) -> list[os.DirEntry[str]]:
    """Return a folder's entries by name; none when it is missing."""
    try:
        with os.scandir(folder) as found:
            return sorted(found, key=lambda e: e.name)
    except OSError:
        return []


def _files(folder: str, out: list[object]) -> None:
    for entry in _entries(folder):
        if entry.is_dir():
            _files(entry.path, out)
        elif entry.name.endswith(_WATCHED):
            seen = entry.stat()
            out.append((entry.path, seen.st_mtime_ns, seen.st_size))
