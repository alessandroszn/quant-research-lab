"""The catalogue of filled-in analyses: what each needs, and a copy ready to run (note 22.18, C).

The program ships its examples (``configs/experiments``) and its studies (``configs/studies``).
:func:`catalogue` lists them. :func:`item_state` says whether one can run in a workspace:

- ``ready``: it reads no file, or public files the workspace has stored;
- ``download``: public files are missing;
- ``own``: it is about the user's own transactions or prices;
- ``invented``: it reads made-up files, the only ones that exist for it.

:func:`filled_in` returns an example for a workspace. One on public data reads the newest file
stored of each dataset, and its window becomes every month those files share: the shipped window
is the made-up files' and says nothing about real ones. A study is copied byte for byte by
:func:`copy_study`, because it was fixed before its results were seen; it reads exactly the files
it names. Nothing here runs an analysis or overwrites a file.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from qrlab.blocks import block_returns, first_whole_period
from qrlab.blocks.before_euro import NO_EURO_HISTORY
from qrlab.core.calendar import Frequency
from qrlab.core.errors import QrlabError
from qrlab.data.jst import DATASET as JST_DATASET
from qrlab.data.ken_french import SOURCE as KEN_FRENCH
from qrlab.data.ken_french import VALUE_WEIGHTED_MONTHLY, parse_ken_french
from qrlab.data.store import RawStore
from qrlab.experiments.config import load_config
from qrlab.experiments.examples import BLOCK_FILES, SUPPORT_FOLDERS, SYNTHETIC_TERMS
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _factor_files as ff
from qrlab.experiments.simple import shared_window
from qrlab.experiments.starting_values import Change, apply_starting_values
from qrlab.experiments.workspace import RawFileEntry

__all__ = [
    "STATUSES",
    "CatalogueItem",
    "FilledIn",
    "ItemState",
    "catalogue",
    "copy_study",
    "filled_in",
    "item_state",
    "newest_files",
    "uses_invented_data",
]

STATUSES = ("ready", "own", "download", "invented")
"""What an analysis of the catalogue can be, in the order of the page's explanation."""

_BY_FILE = {name: dataset for dataset, name in BLOCK_FILES.items()}
_KEN_FRENCH_FILE = "_CSV.zip"  # the library's own names: <dataset>_CSV.zip
_OWN = ("transactions", "own_series.")  # inputs that stand for the user's own files
_FIRST_FACTOR_MONTH = date(1963, 7, 1)  # Fama and French's usual first month


@dataclass(frozen=True)
class CatalogueItem:
    """A filled-in analysis the program ships."""

    id: str  # the file's name, without ``example_``
    kind: str
    study: bool
    path: Path


@dataclass(frozen=True)
class ItemState:
    """Whether an analysis can run in a workspace, and what it lacks."""

    status: str  # one of STATUSES
    missing: tuple[str, ...] = ()  # datasets to download, sorted
    files: tuple[str, ...] = ()  # a study's own files that are not there


@dataclass(frozen=True)
class FilledIn:
    """An example with a workspace's files, before it is written."""

    config: dict[str, Any]
    window: tuple[date, date] | None  # the months its files share, when it reads public ones
    changes: tuple[Change, ...]  # the starting values it took


def catalogue(source: Path) -> tuple[CatalogueItem, ...]:
    """Return the analyses shipped in ``source`` (the repository's layout), by file name."""
    folder = Path(source) / "configs"
    out = []
    for name, study, pattern in (
        ("experiments", False, "example_*.toml"),
        ("studies", True, "*.toml"),
    ):
        for path in sorted((folder / name).glob(pattern)):
            kind = str(_read(path)["experiment"]["kind"])
            out.append(CatalogueItem(path.stem.removeprefix("example_"), kind, study, path))
    return tuple(out)


def newest_files(files: Sequence[RawFileEntry]) -> dict[str, RawFileEntry]:
    """Return dataset -> its newest stored file, from the source the analyses read it from."""
    return {f.dataset: f for f in files if f.latest and f.source == _source(f.dataset)}


def item_state(
    item: CatalogueItem, newest: Mapping[str, RawFileEntry], workspace: Path
) -> ItemState:
    """Return whether ``item`` can run in ``workspace``, whose newest files are ``newest``."""
    if item.study:
        return _study_state(item, Path(workspace))
    inputs = list(_inputs(_read(item.path)))
    if any(name.startswith(_OWN) for name, _ in inputs):
        return ItemState("own")
    datasets = {_dataset(path) for _, path in inputs}
    if None in datasets:
        return ItemState("invented")
    known = sorted(d for d in datasets if d is not None)
    missing = tuple(d for d in known if d not in newest)
    if missing:
        return ItemState("download", missing)
    made_up = any(newest[d].terms == SYNTHETIC_TERMS for d in known)
    return ItemState("invented" if made_up else "ready")


def _study_state(item: CatalogueItem, workspace: Path) -> ItemState:
    """Return whether every file a study names is in the workspace."""
    lacking, names = set(), []
    for _, path in _inputs(_read(item.path)):
        file = (_study_folder(workspace) / path).resolve()
        if not file.is_file():
            lacking.add(file.parent.name)
            names.append(file.name)
    if lacking:
        return ItemState("download", tuple(sorted(lacking)), tuple(names))
    return ItemState("ready")


def filled_in(
    item: CatalogueItem,
    workspace: Path,
    newest: Mapping[str, RawFileEntry],
    *,
    starting: Mapping[str, object] | None = None,
) -> FilledIn:
    """Return an example with the paths and dates of ``workspace``, for its ``configs`` folder.

    Parameters
    ----------
    item
        An example of the catalogue; not a study.
    workspace
        The workspace it will be written in. The made-up files the example reads are copied
        there, next to the others; an existing file is never changed.
    newest
        The workspace's newest files, from :func:`newest_files`.
    starting
        The user's starting values, put over the example's (``apply_starting_values``).

    Raises
    ------
    QrlabError
        For a study, or when a dataset is missing.
    """
    if item.study:
        raise QrlabError(f"{item.id} is a study: it is copied as it is")
    root, config = Path(workspace), _read(item.path)
    state = item_state(item, newest, root)
    if state.missing:
        raise QrlabError(f"{item.id} needs {', '.join(state.missing)}")
    stored: dict[str, str] = {}
    config["inputs"] = _placed(config.get("inputs", {}), item, root, newest, stored)
    parameters, window = config["parameters"], None
    if stored and state.status == "ready":
        parameters, window = _whole_window(item.kind, parameters, stored, root)
    parameters, changes = apply_starting_values(item.kind, parameters, starting or {})
    return FilledIn({**config, "parameters": parameters}, window, changes)


def _placed(
    table: Mapping[str, Any], item: CatalogueItem, root: Path,
    newest: Mapping[str, RawFileEntry], stored: dict[str, str],
) -> dict[str, Any]:  # fmt: skip
    """Return an inputs table with the workspace's files; ``stored`` gets the datasets read."""
    out: dict[str, Any] = {}
    for name, value in table.items():
        if isinstance(value, Mapping):
            out[name] = _placed(value, item, root, newest, stored)
            continue
        dataset = _dataset(str(value))
        if dataset is None:
            file = _brought(item.path.parent / str(value), root)
        else:
            file, stored[name] = newest[dataset].path, dataset
        out[name] = Path(os.path.relpath(file, root / "configs")).as_posix()
    return out


def _brought(file: Path, root: Path) -> Path:
    """Copy a made-up file into the workspace, unless the same one is there; return its place.

    A different file with that name is left alone, and the copy gets a number.
    """
    source = file.resolve()
    support = next((n for n in SUPPORT_FOLDERS if source.parent.name == n), None)
    if support is not None:
        wanted = root / support / source.name
    else:
        parts = source.parts
        inside = parts[len(parts) - 1 - parts[::-1].index("data") :]  # data/…, the last such folder
        wanted = root.joinpath("data", "examples", *inside[1:])
    content, place, number = source.read_bytes(), wanted, 2
    while place.exists() and place.read_bytes() != content:
        place, number = wanted.with_stem(f"{wanted.stem}_{number}"), number + 1
    if not place.exists():
        place.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, place)
    return place


def _whole_window(
    kind: str, parameters: Mapping[str, Any], stored: Mapping[str, str], root: Path
) -> tuple[dict[str, Any], tuple[date, date] | None]:
    """Return ``parameters`` with every month the stored files share as the window, and it.

    Only the dates an example already gives change. The simulated years start when the window
    ends, as for a project (:func:`qrlab.experiments.simple.with_quick_analyses`).
    """
    if kind == "fama_macbeth":
        last = min(_last_month(d, root) for d in stored.values())
        first = _FIRST_FACTOR_MONTH
        return {**parameters, "start": first, "end": last.date()}, (first, last.date())
    if kind in ("economy", "factor_premia"):  # every month of their files, unless they say
        return dict(parameters), None
    if "blocks" not in parameters or set(stored.values()) == {JST_DATASET}:
        return _whole_years(kind, parameters, stored, root)
    factors = ff.needs(parameters) if kind == "explain_lab" else None
    window = shared_window(
        parameters["blocks"] if factors is None else factors.blocks,
        root,
        currency=parameters["currency"],
        real=kind == "future_lab" or parameters.get("real") is True,
        euro_before_1999=str(parameters.get("euro_before_1999", NO_EURO_HISTORY)),
    )
    if factors is not None:  # the config gives no dates: these are the months the run finds
        until = min([window.end, *(_last_month(d, root).date() for d in factors.files)])
        return dict(parameters), (window.start, until)
    ends = {"window_start": window.start, "window_end": window.end}
    out, _ = apply_starting_values(kind, parameters, ends)
    if kind == "future_lab":
        out["start"] = window.end
    return out, (window.start, window.end)


_FIRST_YEAR = ("asset_history", "history_lab", "model_check")  # their ``start`` is optional


def _whole_years(
    kind: str, parameters: Mapping[str, Any], stored: Mapping[str, str], root: Path
) -> tuple[dict[str, Any], tuple[date, date] | None]:
    """Return ``parameters`` over the years the annual file has whole, and those years.

    The real file has holes the made-up one has not (design note 22.22, F2): Italy's bills start
    again in 1922. An example keeps reading every year when there is no hole.
    """
    if (kind != "future_lab" and kind not in _FIRST_YEAR) or "blocks" not in parameters:
        return dict(parameters), None
    (dataset,) = set(stored.values())
    path = RawStore(root / "data").latest(_source(dataset), dataset).path
    data = {dataset: b.load(path, dataset)}
    blocks, currency = parameters["blocks"], parameters["currency"]
    real = kind == "future_lab" or parameters.get("real") is True
    first = first_whole_period(blocks, data, currency=currency, real=real)
    history = block_returns(blocks, data, currency=currency, real=real, start=first)
    last = pd.Timestamp(history.returns.index[-1]).date()
    out = copy.deepcopy(dict(parameters))
    if kind == "future_lab":
        out["assumptions"] = {**out["assumptions"], "window_start": first, "window_end": last}
    else:
        out["start"] = first
    return out, (first, last)


def _last_month(dataset: str, root: Path) -> pd.Timestamp:
    """Return the last month of the newest stored file of a Ken French dataset."""
    store = RawStore(root / "data")
    stored = store.latest(_source(dataset), dataset)
    section = VALUE_WEIGHTED_MONTHLY if "Portfolios" in dataset else None
    data = parse_ken_french(
        store.read(stored), stored.provenance, frequency=Frequency.MONTHLY, section=section
    )
    return pd.Timestamp(data.data.index[-1])


def copy_study(item: CatalogueItem, workspace: Path) -> Path:
    """Copy a study to ``configs/studies``, byte for byte; return its place.

    The same file already there is used as it is.

    Raises
    ------
    QrlabError
        For an analysis that is no study, or when a different file has that name.
    """
    if not item.study:
        raise QrlabError(f"{item.id} is not a study")
    place = _study_folder(Path(workspace)) / item.path.name
    content = item.path.read_bytes()
    if place.exists():
        if place.read_bytes() != content:
            raise QrlabError(f"{place} is a different study with the same name")
        return place
    place.parent.mkdir(parents=True, exist_ok=True)
    place.write_bytes(content)
    return place


def uses_invented_data(config: Path, workspace: Path) -> bool:
    """Whether an analysis reads made-up files of the program's examples.

    A config that cannot be read uses none.
    """
    try:
        inputs = load_config(config).inputs.values()
    except (QrlabError, OSError, KeyError, TypeError, ValueError):
        return False
    made_up = (Path(workspace) / "data" / "examples").resolve()
    return any(made_up in path.parents or _made_up_file(path) for path in inputs)


def _made_up_file(path: Path) -> bool:
    try:
        text = path.with_name(path.name + ".provenance.json").read_text(encoding="utf-8")
        return bool(json.loads(text).get("terms") == SYNTHETIC_TERMS)
    except (OSError, ValueError, AttributeError):
        return False


# ------------------------------------------------------------------------------ helpers
def _read(path: Path) -> dict[str, Any]:
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def _study_folder(workspace: Path) -> Path:
    return workspace / "configs" / "studies"


def _inputs(config: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """Yield each input's name (``group.key`` in a table of files) and its path as written."""
    for name, value in config.get("inputs", {}).items():
        if isinstance(value, Mapping):
            yield from ((f"{name}.{key}", str(path)) for key, path in value.items())
        else:
            yield name, str(value)


def _dataset(path: str) -> str | None:
    """Return the public dataset a made-up file stands for; None when it stands for none."""
    name = path.rsplit("/", 1)[-1]
    if name in _BY_FILE:
        return _BY_FILE[name]
    return name.removesuffix(_KEN_FRENCH_FILE) if name.endswith(_KEN_FRENCH_FILE) else None


def _source(dataset: str) -> str:
    """Return where a dataset is stored; the portfolios of a test are Ken French's."""
    if f"{dataset}{_KEN_FRENCH_FILE}" in _TEST_FILES:
        return KEN_FRENCH
    return b.source_of(dataset)


_TEST_FILES = frozenset({"25_Portfolios_5x5_CSV.zip"})  # an example's, not a building block's
