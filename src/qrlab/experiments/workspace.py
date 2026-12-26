"""Read-only queries on a workspace folder, shared by the desktop app and the CLI.

A workspace is a folder with ``configs/`` (experiment TOML files), ``data/`` (git-ignored: user
files and the raw store under ``data/raw``), ``portfolios/`` (one folder per portfolio described
in the app, phase 8.8) and ``results/`` (run outputs with ``record.json``).
Nothing here computes or changes anything: it lists configs with their validation status, the
runs that were recorded, and the raw files with their provenance.
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from qrlab.core.errors import QrlabError, ValidationError
from qrlab.data.store import RawStore
from qrlab.experiments.config import load_config
from qrlab.experiments.registry import ExperimentKind
from qrlab.experiments.runner import RECORD, validate_experiment

__all__ = [
    "WORKSPACE_FOLDERS",
    "ConfigEntry",
    "RawFileEntry",
    "RunEntry",
    "config_template",
    "create_workspace",
    "enclosing_workspace",
    "list_configs",
    "list_raw_files",
    "list_runs",
]

WORKSPACE_FOLDERS = ("configs", "data", "portfolios", "results")

_MARKS = ("configs", "results")  # the folders every workspace has had since the first version
_INSIDE = (*WORKSPACE_FOLDERS, "lab")

_CONFIG_ERRORS = (QrlabError, tomllib.TOMLDecodeError, OSError, ValueError, KeyError, TypeError)


@dataclass(frozen=True)
class ConfigEntry:
    """A config file, its kind (if readable) and whether it validates."""

    path: Path
    name: str | None
    kind: str | None
    valid: bool
    error: str | None
    project: str = ""  # the Portfolio Lab project that wrote it; empty for one of ``configs/``


@dataclass(frozen=True)
class RunEntry:
    """A recorded run (one ``record.json``)."""

    output_dir: Path
    name: str
    kind: str
    status: str
    started: str
    finished: str
    config_sha256: str
    configurations_tried: int
    error: str | None


@dataclass(frozen=True)
class RawFileEntry:
    """A raw-store file with its provenance."""

    path: Path
    source: str
    dataset: str
    url: str
    retrieved_at: datetime
    size_bytes: int
    sha256: str
    terms: str
    latest: bool
    age_days: int


def create_workspace(root: Path) -> Path:
    """Create the :data:`WORKSPACE_FOLDERS` under ``root`` (existing ones are kept)."""
    folder = Path(root)
    if folder.exists() and not folder.is_dir():
        raise QrlabError(f"{folder} is a file, not a folder")
    for name in WORKSPACE_FOLDERS:
        (folder / name).mkdir(parents=True, exist_ok=True)
    return folder


def enclosing_workspace(folder: Path) -> Path | None:
    """Return the workspace ``folder`` is, or is inside of; ``None`` when there is none.

    A workspace is a folder with ``configs/`` and ``results/``: the nearest one from
    ``folder`` up is returned. A folder named like a part of a workspace (``data``,
    ``portfolios``, ``lab``, …) directly inside one belongs to it even when it has those
    folders too, as happens when it was once opened by mistake.
    """
    here = Path(folder).resolve()
    found = next((p for p in (here, *here.parents) if _is_workspace(p)), None)
    parts = {os.path.normcase(name) for name in _INSIDE}
    while (
        found is not None and os.path.normcase(found.name) in parts and _is_workspace(found.parent)
    ):
        found = found.parent
    return found


def _is_workspace(folder: Path) -> bool:
    return all((folder / name).is_dir() for name in _MARKS)


def list_configs(
    root: Path,
    *,
    kinds: Mapping[str, ExperimentKind],
    only: Collection[str] | None = None,
    projects: bool = False,
) -> list[ConfigEntry]:
    """Every ``*.toml`` under ``configs/``, sorted by path, with its validation result.

    With ``only``, configs of other kinds are left out without being validated (one whose kind
    cannot be read stays). With ``projects``, the configs the Portfolio Lab wrote for its
    projects (``lab/<project>/configs/``) follow, each with its project's name.
    """
    folder = Path(root) / "configs"
    found = [(path, "") for path in sorted(folder.rglob("*.toml"))] if folder.is_dir() else []
    if projects:
        written = sorted((Path(root) / "lab").glob("*/configs/*.toml"))
        found += [(path, path.parents[1].name) for path in written]
    entries = []
    for path, project in found:
        name = kind = None
        try:
            config = load_config(path)
            name, kind = config.name, config.kind
        except _CONFIG_ERRORS:
            pass
        if only is not None and kind is not None and kind not in only:
            continue
        error = None
        try:
            validate_experiment(path, kinds=kinds)
        except _CONFIG_ERRORS as exc:
            error = f"{type(exc).__name__}: {exc}"
        entries.append(ConfigEntry(path, name, kind, error is None, error, project))
    return entries


def list_runs(root: Path) -> list[RunEntry]:
    """Every ``record.json`` under ``results/``, newest finished first.

    Unreadable records are skipped: a folder without a valid record is an incomplete run.
    Folders whose name starts with a dot are skipped too: they are a run's staging folder or
    the earlier outputs it is replacing (design note 12.2).
    """
    folder = Path(root) / "results"
    runs = []
    for record_path in folder.rglob(RECORD) if folder.is_dir() else []:
        if any(part.startswith(".") for part in record_path.relative_to(folder).parts[:-1]):
            continue
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            runs.append(
                RunEntry(
                    output_dir=record_path.parent,
                    name=str(record["experiment"]["name"]),
                    kind=str(record["experiment"]["kind"]),
                    status=str(record["status"]),
                    started=str(record["started"]),
                    finished=str(record["finished"]),
                    config_sha256=str(record["config"]["sha256"]),
                    configurations_tried=int(record["configurations_tried"]),
                    error=None if record["error"] is None else str(record["error"]),
                )
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(runs, key=lambda r: (r.finished, str(r.output_dir)), reverse=True)


def list_raw_files(root: Path, *, now: datetime) -> list[RawFileEntry]:
    """Every raw-store vintage under ``data/raw``, by source and dataset, oldest first.

    ``now`` must be timezone-aware; the age is in whole days.
    """
    if now.utcoffset() is None:
        raise QrlabError("now must be timezone-aware")
    raw = Path(root) / "data" / "raw"
    store = RawStore(Path(root) / "data")
    entries = []
    sources = _folders(raw) if raw.is_dir() else []
    for source in sources:
        for dataset in _folders(raw / source):
            vintages = store.vintages(source, dataset)
            for position, stored in enumerate(vintages):
                p = stored.provenance
                entries.append(
                    RawFileEntry(
                        path=stored.path,
                        source=p.source,
                        dataset=p.dataset,
                        url=p.url,
                        retrieved_at=p.retrieved_at,
                        size_bytes=p.size_bytes,
                        sha256=p.sha256,
                        terms=p.terms,
                        latest=position == len(vintages) - 1,
                        age_days=(now - p.retrieved_at).days,
                    )
                )
    return entries


def _folders(path: Path) -> list[str]:
    """Return the names of the folders in ``path``, sorted."""
    with os.scandir(path) as entries:
        return sorted(e.name for e in entries if e.is_dir())


def config_template(
    kind: ExperimentKind,
    *,
    inputs: Mapping[str, str] | None = None,
    parameters: Mapping[str, str] | None = None,
    groups: Mapping[str, Mapping[str, str]] | None = None,
    seed: int | None = None,
    name: str = "my-experiment",
) -> str:
    """Return a skeleton config for ``kind``: every required key, values left to fill in.

    ``inputs`` (paths, relative to the config) and ``parameters`` (TOML values, e.g.
    ``'"native"'``) are written filled in instead (phase 8.8); their names must be the kind's.
    ``groups`` does the same for the input groups: the files by key (design note 20.3), and
    ``seed`` for the seed of a kind that needs one with some settings and ``name`` for
    the experiment and its folder of results (22.19b).
    """
    given_inputs = dict(inputs or {})
    given_groups = dict(groups or {})
    unknown = sorted(set(given_groups) - set(kind.input_groups))
    if unknown:
        raise ValidationError(f"unknown input groups {unknown} for {kind.name}")
    given = dict(parameters or {})
    unknown = sorted(set(given_inputs) - set(kind.inputs) - set(kind.optional_inputs))
    if unknown:
        raise ValidationError(f"unknown inputs {unknown} for {kind.name}")
    unknown = sorted(set(given) - set(kind.parameters) - set(kind.optional_parameters))
    if unknown:
        raise ValidationError(f"unknown parameters {unknown} for {kind.name}")

    def input_line(name: str, optional: bool) -> str:
        if name in given_inputs:
            return f"{name} = {json.dumps(given_inputs[name])}"
        return (
            f'# {name} = "../data/FILL-IN"  # optional'
            if optional
            else (f'{name} = "../data/FILL-IN"')
        )

    def parameter_line(name: str, optional: bool) -> str:
        if name in given:
            return f"{name} = {given[name]}"
        return f"# {name} = FILL-IN" + ("  # optional" if optional else "")

    lines = [
        f"# New {kind.name} experiment: {kind.description}.",
        "# Fill in every value, then Validate. Paths are relative to this file.",
        "",
        "[experiment]",
        f"name = {json.dumps(name)}",
        f'kind = "{kind.name}"',
        'hypothesis = "State the question before running"',
    ]
    if seed is not None:
        lines.append(f"seed = {seed}")
    elif kind.needs_seed:
        lines.append("seed = 1")
    elif kind.seed_needed is not None:
        lines.append(f"# seed = 1  # {kind.seed_when}")
    lines += ["", "[inputs]"]
    lines += [input_line(name, False) for name in kind.inputs]
    lines += [input_line(name, True) for name in kind.optional_inputs]
    for group in kind.input_groups:
        if given_groups.get(group):
            lines += ["", f"[inputs.{group}]"]
            lines += [f"{k} = {json.dumps(v)}" for k, v in given_groups[group].items()]
            continue
        lines += [
            "",
            f"# [inputs.{group}]  # optional group: one file per key",
            '# KEY = "../data/FILL-IN"',
        ]
    lines += ["", "[parameters]"]
    lines += [parameter_line(name, False) for name in kind.parameters]
    lines += [parameter_line(name, True) for name in kind.optional_parameters]
    lines += ["", "[output]", f'directory = "../results/{name}"', ""]
    return "\n".join(lines)
