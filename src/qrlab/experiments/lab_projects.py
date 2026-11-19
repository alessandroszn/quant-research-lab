"""Portfolio Lab projects: one ``.qrlab`` file, the configs it stands for (design note 14.6a).

A project holds what the lab's analyses share (the blocks, the currency, real terms and up to
six candidates) and, for each chosen analysis, the rest of that kind's parameters unchanged.
It holds no paths: the inputs are the newest files of the workspace's raw store and the
outputs go under ``results/lab/<project>/``. The configs it stands for are ordinary experiment
configs, written to ``lab/<project>/configs/`` and run by the same runner as any other.

The comparison only *selects* numbers the analyses wrote, each with its table's tag and the
file and column it came from; it computes nothing.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import tomli_w

from qrlab.blocks import block
from qrlab.core.errors import QrlabError, ValidationError
from qrlab.data.automated import AUTOMATED
from qrlab.data.store import RawStore
from qrlab.experiments.config import config_hash, require_keys
from qrlab.experiments.guided import stored_inputs
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds._params import number
from qrlab.experiments.runner import RECORD, validate_experiment
from qrlab.lab.history import check_weights

__all__ = [
    "ANALYSES",
    "FORMAT",
    "LAB_FOLDER",
    "LabProject",
    "candidate_totals",
    "lab_comparison",
    "project_configs",
    "project_missing",
    "project_workspace",
    "read_project",
    "write_comparison",
    "write_project_configs",
]

FORMAT = 1
"""The project file format this program writes and reads."""
LAB_FOLDER = "lab"
ANALYSES: Mapping[str, str] = {
    "history": "history_lab",
    "future": "future_lab",
    "check": "model_check",
    "shocks": "shock_lab",
    "construction": "construction_lab",
}
"""Analysis name in a project -> experiment kind, in the order they are written and run."""
_PER_CANDIDATE = frozenset({"history", "check"})  # their kinds take one portfolio
_SHARED = frozenset({"blocks", "currency", "real", "candidates", "weights"})
_NOT_IN_A_PROJECT = frozenset({"own_series"})  # own series stay on the history lab's screen
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


@dataclass(frozen=True)
class LabProject:
    """A checked project file."""

    path: Path
    id: str  # the file's stem: names the project's folders
    name: str
    seed: int
    blocks: tuple[str, ...]
    currency: str
    real: bool
    candidates: Mapping[str, Mapping[str, float]]
    analyses: Mapping[str, Mapping[str, object]]


def read_project(path: Path) -> LabProject:
    """Read and check a ``.qrlab`` project file; the analyses' own keys are checked later."""
    path = Path(path)
    if path.suffix != ".qrlab":
        raise ValidationError(f"{path.name}: a project file ends in .qrlab")
    if not _SAFE.match(path.stem):
        raise ValidationError(
            f"{path.name}: a project's file name may use letters, digits, - and _ only"
        )
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValidationError(f"{path.name}: cannot be read as TOML ({exc})") from exc
    require_keys(
        raw, required={"project", "portfolio", "candidates", "analyses"}, optional=set(),
        where=path.name,
    )  # fmt: skip
    for table in ("project", "portfolio", "candidates", "analyses"):
        if not isinstance(raw[table], dict):
            raise ValidationError(f"[{table}] must be a table")
    project = raw["project"]
    require_keys(project, required={"format", "name", "seed"}, optional=set(), where="[project]")
    version = project["format"]
    if type(version) is not int or version < 1:
        raise ValidationError("[project] format must be a whole number")
    if version > FORMAT:
        raise ValidationError(
            f"this project was written in format {version}; this program reads format "
            f"{FORMAT}: update the program"
        )
    name = project["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("[project] name must be non-empty text")
    seed = project["seed"]
    if type(seed) is not int or seed < 0:
        raise ValidationError("[project] seed must be a whole number >= 0")
    portfolio = raw["portfolio"]
    require_keys(portfolio, required={"blocks", "currency", "real"}, optional=set(),
                 where="[portfolio]")  # fmt: skip
    blocks = portfolio["blocks"]
    if not isinstance(blocks, list) or not blocks or not all(isinstance(x, str) for x in blocks):
        raise ValidationError("[portfolio] blocks must be a non-empty list of building blocks")
    if len(set(blocks)) != len(blocks):
        raise ValidationError("[portfolio] blocks: a building block is listed twice")
    for item in blocks:
        block(item)  # refuses an unknown block
    currency, real = portfolio["currency"], portfolio["real"]
    if not isinstance(currency, str) or not currency:
        raise ValidationError("[portfolio] currency must be text")
    if not isinstance(real, bool):
        raise ValidationError("[portfolio] real must be true or false")
    candidates = b.parse_candidates(raw["candidates"], list(blocks))
    for candidate in candidates:
        if not _SAFE.match(candidate):
            raise ValidationError(
                f"candidate {candidate!r}: a candidate's name may use letters, digits, - and _ only"
            )
    analyses = raw["analyses"]
    if not analyses:
        raise ValidationError("[analyses] must choose at least one analysis")
    unknown = sorted(set(analyses) - set(ANALYSES))
    if unknown:
        raise ValidationError(f"[analyses] unknown {unknown}; choose from {list(ANALYSES)}")
    for analysis, table in analyses.items():
        if not isinstance(table, dict):
            raise ValidationError(f"[analyses.{analysis}] must be a table")
        repeated = sorted(_SHARED & set(table))
        if repeated:
            raise ValidationError(
                f"[analyses.{analysis}] {repeated}: the project's [portfolio] and "
                "[candidates] set these for every analysis"
            )
        barred = sorted(_NOT_IN_A_PROJECT & set(table))
        if barred:
            raise ValidationError(
                f"[analyses.{analysis}] {barred}: own series stay on the history lab's screen"
            )
    return LabProject(
        path=path.resolve(),
        id=path.stem,
        name=name,
        seed=seed,
        blocks=tuple(blocks),
        currency=currency,
        real=real,
        candidates=candidates,
        analyses={a: analyses[a] for a in ANALYSES if a in analyses},
    )


def candidate_totals(
    candidates: Mapping[str, Mapping[str, object]], blocks: Sequence[str]
) -> dict[str, tuple[float | None, str]]:
    """Return each candidate's total weight and what is wrong with it ("" when nothing).

    The check is the one a run makes (``check_weights``): long only, adding up to 1, and only
    blocks the project chose. A weight that is not a number has no total.
    """
    out: dict[str, tuple[float | None, str]] = {}
    for name, weights in candidates.items():
        try:
            values = {str(k): number(weights, k) for k in weights}
        except QrlabError as exc:
            out[name] = (None, str(exc))
            continue
        total = math.fsum(values.values())
        try:  # the candidate's blocks are those it names, as in parse_candidates
            check_weights(values, [x for x in blocks if x in values])
            problem = ""
        except QrlabError as exc:
            problem = str(exc)
        out[name] = (total, problem)
    return out


def project_workspace(project: LabProject) -> Path:
    """Return the workspace a project belongs to: the folder above its ``lab/`` folder."""
    folder = project.path.parent
    if folder.name != LAB_FOLDER:
        raise ValidationError(
            f"{project.path.name} is not in a workspace's {LAB_FOLDER}/ folder; move it there"
        )
    return folder.parent


def _runs(project: LabProject) -> list[tuple[str, str | None, str]]:
    """Return (analysis, candidate or None, run name) in the order they are written."""
    out: list[tuple[str, str | None, str]] = []
    for analysis in project.analyses:
        if analysis in _PER_CANDIDATE:
            out += [(analysis, c, f"{analysis}-{c}") for c in project.candidates]
        else:
            out.append((analysis, None, analysis))
    return out


def _inputs(
    project: LabProject,
    analysis: str,
    blocks: list[str],
    table: Mapping[str, object],
    store: RawStore,
) -> dict[str, Path]:
    """Return input name -> newest stored file for the datasets this analysis needs."""
    parameters = {"blocks": blocks, "currency": project.currency, "real": project.real, **table}
    stored = stored_inputs(ANALYSES[analysis], parameters, store)
    assert not stored.problem, stored.problem  # read_project checked the blocks and currency
    if stored.missing:
        dataset = stored.missing[0]
        how = (
            f"`qrlab fetch {dataset} --data-dir data`"
            if dataset in AUTOMATED
            else "download the JST workbook by hand and import it on the Data screen"
        )
        raise ValidationError(f"the workspace has no stored {dataset}, needed by {analysis}: {how}")
    return dict(stored.found)


def project_missing(project: LabProject, workspace: Path) -> tuple[str, ...]:
    """Return every dataset the project's runs need and the workspace has not stored, sorted.

    The needs are the ones :func:`project_configs` checks, run by run; it stops at the first
    missing dataset, this lists them all, so they can be fetched in one go.
    """
    store = RawStore(Path(workspace).resolve() / "data")
    missing: set[str] = set()
    for analysis, candidate, _ in _runs(project):
        blocks = [
            x for x in project.blocks if candidate is None or x in project.candidates[candidate]
        ]
        table = project.analyses[analysis]
        parameters = {"blocks": blocks, "currency": project.currency, "real": project.real, **table}
        missing |= set(stored_inputs(ANALYSES[analysis], parameters, store).missing)
    return tuple(sorted(missing))


def project_configs(project: LabProject, workspace: Path) -> dict[str, str]:
    """Return file name -> TOML text of every config the project stands for.

    Deterministic: the same project and raw store give the same bytes.
    """
    workspace = Path(workspace).resolve()
    configs = workspace / LAB_FOLDER / project.id / "configs"
    store = RawStore(workspace / "data")
    out = {}
    for analysis, candidate, run in _runs(project):
        kind = KINDS[ANALYSES[analysis]]
        table = project.analyses[analysis]
        accepted = set(kind.parameters) | set(kind.optional_parameters)
        # A run on one candidate holds that candidate's blocks only (its kind wants a weight
        # for every block it lists); the others compare every candidate on all the blocks.
        blocks = [
            x for x in project.blocks if candidate is None or x in project.candidates[candidate]
        ]
        parameters: dict[str, object] = {
            "blocks": blocks,
            "currency": project.currency,
        }
        if "real" in accepted:
            parameters["real"] = project.real
        if candidate is not None:
            parameters["weights"] = dict(project.candidates[candidate])
        else:
            parameters["candidates"] = {k: dict(v) for k, v in project.candidates.items()}
        parameters.update(table)
        experiment: dict[str, object] = {
            "name": f"{project.id}-{run}",
            "kind": kind.name,
            "hypothesis": f"Portfolio Lab project {project.name!r}: {run}",
        }
        if kind.needs_seed:
            experiment["seed"] = project.seed
        inputs = {
            name: _relative(path, configs)
            for name, path in _inputs(project, analysis, blocks, table, store).items()
        }
        output = _relative(workspace / "results" / LAB_FOLDER / project.id / run, configs)
        raw = {
            "experiment": experiment,
            "inputs": inputs,
            "parameters": parameters,
            "output": {"directory": output},
        }
        out[f"{run}.toml"] = tomli_w.dumps(raw)
    return out


def _relative(path: Path, start: Path) -> str:
    return Path(os.path.relpath(path, start)).as_posix()


def write_project_configs(project: LabProject, workspace: Path) -> list[Path]:
    """Write the project's configs to ``lab/<project>/configs/`` after validating them all.

    The configs are validated by the runner in a staging folder at the same depth, then
    replace the folder's earlier configs; nothing is written if one fails.
    """
    workspace = Path(workspace).resolve()
    texts = project_configs(project, workspace)
    folder = workspace / LAB_FOLDER / project.id
    staging = folder / ".staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        for name, text in texts.items():
            path = staging / name
            path.write_text(text, encoding="utf-8")
            try:
                validate_experiment(path, kinds=KINDS)
            except QrlabError as exc:
                raise ValidationError(f"{name}: {exc}") from exc
        configs = folder / "configs"
        configs.mkdir(exist_ok=True)
        for old in configs.glob("*.toml"):  # the project's own generated files
            if old.name not in texts:
                old.unlink()
        written = []
        for name in texts:
            target = configs / name
            (staging / name).replace(target)
            written.append(target)
        return written
    finally:
        shutil.rmtree(staging, ignore_errors=True)


@dataclass(frozen=True)
class _Pick:
    analysis: str
    file: str
    columns: tuple[str, ...]
    keys: tuple[str, ...] = ()
    candidate_column: str | None = None  # None: one run per candidate
    only: Mapping[str, tuple[str, ...]] | None = None


_PICKS = (
    _Pick("history", "summary.csv", ("annualised_return", "max_drawdown"), ("ledger",),
          only={"ledger": ("net_nominal", "net_real")}),
    _Pick("history", "rolling.csv", ("worst",), ("horizon_years",)),
    _Pick("future", "candidates.csv", ("real_p50", "p_goal", "p_depleted"),
          candidate_column="candidate"),
    _Pick("check", "coverage.csv", ("nominal", "observed"), ("method", "horizon_years", "band")),
    _Pick("shocks", "shocks.csv", ("nominal_return", "real_return"), ("shock",),
          candidate_column="candidate"),
    _Pick("construction", "portfolios.csv", ("annual_volatility", "es_per_period",
          "effective_bets"), candidate_column="portfolio"),
)  # fmt: skip
"""What the comparison copies from each analysis's outputs."""


def lab_comparison(project: LabProject, workspace: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the comparison table and the history paths, copied from the runs' outputs.

    The comparison has one row per candidate, analysis and measure, with the value, its
    table's tag, the run, file, row and column it came from, and the run's status: ``current``
    when its config is the one the project stands for now, ``stale`` when the project changed
    since, ``not run`` or ``failed``. The history paths put each candidate's net value index
    (and its real one, for a real project) in one dated table.
    """
    workspace = Path(workspace).resolve()
    texts = project_configs(project, workspace)
    results = workspace / "results" / LAB_FOLDER / project.id
    rows: list[dict[str, object]] = []
    paths: dict[str, pd.Series] = {}
    for analysis, candidate, run in _runs(project):
        folder = results / run
        status, record = _status(folder, texts[f"{run}.toml"])
        names = [candidate] if candidate is not None else list(project.candidates)
        if status in ("not run", "failed"):
            rows += [_empty(c, analysis, run, status) for c in names]
            continue
        assert record is not None
        for pick in (p for p in _PICKS if p.analysis == analysis):
            tag = str(record["outputs"][pick.file]["tag"])
            frame = pd.read_csv(folder / pick.file, keep_default_na=False, dtype=str)
            rows += _picked(frame, pick, candidate, names, run, tag, status)
        if analysis == "history" and candidate is not None:
            path = pd.read_csv(folder / "path.csv", index_col="date", parse_dates=True)
            paths[f"{candidate}_net"] = path["net"]
            if project.real and "net_real" in path:
                paths[f"{candidate}_net_real"] = path["net_real"]
    comparison = pd.DataFrame(rows, columns=list(_COLUMNS))
    history = pd.DataFrame(paths)
    history.index.name = "date"
    return comparison, history


def write_comparison(project: LabProject, workspace: Path) -> list[Path]:
    """Write ``comparison.csv`` (and ``history_paths.csv`` when there are history runs).

    They go to ``results/lab/<project>/`` and are replaced each time.
    """
    comparison, history = lab_comparison(project, workspace)
    folder = Path(workspace).resolve() / "results" / LAB_FOLDER / project.id
    folder.mkdir(parents=True, exist_ok=True)
    written = [folder / "comparison.csv"]
    comparison.to_csv(written[0], index=False, lineterminator="\n")
    paths = folder / "history_paths.csv"
    if history.empty:
        paths.unlink(missing_ok=True)
    else:
        history.to_csv(paths, lineterminator="\n")
        written.append(paths)
    return written


_COLUMNS = ("candidate", "analysis", "measure", "row", "value", "tag", "status", "run", "file")


def _status(folder: Path, text: str) -> tuple[str, dict[str, Any] | None]:
    record_path = folder / RECORD
    if not record_path.is_file():
        return "not run", None
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != "success":
        return "failed", None
    current = record["config"]["sha256"] == config_hash(tomllib.loads(text))
    return ("current" if current else "stale"), record


def _empty(candidate: str, analysis: str, run: str, status: str) -> dict[str, object]:
    return {"candidate": candidate, "analysis": analysis, "measure": "", "row": "",
            "value": math.nan, "tag": "", "status": status, "run": run, "file": ""}  # fmt: skip


def _picked(
    frame: pd.DataFrame,
    pick: _Pick,
    candidate: str | None,
    names: list[str],
    run: str,
    tag: str,
    status: str,
) -> list[dict[str, object]]:
    out = []
    for _, line in frame.iterrows():
        if pick.only and any(str(line[k]) not in v for k, v in pick.only.items()):
            continue
        who = candidate if pick.candidate_column is None else str(line[pick.candidate_column])
        if who not in names:
            continue  # a constructed portfolio, not a candidate
        row = ", ".join(f"{k}={line[k]}" for k in pick.keys)
        for column in pick.columns:
            text = str(line[column])
            out.append({
                "candidate": who, "analysis": pick.analysis, "measure": column, "row": row,
                "value": float(text) if text else math.nan, "tag": tag, "status": status,
                "run": run, "file": pick.file,
            })  # fmt: skip
    return out
