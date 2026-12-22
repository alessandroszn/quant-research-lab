"""Portfolio Lab projects: one ``.qrlab`` file, the configs it stands for (design note 14.6a).

A project holds what the lab's analyses share (the blocks, the currency, real terms and up to
six candidates) and, for each chosen analysis, the rest of that kind's parameters unchanged.
It holds no paths: the inputs are the newest files of the workspace's raw store and the
outputs go under ``results/lab/<project>/``. The configs it stands for are ordinary experiment
configs, written to ``lab/<project>/configs/`` and run by the same runner as any other.

The comparison only *selects* numbers the analyses wrote, each with its table's tag and the
file and column it came from; it computes nothing.

Since format 2 (design note 15.2), a candidate may be the owner's portfolio on a date: its
weights are copied from a finished portfolio report with a ``blocks`` input
(:func:`portfolio_candidate`), and ``[sources]`` records where they came from (the report's
run, its date and its config hash). A snapshot never follows the portfolio: a new date is a
new candidate.

Since format 3 (design note 17.7c, step 17.7d), ``[protection]`` holds up to three protected
sleeves, and a candidate may hold a sleeve by name like a block. The project states one
volatility rule per sleeve, ``constant`` or ``scaled`` (the block's own volatility times a
ratio), and each analysis's config carries the rule its kind accepts (:func:`kind_protection`).
A history run holds only the sleeves its candidate holds; the future run every sleeve some
candidate holds. The model check, the shock lab and the construction lab model no sleeves: a
candidate holding one is left out of their configs, and the comparison says *not applicable*
with the reason.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import tomli_w

from qrlab.blocks import EURO_BEFORE_1999, NO_EURO_HISTORY, UNMAPPED, block
from qrlab.core.errors import QrlabError, ValidationError
from qrlab.data.automated import AUTOMATED
from qrlab.data.store import RawStore
from qrlab.experiments.config import config_hash, require_keys
from qrlab.experiments.guided import stored_inputs
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _protection as pr
from qrlab.experiments.kinds._params import number
from qrlab.experiments.runner import RECORD, validate_experiment
from qrlab.lab.history import check_weights

__all__ = [
    "ANALYSES",
    "EURO_HISTORY_CHOICES",
    "EURO_HISTORY_FORMAT",
    "FORMAT",
    "LAB_FOLDER",
    "MAX_SLEEVES",
    "NOT_APPLICABLE",
    "NOT_APPLICABLE_REASON",
    "PROTECTION_FORMAT",
    "REPORT_KIND",
    "SOURCES_FORMAT",
    "CandidateSource",
    "LabProject",
    "add_portfolio_candidate",
    "candidate_totals",
    "kind_protection",
    "lab_comparison",
    "lab_periods",
    "lab_statuses",
    "lab_workspace",
    "portfolio_candidate",
    "project_configs",
    "project_missing",
    "project_workspace",
    "read_project",
    "write_comparison",
    "write_project_configs",
]

FORMAT = 4
"""The newest project file format this program reads (4: ``euro_before_1999``, note 22.16)."""
SOURCES_FORMAT = 2
"""The first format with ``[sources]``."""
PROTECTION_FORMAT = 3
"""The first format with ``[protection]``."""
EURO_HISTORY_FORMAT = 4
"""The first format with ``[portfolio] euro_before_1999``."""
EURO_HISTORY_CHOICES = (NO_EURO_HISTORY, *EURO_BEFORE_1999)
"""What ``euro_before_1999`` can be; the first one, the default, is not written in a project."""
MAX_SLEEVES = pr.MAX_SLEEVES
"""At most three protected sleeves in a project, as in a run."""
NOT_APPLICABLE = "not applicable"
"""The comparison's status of a candidate an analysis leaves out: it holds a protected sleeve."""
NOT_APPLICABLE_REASON = "holds a protected sleeve, which this analysis does not model"
"""The reason, in the ``row`` column of a *not applicable* row."""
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
_NO_SLEEVES = frozenset({"check", "shocks", "construction"})  # their kinds model no sleeve
_RULES = ("constant", "scaled")  # a project's volatility rules
_KIND_RULE = {"history": "realised", "future": "assumed"}  # what scaled is in each kind
_SHARED = frozenset({"blocks", "currency", "real", "candidates", "weights", "euro_before_1999"})
_NOT_IN_A_PROJECT = frozenset({"own_series"})  # own series stay on the history lab's screen
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_HASH = re.compile(r"^[0-9a-f]{64}$")
REPORT_KIND = "portfolio_report"
"""The kind whose runs give a portfolio candidate."""


@dataclass(frozen=True)
class CandidateSource:
    """Where a candidate's weights came from: a portfolio report run, on its valuation date."""

    report_run: str  # the report's experiment name
    on: date  # its last valuation date
    config_hash: str  # the SHA-256 of its config, as its record states

    def label(self) -> str:
        """Return the candidate's description: ``your portfolio on <date>``."""
        return f"your portfolio on {self.on.isoformat()}"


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
    sources: Mapping[str, CandidateSource] = field(default_factory=dict)
    protection: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)  # name -> sleeve
    euro_before_1999: str = NO_EURO_HISTORY

    def sleeves_of(self, candidate: str) -> list[str]:
        """Return the sleeves ``candidate`` holds, in the project's order."""
        return [s for s in self.protection if s in self.candidates[candidate]]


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
    return _project(raw, path)


def _project(raw: Mapping[str, Any], path: Path) -> LabProject:
    """Check a project's tables; ``path`` names it (its stem is the project's id)."""
    require_keys(
        raw, required={"project", "portfolio", "candidates", "analyses"},
        optional={"sources", "protection"}, where=path.name,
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
    require_keys(portfolio, required={"blocks", "currency", "real"}, optional={"euro_before_1999"},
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
    euro = b.parse_euro_history(portfolio)
    if "euro_before_1999" in portfolio and version < EURO_HISTORY_FORMAT:
        raise ValidationError(
            f"[portfolio] euro_before_1999 needs format {EURO_HISTORY_FORMAT} in [project]"
        )
    analyses = raw["analyses"]
    names = [str(c) for c in raw["candidates"]]
    protection = _protection(raw.get("protection"), version, blocks, names, currency,
                             "future" in analyses)  # fmt: skip
    candidates = b.parse_candidates(raw["candidates"], list(blocks) + list(protection))
    for candidate in candidates:
        if not _SAFE.match(candidate):
            raise ValidationError(
                f"candidate {candidate!r}: a candidate's name may use letters, digits, - and _ only"
            )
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
        if "protection" in table:
            raise ValidationError(
                f"[analyses.{analysis}] protection: the project's [protection] sets it for every "
                "analysis"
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
        sources=_sources(raw.get("sources"), version, candidates),
        protection=protection,
        euro_before_1999=euro,
    )


def _protection(
    value: object,
    version: int,
    blocks: Sequence[str],
    candidates: Sequence[str],
    currency: object,
    future: bool,
) -> dict[str, dict[str, Any]]:
    """Check ``[protection]``: the kinds' sleeves, with a project's rules (17.7d)."""
    if value is None:
        return {}
    if not isinstance(value, dict) or not value:
        raise ValidationError(
            "[protection] must be a table of sleeves: name = { block = ..., strategy = ..., ... }"
        )
    if version < PROTECTION_FORMAT:
        raise ValidationError(f"[protection] needs format {PROTECTION_FORMAT} in [project]")
    for name, spec in value.items():
        where = f"[protection.{name}]"
        if not _SAFE.match(name):
            raise ValidationError(f"{where}: a sleeve's name may use letters, digits, - and _ only")
        try:
            block(name)
        except ValidationError:
            pass  # not a building block's name: good
        else:
            raise ValidationError(
                f"{where}: a sleeve's name must differ from every building block's"
            )
        if name in candidates:
            raise ValidationError(f"{where}: a sleeve's name must differ from every candidate's")
        if isinstance(spec, dict) and isinstance(spec.get("volatility"), dict):
            rule = spec["volatility"].get("rule")
            if rule not in _RULES:
                raise ValidationError(
                    f"{where} volatility: a project's rule is constant or scaled, got {rule!r}"
                )
    # The kinds' own checks, on the history's form of each sleeve (scaled -> realised).
    as_history = {
        n: kind_protection(s, "history") if isinstance(s, dict) else s for n, s in value.items()
    }
    specs = pr.parse_protection(
        {"protection": as_history}, columns=list(blocks), rules=("constant", "realised")
    )
    for spec in specs:
        if spec.rate is not None:
            continue
        where = f"[protection.{spec.name}]"
        if currency != "EUR":
            raise ValidationError(
                f"{where} a rate from the euro cash block prices options in euros: "
                'set currency = "EUR"'
            )
        if future and pr.CASH not in blocks:
            raise ValidationError(
                f"{where} a rate from the euro cash block needs {pr.CASH!r} among the blocks when "
                "the future analysis is chosen"
            )
    return {str(name): dict(spec) for name, spec in value.items()}


def kind_protection(sleeve: Mapping[str, Any], analysis: str) -> dict[str, Any]:
    """Return a project's sleeve as ``analysis``'s kind takes it (design note 17.7c).

    The rule ``scaled`` (``ratio`` and ``window``) becomes ``realised`` with ``window`` and
    ``ratio`` in the history analysis and ``assumed`` with ``ratio`` alone in the future
    analysis; ``constant`` and every other key are copied unchanged, in their order (so a key
    the kind does not know is still refused by the kind).
    """
    out = dict(sleeve)
    volatility = sleeve.get("volatility")
    if isinstance(volatility, Mapping) and volatility.get("rule") == "scaled":
        rule = _KIND_RULE[analysis]
        rest = {str(k): v for k, v in volatility.items() if k != "rule"}
        window = {"window": rest.pop("window")} if "window" in rest else {}
        out["volatility"] = {"rule": rule, **(window if rule == "realised" else {}), **rest}
    return out


def _sources(
    value: object, version: int, candidates: Mapping[str, object]
) -> dict[str, CandidateSource]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValidationError(
            "[sources] must be a table: candidate = { report_run, on, config_hash }"
        )
    if version < SOURCES_FORMAT:
        raise ValidationError(f"[sources] needs format {SOURCES_FORMAT} in [project]")
    out: dict[str, CandidateSource] = {}
    for name, table in value.items():
        where = f"[sources.{name}]"
        if name not in candidates:
            raise ValidationError(f"{where}: {name!r} is not a candidate")
        if not isinstance(table, dict):
            raise ValidationError(f"{where} must be a table")
        require_keys(table, required={"report_run", "on", "config_hash"}, optional=set(),
                     where=where)  # fmt: skip
        run, on, digest = table["report_run"], table["on"], table["config_hash"]
        if not isinstance(run, str) or not run.strip():
            raise ValidationError(f"{where} report_run must be non-empty text")
        if type(on) is not date:
            raise ValidationError(f"{where} on must be a date (YYYY-MM-DD, not quoted)")
        if not isinstance(digest, str) or not _HASH.match(digest):
            raise ValidationError(f"{where} config_hash must be a SHA-256 in hex")
        out[name] = CandidateSource(run, on, digest)
    return out


def portfolio_candidate(run_folder: Path) -> tuple[dict[str, float], CandidateSource]:
    """Return the block weights of a finished portfolio report run, and where they came from.

    The weights are read exactly as written (``block_weights.csv``), in catalogue order. The
    run must be a successful ``portfolio_report`` with a ``blocks`` input; nothing may be
    unmapped (a fund that is not mapped is named, never dropped) and no weight may be negative
    (the lab's candidates are long only).
    """
    folder = Path(run_folder)
    record_path = folder / RECORD
    if not record_path.is_file():
        raise ValidationError(f"{folder.name}: no finished run here (no {RECORD})")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    kind = record["experiment"]["kind"]
    if kind != REPORT_KIND:
        raise ValidationError(f"{folder.name} is a {kind} run, not a portfolio report")
    if record.get("status") != "success":
        raise ValidationError(f"{folder.name}: the report did not succeed")
    weights_path = folder / "block_weights.csv"
    if not weights_path.is_file():
        raise ValidationError(
            f"{folder.name}: the report has no block weights; give it a blocks input (your "
            "mapping of funds to building blocks) and run it again"
        )
    table = pd.read_csv(weights_path, dtype=str, keep_default_na=False)
    weights = {str(b): float(w) for b, w in zip(table["block"], table["weight"], strict=True)}
    unmapped = weights.pop(UNMAPPED, 0.0)
    if unmapped != 0.0:
        rows = pd.read_csv(folder / "block_unmapped.csv", dtype=str, keep_default_na=False)
        names = rows.loc[rows["status"] == "not_mapped", "holding"].tolist()
        raise ValidationError(
            f"{unmapped:.2%} of the portfolio is not mapped to building blocks: {names}; map "
            "them in the blocks file and run the report again"
        )
    negative = [name for name, weight in weights.items() if weight < 0.0]
    if negative:
        raise ValidationError(
            f"negative block weights {negative} (an overdraft?): the lab's candidates are long only"
        )
    dates = pd.read_csv(folder / "value.csv", dtype=str)["date"]
    source = CandidateSource(
        report_run=str(record["experiment"]["name"]),
        on=date.fromisoformat(str(dates.iloc[-1])),
        config_hash=str(record["config"]["sha256"]),
    )
    return weights, source


def add_portfolio_candidate(text: str, run_folder: Path, name: str) -> str:
    """Return a project's text with the portfolio of a report run added as candidate ``name``.

    The weights are copied exactly as the run wrote them (:func:`portfolio_candidate`), the
    blocks the project lacks are added to ``[portfolio] blocks``, ``[sources.<name>]`` records
    the run, and the format becomes at least 2. The project must be valid before and after;
    the text is written in qrlab's layout (comments are not kept).
    """
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ValidationError(f"the project cannot be read as TOML ({exc})") from exc
    where = Path("project.qrlab")
    _project(raw, where)
    if not _SAFE.match(name):
        raise ValidationError(
            f"candidate {name!r}: a candidate's name may use letters, digits, - and _ only"
        )
    if name in raw["candidates"]:
        raise ValidationError(f"{name!r} is already a candidate")
    if len(raw["candidates"]) >= b.MAX_CANDIDATES:
        raise ValidationError(f"at most {b.MAX_CANDIDATES} candidates in a project")
    weights, source = portfolio_candidate(run_folder)
    blocks = raw["portfolio"]["blocks"]
    blocks += [x for x in weights if x not in blocks]
    raw["candidates"][name] = weights
    raw.setdefault("sources", {})[name] = {
        "report_run": source.report_run,
        "on": source.on,
        "config_hash": source.config_hash,
    }
    raw["project"]["format"] = max(raw["project"]["format"], SOURCES_FORMAT)
    out = tomli_w.dumps(raw)
    _project(tomllib.loads(out), where)
    return out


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


_WORKSPACE_MARKS = ("configs", "results")
"""The folders every workspace has held, in every version: what makes a folder a workspace."""


def lab_workspace(path: Path) -> Path | None:
    """Return the workspace whose ``lab/`` folder holds the project file ``path``, or ``None``.

    For a project given from outside the app (a double click, design note 14.6c): the file
    must sit directly in a folder named ``lab`` (any case on Windows, whose folder names ignore
    it) whose parent holds ``configs/`` and ``results/``. The file is not read, so an invalid
    project still finds its workspace. A relative ``path`` is taken from the current folder.

    Raises
    ------
    ValidationError
        If ``path`` does not end in ``.qrlab`` or is not an existing file.
    """
    file = Path(path)
    if file.suffix != ".qrlab":
        raise ValidationError(f"{file.name}: a project file ends in .qrlab")
    if not file.is_file():
        raise ValidationError(f"{file}: no such project file")
    folder = file.resolve().parent
    if os.path.normcase(folder.name) != os.path.normcase(LAB_FOLDER):
        return None
    root = folder.parent
    return root if all((root / name).is_dir() for name in _WORKSPACE_MARKS) else None


def _entries(project: LabProject) -> list[tuple[str, str | None, str | None]]:
    """Return (analysis, candidate or None, run name or None) in the order they are written.

    A run name of ``None`` is a candidate the analysis leaves out (it holds a sleeve the kind
    does not model); an analysis that leaves out every candidate has no run.
    """
    out: list[tuple[str, str | None, str | None]] = []
    for analysis in project.analyses:
        left = [c for c in project.candidates if _left_out(project, analysis, c)]
        if analysis in _PER_CANDIDATE:
            out += [(analysis, c, None if c in left else f"{analysis}-{c}")
                    for c in project.candidates]  # fmt: skip
        else:
            if len(left) < len(project.candidates):
                out.append((analysis, None, analysis))
            out += [(analysis, c, None) for c in left]
    return out


def _runs(project: LabProject) -> list[tuple[str, str | None, str]]:
    """Return (analysis, candidate or None, run name) of every run, in the order written."""
    return [(a, c, r) for a, c, r in _entries(project) if r is not None]


def _left_out(project: LabProject, analysis: str, candidate: str) -> bool:
    return analysis in _NO_SLEEVES and bool(project.sleeves_of(candidate))


def _held(project: LabProject, analysis: str, candidate: str | None) -> list[str]:
    """Return the sleeves a run holds: its candidate's, or every one some candidate holds."""
    if analysis not in _KIND_RULE:
        return []
    if candidate is not None:
        return project.sleeves_of(candidate)
    return [s for s in project.protection if any(s in w for w in project.candidates.values())]


def _run_blocks(project: LabProject, analysis: str, candidate: str | None) -> list[str]:
    """Return a run's blocks: all, or its candidate's and the blocks under its sleeves."""
    if candidate is None:
        return list(project.blocks)
    under = {project.protection[s]["block"] for s in _held(project, analysis, candidate)}
    weights = project.candidates[candidate]
    return [x for x in project.blocks if x in weights or x in under]


def _protection_of(
    project: LabProject, analysis: str, candidate: str | None
) -> dict[str, dict[str, Any]]:
    held = _held(project, analysis, candidate)
    return {s: kind_protection(project.protection[s], analysis) for s in held}


def _inputs(
    project: LabProject,
    analysis: str,
    candidate: str | None,
    store: RawStore,
) -> dict[str, Path]:
    """Return input name -> newest stored file for the datasets this analysis needs."""
    stored = stored_inputs(ANALYSES[analysis], _needs(project, analysis, candidate), store)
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


def _euro_history(project: LabProject) -> dict[str, object]:
    """Return the runs' ``euro_before_1999``, left out when the project does not ask for it."""
    euro = project.euro_before_1999
    return {} if euro == NO_EURO_HISTORY else {"euro_before_1999": euro}


def _needs(project: LabProject, analysis: str, candidate: str | None) -> dict[str, object]:
    """Return what :func:`stored_inputs` reads of a run: blocks, terms, table, sleeves."""
    parameters: dict[str, object] = {
        "blocks": _run_blocks(project, analysis, candidate),
        "currency": project.currency,
        "real": project.real,
        **_euro_history(project),
        **project.analyses[analysis],
    }
    protection = _protection_of(project, analysis, candidate)
    if protection:
        parameters["protection"] = protection
    return parameters


def project_missing(project: LabProject, workspace: Path) -> tuple[str, ...]:
    """Return every dataset the project's runs need and the workspace has not stored, sorted.

    The needs are the ones :func:`project_configs` checks, run by run; it stops at the first
    missing dataset, this lists them all, so they can be fetched in one go.
    """
    store = RawStore(Path(workspace).resolve() / "data")
    missing: set[str] = set()
    for analysis, candidate, _ in _runs(project):
        needs = _needs(project, analysis, candidate)
        missing |= set(stored_inputs(ANALYSES[analysis], needs, store).missing)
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
        # for every block it lists), and the blocks under the sleeves it holds (weighted 0);
        # the others compare every candidate they model on all the blocks.
        parameters: dict[str, object] = {
            "blocks": _run_blocks(project, analysis, candidate),
            "currency": project.currency,
        }
        if "real" in accepted:
            parameters["real"] = project.real
        parameters.update(_euro_history(project))
        if candidate is not None:
            parameters["weights"] = dict(project.candidates[candidate])
        else:
            parameters["candidates"] = {
                k: dict(v)
                for k, v in project.candidates.items()
                if not _left_out(project, analysis, k)
            }
        parameters.update(table)
        protection = _protection_of(project, analysis, candidate)
        if protection:
            parameters["protection"] = protection
        experiment: dict[str, object] = {
            "name": f"{project.id}-{run}",
            "kind": kind.name,
            "hypothesis": f"Portfolio Lab project {project.name!r}: {run}",
        }
        if kind.needs_seed:
            experiment["seed"] = project.seed
        inputs = {
            name: _relative(path, configs)
            for name, path in _inputs(project, analysis, candidate, store).items()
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
    optional: bool = False  # a run without the file is skipped (17.7d)


_PICKS = (
    _Pick("history", "summary.csv", ("annualised_return", "max_drawdown"), ("ledger",),
          only={"ledger": ("net_nominal", "net_real")}),
    _Pick("history", "rolling.csv", ("worst",), ("horizon_years",)),
    _Pick("history", "protection.csv", ("without", "difference"), ("measure",),
          only={"measure": ("annualised_return", "max_drawdown")}, optional=True),
    _Pick("future", "candidates.csv", ("real_p50", "p_goal", "p_depleted"),
          candidate_column="candidate"),
    _Pick("future", "drawdowns.csv", ("max_drawdown_p50", "p_deeper_30"),
          candidate_column="candidate", optional=True),
    _Pick("check", "coverage.csv", ("nominal", "observed"), ("method", "horizon_years", "band")),
    _Pick("shocks", "shocks.csv", ("nominal_return", "real_return"), ("shock",),
          candidate_column="candidate"),
    _Pick("construction", "portfolios.csv", ("annual_volatility", "es_per_period",
          "effective_bets"), candidate_column="portfolio"),
)  # fmt: skip
"""What the comparison copies from each analysis's outputs."""


def lab_statuses(project: LabProject, workspace: Path) -> dict[str, str]:
    """Return each run's status: ``current``, ``newer data``, ``stale``, ``not run``, ``failed``.

    ``current`` means that the run's config is the one the project stands for now. ``newer
    data`` means that only its input files differ: newer downloads of the same datasets.
    ``stale`` means that a setting of the project changed.
    """
    workspace = Path(workspace).resolve()
    results = workspace / "results" / LAB_FOLDER / project.id
    return {
        Path(name).stem: _status(results / Path(name).stem, text)[0]
        for name, text in project_configs(project, workspace).items()
    }


def lab_comparison(project: LabProject, workspace: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the comparison table and the history paths, copied from the runs' outputs.

    The comparison has one row per candidate, analysis and measure, with the value, its
    table's tag, the run, file, row and column it came from, and the run's status: ``current``
    when its config is the one the project stands for now, ``newer data`` when only its input
    files are older downloads, ``stale`` when a setting changed since, ``not run`` or
    ``failed``. A candidate an analysis leaves out (it holds a protected
    sleeve, which the model check, the shock lab and the construction lab do not model) has
    one row with the status ``not applicable`` and the reason in ``row``. The history paths put
    each candidate's net value index (and its real one, for a real project) in one dated table.
    """
    workspace = Path(workspace).resolve()
    texts = project_configs(project, workspace)
    results = workspace / "results" / LAB_FOLDER / project.id
    rows: list[dict[str, object]] = []
    paths: dict[str, pd.Series] = {}
    for analysis, candidate, run in _entries(project):
        if run is None:
            assert candidate is not None
            rows.append(_empty(candidate, analysis, "", NOT_APPLICABLE, NOT_APPLICABLE_REASON))
            continue
        folder = results / run
        status, record = _status(folder, texts[f"{run}.toml"])
        names = (
            [candidate]
            if candidate is not None
            else [c for c in project.candidates if not _left_out(project, analysis, c)]
        )
        if status in ("not run", "failed"):
            rows += [_empty(c, analysis, run, status) for c in names]
            continue
        assert record is not None
        for pick in (p for p in _PICKS if p.analysis == analysis):
            if pick.optional and pick.file not in record["outputs"]:
                continue  # an older run, or a run without sleeves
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


_PERIODS = ("candidate", "run", "first", "last", "periods")


def lab_periods(project: LabProject, workspace: Path) -> pd.DataFrame:
    """Return the period each finished history run covers, copied from its ``path.csv``.

    One row per history run that succeeded (``current``, ``newer data`` or ``stale``): the
    candidate, the run,
    the first and last date of its path as written, and its number of periods (the path's
    rows less the first, which is the value before the first return: months, or years for
    annual blocks). Candidates' histories can differ, since each runs over the months its own
    blocks and sleeves share (design note 17.7c); the library never aligns them itself.
    """
    workspace = Path(workspace).resolve()
    texts = project_configs(project, workspace)
    results = workspace / "results" / LAB_FOLDER / project.id
    rows = []
    for analysis, candidate, run in _runs(project):
        if analysis != "history":
            continue
        status, _ = _status(results / run, texts[f"{run}.toml"])
        if status not in ("current", "newer data", "stale"):
            continue
        dates = pd.read_csv(results / run / "path.csv", usecols=["date"], dtype=str)["date"]
        rows.append((candidate, run, str(dates.iloc[0]), str(dates.iloc[-1]), len(dates) - 1))
    return pd.DataFrame(rows, columns=list(_PERIODS))


def write_comparison(project: LabProject, workspace: Path) -> list[Path]:
    """Write ``comparison.csv``, and the other tables when they apply.

    ``history_paths.csv`` and ``periods.csv`` (:func:`lab_periods`) are written when there are
    finished history runs, ``sources.csv`` (candidate, its description, the report run, its
    date and config hash) when a candidate is the owner's portfolio (15.2). They go to
    ``results/lab/<project>/`` and are replaced each time.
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
    periods = lab_periods(project, workspace)
    periods_file = folder / "periods.csv"
    if periods.empty:
        periods_file.unlink(missing_ok=True)
    else:
        periods.to_csv(periods_file, index=False, lineterminator="\n")
        written.append(periods_file)
    sources = folder / "sources.csv"
    if not project.sources:
        sources.unlink(missing_ok=True)
    else:
        rows = [
            (name, s.label(), s.report_run, s.on.isoformat(), s.config_hash)
            for name, s in project.sources.items()
        ]
        columns = ["candidate", "description", "report_run", "on", "config_hash"]
        pd.DataFrame(rows, columns=columns).to_csv(sources, index=False, lineterminator="\n")
        written.append(sources)
    return written


_COLUMNS = ("candidate", "analysis", "measure", "row", "value", "tag", "status", "run", "file")


def _status(folder: Path, text: str) -> tuple[str, dict[str, Any] | None]:
    record_path = folder / RECORD
    if not record_path.is_file():
        return "not run", None
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != "success":
        return "failed", None
    raw = tomllib.loads(text)
    if record["config"]["sha256"] == config_hash(raw):
        return "current", record
    # Only the pinned input files differ: newer downloads, not a changed project (22.12, B1).
    stored = record["config"].get("content")
    same_settings = isinstance(stored, dict) and _without_inputs(stored) == _without_inputs(
        json.loads(json.dumps(raw, default=str))
    )
    return ("newer data" if same_settings else "stale"), record


def _without_inputs(content: Mapping[str, Any]) -> dict[str, Any]:
    """Return a config's content without the tables that name files: inputs and output."""
    return {k: v for k, v in content.items() if k not in ("inputs", "output")}


def _empty(
    candidate: str, analysis: str, run: str, status: str, row: str = ""
) -> dict[str, object]:
    return {"candidate": candidate, "analysis": analysis, "measure": "", "row": row,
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
