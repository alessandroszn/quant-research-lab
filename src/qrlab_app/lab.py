"""Qt-free state of the Lab screen (design notes 14.6 and 14.6b, step R7).

A project is a ``.qrlab`` file in the workspace's ``lab/`` folder. This view-model keeps its
text, turns the screen's edits into that text (the blocks, the candidates' weights, which
analyses are chosen, each analysis's short form) and asks the library for everything else:
checking it (:func:`qrlab.experiments.lab_projects.read_project`), the configs it stands for,
the candidates' sums, the comparison and its cards. Nothing here computes a number.

A candidate may be the owner's portfolio, copied by the library from a finished portfolio
report with building blocks (design note 15.2b); its weights and blocks are then read-only
here, and removing it removes its source.

A project file from outside the workspace (a double click, design note 14.6c) is copied into
``lab/`` byte for byte by :meth:`LabViewModel.import_project`; nothing is ever overwritten.

Protected sleeves (design note 17.7c, step 17.7d) are written to ``[protection]`` as the
screen's dialog gives them; a candidate holds one by name, like a block. The library checks the
table on *Check* and maps each sleeve's rule to each analysis's own (``kind_protection``).
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import tomli_w

from qrlab.experiments.downloads import Fetcher, downloadable, web_fetcher
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.lab_cards import LabQuestion, lab_questions
from qrlab.experiments.lab_projects import (
    ANALYSES,
    EURO_HISTORY_CHOICES,
    EURO_HISTORY_FORMAT,
    LAB_FOLDER,
    MAX_SLEEVES,
    PROTECTION_FORMAT,
    REPORT_KIND,
    add_portfolio_candidate,
    candidate_totals,
    kind_protection,
    project_configs,
    project_missing,
    read_project,
    write_comparison,
    write_project_configs,
)
from qrlab.experiments.trust import starting_check, trust, with_estimation_error
from qrlab_app.downloads import DownloadJob
from qrlab_app.form import FormModel
from qrlab_app.guided import parse_percent
from qrlab_app.viewmodels import AppError, WorkspaceViewModel, check_file_name

__all__ = [
    "EXAMPLE_PROJECT",
    "MAX_CANDIDATES",
    "MAX_SLEEVES",
    "SHARED",
    "LabViewModel",
    "new_project_text",
]

MAX_CANDIDATES = 6
"""The labs' limit (``parse_candidates``); the screen offers no seventh."""

SHARED = frozenset(
    {"blocks", "currency", "real", "candidates", "weights", "protection", "euro_before_1999"}
)
"""Keys the project sets for every analysis: its short forms never ask them."""
_SLEEVE_KINDS = frozenset({"history", "future"})  # the analyses that model sleeves

EXAMPLE_PROJECT = Path("examples") / "lab" / "example-portfolio-lab.qrlab"
"""The shipped example project, relative to the examples' folder (``examples_source``)."""

_EXTENSION = ".qrlab"


def _reason(exc: OSError | UnicodeDecodeError) -> str:
    """Say why a file could not be read, without the path the message already names."""
    if isinstance(exc, UnicodeDecodeError):
        return "not UTF-8 text"
    return exc.strerror or str(exc)


def new_project_text(name: str) -> str:
    """Return a new project: two blocks, one candidate, no analysis chosen yet."""
    content = {
        "project": {"format": 1, "name": name, "seed": 1},
        "portfolio": {
            "blocks": ["developed_equity", "euro_gov_10y"],
            "currency": "EUR",
            "real": True,
        },
        "candidates": {"balanced": {"developed_equity": 0.6, "euro_gov_10y": 0.4}},
        "analyses": {},
    }
    return tomli_w.dumps(content)


class LabViewModel:
    """The workspace's projects and the text of the one being edited."""

    def __init__(
        self,
        workspace: WorkspaceViewModel,
        *,
        examples_source: Callable[[], Path | None],
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        fetcher: Callable[[], Fetcher] = web_fetcher,
    ) -> None:
        """Bind to the workspace; ``examples_source`` finds the shipped example project.

        ``now`` and ``fetcher`` serve the downloads of missing data (design note 14.6b, R7b).
        """
        self.workspace = workspace
        self.examples_source = examples_source
        self.now = now
        self.fetcher = fetcher
        self.names: list[str] = []
        self.selected: str | None = None
        self.text = ""
        self.saved_text = ""

    # ------------------------------------------------------------------------ projects
    def latest(self) -> str | None:
        """Return the project saved last, or ``None`` when there is none.

        Files written in the same instant, as Linux dates a whole folder of examples, go by name.
        """
        names = self.refresh()
        folder = self.folder()
        return max(
            names, key=lambda n: ((folder / f"{n}.qrlab").stat().st_mtime_ns, n), default=None
        )

    def folder(self) -> Path:
        """Return the workspace's ``lab/`` folder (created when missing)."""
        folder = self.workspace.require() / LAB_FOLDER
        folder.mkdir(exist_ok=True)
        return folder

    def path(self) -> Path:
        """Return the selected project's file."""
        return self.folder() / f"{self._require()}{_EXTENSION}"

    def refresh(self) -> list[str]:
        """List the projects, by file name without ``.qrlab``."""
        self.names = sorted(p.stem for p in self.folder().glob(f"*{_EXTENSION}"))
        return self.names

    def select(self, name: str) -> str:
        """Load a project's text; a file that cannot be read as text is refused."""
        path = self.folder() / f"{name}{_EXTENSION}"
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise AppError("lab.unreadable", name=path.name, message=_reason(exc)) from exc
        self.text = self.saved_text = text
        self.selected = name
        return self.text

    def clear(self) -> None:
        """Forget the selection (another workspace was opened)."""
        self.names, self.selected, self.text, self.saved_text = [], None, "", ""

    @property
    def dirty(self) -> bool:
        """Whether the text differs from the file."""
        return self.selected is not None and self.text != self.saved_text

    def create(self, name: str) -> str:
        """Write a new project and select it; an existing name is refused."""
        return self._write_new(name, new_project_text(check_file_name(name)))

    def duplicate(self, name: str) -> str:
        """Copy the selected project under a new name (its text as saved) and select it."""
        self._require()
        return self._write_new(name, self.saved_text)

    def copy_example(self) -> str:
        """Copy the shipped example project into ``lab/`` (or select it if already there)."""
        source = self.examples_source()
        example = None if source is None else source / EXAMPLE_PROJECT
        if example is None or not example.is_file():
            raise AppError("home.examples_missing")
        target = self.folder() / example.name
        if not target.exists():
            target.write_text(example.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        self.refresh()
        self.select(target.stem)
        return target.stem

    def import_project(self, source: Path, name: str | None = None) -> str:
        """Copy a project file into ``lab/`` byte for byte and select it; return its name.

        The copy is named ``name`` (``.qrlab`` typed with it is dropped) or, by default, like
        the file. A file of that name already holding the same bytes is selected without a
        copy; one holding other bytes raises ``lab.name_taken``, so the screen asks for
        another name. The source is never changed, and a file that is not text is refused.
        """
        origin = Path(source)
        stem = origin.stem if name is None else check_file_name(name).removesuffix(_EXTENSION)
        stem = check_file_name(stem)
        try:
            data = origin.read_bytes()
            data.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise AppError("lab.import_failed", path=origin, message=_reason(exc)) from exc
        target = self.folder() / f"{stem}{_EXTENSION}"
        if not target.exists():
            target.write_bytes(data)
        elif target.read_bytes() != data:
            raise AppError("lab.name_taken", name=stem)
        self.refresh()
        self.select(stem)
        return stem

    def save(self) -> None:
        """Write the text to the project's file."""
        self.path().write_text(self.text, encoding="utf-8", newline="\n")
        self.saved_text = self.text

    def revert(self) -> None:
        """Drop unsaved edits."""
        self.text = self.saved_text

    # ------------------------------------------------------------------------ editing
    def set_text(self, text: str) -> None:
        """Replace the text (the TOML tab)."""
        self.text = text

    def content(self) -> dict[str, Any] | None:
        """Return the text as tables, or ``None`` when it is not TOML the screen can edit."""
        try:
            content = tomllib.loads(self.text)
        except tomllib.TOMLDecodeError:
            return None
        for table in ("project", "portfolio", "candidates", "analyses"):
            if not isinstance(content.get(table), dict):
                return None
        return content

    def set_blocks(self, blocks: list[str]) -> None:
        """Choose the blocks; a candidate keeps its weights on the blocks still chosen.

        A block that a portfolio from a report holds cannot be dropped. Weights on sleeves stay.
        """
        content = self._content()
        for name in self.sources():
            for block in content["candidates"].get(name, {}):
                if block not in blocks:
                    raise AppError("lab.portfolio_blocks", name=name, block=block)
        content["portfolio"]["blocks"] = list(blocks)
        sleeves = self.sleeves()
        for weights in content["candidates"].values():
            for block in [b for b in weights if b not in blocks and b not in sleeves]:
                del weights[block]
        self._write(content)

    def sleeves(self) -> dict[str, dict[str, Any]]:
        """Return the project's protected sleeves, name -> table, as written."""
        content = self.content()
        protection = {} if content is None else content.get("protection", {})
        if not isinstance(protection, dict):
            return {}
        return {str(k): dict(v) for k, v in protection.items() if isinstance(v, dict)}

    def set_sleeve(self, name: str, table: Mapping[str, Any], old: str | None = None) -> None:
        """Add a sleeve, or replace ``old`` (renamed: the candidates' weights follow).

        At most three sleeves, names unique. The project's format becomes at least 3.
        """
        content = self._content()
        clean = check_file_name(name)
        protection = content.get("protection")
        sleeves: dict[str, Any] = dict(protection) if isinstance(protection, dict) else {}
        if clean != old and clean in sleeves:
            raise AppError("error.exists", name=clean)
        if old is None and len(sleeves) >= MAX_SLEEVES:
            raise AppError("lab.too_many_sleeves", count=MAX_SLEEVES)
        if old is not None and old in sleeves:
            sleeves = {clean if k == old else k: v for k, v in sleeves.items()}
            candidates = content["candidates"]
            for candidate, weights in candidates.items():
                candidates[candidate] = {clean if k == old else k: v for k, v in weights.items()}
        sleeves[clean] = dict(table)
        version = content["project"].get("format", 1)
        if isinstance(version, int):
            content["project"]["format"] = max(version, PROTECTION_FORMAT)
        self._write(_with_protection(content, sleeves))

    def remove_sleeve(self, name: str) -> None:
        """Remove a sleeve and every candidate's weight on it."""
        content = self._content()
        sleeves = dict(self.sleeves())
        sleeves.pop(name, None)
        for weights in content["candidates"].values():
            weights.pop(name, None)
        self._write(_with_protection(content, sleeves))

    def weight_rows(self) -> list[str]:
        """Return the weights table's rows: the blocks, then the sleeves."""
        content = self._content()
        return list(content["portfolio"]["blocks"]) + list(self.sleeves())

    def set_currency(self, currency: str) -> None:
        """Set the project's currency."""
        content = self._content()
        content["portfolio"]["currency"] = currency.strip()
        self._write(content)

    def set_euro_history(self, euro: str) -> None:
        """Set what stands for the euro before 1999; ``"none"`` leaves the key out of the file.

        The project's format becomes at least 4 when it asks for a history before 1999.
        """
        content = self._content()
        portfolio = content["portfolio"]
        if euro == EURO_HISTORY_CHOICES[0]:
            portfolio.pop("euro_before_1999", None)
        else:
            portfolio["euro_before_1999"] = euro
            version = content["project"].get("format", 1)
            if isinstance(version, int):
                content["project"]["format"] = max(version, EURO_HISTORY_FORMAT)
        self._write(content)

    def set_real(self, real: bool) -> None:
        """Set real or nominal terms."""
        content = self._content()
        content["portfolio"]["real"] = real
        self._write(content)

    def add_candidate(self, name: str) -> None:
        """Add a candidate with no weights yet; at most six, names unique."""
        content = self._content()
        clean = check_file_name(name)
        if clean in content["candidates"]:
            raise AppError("error.exists", name=clean)
        if len(content["candidates"]) >= MAX_CANDIDATES:
            raise AppError("lab.too_many", count=MAX_CANDIDATES)
        content["candidates"][clean] = {}
        self._write(content)

    def remove_candidate(self, name: str) -> None:
        """Remove a candidate (and its source, for a portfolio from a report)."""
        content = self._content()
        content["candidates"].pop(name, None)
        sources = content.get("sources")
        if isinstance(sources, dict):
            sources.pop(name, None)
            if not sources:
                del content["sources"]
        self._write(content)

    def sources(self) -> dict[str, str]:
        """Return each portfolio candidate's valuation date (ISO text), by candidate."""
        content = self.content()
        sources = {} if content is None else content.get("sources", {})
        if not isinstance(sources, dict):
            return {}
        return {
            name: str(table.get("on", ""))
            for name, table in sources.items()
            if isinstance(table, dict)
        }

    def portfolio_runs(self) -> list[str]:
        """List the workspace's finished portfolio report runs that wrote block weights."""
        out = []
        for record in sorted((self.workspace.require() / "results").glob("*/record.json")):
            try:
                data = json.loads(record.read_text(encoding="utf-8"))
                kind = data["experiment"]["kind"]
            except (OSError, ValueError, KeyError, TypeError):
                continue  # not a run's record
            if kind == REPORT_KIND and (record.parent / "block_weights.csv").is_file():
                out.append(record.parent.name)
        return out

    def add_portfolio(self, run: str, name: str) -> None:
        """Add the portfolio of a report run as a candidate, through the library."""
        folder = self.workspace.require() / "results" / run
        try:
            self.text = add_portfolio_candidate(self.text, folder, name.strip())
        except Exception as exc:  # the library's refusal, said as it is
            raise AppError("lab.problem", message=str(exc)) from exc

    def set_weight(self, candidate: str, block: str, text: str) -> None:
        """Set a weight from its percentage (``60`` or ``12,5``); blank removes it.

        A portfolio from a report keeps the weights the report wrote.
        """
        if candidate in self.sources():
            raise AppError("lab.from_portfolio", name=candidate)
        content = self._content()
        weights = content["candidates"][candidate]
        if not text.strip():
            weights.pop(block, None)
        else:
            weights[block] = parse_percent(text)  # text that is not a number stays text
        self._write(content)

    def totals(self) -> dict[str, tuple[float | None, str]]:
        """Return each candidate's sum and what is wrong with it, from the library."""
        content = self._content()
        return candidate_totals(content["candidates"], self.weight_rows())

    def set_analysis(self, analysis: str, on: bool) -> None:
        """Choose an analysis or drop it.

        A check starts from the projection's own method (22.14), anything else from the example
        project's table.
        """
        content = self._content()
        if not on:
            content["analyses"].pop(analysis, None)
        elif analysis not in content["analyses"]:
            table = starting_check(content) if analysis == "check" else None
            table = self.example_table(analysis) if table is None else table
            if "assumptions" in table:
                table["assumptions"] = with_estimation_error(table["assumptions"])
            content["analyses"][analysis] = table
        self._write(content)

    def example_table(self, analysis: str) -> dict[str, Any]:
        """Return the example project's table for an analysis, or an empty one."""
        source = self.examples_source()
        path = None if source is None else source / EXAMPLE_PROJECT
        if path is None or not path.is_file():
            return {}
        table = tomllib.loads(path.read_text(encoding="utf-8"))["analyses"].get(analysis, {})
        return dict(table)

    # ------------------------------------------------------------------ the short forms
    def analysis_form(self, analysis: str) -> FormModel:
        """Return an analysis as a config the guided form can show (shared keys from the project).

        Raises
        ------
        AppError
            When the analysis is not chosen or the form cannot show it.
        """
        content = self._content()
        if analysis not in content["analyses"]:
            raise AppError("lab.not_chosen", analysis=analysis)
        kind = KINDS[ANALYSES[analysis]]
        portfolio = content["portfolio"]
        blocks = list(portfolio["blocks"])
        parameters: dict[str, Any] = {"blocks": blocks, "currency": portfolio["currency"]}
        if "real" in set(kind.parameters) | set(kind.optional_parameters):
            parameters["real"] = portfolio["real"]
        if "euro_before_1999" in portfolio:
            parameters["euro_before_1999"] = portfolio["euro_before_1999"]
        sleeves = self.sleeves()
        models = analysis in _SLEEVE_KINDS
        candidates = {  # an analysis without sleeves leaves out the candidates holding one
            k: v for k, v in content["candidates"].items()
            if models or not any(s in v for s in sleeves)
        }  # fmt: skip
        held: list[str]
        if "weights" in kind.parameters:
            first: dict[str, Any] = next(iter(candidates.values()), {})
            held = [s for s in sleeves if s in first]
            under = {sleeves[s].get("block") for s in held}
            parameters["weights"] = dict(first)
            parameters["blocks"] = [b for b in blocks if b in first or b in under] or blocks
        else:
            parameters["candidates"] = {k: dict(v) for k, v in candidates.items()}
            held = [s for s in sleeves if any(s in v for v in candidates.values())]
        parameters.update(content["analyses"][analysis])
        if models and held:
            parameters["protection"] = {s: kind_protection(sleeves[s], analysis) for s in held}
        config = {
            "experiment": {
                "name": f"lab-{analysis}",
                "kind": kind.name,
                "hypothesis": "Portfolio Lab",
            },
            "inputs": {},
            "parameters": parameters,
            "output": {"directory": "lab"},
        }
        return FormModel.from_text(tomli_w.dumps(config), KINDS)

    def apply_form(self, analysis: str, form: FormModel) -> None:
        """Keep an analysis's short form: its parameters without the project's shared keys."""
        content = self._content()
        parameters = form.to_config().get("parameters", {})
        assert isinstance(parameters, Mapping)
        content["analyses"][analysis] = {k: v for k, v in parameters.items() if k not in SHARED}
        self._write(content)

    # ------------------------------------------------------------------- the library
    def check(self) -> list[str]:
        """Save, then check the project and return the configs it stands for, by name.

        Raises
        ------
        AppError
            With the library's message, unchanged (a missing dataset names how to get it).
        """
        self.save()
        try:
            project = read_project(self.path())
            return sorted(project_configs(project, self.workspace.require()))
        except Exception as exc:  # QrlabError (ValidationError, DataNotFoundError, ...)
            raise AppError("lab.problem", message=str(exc)) from exc

    def run_all(self) -> list[Path]:
        """Save, write the project's configs and return them, in the order they run."""
        self.save()
        try:
            return write_project_configs(read_project(self.path()), self.workspace.require())
        except Exception as exc:  # the library's refusal, said as it is
            raise AppError("lab.problem", message=str(exc)) from exc

    def missing(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return the saved project's missing data: what qrlab downloads, what it does not.

        Nothing when the project cannot be read: *Check* says why.
        """
        try:
            project = read_project(self.path())
        except Exception:  # not valid yet: there is nothing to say about its data
            return (), ()
        return downloadable(project_missing(project, self.workspace.require()))

    def download_job(self, datasets: Sequence[str]) -> DownloadJob:
        """Return a job that downloads ``datasets`` into the workspace (not started yet)."""
        root = self.workspace.require()
        return DownloadJob(root, datasets, fetcher=self.fetcher(), now=self.now)

    def comparison(self) -> tuple[list[LabQuestion], pd.DataFrame, pd.DataFrame] | None:
        """Write and return the comparison: its cards, its table and the history paths.

        ``None`` when the saved project cannot be read or checked (the screen shows *Check*'s
        message instead).
        """
        try:
            project = read_project(self.path())
            files = write_comparison(project, self.workspace.require())
        except Exception:  # not valid yet, or its data are missing: nothing to compare
            return None
        table = pd.read_csv(files[0], keep_default_na=False, na_values=[""])
        history = [f for f in files if f.name == "history_paths.csv"]
        paths = pd.read_csv(history[0], index_col="date") if history else pd.DataFrame()
        found = [f for f in files if f.name == "periods.csv"]
        periods = pd.read_csv(found[0], dtype=str) if found else None
        said = trust(project, self.workspace.require(), list(project.candidates))
        questions = lab_questions(table, real=project.real, periods=periods, trust=said)
        return questions, table, paths

    # ------------------------------------------------------------------------ helpers
    def _require(self) -> str:
        if self.selected is None:
            raise AppError("lab.no_selection")
        return self.selected

    def _content(self) -> dict[str, Any]:
        content = self.content()
        if content is None:
            raise AppError("lab.bad_text")
        return content

    def write_content(self, content: Mapping[str, Any]) -> None:
        """Replace the text with ``content`` as TOML (not saved yet)."""
        self._write(content)

    def write_new(self, name: str, content: Mapping[str, Any]) -> str:
        """Write a new project from its tables and select it; a taken name is refused."""
        return self._write_new(name, tomli_w.dumps(dict(content)))

    def _write(self, content: Mapping[str, Any]) -> None:
        self.text = tomli_w.dumps(dict(content))

    def _write_new(self, name: str, text: str) -> str:
        clean = check_file_name(name)
        path = self.folder() / f"{clean}{_EXTENSION}"
        if path.exists():
            raise AppError("error.exists", name=path.name)
        path.write_text(text, encoding="utf-8", newline="\n")
        self.refresh()
        self.select(clean)
        return clean


def _with_protection(content: Mapping[str, Any], sleeves: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``content`` with ``[protection]`` after ``[portfolio]`` (none when empty)."""
    out: dict[str, Any] = {}
    for key, value in content.items():
        if key == "protection":
            continue
        out[key] = value
        if key == "portfolio" and sleeves:
            out["protection"] = dict(sleeves)
    return out
