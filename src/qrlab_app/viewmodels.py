"""Qt-free state of the app's screens; widgets only display it and forward user actions."""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
import tomli_w

from qrlab.experiments import RunResult, load_config, validate_experiment
from qrlab.experiments.answers import Answer, answer
from qrlab.experiments.catalogue import uses_invented_data
from qrlab.experiments.downloads import Fetcher, downloadable, web_fetcher
from qrlab.experiments.examples import WorkspaceData, create_example_workspace, workspace_data
from qrlab.experiments.guided import BLOCK_KINDS, workspace_inputs
from qrlab.experiments.headlines import (
    BAR_CHARTS,
    MAIN_CHARTS,
    BarPlan,
    ChartPlan,
    Headline,
    bar_plan,
    chart_plan,
    headlines,
)
from qrlab.experiments.history import RunComparison, compare_runs, earlier_runs
from qrlab.experiments.ledger import LedgerRepair, repair_ledger
from qrlab.experiments.portfolios import import_downloaded_file
from qrlab.experiments.registry import ExperimentKind
from qrlab.experiments.schema import check_parameters
from qrlab.experiments.starting_values import (
    STARTING_VALUES,
    Change,
    apply_starting_values,
    check_starting_values,
)
from qrlab.experiments.workspace import (
    ConfigEntry,
    RawFileEntry,
    RunEntry,
    config_template,
    create_workspace,
    enclosing_workspace,
    list_configs,
    list_raw_files,
    list_runs,
)
from qrlab_app.downloads import DownloadJob
from qrlab_app.preferences import CHOICES, NAMES, Preferences
from qrlab_app.strings import LANGUAGES, tr

__all__ = [
    "MAX_RECENT",
    "VERSIONS",
    "AppError",
    "ConfigSummary",
    "DataViewModel",
    "ExperimentViewModel",
    "HistoryViewModel",
    "RecentWorkspace",
    "ResultView",
    "RunChoice",
    "SettingsStore",
    "SettingsViewModel",
    "TableView",
    "WorkspaceViewModel",
    "check_file_name",
    "has_comments",
    "leading_comments",
    "load_result",
]

VERSIONS = ("easy", "advanced")
"""The two versions of the app: the easy one, and the one with every page in sight (22.15)."""

MAX_RECENT = 8
"""Recent workspaces kept in the settings."""


class AppError(Exception):
    """A user action that cannot be done (shown as a message, never a crash).

    It carries a string key and its values, so the screen shows it in the user's language;
    ``str(error)`` is the English text.
    """

    def __init__(self, key: str, **values: object) -> None:
        """Store the key and values; the English text is the exception message."""
        super().__init__(tr(key, "en", **values))
        self.key = key
        self.values = values

    def text(self, language: str) -> str:
        """Return the message in ``language``."""
        return tr(self.key, language, **self.values)


def check_file_name(text: str) -> str:
    """Return ``text`` stripped if it can be a file or folder name, else raise AppError."""
    name = text.strip()
    if not name or any(c in name for c in '/\\:*?"<>|') or name.startswith("."):
        raise AppError("error.bad_name", name=repr(text))
    return name


def has_comments(text: str) -> bool:
    """Whether TOML ``text`` has a comment (a ``#`` outside strings)."""
    index = 0
    while index < len(text):
        if text[index] == "#":
            return True
        for quote in ('"""', "'''", '"', "'"):
            if text.startswith(quote, index):
                index = _string_end(text, index + len(quote), quote)
                break
        else:
            index += 1
    return False


def leading_comments(text: str) -> str:
    """Return the comment and blank lines at the top of TOML ``text``, as written."""
    end = 0
    for line in text.splitlines(keepends=True):
        if line.strip() and not line.lstrip().startswith("#"):
            break
        end += len(line)
    return text[:end]


def _string_end(text: str, index: int, quote: str) -> int:
    """Return the index after the string that started before ``index``."""
    while index < len(text):
        if quote[0] == '"' and text[index] == "\\":
            index += 2
        elif text.startswith(quote, index):
            index += len(quote)
            while len(quote) == 3 and text.startswith(quote[0], index):
                index += 1  # a multi-line string may end with one or two more quotes
            return index
        else:
            index += 1
    return index


@dataclass(frozen=True)
class TableView:
    """One output table with its sample tag."""

    name: str
    tag: str
    frame: pd.DataFrame


@dataclass(frozen=True)
class ResultView:
    """Everything a finished run wrote, read back from its folder."""

    output_dir: Path
    status: str
    error: str | None
    tables: tuple[TableView, ...]
    scalars: tuple[tuple[str, object, str], ...]  # name, value as recorded, tag
    figures: tuple[Path, ...]
    report: Path | None
    notice: str | None = None
    kind: str = ""  # the experiment kind, for the outputs' labels (design note 14.6b, R2)
    headlines: tuple[Headline, ...] = ()  # the answer first (design note 14.6b, R3)
    chart: ChartPlan | None = None  # the kind's main chart on this run (design 14.6b, R8)
    bars: BarPlan | None = None  # or its bars, when it has no line over time (22.22)
    answer: Answer | None = None  # the result in a sentence (design note 14.6b, R9)


def load_result(output_dir: Path) -> ResultView:
    """Read ``record.json`` and the files it lists (tables, figures, report)."""
    record_path = Path(output_dir) / "record.json"
    if not record_path.is_file():
        raise AppError("error.no_record", folder=output_dir)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    tables, figures, report = [], [], None
    for name, info in sorted(record["outputs"].items()):
        path = Path(output_dir) / name
        if name.endswith(".csv"):
            tables.append(TableView(name[:-4], str(info["tag"]), pd.read_csv(path, index_col=0)))
        elif name.endswith(".png"):
            figures.append(path)
        elif name == "report.html":
            report = path
    scalars = tuple(
        (name, item["value"], str(item["tag"])) for name, item in sorted(record["scalars"].items())
    )
    kind = str(record.get("experiment", {}).get("kind", ""))
    plan = None
    if kind in MAIN_CHARTS:
        drawn = MAIN_CHARTS[kind].table_of([t.name for t in tables])
        table = next((t for t in tables if t.name == drawn), None)
        plan = None if table is None else chart_plan(kind, table.frame, record)
    bars = None
    if kind in BAR_CHARTS:
        table = next((t for t in tables if t.name == BAR_CHARTS[kind].table), None)
        bars = None if table is None else bar_plan(kind, table.frame)
    return ResultView(
        bars=bars,
        output_dir=Path(output_dir),
        status=str(record["status"]),
        error=record["error"],
        tables=tuple(tables),
        scalars=scalars,
        figures=tuple(figures),
        report=report,
        notice=record.get("notice"),
        kind=kind,
        headlines=tuple(headlines(Path(output_dir))) if "experiment" in record else (),
        chart=plan,
        answer=answer(Path(output_dir)) if "experiment" in record else None,
    )


class WorkspaceViewModel:
    """The open workspace folder (``configs/``, ``data/``, ``results/``)."""

    def __init__(self) -> None:
        """Start with no workspace open."""
        self.root: Path | None = None

    def open(self, root: Path) -> Path:
        """Open a workspace, or the workspace a folder inside it belongs to (design 22.9).

        Standard sub-folders missing from an older workspace are created. A folder that is not
        part of a workspace is refused and left as it is: :meth:`create` makes it one.
        """
        folder = Path(root)
        if not folder.is_dir():
            raise AppError("error.not_folder", folder=folder)
        found = enclosing_workspace(folder)
        if found is None:
            raise AppError("error.not_workspace", folder=folder)
        self.root = create_workspace(found)
        return self.root

    def create(self, root: Path) -> Path:
        """Create (or complete) a workspace folder and open it."""
        try:
            self.root = create_workspace(Path(root))
        except Exception as exc:  # create_workspace raises QrlabError or OSError
            raise AppError("error.workspace", folder=root, message=str(exc)) from exc
        return self.root

    def require(self) -> Path:
        """Return the open workspace or raise :class:`AppError`."""
        if self.root is None:
            raise AppError("screen.no_workspace")
        return self.root


@dataclass(frozen=True)
class ConfigSummary:
    """A config as the list shows it (design note 14.6b, R10): its name and its last run."""

    path: Path
    name: str  # the experiment's name, or the file's name when the config cannot be read
    valid: bool
    error: str | None
    finished: str | None  # when its last run finished; None if it never ran
    status: str | None
    project: str = ""  # the lab project it belongs to: it is changed there, not here (22.13)


@dataclass(frozen=True)
class RunChoice:
    """One run of the selected analysis: the latest, or one the runner kept (R10)."""

    folder: Path
    finished: str
    status: str
    latest: bool


class ExperimentViewModel:
    """One analysis screen: its configs, the editor text, validation and the run state."""

    def __init__(
        self,
        workspace: WorkspaceViewModel,
        *,
        kinds: Mapping[str, ExperimentKind],
        kind_names: Sequence[str],
    ) -> None:
        """Bind the screen to the kinds it shows."""
        unknown = sorted(set(kind_names) - set(kinds))
        if unknown:
            raise AppError("error.unknown_kinds", kinds=unknown)
        self.workspace = workspace
        self.kinds = kinds
        self.kind_names = tuple(kind_names)
        self.entries: list[ConfigEntry] = []
        self.selected: Path | None = None
        self.text = ""
        self.saved_text = ""
        self.form_wrote = False
        self.status = "idle"
        self.result: ResultView | None = None
        self.error: str | None = None
        self.starting_changes: tuple[Change, ...] = ()

    # ---------------------------------------------------------------------- configs
    def refresh(self) -> list[ConfigEntry]:
        """List the configs of this screen's kinds: the workspace's own, then the projects'.

        A config that cannot be read is listed too, unless a project wrote it.
        """
        root = self.workspace.require()
        found = list_configs(root, kinds=self.kinds, only=self.kind_names, projects=True)
        self.entries = [e for e in found if e.kind is not None or not e.project]
        return self.entries

    @property
    def project(self) -> str:
        """Return the lab project the selected config belongs to; empty for the page's own."""
        return next((e.project for e in self.entries if e.path == self.selected), "")

    def summaries(self) -> list[ConfigSummary]:
        """Return the listed configs by their names, with the time and status of the last run."""
        out = []
        for entry in self.entries:
            finished = status = None
            try:
                folder = load_config(entry.path).output_dir
                record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
                finished, status = str(record["finished"]), str(record["status"])
            except Exception:  # an unreadable config, or no finished run yet
                pass
            name = entry.name or entry.path.name
            out.append(
                ConfigSummary(
                    entry.path, name, entry.valid, entry.error, finished, status, entry.project
                )
            )
        return out

    def runs(self) -> list[RunChoice]:
        """Return the selected config's runs: the latest first, then the kept earlier ones."""
        try:
            folder = load_config(self._require_selected()).output_dir
            record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
            latest = RunChoice(folder, str(record["finished"]), str(record["status"]), latest=True)
        except Exception:  # no readable config or record, or never run: nothing to choose from
            return []
        kept = [
            RunChoice(e.folder, e.finished, e.status, latest=False) for e in earlier_runs(folder)
        ]
        return [latest, *kept]

    def open_run(self, folder: Path) -> ResultView:
        """Load one run's outputs to show; nothing is run again."""
        return load_result(folder)

    def compare(self, a: Path, b: Path) -> RunComparison:
        """Compare two runs of the selected analysis.

        Raises
        ------
        AppError
            When they cannot be compared (a failed run, a missing record).
        """
        try:
            return compare_runs(a, b)
        except Exception as exc:  # ValidationError or an unreadable record
            raise AppError("error.compare", message=str(exc)) from exc

    def select(self, path: Path) -> str:
        """Load a config into the editor and its last result, if any."""
        self.selected = Path(path)
        self.text = self.selected.read_text(encoding="utf-8")
        self.saved_text = self.text
        self.form_wrote = False
        self.error = None
        self.status = "idle"
        self.result = self._existing_result()
        return self.text

    def set_text(self, text: str) -> None:
        """Replace the editor text (not yet saved)."""
        self.text = text

    def set_form_text(self, text: str) -> None:
        """Replace the text with what the form wrote (TOML without comments; not yet saved)."""
        self.text = text
        self.form_wrote = True

    @property
    def loses_comments(self) -> bool:
        """Whether saving now drops comments of the saved file, because the form wrote the text."""
        return self.form_wrote and self.dirty and has_comments(self.saved_text)

    @property
    def dirty(self) -> bool:
        """Whether the editor text differs from what was last loaded or saved."""
        return self.selected is not None and self.text != self.saved_text

    def save(self) -> Path:
        """Write the editor text to the selected file."""
        path = self._require_selected()
        path.write_text(self.text, encoding="utf-8", newline="\n")
        self.saved_text = self.text
        self.form_wrote = False
        return path

    def revert(self) -> str:
        """Drop unsaved edits; return the text last loaded or saved."""
        self.text = self.saved_text
        self.form_wrote = False
        return self.text

    def clear(self) -> None:
        """Forget the selection (another workspace was opened)."""
        self.entries = []
        self.selected = None
        self.text = self.saved_text = ""
        self.form_wrote = False
        self.status = "idle"
        self.result = None
        self.error = None

    def new_from_template(self, kind_name: str, file_name: str) -> Path:
        """Create ``configs/<file_name>.toml`` from the kind's template and select it."""
        if kind_name not in self.kind_names:
            raise AppError("error.not_on_screen", kind=kind_name)
        path = self._new_path(file_name)
        path.write_text(config_template(self.kinds[kind_name]), encoding="utf-8", newline="\n")
        self.select(path)
        return path

    @property
    def invented(self) -> bool:
        """Whether the selected analysis reads made-up files (design note 22.18, C)."""
        root = self.workspace.root
        chosen = self.selected
        return root is not None and chosen is not None and uses_invented_data(chosen, root)

    def examples(self, kind_name: str) -> list[Path]:
        """Return the workspace's example configs of a kind (``example_*.toml``), by name."""
        return [
            e.path
            for e in self.entries
            if e.kind == kind_name and e.path.name.startswith("example_")
        ]

    def example_text(self, kind_name: str) -> str | None:
        """Return the text of the kind's first example config, or None when there is none."""
        found = self.examples(kind_name)
        return found[0].read_text(encoding="utf-8") if found else None

    def new_from_example(
        self, file_name: str, example: Path, *, starting: Mapping[str, object] | None = None
    ) -> Path:
        """Copy an example to ``configs/<file_name>.toml`` with its own name and output folder.

        The values are the example's, shown in the form as example values; the output goes to
        ``results/<file_name>``, so the example's results are never overwritten. ``starting``
        are the settings' starting values: they replace the keys the example has (design note
        22.10d), and :attr:`starting_changes` lists them for the screen to say. A config the
        kind refuses with them is not written.
        """
        config = tomllib.loads(Path(example).read_text(encoding="utf-8"))
        changes: tuple[Change, ...] = ()
        if starting:
            kind = str(config["experiment"]["kind"])
            try:
                parameters, changes = apply_starting_values(kind, config["parameters"], starting)
                spec = self.kinds[kind]
                if spec.schema is not None:
                    check_parameters(spec.schema, parameters)
                spec.parse(parameters)
            except Exception as exc:  # the library's refusal, told in its own words
                raise AppError("start.refused", error=str(exc)) from exc
            config = {**config, "parameters": parameters}
        path = self.new_from_config(file_name, config)
        self.starting_changes = changes
        return path

    def new_from_config(self, file_name: str, config: Mapping[str, Any]) -> Path:
        """Write a config's tables to ``configs/<file_name>.toml`` and select it.

        The experiment takes the file's name and its output goes to ``results/<file_name>``
        (also the explorer's *Keep as an analysis*, design note 17.7c); a taken name is
        refused.
        """
        self.starting_changes = ()
        path = self._new_path(file_name)
        content = dict(config)
        content["experiment"] = {**content["experiment"], "name": path.stem}
        content["output"] = {"directory": f"../results/{path.stem}"}
        path.write_text(tomli_w.dumps(content), encoding="utf-8", newline="\n")
        self.select(path)
        return path

    def workspace_root(self) -> Path | None:
        """Return the open workspace's folder, or None."""
        return self.workspace.root

    def duplicate(self, file_name: str) -> Path:
        """Copy the selected config to ``configs/<file_name>.toml`` and select the copy."""
        source = self._require_selected()
        if self.project:  # its paths start from another folder, and its results stay its own
            config = tomllib.loads(source.read_text(encoding="utf-8"))
            config["inputs"] = {
                name: _moved(value, source.parent, self.workspace.require() / "configs")
                for name, value in config.get("inputs", {}).items()
            }
            return self.new_from_config(file_name, config)
        path = self._new_path(file_name)
        path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        self.select(path)
        return path

    # -------------------------------------------------------------------- validate
    def validate(self) -> tuple[bool, str]:
        """Save, then validate with the runner; the message is the runner's own."""
        path = self.save()
        try:
            config, kind, _ = validate_experiment(path, kinds=self.kinds)
        except Exception as exc:  # any config problem is reported verbatim, never raised
            return False, f"{type(exc).__name__}: {exc}"
        return True, f"{config.name} ({kind.name})"

    def output_exists(self) -> bool:
        """Whether running the selected config would replace earlier outputs."""
        path = self._require_selected()
        try:
            return load_config(path).output_dir.exists()
        except Exception:  # an unreadable config has no output folder to replace
            return False

    # ------------------------------------------------------------------------- run
    def prepare_run(self) -> Path:
        """Save and validate; return the config to put in the run queue (design 12.2b).

        The status becomes ``waiting``; the screen follows the queue from there.
        """
        ok, message = self.validate()
        if not ok:
            raise AppError("screen.invalid", error=message)
        self.status = "waiting"
        self.error = None
        return self._require_selected()

    def finish(self, result: RunResult) -> ResultView:
        """Record a finished run (success or recorded failure) and load its outputs."""
        self.result = load_result(result.output_dir)
        self.status = "done" if result.succeeded else "failed"
        self.error = self.result.error
        return self.result

    def fail(self, message: str) -> None:
        """Record a run that raised before writing a record."""
        self.status = "failed"
        self.error = message

    def repair_ledger(self) -> LedgerRepair:
        """Repair the ledger of tries of the selected analysis's results (design note 22.22)."""
        try:
            return repair_ledger(load_config(self._require_selected()).output_dir.parent)
        except (ValueError, OSError) as exc:
            raise AppError("ledger.failed", error=str(exc)) from exc

    # --------------------------------------------------------------------- helpers
    def _require_selected(self) -> Path:
        if self.selected is None:
            raise AppError("error.no_selection")
        return self.selected

    def _new_path(self, file_name: str) -> Path:
        path = self.workspace.require() / "configs" / f"{check_file_name(file_name)}.toml"
        if path.exists():
            raise AppError("error.exists", name=path.name)
        return path

    def _existing_result(self) -> ResultView | None:
        try:
            output_dir = load_config(self._require_selected()).output_dir
            return load_result(output_dir)
        except Exception:  # no readable config or no finished run yet
            return None


def _moved(value: str, old: Path, new: Path) -> str:
    """Return a path relative to the folder ``old`` as one relative to ``new``."""
    target = (old / value).resolve()
    return Path(os.path.relpath(target, Path(new).resolve())).as_posix()


class HomeViewModel:
    """What Home shows of a workspace besides its portfolios: examples to run, its data (R5)."""

    def __init__(
        self,
        workspace: WorkspaceViewModel,
        *,
        now: Callable[[], datetime],
        examples_source: Callable[[], Path | None],
    ) -> None:
        """Bind to the workspace; ``examples_source`` is where the shipped examples are."""
        self.workspace = workspace
        self.now = now
        self.examples_source = examples_source

    def examples_to_run(self) -> int:
        """Return how many of the workspace's example configs have no results yet."""
        return len(self.example_configs_to_run())

    def example_configs_to_run(self) -> list[Path]:
        """Return the workspace's example configs whose output folder has no record yet."""
        folder = self.workspace.require() / "configs"
        out = []
        for path in sorted(folder.glob("example_*.toml")):
            try:
                output = load_config(path).output_dir
            except Exception:  # an unreadable config is shown, with its error, on its screen
                continue
            if not (output / "record.json").is_file():
                out.append(path)
        return out

    def data(self) -> WorkspaceData:
        """Return what the workspace holds of the building blocks' data, and what is missing."""
        return workspace_data(self.workspace.require(), now=self.now())

    def make_examples(self, parent: Path, name: str) -> Path:
        """Make the example workspace ``parent/name``; an existing one is reopened as it is.

        Raises
        ------
        AppError
            When the program has no examples, or they cannot be written there.
        """
        source = self.examples_source()
        if source is None:
            raise AppError("home.examples_missing")
        folder = Path(parent) / name
        if (folder / "configs").is_dir():
            return folder
        try:
            return create_example_workspace(source, folder, now=self.now())
        except Exception as exc:  # QrlabError or OSError, said with the folder
            raise AppError("error.examples", folder=folder, message=str(exc)) from exc


class HistoryViewModel:
    """All recorded runs of the workspace, newest first."""

    def __init__(self, workspace: WorkspaceViewModel) -> None:
        """Bind to the workspace."""
        self.workspace = workspace
        self.runs: list[RunEntry] = []

    def refresh(self) -> list[RunEntry]:
        """Read the records again."""
        self.runs = list_runs(self.workspace.require())
        return self.runs


class DataViewModel:
    """Raw-store files of the workspace with provenance and age."""

    def __init__(
        self,
        workspace: WorkspaceViewModel,
        *,
        now: Callable[[], datetime],
        fetcher: Callable[[], Fetcher] = web_fetcher,
    ) -> None:
        """Bind to the workspace; ``now`` is an explicit clock, ``fetcher`` downloads (R7b)."""
        self.workspace = workspace
        self.now = now
        self.fetcher = fetcher
        self.files: list[RawFileEntry] = []

    def refresh(self) -> list[RawFileEntry]:
        """Read the raw store again."""
        self.files = list_raw_files(self.workspace.require(), now=self.now())
        return self.files

    def state(self) -> WorkspaceData:
        """Return how many building-block datasets the files listed hold, and how old."""
        return workspace_data(self.workspace.require(), now=self.now(), files=self.files)

    def needs(self) -> list[tuple[str, tuple[str, ...]]]:
        """Return each analysis on building blocks that misses data: its name and the datasets.

        The needs follow the kinds' own rules (``qrlab.experiments.guided.stored_inputs``); a
        config that cannot be read is left out here and shown, with its error, on its screen.
        """
        root = self.workspace.require()
        out = []
        for path in sorted((root / "configs").rglob("*.toml")):
            try:
                content = tomllib.loads(path.read_text(encoding="utf-8"))
                kind = str(content["experiment"]["kind"])
                name = str(content["experiment"].get("name", path.stem))
                if kind not in BLOCK_KINDS:
                    continue
                missing = workspace_inputs(kind, content.get("parameters", {}), root).missing
            except Exception:  # unreadable TOML, or parameters of the wrong shape
                continue
            if missing:
                out.append((name, missing))
        return out

    def missing_downloads(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return the datasets the analyses miss: those qrlab downloads, those it does not."""
        return downloadable(d for _, missing in self.needs() for d in missing)

    def stored_downloads(self) -> tuple[str, ...]:
        """Return the stored datasets qrlab downloads by itself: the ones it can update."""
        return downloadable(sorted({f.dataset for f in self.files if f.latest}))[0]

    def download_job(self, datasets: Sequence[str]) -> DownloadJob:
        """Return a job that downloads ``datasets`` into the workspace (not started yet)."""
        root = self.workspace.require()
        return DownloadJob(root, datasets, fetcher=self.fetcher(), now=self.now)

    def import_file(self, path: Path, dataset: str) -> Path:
        """Copy a file downloaded by hand into the raw store, unchanged, with its provenance.

        The source is ``user`` and the dataset the name given; the file keeps its bytes, and
        only its name is recorded (``qrlab.experiments.portfolios.import_downloaded_file``).
        """
        root = self.workspace.require()
        name = check_file_name(dataset)
        try:
            stored = import_downloaded_file(root, Path(path), dataset=name, now=self.now)
        except Exception as exc:  # import_local_file raises QrlabError or OSError
            raise AppError("error.import", name=Path(path).name, message=str(exc)) from exc
        self.refresh()
        return stored


# ------------------------------------------------------------------------------ settings
class SettingsStore(Protocol):
    """Where settings live: strings by key (``QSettings`` in the app, a dict in tests)."""

    def get(self, key: str) -> str | None:
        """Return the stored value or ``None``."""

    def set(self, key: str, value: str) -> None:
        """Store a value."""


@dataclass(frozen=True)
class RecentWorkspace:
    """A recently opened workspace; ``exists`` is false when its folder is gone."""

    path: Path
    exists: bool


class SettingsViewModel:
    """Language, recent workspaces and window geometry, kept between sessions.

    Parameters
    ----------
    store
        Where the values are kept.
    system_language
        The system locale's name, such as ``"it_IT"``: until a language is chosen the app is
        in Italian when it starts with ``it``, in English otherwise.
    """

    def __init__(self, store: SettingsStore, *, system_language: str) -> None:
        """Bind to a store."""
        self.store = store
        self.default_language = "it" if system_language.lower().startswith("it") else "en"
        if store.get("version") in ("simple", "nerd"):  # the names until 22.18: it opens in full
            store.set("version", "advanced")

    @property
    def language(self) -> str:
        """The chosen language; an unknown stored value falls back to the default."""
        stored = self.store.get("language")
        return stored if stored in LANGUAGES else self.default_language

    def set_language(self, language: str) -> None:
        """Choose the interface language."""
        if language not in LANGUAGES:
            raise AppError("error.language", code=language)
        self.store.set("language", language)

    def recent(self) -> list[RecentWorkspace]:
        """Recent workspaces, most recent first; a stored value that cannot be read is ignored."""
        return [RecentWorkspace(p, p.is_dir()) for p in self._paths()]

    def remember(self, root: Path) -> None:
        """Put ``root`` first, without duplicates, keeping at most :data:`MAX_RECENT`."""
        folder = Path(root).resolve()
        paths = [folder] + [p for p in self._paths() if p.resolve() != folder]
        self._write(paths[:MAX_RECENT])

    def forget(self, root: Path) -> None:
        """Remove ``root`` from the recent workspaces."""
        folder = Path(root).resolve()
        self._write([p for p in self._paths() if p.resolve() != folder])

    def clear_recent(self) -> None:
        """Remove every recent workspace."""
        self._write([])

    @property
    def geometry(self) -> str | None:
        """The saved window geometry (hex), if any."""
        return self.store.get("window_geometry")

    def set_geometry(self, value: str) -> None:
        """Save the window geometry (hex)."""
        self.store.set("window_geometry", value)

    @property
    def last_screen(self) -> str | None:
        """The navigation key of the screen shown last (design note 14.6b, R11), if any."""
        return self.store.get("last_screen")

    def set_last_screen(self, key: str) -> None:
        """Remember the screen shown last."""
        self.store.set("last_screen", key)

    @property
    def version(self) -> str:
        """The version of the app shown: ``advanced`` until ``easy`` is chosen (note 22.18, A)."""
        return "easy" if self.store.get("version") == "easy" else "advanced"

    def set_version(self, version: str) -> None:
        """Keep the choice between the easy version and the one with everything in sight."""
        if version not in VERSIONS:
            raise AppError("error.preference", name="version", value=version)
        self.store.set("version", version)

    # ---------------------------------------------------------------------- the app's own
    def preferences(self) -> Preferences:
        """Return the app's settings (design note 22.10d); an unreadable value is the default."""
        found = Preferences()
        for name in NAMES:
            raw = self.store.get(f"pref_{name}")
            if raw is None:
                continue
            if name == "report_folder":
                found = replace(found, report_folder=raw)
                continue
            allowed = CHOICES[name]
            value: object = int(raw) if raw.isdigit() and isinstance(allowed[0], int) else raw
            if value in allowed:
                found = replace(found, **{name: value})  # type: ignore[arg-type]
        return found

    def set_preference(self, name: str, value: object) -> None:
        """Store one of the app's settings; refuse an unknown name or value."""
        if name not in NAMES:
            raise AppError("error.preference", name=name, value=value)
        if name == "report_folder":
            self.store.set("pref_report_folder", str(value))
            return
        allowed = CHOICES[name]
        if value not in allowed or type(value) is not type(allowed[0]):
            raise AppError("error.preference", name=name, value=value)
        self.store.set(f"pref_{name}", str(value))

    def reset(self) -> None:
        """Put the settings back to their first values (design note 22.18, E).

        The language, the folder of the reports, the working folders and the window's place stay.
        """
        for name in NAMES:
            if name != "report_folder":
                self.set_preference(name, getattr(Preferences(), name))
        for name in STARTING_VALUES:
            self.set_starting_value(name, None)
        self.set_version("advanced")

    def starting_values(self) -> dict[str, object]:
        """Return the starting values chosen for new analyses; one unreadable is left out."""
        found: dict[str, object] = {}
        for name in STARTING_VALUES:
            raw = self.store.get(f"start_{name}")
            if not raw:
                continue
            try:
                value: object = (
                    raw if name == "currency"
                    else date.fromisoformat(raw) if name.startswith("window")
                    else float(raw)
                )  # fmt: skip
                check_starting_values({name: value})
            except ValueError:  # ValidationError, or text that is no number or date
                continue
            found[name] = value
        return found

    def set_starting_value(self, name: str, value: object) -> None:
        """Store a starting value, or forget it (``None``); refuse one the library refuses."""
        if value is None:
            self.store.set(f"start_{name}", "")
            return
        values = {**self.starting_values(), name: value}
        try:
            check_starting_values(values)
        except ValueError as exc:  # ValidationError
            raise AppError("start.wrong", error=str(exc)) from exc
        text = value.isoformat() if isinstance(value, date) else str(value)
        self.store.set(f"start_{name}", text)

    def _paths(self) -> list[Path]:
        raw = self.store.get("recent_workspaces")
        try:
            values = json.loads(raw) if raw else []
        except json.JSONDecodeError:
            return []
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            return []
        return [Path(v) for v in values]

    def _write(self, paths: list[Path]) -> None:
        self.store.set("recent_workspaces", json.dumps([str(p) for p in paths]))
