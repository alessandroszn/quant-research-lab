"""The example workspace, and the state of a workspace's data (14.6b, step R5).

The program ships the repository's examples: the example configs, the files they refer to and
their synthetic data. :func:`create_example_workspace` makes a ready-to-open workspace of them:

- ``configs/example_*.toml``: one example of each analysis, their paths rewritten for the
  workspace (``../data/examples/…`` for the inputs, ``../results/…`` for the outputs);
- ``checks/``, ``csv_mappings/``, ``scenarios/``: the files the configs refer to;
- ``data/examples/``: the synthetic input files, unchanged;
- ``data/raw/``: a raw store holding the synthetic building-block files under their own
  sources, so the guided forms and the Portfolio Lab find their data;
- ``lab/``: the example Portfolio Lab project;
- ``README.txt``: what the folder is, in Italian and English.

Every number in it is made up, and the raw store's terms say so. Nothing is run: the results
come from running the examples.

:func:`workspace_data` tells what a workspace's raw store holds of the building blocks'
datasets, how old each is, and what is missing.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from qrlab.core.errors import QrlabError
from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.runner import validate_experiment
from qrlab.experiments.workspace import RawFileEntry, create_workspace, list_raw_files

__all__ = [
    "BLOCK_FILES",
    "SUPPORT_FOLDERS",
    "SYNTHETIC_TERMS",
    "WorkspaceData",
    "create_example_workspace",
    "is_example_source",
    "workspace_data",
]

SUPPORT_FOLDERS = ("checks", "csv_mappings", "scenarios")
"""Folders of ``configs/`` that the example configs refer to as ``../<folder>/…``."""

_AREAS = ("ita", "deu", "usa")  # Global Factor Data's codes
BLOCK_FILES = {
    "F-F_Research_Data_Factors": "F-F_Research_Data_Factors_CSV.zip",
    "Developed_3_Factors": "Developed_3_Factors_CSV.zip",
    "Developed_5_Factors": "Developed_5_Factors_CSV.zip",
    "Developed_Mom_Factor": "Developed_Mom_Factor_CSV.zip",
    "eurofxref-hist": "eurofxref-hist.zip",
    "eonia": "eonia.csv",
    "estr": "estr.csv",
    "hicp_euro_area": "hicp_euro_area.csv",
    "yc_aaa_spot_9y": "yc_aaa_spot_9y.csv",
    "yc_aaa_spot_10y": "yc_aaa_spot_10y.csv",
    "bund_spot_9y": "bund_spot_9y.csv",
    "bund_spot_10y": "bund_spot_10y.csv",
    "JSTdatasetR6": "JSTdatasetR6.xlsx",
    "WS_SPP": "WS_SPP.zip",
    "WS_TC": "WS_TC.zip",
    "WS_EER": "WS_EER.zip",
    "ciss": "ciss.csv",
    "pink_sheet": "pink_sheet.xlsx",
    "ebp": "ebp.csv",
    **{f"jkp_{a}_{w}": f"jkp_{a}_{w}.zip" for a in _AREAS for w in ("market", "themes")},
}
"""Dataset -> its synthetic file in ``examples/data/blocks`` (made by make_example_blocks)."""

SYNTHETIC_TERMS = "SYNTHETIC example data made by scripts/make_example_blocks.py: not real prices"
"""The terms recorded for the example raw store: what the files are."""

_README = """Quant Research Lab - workspace di esempio / example workspace

ITALIANO
Tutti i dati qui dentro sono SINTETICI: numeri inventati nei formati reali, per vedere come
funzionano le analisi. Non usarli per decisioni.
- configs/: un esempio di ogni analisi (aprili dalle schermate dell'app)
- data/: i file di dati sintetici; data/raw/ e' l'archivio dei dati dei mattoni
- lab/: un progetto del Laboratorio con tre portafogli candidati
- results/: dove scrivono le analisi (vuota finche' non le esegui)

ENGLISH
Every number in here is SYNTHETIC: made up, in the real formats, to show how the analyses
work. Do not use it for decisions.
- configs/: one example of each analysis (open them from the app's screens)
- data/: the synthetic data files; data/raw/ is the store of the building blocks' data
- lab/: a Portfolio Lab project with three candidate portfolios
- results/: where the analyses write (empty until you run them)

Analisi a scopo di ricerca, non consulenza finanziaria.
Research analytics, not investment advice.
"""


def is_example_source(source: Path) -> bool:
    """Whether ``source`` holds the shipped examples (the repository's layout)."""
    folder = Path(source)
    return (
        any((folder / "configs" / "experiments").glob("example_*.toml"))
        and (folder / "examples" / "data" / "blocks").is_dir()
    )


def create_example_workspace(source: Path, destination: Path, *, now: datetime) -> Path:
    """Make the example workspace in ``destination`` (which must not exist) from ``source``.

    ``now`` (timezone-aware) is recorded as the time the synthetic files were stored. Every
    config is validated before the folder is returned.

    Raises
    ------
    QrlabError
        When ``source`` does not hold the examples, ``destination`` exists, ``now`` is naive,
        or a config does not validate in its new place.
    """
    origin, dest = Path(source), Path(destination)
    if now.utcoffset() is None:
        raise QrlabError("now must be timezone-aware")
    if not is_example_source(origin):
        raise QrlabError(f"{origin} does not hold the examples")
    if dest.exists():
        raise QrlabError(f"{dest} already exists")
    create_workspace(dest)
    shutil.copytree(origin / "examples" / "data", dest / "data" / "examples")
    for folder in SUPPORT_FOLDERS:
        shutil.copytree(origin / "configs" / folder, dest / folder)
    for config in sorted((origin / "configs" / "experiments").glob("example_*.toml")):
        text = config.read_text(encoding="utf-8")
        text = text.replace('"../../examples/data/', '"../data/examples/')
        text = text.replace('directory = "../../results/', 'directory = "../results/')
        if '"../../' in text:
            raise QrlabError(f"{config.name} refers to a path outside the examples")
        (dest / "configs" / config.name).write_text(text, encoding="utf-8", newline="\n")
    store = RawStore(dest / "data")
    blocks = origin / "examples" / "data" / "blocks"
    for dataset, name in BLOCK_FILES.items():
        content = (blocks / name).read_bytes()
        provenance = Provenance(
            source=b.source_of(dataset),
            dataset=dataset,
            url=f"file:{name}",
            retrieved_at=now,
            sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
            terms=SYNTHETIC_TERMS,
        )
        store.put(content, provenance)
    (dest / "lab").mkdir()
    for project in sorted((origin / "examples" / "lab").glob("*.qrlab")):
        shutil.copy2(project, dest / "lab" / project.name)
    (dest / "README.txt").write_text(_README, encoding="utf-8", newline="\n")
    for config in sorted((dest / "configs").glob("*.toml")):
        try:
            validate_experiment(config, kinds=KINDS)
        except Exception as exc:  # any config problem, with the file's name
            raise QrlabError(f"{config.name} does not validate in {dest}: {exc}") from exc
    return dest


@dataclass(frozen=True)
class WorkspaceData:
    """What a workspace's raw store holds of the building blocks' datasets."""

    stored: tuple[tuple[str, int], ...]  # (dataset, age of its newest file in days), by name
    missing: tuple[str, ...]  # the catalogue's datasets with no stored file, by name
    other: int  # stored datasets that are not the blocks' (e.g. a portfolio's prices)
    broken_link: str = ""  # where ``data`` or ``data/raw`` links to, when that is gone


def workspace_data(
    root: Path, *, now: datetime, files: Sequence[RawFileEntry] | None = None
) -> WorkspaceData:
    """Return the state of a workspace's data; ``now`` must be timezone-aware.

    ``files`` is the listing of :func:`~qrlab.experiments.workspace.list_raw_files` when the
    caller has just read it; it is read here otherwise.

    A ``data`` or ``data/raw`` folder that is a link (a junction on Windows) to a folder that is
    gone is named in ``broken_link``: it is not an empty store (design note 22.12, B9).
    """
    listed = list_raw_files(Path(root), now=now) if files is None else files
    newest = {e.dataset: e.age_days for e in listed if e.latest}
    known = set(b.INPUTS.values())
    stored = tuple(sorted((d, age) for d, age in newest.items() if d in known))
    missing = tuple(sorted(known - set(newest)))
    broken = _broken_link(Path(root) / "data") or _broken_link(Path(root) / "data" / "raw")
    return WorkspaceData(stored, missing, len(set(newest) - known), broken)


def _broken_link(path: Path) -> str:
    """Return the target of ``path`` when it is a link whose target is gone; else empty."""
    if path.exists() or not os.path.lexists(path):
        return ""
    try:
        target = os.readlink(path)
    except OSError:  # not a link: something else is wrong, and the store says so
        return ""
    return target.removeprefix("\\\\?\\")  # Windows writes junctions as \\?\C:\...
