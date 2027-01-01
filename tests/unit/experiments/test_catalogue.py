"""The catalogue of filled-in analyses (design note 22.18, C). Every file is synthetic."""

from __future__ import annotations

import hashlib
import io
import tomllib
from collections import Counter
from collections.abc import Collection
from datetime import UTC, date, datetime
from pathlib import Path

import openpyxl
import pytest
import tomli_w

from qrlab.core.errors import QrlabError
from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments.catalogue import (
    CatalogueItem,
    ItemState,
    catalogue,
    copy_study,
    filled_in,
    item_state,
    newest_files,
    uses_invented_data,
)
from qrlab.experiments.examples import BLOCK_FILES, SYNTHETIC_TERMS
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.runner import run_experiment, validate_experiment
from qrlab.experiments.workspace import RawFileEntry, create_workspace, list_raw_files

ROOT = Path(__file__).parents[3]
BLOCKS = ROOT / "examples" / "data" / "blocks"
NOW = datetime(2026, 12, 26, tzinfo=UTC)
ITEMS = {item.id: item for item in catalogue(ROOT)}
PORTFOLIOS = "25_Portfolios_5x5"
SHARED = (date(2015, 1, 31), date(2021, 12, 31))
"""By hand: the files' yields and prices go from December 2014 to December 2021, and the first
month's return needs the month before."""


def _workspace(
    folder: Path, *, terms: str = "public", without: Collection[str] = ()
) -> tuple[Path, dict[str, RawFileEntry]]:
    """Make a folder that stores the examples' files, as if they had been downloaded."""
    root = create_workspace(folder)
    store = RawStore(root / "data")
    files = {**BLOCK_FILES, PORTFOLIOS: f"{PORTFOLIOS}_CSV.zip"}
    for dataset, name in files.items():
        if dataset in without:
            continue
        content = (BLOCKS / name).read_bytes()
        source = "ken_french" if dataset == PORTFOLIOS else b.source_of(dataset)
        store.put(content, Provenance(
            source=source, dataset=dataset, url="https://example.org", retrieved_at=NOW,
            sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content), terms=terms,
        ))  # fmt: skip
    return root, newest_files(list_raw_files(root, now=NOW))


def _write(config: dict[str, object], root: Path, name: str) -> Path:
    path = root / "configs" / f"{name}.toml"
    path.write_text(
        tomli_w.dumps({**config, "output": {"directory": f"../results/{name}"}}), encoding="utf-8"
    )
    return path


# ------------------------------------------------------------------------------ the list
def test_every_shipped_analysis_is_listed() -> None:
    examples = list((ROOT / "configs" / "experiments").glob("example_*.toml"))
    studies = list((ROOT / "configs" / "studies").glob("*.toml"))
    assert (len(examples), len(studies)) == (74, 21)
    assert len(ITEMS) == 95  # no two have the same name
    assert {i.path for i in ITEMS.values()} == {*examples, *studies}
    assert sum(i.study for i in ITEMS.values()) == 21
    assert {i.kind for i in ITEMS.values()} <= set(KINDS)
    assert ITEMS["shock_lab"].kind == "shock_lab"


# ------------------------------------------------------------------------------ the marks
def test_marks_with_none_some_and_all_of_the_data(tmp_path: Path) -> None:
    # Counted by hand on the 74 examples: 27 read no file, 8 are about the user's own files, 9 have
    # only made-up files, and the other 30 read public data.
    nothing = Counter(item_state(i, {}, tmp_path).status for i in ITEMS.values())
    assert nothing == {"ready": 27, "own": 8, "invented": 9, "download": 30 + 21}

    root, newest = _workspace(tmp_path / "all")
    every = Counter(item_state(i, newest, root).status for i in ITEMS.values() if not i.study)
    assert every == {"ready": 27 + 30, "own": 8, "invented": 9}

    root, newest = _workspace(tmp_path / "some", without={"hicp_euro_area"})
    assert item_state(ITEMS["history_lab"], newest, root) == ItemState(
        "download", ("hicp_euro_area",)
    )
    assert item_state(ITEMS["construction_lab"], newest, root).status == "ready"  # no inflation


def test_made_up_files_in_the_store_are_said(tmp_path: Path) -> None:
    root, newest = _workspace(tmp_path / "ws", terms=SYNTHETIC_TERMS)
    assert item_state(ITEMS["history_lab"], newest, root).status == "invented"
    assert item_state(ITEMS["shock_lab"], newest, root).status == "ready"  # reads no file


def test_a_study_wants_the_very_files_it_names(tmp_path: Path) -> None:
    item = ITEMS["bands_with_estimation_error"]
    state = item_state(item, {}, tmp_path)
    assert state.status == "download"
    assert state.missing == ("JSTdatasetR6",)
    (name,) = state.files
    folder = tmp_path / "data" / "raw" / b.source_of("JSTdatasetR6") / "JSTdatasetR6"
    folder.mkdir(parents=True)
    (folder / f"other_{name}").write_bytes(b"x")  # another download is not that one
    assert item_state(item, {}, tmp_path) == state
    (folder / name).write_bytes(b"x")
    assert item_state(item, {}, tmp_path) == ItemState("ready")


# ------------------------------------------------------------------------------ the copies
def test_a_copy_reads_the_newest_files_over_every_shared_month(tmp_path: Path) -> None:
    root, newest = _workspace(tmp_path / "ws")
    found = filled_in(ITEMS["history_lab"], root, newest)
    assert found.window == SHARED
    path = _write(found.config, root, "x")
    inputs = tomllib.loads(path.read_text("utf-8"))["inputs"]
    assert len(inputs) == 5
    for stored in inputs.values():
        assert stored.startswith("../data/raw/")
        assert (path.parent / stored).is_file()

    future = filled_in(ITEMS["future_lab"], root, newest).config["parameters"]
    assert future["assumptions"]["window_start"] == SHARED[0]
    assert future["assumptions"]["window_end"] == SHARED[1]
    assert future["start"] == SHARED[1]  # the simulated years follow the last month known

    factors = filled_in(ITEMS["fama_macbeth"], root, newest)
    assert factors.window is not None
    assert factors.window[0] == date(1963, 7, 1)
    assert factors.config["parameters"]["end"] == factors.window[1]


def test_every_example_passes_its_check_once_copied(tmp_path: Path) -> None:
    root, newest = _workspace(tmp_path / "ws")
    for item in ITEMS.values():
        if item.study:
            continue
        found = filled_in(item, root, newest)
        validate_experiment(_write(found.config, root, item.id), kinds=KINDS)
        assert found.config["experiment"]["kind"] == item.kind


def test_the_users_starting_values_are_put_and_said(tmp_path: Path) -> None:
    root, newest = _workspace(tmp_path / "ws")
    found = filled_in(ITEMS["construction_lab"], root, newest,
                      starting={"window_start": date(2017, 1, 1)})  # fmt: skip
    assert found.config["parameters"]["window_start"] == date(2017, 1, 1)
    assert [change.value for change in found.changes] == ["window_start"]


def test_made_up_files_are_brought_once_and_never_overwritten(tmp_path: Path) -> None:
    root = create_workspace(tmp_path / "ws")
    item = ITEMS["risk_report"]
    first = filled_in(item, root, {}).config["inputs"]
    places = {root / "configs" / str(path) for path in first.values()}
    assert all(place.is_file() for place in places)
    before = {p: p.read_bytes() for p in (root / "data").rglob("*") if p.is_file()}
    assert filled_in(item, root, {}).config["inputs"] == first  # the same files: used again
    assert {p: p.read_bytes() for p in (root / "data").rglob("*") if p.is_file()} == before
    mine = min(places).resolve()
    mine.write_bytes(b"mine")
    again = filled_in(item, root, {}).config["inputs"]
    assert mine.read_bytes() == b"mine"
    assert any(f"{mine.stem}_2" in str(path) for path in again.values())


def test_refusals(tmp_path: Path) -> None:
    root = create_workspace(tmp_path / "ws")
    with pytest.raises(QrlabError, match="needs Developed_3_Factors"):
        filled_in(ITEMS["history_lab"], root, {})
    with pytest.raises(QrlabError, match="copied as it is"):
        filled_in(ITEMS["study5_future"], root, {})
    with pytest.raises(QrlabError, match="not a study"):
        copy_study(ITEMS["history_lab"], root)


def test_a_study_is_copied_byte_for_byte(tmp_path: Path) -> None:
    root = create_workspace(tmp_path / "ws")
    item = ITEMS["study5_future"]
    place = copy_study(item, root)
    assert place == root / "configs" / "studies" / item.path.name
    assert place.read_bytes() == item.path.read_bytes()
    assert copy_study(item, root) == place  # there already: used as it is
    place.write_bytes(b"changed")
    with pytest.raises(QrlabError, match="different study"):
        copy_study(item, root)
    assert place.read_bytes() == b"changed"


# ------------------------------------------------------------------------------ made-up data
def test_results_on_made_up_data_are_recognised(tmp_path: Path) -> None:
    def config(item: CatalogueItem, root: Path, newest: dict[str, RawFileEntry]) -> Path:
        return _write(filled_in(item, root, newest).config, root, item.id)

    root, newest = _workspace(tmp_path / "real")
    assert uses_invented_data(config(ITEMS["risk_report"], root, newest), root)
    assert not uses_invented_data(config(ITEMS["history_lab"], root, newest), root)
    assert not uses_invented_data(config(ITEMS["shock_lab"], root, newest), root)
    assert not uses_invented_data(root / "configs" / "gone.toml", root)
    made_up, newest = _workspace(tmp_path / "made_up", terms=SYNTHETIC_TERMS)
    assert uses_invented_data(config(ITEMS["history_lab"], made_up, newest), made_up)


def test_the_explain_lab_says_the_months_it_will_use(tmp_path: Path) -> None:
    """Design note 22.19: its files decide the months, and the config gives no dates."""
    root, newest = _workspace(tmp_path / "ws")
    item = ITEMS["explain_lab"]
    found = filled_in(item, root, newest)
    assert found.window == SHARED
    assert "start" not in found.config["parameters"]
    assert "factors_developed" in found.config["inputs"]


# ------------------------------------------------------------------------------ years without data
def _with_holes(content: bytes) -> bytes:
    """Return the made-up annual file without Italy's bill rate in 1902-1905 and 1910-1915."""
    book = openpyxl.load_workbook(io.BytesIO(content))
    sheet = book.worksheets[-1]
    head = [cell.value for cell in sheet[1]]
    year, iso, bills = (head.index(n) for n in ("year", "iso", "bill_rate"))
    empty = {*range(1902, 1906), *range(1910, 1916)}
    for row in sheet.iter_rows(min_row=2):
        if row[iso].value == "ITA" and row[year].value in empty:
            row[bills].value = None
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


@pytest.mark.parametrize(
    "name",
    ["asset_history_jst", "history_lab_jst", "history_lab_plan", "model_check_jst",
     "model_check_panel", "future_lab_bootstrap"],
)  # fmt: skip
def test_the_annual_examples_run_on_a_file_with_holes(tmp_path: Path, name: str) -> None:
    # Six cards failed on the real file, whose Italian bill rate has holes (design note 22.22).
    root, _ = _workspace(tmp_path / "ws", without=("JSTdatasetR6",))
    content = _with_holes((BLOCKS / "JSTdatasetR6.xlsx").read_bytes())
    RawStore(root / "data").put(content, Provenance(
        source=b.source_of("JSTdatasetR6"), dataset="JSTdatasetR6", url="https://example.org",
        retrieved_at=NOW, sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content),
        terms="public",
    ))  # fmt: skip
    found = filled_in(ITEMS[name], root, newest_files(list_raw_files(root, now=NOW)))
    if name == "model_check_panel":  # it reads shares and bonds only
        assert found.window is None
    else:
        assert found.window == (date(1916, 12, 31), date(1950, 12, 31))  # by hand: after 1915
    result = run_experiment(_write(found.config, root, name), kinds=KINDS, overwrite=False)
    assert result.record["error"] is None
