"""The example workspace and the state of a workspace's data (14.6b, step R5)."""

from __future__ import annotations

import hashlib
import shutil
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from qrlab.core.errors import QrlabError
from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments.examples import (
    BLOCK_FILES,
    SYNTHETIC_TERMS,
    WorkspaceData,
    create_example_workspace,
    is_example_source,
    workspace_data,
)
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.workspace import list_raw_files

ROOT = Path(__file__).parents[3]
WHEN = datetime(2026, 11, 18, 12, tzinfo=UTC)


def test_the_repository_holds_the_examples(tmp_path: Path) -> None:
    assert is_example_source(ROOT)
    assert not is_example_source(tmp_path)
    blocks = {p.name for p in (ROOT / "examples" / "data" / "blocks").iterdir()}
    own = {  # own series, not stored datasets
        f"own_{name}{suffix}"
        for name in ("gold", "world_fund", "balanced_fund")
        for suffix in (".csv", "_mapping.toml")
    }
    portfolios = {"25_Portfolios_5x5_CSV.zip"}  # the fama_macbeth example's, not a block
    assert set(BLOCK_FILES.values()) == blocks - own - portfolios


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an example workspace made once from the repository."""
    return create_example_workspace(ROOT, tmp_path_factory.mktemp("ex") / "ws", now=WHEN)


def test_the_example_workspace(made: Path) -> None:
    repo = sorted(p.name for p in (ROOT / "configs" / "experiments").glob("example_*.toml"))
    assert sorted(p.name for p in (made / "configs").glob("*.toml")) == repo
    for name in ("checks", "csv_mappings", "scenarios", "portfolios", "results", "lab"):
        assert (made / name).is_dir()
    config = tomllib.loads((made / "configs" / "example_risk_report.toml").read_text("utf-8"))
    assert config["inputs"]["returns"] == "../data/examples/asset_returns.csv"
    assert config["output"]["directory"] == "../results/example-risk-report"
    assert (made / "data" / "examples" / "asset_returns.csv").read_bytes() == (
        ROOT / "examples" / "data" / "asset_returns.csv"
    ).read_bytes()  # unchanged
    stored = list_raw_files(made, now=WHEN)
    assert sorted(e.dataset for e in stored) == sorted(BLOCK_FILES)
    assert {e.terms for e in stored} == {SYNTHETIC_TERMS}
    assert {e.retrieved_at for e in stored} == {WHEN}
    assert all(e.source == b.source_of(e.dataset) for e in stored)
    assert (made / "lab" / "example-portfolio-lab.qrlab").is_file()
    readme = (made / "README.txt").read_text(encoding="utf-8")
    assert "SINTETICI" in readme
    assert "SYNTHETIC" in readme
    assert list((made / "results").iterdir()) == []  # nothing is run


def test_what_is_refused(made: Path, tmp_path: Path) -> None:
    with pytest.raises(QrlabError, match="already exists"):
        create_example_workspace(ROOT, made, now=WHEN)
    with pytest.raises(QrlabError, match="timezone-aware"):
        create_example_workspace(ROOT, tmp_path / "a", now=datetime(2026, 11, 18))
    with pytest.raises(QrlabError, match="does not hold the examples"):
        create_example_workspace(tmp_path, tmp_path / "b", now=WHEN)
    # A copy of the examples where one config reaches outside them.
    source = tmp_path / "source"
    (source / "configs").mkdir(parents=True)
    shutil.copytree(ROOT / "configs" / "experiments", source / "configs" / "experiments")
    for folder in ("checks", "csv_mappings", "scenarios"):
        shutil.copytree(ROOT / "configs" / folder, source / "configs" / folder)
    shutil.copytree(ROOT / "examples", source / "examples")
    risk = source / "configs" / "experiments" / "example_risk_report.toml"
    text = risk.read_text(encoding="utf-8")
    risk.write_text(text.replace('"../../examples/data/asset_returns.csv"', '"../../x.csv"'))
    with pytest.raises(QrlabError, match=r"example_risk_report.toml refers to a path outside"):
        create_example_workspace(source, tmp_path / "c", now=WHEN)
    risk.write_text(text.replace("confidence = 0.95", "confidence = 2.0"), encoding="utf-8")
    with pytest.raises(QrlabError, match=r"example_risk_report.toml does not validate"):
        create_example_workspace(source, tmp_path / "d", now=WHEN)


def test_the_state_of_the_data(made: Path, tmp_path: Path) -> None:
    later = datetime(2026, 11, 21, 12, tzinfo=UTC)
    state = workspace_data(made, now=later)
    blocks = set(BLOCK_FILES) & set(b.INPUTS.values())
    assert dict(state.stored) == dict.fromkeys(blocks, 3)  # three days old
    assert set(state.missing) == set(b.INPUTS.values()) - set(BLOCK_FILES)
    assert "Europe_3_Factors" in state.missing
    assert (
        state.other == 2 + 6 + 6  # share factors (22.19), the economy's, the areas'
    )  # the explain lab's factors (22.19), the economy's and the areas'
    empty = tmp_path / "empty"
    assert workspace_data(empty, now=later) == WorkspaceData(
        (), tuple(sorted(set(b.INPUTS.values()))), 0
    )
    content = b"date,price\n"
    RawStore(empty / "data").put(content, Provenance(
        source="user", dataset="prices", url="file:prices.csv", retrieved_at=WHEN,
        sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content), terms="mine",
    ))  # fmt: skip
    assert workspace_data(empty, now=later).other == 1  # not a building block's dataset


def _link(link: Path, target: Path) -> None:
    """Make a folder link as Windows does (a junction) or as Linux does (a symbolic link)."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_a_broken_data_link_is_said(tmp_path: Path) -> None:
    """Regression (22.12, B9): a data link to a moved folder looked like a store with no data."""
    later = datetime(2026, 11, 21, 12, tzinfo=UTC)
    root = tmp_path / "ws"
    (root / "data").mkdir(parents=True)
    target = tmp_path / "old place" / "raw"
    target.mkdir(parents=True)
    _link(root / "data" / "raw", target)
    assert workspace_data(root, now=later).broken_link == ""  # the link works
    target.rmdir()
    state = workspace_data(root, now=later)
    assert Path(state.broken_link) == target
    assert state.stored == ()
    # A missing folder that is no link is just an empty store.
    assert workspace_data(tmp_path / "empty", now=later).broken_link == ""
