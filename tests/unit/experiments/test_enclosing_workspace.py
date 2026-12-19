"""Which workspace a chosen folder belongs to (design note 22.9): folder trees made by hand."""

from __future__ import annotations

from pathlib import Path

import pytest

from qrlab.experiments.workspace import create_workspace, enclosing_workspace


def test_a_workspace_is_its_own(tmp_path: Path) -> None:
    root = create_workspace(tmp_path / "ws")
    assert enclosing_workspace(root) == root.resolve()


@pytest.mark.parametrize("inside", ["portfolios", "data/raw/user", "results/lab/mine", "lab"])
def test_a_folder_inside_a_workspace_is_the_workspaces(tmp_path: Path, inside: str) -> None:
    root = create_workspace(tmp_path / "ws")
    (root / inside).mkdir(parents=True, exist_ok=True)
    assert enclosing_workspace(root / inside) == root.resolve()


def test_a_part_once_opened_by_mistake_still_belongs_to_its_workspace(tmp_path: Path) -> None:
    root = create_workspace(tmp_path / "ws")
    create_workspace(root / "portfolios")  # what the app did before this repair
    assert enclosing_workspace(root / "portfolios") == root.resolve()
    assert enclosing_workspace(root / "portfolios" / "configs") == root.resolve()


def test_a_workspace_inside_anothers_data_folder_is_its_own(tmp_path: Path) -> None:
    outer = create_workspace(tmp_path / "outer")
    inner = create_workspace(outer / "data" / "mine")
    assert enclosing_workspace(inner) == inner.resolve()


def test_a_workspace_may_be_named_like_a_part(tmp_path: Path) -> None:
    root = create_workspace(tmp_path / "Documents" / "data")
    assert enclosing_workspace(root) == root.resolve()


def test_no_workspace_and_nothing_written(tmp_path: Path) -> None:
    folder = tmp_path / "Downloads"
    (folder / "configs").mkdir(parents=True)  # one mark is not enough
    assert enclosing_workspace(folder) is None
    assert sorted(p.name for p in folder.iterdir()) == ["configs"]
