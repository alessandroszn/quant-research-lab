"""Which workspace a project file belongs to, for a double click (design note 14.6c).

The cases are folder trees made by hand: a project counts as a workspace's only when it sits
directly in a ``lab/`` folder whose parent holds ``configs/`` and ``results/``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments.lab_projects import lab_workspace


def _workspace(root: Path, *, folders: tuple[str, ...] = ("configs", "results")) -> Path:
    for name in folders:
        (root / name).mkdir(parents=True)
    return root


def _project(folder: Path, name: str = "plan.qrlab") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("not even TOML: the file is not read\n", encoding="utf-8")
    return path


def test_a_project_in_a_workspaces_lab_folder(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws")
    assert lab_workspace(_project(root / "lab")) == root.resolve()


def test_a_relative_path_is_resolved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _workspace(tmp_path / "ws")
    _project(root / "lab")
    monkeypatch.chdir(root / "configs")
    assert lab_workspace(Path("..") / "lab" / "plan.qrlab") == root.resolve()


def test_an_older_workspace_without_portfolios_still_counts(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws")  # configs and results only, no data/ or portfolios/
    assert not (root / "portfolios").exists()
    assert lab_workspace(_project(root / "lab")) == root.resolve()


@pytest.mark.parametrize("missing", ["configs", "results"])
def test_a_lab_folder_whose_parent_is_not_a_workspace(tmp_path: Path, missing: str) -> None:
    kept = tuple(name for name in ("configs", "results") if name != missing)
    root = _workspace(tmp_path / "ws", folders=kept)
    assert lab_workspace(_project(root / "lab")) is None


def test_a_project_anywhere_else(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws")
    assert lab_workspace(_project(tmp_path / "Downloads")) is None
    assert lab_workspace(_project(root / "lab" / "old")) is None  # only directly in lab/
    assert lab_workspace(_project(root)) is None  # the workspace itself is not lab/


def test_a_lab_folder_named_with_capitals(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws")
    found = lab_workspace(_project(root / "Lab"))
    # Windows folder names ignore case, so Lab/ is the workspace's lab/ there; elsewhere not.
    assert found == (root.resolve() if os.name == "nt" else None)


def test_what_is_not_a_project_file_is_refused(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws")
    with pytest.raises(ValidationError, match=r"^plan\.toml: a project file ends in \.qrlab$"):
        lab_workspace(_project(root / "lab", "plan.toml"))
    with pytest.raises(ValidationError, match="no such project file"):
        lab_workspace(root / "lab" / "missing.qrlab")
    (root / "lab" / "folder.qrlab").mkdir()
    with pytest.raises(ValidationError, match="no such project file"):
        lab_workspace(root / "lab" / "folder.qrlab")
