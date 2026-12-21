"""What keeps the app quick (design note 22.13): light start, one reading, pages when needed."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app_helpers import FakeUser, make_window, make_workspace
from qrlab.data import store as raw_store
from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab_app.main_window import ANALYSIS_SCREENS, MainWindow
from qrlab_app.pages import LazyPages, workspace_stamp
from qrlab_app.start_window import start_window
from qrlab_app.theme import ICON


def _modules_after(statement: str) -> set[str]:
    code = f"import sys\n{statement}\nprint(' '.join(sys.modules))"
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    return set(done.stdout.split())


def test_the_start_window_comes_before_the_slow_imports() -> None:
    loaded = _modules_after("import qrlab_app.app")
    assert not {"numpy", "pandas", "scipy", "matplotlib"} & loaded


def test_the_window_opens_without_the_slowest_libraries() -> None:
    loaded = _modules_after("import qrlab.experiments.kinds, qrlab_app.main_window")
    assert "pandas" in loaded  # the check reads the right process
    assert not {"scipy.stats", "statsmodels.api", "openpyxl", "matplotlib"} & loaded


def test_the_start_window_says_the_name(qapp: QApplication) -> None:
    window = start_window(qapp, ICON, "it")
    assert window.accessibleName() == "Apertura in corso…"
    assert not window.pixmap().isNull()


# ------------------------------------------------------------------------- the raw store
def _put(store: RawStore, content: bytes, day: int, dataset: str = "prices") -> None:
    store.put(
        content,
        Provenance(
            source="user",
            dataset=dataset,
            url="file:prices.csv",
            retrieved_at=datetime(2026, 11, day, tzinfo=UTC),
            sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
            terms="invented",
        ),
    )


def test_a_provenance_file_is_read_once(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    _put(store, b"one", 1)
    store.vintages("user", "prices")
    before = raw_store._provenance.cache_info().misses
    first = store.vintages("user", "prices")
    assert raw_store._provenance.cache_info().misses == before
    _put(store, b"two", 2)  # a new vintage is seen at once
    assert [v.provenance.size_bytes for v in store.vintages("user", "prices")] == [3, 3]
    assert first[0] == store.vintages("user", "prices")[0]


def test_a_changed_provenance_file_is_read_again(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    _put(store, b"one", 1)
    stored = store.latest("user", "prices")
    sidecar = stored.path.with_name(stored.path.name + ".provenance.json")
    text = sidecar.read_text(encoding="utf-8").replace("invented", "other terms")
    sidecar.chmod(0o666)
    sidecar.write_text(text, encoding="utf-8")
    assert store.latest("user", "prices").provenance.terms == "other terms"


# ---------------------------------------------------------------------------- the pages
def test_lazy_pages_build_each_page_once() -> None:
    built: list[int] = []

    def build(position: int) -> str:
        built.append(position)
        return f"page {position}"

    pages = LazyPages(3, build)
    assert len(pages) == 3
    assert list(pages.built()) == []
    assert pages[1] == "page 1" == pages[1]
    assert pages[-1] == "page 2"
    assert built == [1, 2]
    assert list(pages.built()) == ["page 1", "page 2"]
    assert pages[0:2] == ["page 0", "page 1"]
    with pytest.raises(IndexError):
        pages[3]


def test_the_stamp_follows_configs_projects_runs_and_data(tmp_path: Path) -> None:
    root = make_workspace(tmp_path)
    seen = [workspace_stamp(root)]
    assert workspace_stamp(root) == seen[0]
    for name in ("configs/new.toml", "lab/plan.qrlab", "results/lab/plan/history/record.json"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
        seen.append(workspace_stamp(root))
    _put(RawStore(root / "data"), b"new", 3, dataset="another")
    seen.append(workspace_stamp(root))
    (root / "results/lab/plan/comparison.csv").write_text("x", encoding="utf-8")
    assert workspace_stamp(root) == seen[-1]  # what the app itself writes from the others
    assert len(set(seen)) == 5
    assert workspace_stamp(tmp_path / "nowhere") == (str(tmp_path / "nowhere"),)


def test_opening_builds_no_analysis_page_and_a_visit_builds_one(
    qapp: QApplication, tmp_path: Path
) -> None:
    window: MainWindow = make_window(FakeUser(make_workspace(tmp_path)))
    window.home.open_button.click()
    assert list(window.analysis.built()) == []
    key = ANALYSIS_SCREENS[2][0]
    window.go_to_key(key)
    (page,) = window.analysis.built()
    assert window.stack.currentWidget() is page
    assert window.stack.indexOf(page) == window.page_keys.index(key)
    window.close()


def test_a_page_is_read_again_only_after_a_change(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_workspace(tmp_path)
    window: MainWindow = make_window(FakeUser(root))
    window.home.open_button.click()
    reads: list[int] = []
    refresh = window.data.refresh

    def counted() -> None:
        reads.append(1)
        refresh()

    monkeypatch.setattr(window.data, "refresh", counted)
    window.go_to_key("nav.data")
    window.go_to_key("nav.home")
    window.go_to_key("nav.data")
    assert len(reads) == 1  # nothing changed in between
    _put(RawStore(root / "data"), b"new", 3, dataset="another")
    window.go_to_key("nav.home")
    window.go_to_key("nav.data")
    assert len(reads) == 2
    window.close()
