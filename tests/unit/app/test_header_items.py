"""A table's header items are never read as objects (fix 2026-12).

Qt makes them itself and ``QTableWidget.clear()`` deletes them without telling PySide, so a
Python reference kept to one still counts as valid. When a new cell gets the same address, the
next ``clear()`` uses freed memory: on Linux the suite died there now and then. The text is
read from the table's model, which hands out no reference.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).parents[3]
FORBIDDEN = ("horizontalHeaderItem(", "verticalHeaderItem(")


def test_no_code_takes_a_header_item() -> None:
    files = [*(ROOT / "src" / "qrlab_app").rglob("*.py"), *(ROOT / "tests").rglob("*.py")]
    assert len(files) > 50  # the two folders were found
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{number}"
        for path in files
        if path != Path(__file__)
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if any(call in line for call in FORBIDDEN)
    ]
    assert not found, "read headerData(...) from the table's model instead: " + ", ".join(found)
