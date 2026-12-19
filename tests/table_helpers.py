"""Reading a table's headers in the app tests, without a reference to Qt's own items."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidget


def column_headers(table: QTableWidget) -> list[str]:
    """Return the text above every column."""
    model, across = table.model(), Qt.Orientation.Horizontal
    return [str(model.headerData(c, across)) for c in range(table.columnCount())]


def row_headers(table: QTableWidget) -> list[str]:
    """Return the text beside every row."""
    model, down = table.model(), Qt.Orientation.Vertical
    return [str(model.headerData(r, down)) for r in range(table.rowCount())]
