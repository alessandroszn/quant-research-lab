"""Copy a chosen file into a portfolio's folder without ever overwriting another (20.6, 22.20)."""

from __future__ import annotations

import hashlib
from pathlib import Path

__all__ = ["store_copy"]


def store_copy(folder: Path, name: str, content: bytes) -> Path:
    """Write ``content`` as ``name``, or beside it when that name holds something else."""
    path = folder / name
    if path.is_file() and path.read_bytes() != content:
        digest = hashlib.sha256(content).hexdigest()[:8]
        path = folder / f"{Path(name).stem}-{digest}{Path(name).suffix}"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path
