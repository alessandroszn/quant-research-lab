"""Write and check a release's ``SHA256SUMS.txt`` (design note 18.2).

Usage::

    python packaging/checksums.py write OUT FILE...
    python packaging/checksums.py check SUMS

``write`` lists each file by its base name, in the format of GNU ``sha256sum``: the lowercase
hash, two spaces, the name; sorted by name, LF line endings, a final newline. ``check`` reads
that format (LF or CRLF, either case, text or binary mode) and hashes each file named, looked
up next to the sums file. Standard library only, so a bare ``python3`` can run it.
"""

from __future__ import annotations

import hashlib
import re
import sys
from collections.abc import Sequence
from pathlib import Path

__all__ = ["check", "check_name", "main", "sha256", "write"]

_LINE = re.compile(r"(?P<hash>[0-9a-fA-F]{64}) (?P<mode>[ *])(?P<name>.+)")
_BLOCK = 1 << 20
_USAGE = "usage: checksums.py write OUT FILE... | checksums.py check SUMS"


def check_name(name: str) -> None:
    """Refuse a name ``sha256sum`` would escape, read as a mode flag, or resolve elsewhere.

    Raises
    ------
    ValueError
        If the name is empty or holds a newline, carriage return, slash or backslash, or
        starts with ``*``.
    """
    if not name or any(c in name for c in "\n\r/\\") or name.startswith("*"):
        raise ValueError(f"the name {name!r} cannot be listed in a sums file")


def sha256(path: Path) -> str:
    """Return the lowercase hex SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def write(files: Sequence[Path], out: Path) -> None:
    """Write ``out`` with one line per file; nothing is written if any file is refused.

    Raises
    ------
    ValueError
        If there are no files, a name cannot be listed, two files share a base name, ``out``
        is among the files, or a path is not a file.
    """
    if not files:
        raise ValueError("no files to list")
    for path in files:
        check_name(path.name)
    names = [path.name for path in files]
    for name in sorted(set(names)):
        if names.count(name) > 1:
            raise ValueError(f"two files named {name!r}")
    if any(path.resolve() == out.resolve() for path in files):
        raise ValueError(f"the sums file lists itself: {out}")
    for path in files:
        if not path.is_file():
            raise ValueError(f"not a file: {path}")
    lines = [f"{sha256(path)}  {path.name}\n" for path in sorted(files, key=lambda p: p.name)]
    out.write_bytes("".join(lines).encode("ascii"))


def _parse(sums: Path) -> list[tuple[str, str]]:
    text = sums.read_bytes().decode("utf-8")
    entries: list[tuple[str, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = _LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"{sums.name}, line {number}: not 'HASH  NAME': {line!r}")
        name = match["name"]
        try:
            check_name(name)
        except ValueError as exc:
            raise ValueError(f"{sums.name}, line {number}: {exc}") from None
        if any(name == seen for _, seen in entries):
            raise ValueError(f"{sums.name}, line {number}: {name!r} is listed twice")
        entries.append((match["hash"].lower(), name))
    if not entries:
        raise ValueError(f"{sums.name}: no lines")
    return entries


def _verdicts(sums: Path) -> list[tuple[str, str]]:
    """Return each listed name with ``OK``, ``missing`` or ``hash differs``, in order."""
    out = []
    for expected, name in _parse(sums):
        path = sums.parent / name
        if not path.is_file():
            out.append((name, "missing"))
        elif sha256(path) != expected:
            out.append((name, "hash differs"))
        else:
            out.append((name, "OK"))
    return out


def check(sums: Path) -> list[str]:
    """Return the failures, as ``NAME: missing`` or ``NAME: hash differs``; empty if all match.

    Raises
    ------
    ValueError
        If the sums file is empty or a line is malformed, names a path or repeats a name.
    """
    return [f"{name}: {verdict}" for name, verdict in _verdicts(sums) if verdict != "OK"]


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``write`` or ``check``; 1 on a refusal or a failed check, 2 on bad usage."""
    args = list(sys.argv[1:] if argv is None else argv)
    command = args[0] if args else ""
    if not ((command == "write" and len(args) >= 2) or (command == "check" and len(args) == 2)):
        print(_USAGE, file=sys.stderr)
        return 2
    try:
        if command == "write":
            out, files = Path(args[1]), [Path(a) for a in args[2:]]
            write(files, out)
            print(f"wrote {out} ({len(files)} files)")
            return 0
        failed = 0
        for name, verdict in _verdicts(Path(args[1])):
            if verdict == "OK":
                print(f"{name}: OK")
            else:
                print(f"checksums: {name}: {verdict}", file=sys.stderr)
                failed += 1
    except ValueError as exc:
        print(f"checksums: {exc}", file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover - run as a script by the workflows
    raise SystemExit(main())
