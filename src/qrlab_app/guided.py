"""Rules of the settings page over a :class:`FormModel`, without Qt (14.6b, R4; 22.10a).

- **Percentages are only how a fraction is typed.** ``26`` is stored as ``0.26``; text that is
  not a number is stored as typed, so the schema check names the key instead of the page
  guessing.
- **Blocks keep their order.** A block ticked is added at the end; a block unticked leaves the
  list and every table that names it, in the same change.
- **Data from the workspace:** :func:`apply_inputs` writes, as the config's input files, the
  workspace's newest stored file of each dataset the blocks need, and nothing else; what is
  missing is reported, not filled.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path

from qrlab.experiments.guided import (
    Question,
    StoredInputs,
    block_names,
    field_at,
    questions,
)
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _economy_files as ef
from qrlab.experiments.kinds import _factor_files as ff
from qrlab.experiments.kinds import factor_premia as fp
from qrlab.experiments.schema import Field, FieldKind
from qrlab_app.form import FieldPath, FormModel, relative_path

__all__ = [
    "BLOCK_INPUTS",
    "add_candidate",
    "apply_inputs",
    "block_names",
    "example_paths",
    "parse_percent",
    "percent_text",
    "question_fields",
    "remove_candidate",
    "remove_entry",
    "set_blocks",
    "set_percent",
    "set_weight",
    "weight_sum",
]

BLOCK_INPUTS = frozenset((*b.INPUTS, *ff.INPUTS, *ef.INPUTS, *fp.INPUTS))
"""The input names of the raw store's datasets (``kf_us``, ``ecb_fx``, ``bis_houses``, …)."""


def question_fields(model: FormModel) -> list[tuple[Question, Field, FieldPath]]:
    """Return the kind's questions with their schema field and their path in the config."""
    schema = model.kind.schema
    assert schema is not None  # the form refuses a kind without one
    return [
        (q, field_at(schema, q.path), ("parameters", *q.path)) for q in questions(model.kind.name)
    ]


# ------------------------------------------------------------------------------ percentages
def percent_text(value: object, language: str) -> str:
    """Return a fraction as the percentage typed for it (``0.26`` -> ``26``); text as it is."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return "" if value is None else str(value)
    if not math.isfinite(value):
        return str(value)
    text = f"{(Decimal(repr(value)) * 100).normalize():f}"  # exact: 0.07 is 7, not 7.000…01
    return text.replace(".", ",") if language == "it" else text


def parse_percent(text: str) -> object:
    """Return the fraction a typed percentage stands for; text that is not a number stays text.

    A comma is read as the decimal mark, as Italian writes it.
    """
    stripped = text.strip().replace(",", ".")
    try:
        return float(Decimal(stripped) / 100)
    except InvalidOperation:
        return text


def set_percent(model: FormModel, path: FieldPath, spec: Field, text: str) -> None:
    """Set a fraction from its typed percentage; blank text removes the key."""
    value = parse_percent(text)
    model.set_text(path, spec, repr(value) if isinstance(value, float) else text)


def set_weight(model: FormModel, path: FieldPath, spec: Field, block: str, text: str) -> None:
    """Set one block's weight (``spec`` is the map's) from its percentage; blank removes it."""
    if not text.strip():
        model.remove((*path, block))
        return
    assert spec.item is not None  # a map of weights has one
    value = parse_percent(text)
    shown = repr(value) if isinstance(value, float) else text
    model.set_text((*path, block), spec.item, shown, entry=True)


def weight_sum(model: FormModel, path: FieldPath) -> float | None:
    """Return the sum of the numeric weights of a map, or None when there are none."""
    weights = model.value(path)
    if not isinstance(weights, dict):
        return None
    numbers = [
        v for v in weights.values() if isinstance(v, int | float) and not isinstance(v, bool)
    ]
    return float(sum(numbers)) if numbers else None


# ------------------------------------------------------------------------------ blocks
def set_blocks(model: FormModel, path: FieldPath, spec: Field, chosen: set[str]) -> None:
    """Make the blocks the ``chosen`` ones: kept in their order, new ones at the end.

    A block that leaves also leaves every table with an entry per block (weights, candidates,
    means, bounds). A correlation matrix over the blocks loses its line and column, and gains a
    blank one, with 1 on the diagonal, for each new block: what is typed stays with its blocks.
    """
    current = model.value(path)
    before = [x for x in current if isinstance(x, str)] if isinstance(current, list) else []
    kept = [x for x in before if x in chosen]
    added = [k for k, _ in block_names("en") if k in chosen and k not in kept]
    assert spec.item is not None  # a list of blocks has one
    model.put(path, [])
    for index, item in enumerate(kept + added):
        model.add_item(path, spec)
        model.set_text((*path, index), spec.item, item, entry=True)
    own = model.value((*path[:-1], "own_series"))
    others = len(own) if isinstance(own, dict) else 0
    lines: list[int | None] = [before.index(x) for x in kept] + [None] * len(added)
    lines += range(len(before), len(before) + others)
    parameters = next(f for f in model.fields if f.key == path[0])
    for where, found in _tables(parameters, model.value(path[:-1]), path[:-1]):
        if found.kind is FieldKind.MAP:
            for block in set(before) - chosen:
                model.remove((*where, block))
        elif len(_list(model.value(where))) == len(before) + others:
            _move_lines(model, where, lines)


def remove_entry(model: FormModel, path: FieldPath, spec: Field) -> None:
    """Remove an item or an entry; an optional list or map (``spec``) left empty goes too.

    An asset (or a series of the user's own) also leaves the correlation matrix it is a line
    of, so that the correlations that stay keep their assets.
    """
    place, count = _line_of(model, path)
    matrix = (*path[:-2], "correlation")
    if path[-2] == "own_series":
        matrix = (*path[:-2], "assumptions", "correlation")
    model.remove(path)
    if place is not None and len(_list(model.value(matrix))) == count:
        _move_lines(model, matrix, [i for i in range(count) if i != place])
    if not spec.required and not model.value(path[:-1]):
        model.remove(path[:-1])


def _line_of(model: FormModel, path: FieldPath) -> tuple[int | None, int]:
    """Return an entry's line in its correlation matrix, or None, and the matrix's size."""
    entries = model.value(path[:-1])
    if path[-2] not in ("assets", "own_series") or not isinstance(entries, dict):
        return None, 0
    blocks = _list(model.value((*path[:-2], "blocks"))) if path[-2] == "own_series" else []
    return len(blocks) + list(entries).index(path[-1]), len(blocks) + len(entries)


def _tables(spec: Field, value: object, path: FieldPath) -> Iterator[tuple[FieldPath, Field]]:
    """Yield the maps and matrices inside a table, with their path."""
    if spec.kind in (FieldKind.MAP, FieldKind.MATRIX):
        yield path, spec
    if not isinstance(value, dict):
        return
    if spec.kind is FieldKind.MAP:
        assert spec.item is not None  # a map has one
        for key, inner in value.items():
            yield from _tables(spec.item, inner, (*path, key))
        return
    fields = spec.fields
    if spec.kind is FieldKind.VARIANT:
        fields = spec.variants.get(str(value.get(str(spec.selector))), ())
    for child in fields:
        if child.key in value:
            yield from _tables(child, value[child.key], (*path, child.key))


def _list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _move_lines(model: FormModel, path: FieldPath, lines: list[int | None]) -> None:
    """Make a matrix the given lines of itself; ``None`` is a new blank line, 1 on the diagonal."""

    def cell(row: int, column: int) -> object:
        r, c = lines[row], lines[column]
        if r is None or c is None:
            return 1 if row == column else ""
        return model.value((*path, r, c))

    size = range(len(lines))
    model.put(path, [[cell(r, c) for c in size] for r in size])


# ------------------------------------------------------------------------------ candidates
def add_candidate(model: FormModel, path: FieldPath, spec: Field, name: str) -> None:
    """Add an empty candidate; the form names a blank or repeated name (``AppError``)."""
    model.add_entry(path, spec, name)


def remove_candidate(model: FormModel, path: FieldPath, name: str) -> None:
    """Remove a candidate and its weights."""
    model.remove((*path, name))


# ------------------------------------------------------------------------------ examples
def example_paths(model: FormModel, example: FormModel | None) -> set[FieldPath]:
    """Return the question paths whose value equals the example's (shown as example values)."""
    if example is None or example.kind.name != model.kind.name:
        return set()
    return {
        where
        for _, _, where in question_fields(model)
        if model.present(where) and model.value(where) == example.value(where)
    }


# ------------------------------------------------------------------------------ the data
def apply_inputs(model: FormModel, stored: StoredInputs, config: Path) -> None:
    """Make the config's block inputs the stored files; other inputs are left as they are."""
    inputs = model.value(("inputs",))
    for name in list(inputs) if isinstance(inputs, Mapping) else []:
        if name in BLOCK_INPUTS:
            model.remove(("inputs", name))
    spec = next(f for f in model.fields if f.key == "inputs")
    specs = {f.key: f for f in spec.fields}
    for name, path in sorted(stored.found.items()):
        model.set_text(("inputs", name), specs[name], relative_path(path, config))
