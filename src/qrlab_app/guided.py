"""The guided form's state: the kind's questions over a :class:`FormModel` (14.6b, step R4).

The questions are declared by the library (:mod:`qrlab.experiments.guided`); this module only
reads and writes the config through :class:`FormModel`, so the guided form, the full form and
the TOML tab always edit the same text. Rules:

- **Percentages are only how a fraction is typed.** ``26`` is stored as ``0.26``; text that is
  not a number is stored as typed, so the schema check names the key instead of the form
  guessing.
- **Blocks keep their order.** A block ticked is added at the end; a block unticked leaves the
  list, and its weights leave the weights and every candidate, in the same change.
- **Example values are marked, never assumed.** A value equal to the one in the workspace's
  example of the same kind is shown as an example value until it is changed.
- **Data from the workspace:** :func:`apply_inputs` writes, as the config's input files, the
  workspace's newest stored file of each dataset the blocks need, and nothing else; what is
  missing is reported, not filled.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from qrlab.experiments.guided import (
    Control,
    Question,
    StoredInputs,
    block_names,
    field_at,
    questions,
)
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.schema import Field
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
    "set_blocks",
    "set_percent",
    "set_weight",
    "weight_sum",
]

BLOCK_INPUTS = frozenset(b.INPUTS)
"""The input names of the building blocks' datasets (``kf_us``, ``ecb_fx``, …)."""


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
    text = f"{value * 100:.10g}"
    return text.replace(".", ",") if language == "it" else text


def parse_percent(text: str) -> object:
    """Return the fraction a typed percentage stands for; text that is not a number stays text.

    A comma is read as the decimal mark, as Italian writes it.
    """
    stripped = text.strip().replace(",", ".")
    try:
        number = float(stripped)
    except ValueError:
        return text
    return number / 100.0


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

    A block that leaves also leaves the kind's weights and every candidate.
    """
    current = model.value(path)
    before = [x for x in current if isinstance(x, str)] if isinstance(current, list) else []
    kept = [x for x in before if x in chosen]
    added = [k for k, _ in block_names("en") if k in chosen and k not in kept]
    model.remove(path)
    assert spec.item is not None  # a list of blocks has one
    for index, item in enumerate(kept + added):
        model.add_item(path, spec)
        model.set_text((*path, index), spec.item, item, entry=True)
    gone = set(before) - chosen
    for question, _, where in question_fields(model):
        if question.control is Control.WEIGHTS:
            for block in gone:
                model.remove((*where, block))
        elif question.control is Control.CANDIDATES:
            candidates = model.value(where)
            for name in list(candidates) if isinstance(candidates, dict) else []:
                for block in gone:
                    model.remove((*where, name, block))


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
