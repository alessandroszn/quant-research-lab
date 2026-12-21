"""How the settings page writes values and reads what is typed (design note 22.10a), without Qt.

A config keeps its own types: ``0.26``, ``2026-12-31``, ``true``. On the page the same values
read ``26`` with a percent sign, ``31/12/2026`` and *Yes*. This module goes both ways, and one
rule holds for every function that reads: **text it cannot read stays text**, so the schema's
check names the setting instead of the page guessing a value.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date

from qrlab.experiments.guided import block_names
from qrlab.experiments.schema import Field, FieldKind
from qrlab.experiments.setting_names import choice_name, input_name, is_percent, setting_name
from qrlab_app.display import date_text
from qrlab_app.form import FieldPath, scalar_text
from qrlab_app.guided import parse_percent, percent_text
from qrlab_app.strings import tr, tr_value

__all__ = [
    "number_text",
    "problem_text",
    "read_scalar",
    "schema_path",
    "shown_choices",
    "shown_scalar",
    "unit_text",
    "value_summary",
]

_ITALIAN_DATE = re.compile(r"(\d{1,2})[/.](\d{1,2})[/.](\d{4})")
_UNITS = frozenset({"days", "months", "periods", "years", "basis points", "volatility points"})
"""The units worth writing; *paths*, *steps* and the like only repeat the setting's name."""
_LIST_SHOWN = 4  # items of a list written in a summary


def schema_path(path: FieldPath, spec: Field) -> tuple[str, ...]:
    """Return the schema keys of a config path: without the section, indices and free keys.

    ``spec`` is the section's field; a path's free keys are those of its maps.
    """
    keys: list[str] = []
    current: Field | None = spec
    for step in path[1:]:
        if current is None or isinstance(step, int):
            current = current if current is None or not isinstance(step, int) else current.item
            continue
        if current.kind is FieldKind.MAP:
            current = current.item
            continue
        keys.append(step)
        children = [*current.fields, *(f for v in current.variants.values() for f in v)]
        current = next((f for f in children if f.key == step), None)
    return tuple(keys)


# ------------------------------------------------------------------------------ scalars
def shown_scalar(path: Sequence[str], spec: Field, value: object, language: str) -> str:
    """Return the text a scalar is shown as; what is not of the field's type is shown as it is."""
    if is_percent(path, spec):
        return percent_text(value, language)
    if spec.kind is FieldKind.DATE and type(value) is date:
        return date_text(value, language)
    return number_text(value, language) if isinstance(value, float) else scalar_text(value)


def number_text(value: object, language: str) -> str:
    """Return a number as it is typed: ``4200`` for ``4200.0``, a decimal comma in Italian."""
    text = scalar_text(value).removesuffix(".0")
    return text.replace(".", ",") if language == "it" and isinstance(value, float) else text


def read_scalar(path: Sequence[str], spec: Field, text: str, language: str) -> str:
    """Return the text the config's own reader takes for what was typed."""
    stripped = text.strip()
    if spec.also and stripped in spec.also:
        return stripped
    if is_percent(path, spec):
        value = parse_percent(text)
        return repr(value) if isinstance(value, float) else text
    if spec.kind is FieldKind.DATE:
        match = _ITALIAN_DATE.fullmatch(stripped)
        if match and language == "it":
            day, month, year = (int(x) for x in match.groups())
            try:
                return date(year, month, day).isoformat()
            except ValueError:
                return text
    decimal = stripped.count(",") == 1 and "." not in stripped
    if spec.kind is FieldKind.NUMBER and language == "it" and decimal:
        return stripped.replace(",", ".")
    return text


def unit_text(
    path: Sequence[str], spec: Field, language: str, currency: str = "", period: str = ""
) -> str:
    """Return the unit written after a box: ``%``, the currency, ``months``; empty for none.

    ``period`` is what a period is here (``months`` or ``years``, from the blocks): a setting in
    periods is then written in it (design note 22.12, B10).
    """
    if is_percent(path, spec):
        return "%"
    if spec.unit == "currency units":
        return currency
    if spec.unit == "periods" and period:
        return tr_value("unit", period, language)
    return tr_value("unit", spec.unit, language) if spec.unit in _UNITS else ""


def shown_choices(path: Sequence[str], spec: Field, language: str) -> list[tuple[str, str]]:
    """Return a choice's values with their names, in order."""
    if spec.kind is FieldKind.BOOLEAN:
        return [("true", tr("form.yes", language)), ("false", tr("form.no", language))]
    blocks = dict(block_names(language))
    names = {c: blocks.get(c) or choice_name(path, c, language) for c in spec.choices}
    return [(c, name[:1].upper() + name[1:]) for c, name in names.items()]


# ------------------------------------------------------------------------------ summaries
def value_summary(path: Sequence[str], spec: Field, value: object, language: str) -> str:
    """Return a setting's value in a few words, for the line of a folded section.

    Empty when there is nothing to say: an absent value, or a table (its fields speak).
    """
    kind = spec.kind
    if value is None or value == "":
        return ""
    if kind in (FieldKind.CHOICE, FieldKind.BOOLEAN):
        shown = dict(shown_choices(path, spec, language))
        return shown.get(scalar_text(value), str(value))
    if kind is FieldKind.VARIANT:
        assert spec.selector is not None  # a variant has one
        option = value.get(spec.selector) if isinstance(value, dict) else None
        return choice_name((*path, spec.selector), str(option), language) if option else ""
    if kind is FieldKind.LIST and isinstance(value, list):
        assert spec.item is not None  # a list has one
        texts = [value_summary(path, spec.item, x, language) for x in value[:_LIST_SHOWN]]
        rest = len(value) - _LIST_SHOWN
        return ", ".join(texts) + (f" +{rest}" if rest > 0 else "")
    if kind in (FieldKind.MAP, FieldKind.RECORDS, FieldKind.MATRIX):
        size = len(value) if isinstance(value, dict | list) else 0
        return "" if not size else str(size)
    if kind is FieldKind.TABLE:
        return ""
    text = shown_scalar(path, spec, value, language)
    unit = unit_text(path, spec, language)
    return f"{text} {unit}".strip()


# ------------------------------------------------------------------------------ problems
_REASONS = (
    (re.compile(r"missing keys \[(?P<keys>.+)\]"), "form.problem.missing"),
    (re.compile(r"an integer is required"), "form.problem.integer"),
    (re.compile(r"a (finite )?number is required"), "form.problem.number"),
    (re.compile(r"true or false is required"), "form.problem.choose"),
    (re.compile(r"one of \[.*\] is required"), "form.problem.choose"),
    (re.compile(r"\w+ must be one of \[.*\]"), "form.problem.choose"),
    (re.compile(r"a date \(YYYY-MM-DD\) is required"), "form.problem.date"),
    (re.compile(r"non-empty text is required"), "form.problem.text"),
    (re.compile(r"(the list )?must not be empty"), "form.problem.empty"),
    (re.compile(r"a value (?P<range>.+) is required, got (?P<got>.+)"), "form.problem.range"),
    (re.compile(r"row \d+ must (be a list of \d+ numbers|hold numbers)"), "form.problem.matrix"),
)
_BOUND = re.compile(r"(>=|<=|>|<) (-?[\d.e+-]+)")


def problem_text(message: str, kind: str, path: FieldPath, section: Field, language: str) -> str:
    """Return the schema's message in plain words, with the setting's name.

    ``path`` is the setting the message is about and ``section`` the field of its section. A
    message this module does not know is returned as it is: it is never hidden.
    """
    keys = schema_path(path, section)
    for pattern, text in _REASONS:
        match = pattern.search(message)
        if match is None:
            continue
        if text == "form.problem.missing":
            missing = [k.strip(" '\"") for k in match.group("keys").split(",")]
            parent = keys[:-1] if keys and keys[-1] in missing else keys
            names = [_name(kind, path, (*parent, k), language) for k in missing]
            return tr(text, language, names=", ".join(names))
        values = match.groupdict()
        if "range" in values:
            return tr(text, language, range=_range(values["range"], keys, section, path, language))
        return tr(text, language)
    return message


def _name(kind: str, path: FieldPath, keys: Sequence[str], language: str) -> str:
    if path[0] == "inputs":
        return input_name(keys[-1], language)
    if path[0] != "parameters":
        keys = (str(path[0]), *keys)
    return setting_name(kind, keys, language)


def _range(text: str, keys: Sequence[str], section: Field, path: FieldPath, language: str) -> str:
    """Write ``>= 0 and <= 1`` as the box is written: in percent where it holds a percentage."""
    spec = _spec_at(section, path)
    percent = spec is not None and is_percent(keys, spec)
    signs = {">=": "\N{GREATER-THAN OR EQUAL TO}", "<=": "\N{LESS-THAN OR EQUAL TO}"}
    parts = []
    for sign, number in _BOUND.findall(text):
        shown = percent_text(float(number), language) + " %" if percent else number
        parts.append(f"{signs.get(sign, sign)} {shown}")
    return ", ".join(parts)


def _spec_at(section: Field, path: FieldPath) -> Field | None:
    """Return the field at a config path under ``section``, or None."""
    current: Field | None = section
    for step in path[1:]:
        if current is None:
            return None
        if isinstance(step, int):
            current = current.item if current.kind is FieldKind.LIST else current
        elif current.kind is FieldKind.MAP:
            current = current.item
        else:
            children = [*current.fields, *(f for v in current.variants.values() for f in v)]
            current = next((f for f in children if f.key == step), None)
    return current
