"""Starting values for new analyses (design note 22.10d)."""

from __future__ import annotations

import copy
import tomllib
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.schema import Field, FieldKind, check_parameters
from qrlab.experiments.starting_values import (
    KEYS,
    STARTING_VALUES,
    Change,
    apply_starting_values,
    starting_name,
)

ROOT = Path(__file__).parents[3]
EXAMPLES = sorted((ROOT / "configs" / "experiments").glob("example_*.toml"))
EVERY = {
    "currency": "USD",
    "capital_gains_tax": 0.2,
    "proportional_cost": 0.001,
    "initial_value": 75_000.0,
    "window_start": date(2005, 1, 1),
    "window_end": date(2020, 12, 31),
}
KIND_OF = {
    "currency": (FieldKind.CURRENCY, None),
    "capital_gains_tax": (FieldKind.NUMBER, "fraction"),
    "proportional_cost": (FieldKind.NUMBER, "fraction"),
    "initial_value": (FieldKind.NUMBER, "currency units"),
    "window_start": (FieldKind.DATE, None),
    "window_end": (FieldKind.DATE, None),
}


def _field(fields: tuple[Field, ...], path: tuple[str, ...]) -> Field | None:
    """Return the field at ``path``, looking into tables and every option of a variant."""
    for found in fields:
        if found.key != path[0]:
            continue
        if len(path) == 1:
            return found
        inner = list(found.fields)
        for option in (found.variants or {}).values():
            inner += option
        return _field(tuple(inner), path[1:])
    return None


def _example(kind: str) -> dict[str, Any]:
    for path in EXAMPLES:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        if raw["experiment"]["kind"] == kind:
            return dict(raw["parameters"])
    raise AssertionError(kind)


def test_every_listed_key_is_in_its_kinds_schema_with_the_right_type() -> None:
    assert set(KEYS) == set(STARTING_VALUES) == set(KIND_OF)
    for value, kinds in KEYS.items():
        for kind, paths in kinds.items():
            schema = KINDS[kind].schema
            assert schema is not None
            for path in paths:
                found = _field(schema.parameters, path)
                assert found is not None, (value, kind, path)
                assert (found.kind, found.unit if found.unit else None) == KIND_OF[value], path


def test_only_keys_the_example_has_change_and_the_list_is_exact() -> None:
    parameters = _example("construction_lab")
    before = copy.deepcopy(parameters)
    values = {"currency": "USD", "window_start": date(2016, 1, 1), "capital_gains_tax": 0.26}
    changed, changes = apply_starting_values("construction_lab", parameters, values)
    assert parameters == before  # the input is not changed
    assert changes == (
        Change("currency", ("currency",), "EUR", "USD"),
        Change("window_start", ("window_start",), date(2015, 1, 1), date(2016, 1, 1)),
    )
    assert changed == before | {"currency": "USD", "window_start": date(2016, 1, 1)}
    assert "capital_gains_tax" not in changed  # never added


def test_a_value_equal_to_the_examples_is_no_change() -> None:
    parameters = _example("construction_lab")
    changed, changes = apply_starting_values("construction_lab", parameters, {"currency": "EUR"})
    assert (changed, changes) == (parameters, ())


def test_nested_keys_and_variants() -> None:
    parameters = _example("future_lab")
    changed, changes = apply_starting_values("future_lab", parameters, EVERY)
    paths = {c.path for c in changes}
    assert ("plan", "initial_wealth") in paths
    assert changed["plan"]["initial_wealth"] == 75_000.0
    assert ("assumptions", "window_start") in paths
    assert parameters["plan"]["initial_wealth"] == 50_000


def test_kinds_without_the_key_are_left_alone() -> None:
    parameters = _example("options_lab")
    changed, changes = apply_starting_values("options_lab", parameters, EVERY)
    assert (changed, changes) == (parameters, ())


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_every_example_with_every_starting_value_passes_its_schema(path: Path) -> None:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    kind = raw["experiment"]["kind"]
    schema = KINDS[kind].schema
    assert schema is not None
    changed, _ = apply_starting_values(kind, raw["parameters"], EVERY)
    check_parameters(schema, changed)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"currency": "usd"}, "currency"),
        ({"currency": "EURO"}, "currency"),
        ({"capital_gains_tax": 1.0}, "between 0 and 1"),
        ({"proportional_cost": -0.001}, "between 0 and 1"),
        ({"initial_value": 0.0}, "above zero"),
        ({"window_start": "2005-01-01"}, "a date"),
        ({"window_start": date(2021, 1, 1), "window_end": date(2020, 12, 31)}, "after"),
        ({"colour": "red"}, "unknown starting value"),
    ],
)
def test_wrong_values_are_refused(values: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        apply_starting_values("history_lab", _example("history_lab"), values)


def test_every_starting_value_has_a_name_in_both_languages() -> None:
    for value in STARTING_VALUES:
        en, it = starting_name(value, "en"), starting_name(value, "it")
        assert en != value
        assert it != en
    assert starting_name("proportional_cost", "it") == "Costo per operazione"
