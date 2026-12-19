"""The guided form's state, without Qt (14.6b, step R4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from qrlab.experiments.guided import StoredInputs, block_names, field_at
from qrlab.experiments.kinds import KINDS
from qrlab_app.form import FieldPath, FormModel
from qrlab_app.guided import (
    BLOCK_INPUTS,
    add_candidate,
    apply_inputs,
    example_paths,
    parse_percent,
    percent_text,
    question_fields,
    remove_candidate,
    remove_entry,
    set_blocks,
    set_percent,
    set_weight,
    weight_sum,
)
from qrlab_app.viewmodels import AppError

ROOT = Path(__file__).parents[3]


def _example(name: str) -> FormModel:
    path = ROOT / "configs" / "experiments" / name
    return FormModel.from_text(path.read_text(encoding="utf-8"), KINDS)


def _spec(model: FormModel, *path: str):  # type: ignore[no-untyped-def]
    schema = model.kind.schema
    assert schema is not None
    return field_at(schema, path)


# ------------------------------------------------------------------------------ percentages
@pytest.mark.parametrize(
    ("value", "en", "it"),
    [(0.26, "26", "26"), (0.002, "0.2", "0,2"), (1, "100", "100"), (None, "", ""),
     ("ter", "ter", "ter"), (True, "True", "True")],
)  # fmt: skip
def test_percent_text(value: object, en: str, it: str) -> None:
    assert percent_text(value, "en") == en
    assert percent_text(value, "it") == it


def test_parse_percent() -> None:
    assert parse_percent("26") == pytest.approx(0.26)
    assert parse_percent(" 0,2 ") == pytest.approx(0.002)  # a comma is the decimal mark
    assert parse_percent("abc") == "abc"  # kept as typed, so the check names the key


def test_set_percent_writes_the_fraction() -> None:
    model = _example("example_future_lab.toml")
    path = ("parameters", "plan", "capital_gains_tax")
    spec = _spec(model, "plan", "capital_gains_tax")
    set_percent(model, path, spec, "12,5")
    assert model.value(path) == pytest.approx(0.125)
    set_percent(model, path, spec, "lots")
    assert model.value(path) == "lots"
    assert model.check() is not None  # named by the schema check
    set_percent(model, path, spec, "")
    assert not model.present(path)


# ------------------------------------------------------------------------------ weights
def test_weights_by_percent_and_their_sum() -> None:
    model = _example("example_history_lab_plan.toml")
    path = ("parameters", "weights")
    spec = _spec(model, "weights")
    assert weight_sum(model, path) == pytest.approx(1.0)
    set_weight(model, path, spec, "jst_equity_ita", "40")
    assert model.value((*path, "jst_equity_ita")) == pytest.approx(0.4)
    assert weight_sum(model, path) == pytest.approx(0.9)
    set_weight(model, path, spec, "jst_bills_ita", "")
    assert not model.present((*path, "jst_bills_ita"))
    set_weight(model, path, spec, "jst_bonds_ita", "x")
    assert model.value((*path, "jst_bonds_ita")) == "x"
    assert weight_sum(model, path) == pytest.approx(0.4)  # text is not counted
    model.remove(path)
    assert weight_sum(model, path) is None


# ------------------------------------------------------------------------------ blocks
def test_block_names_in_catalogue_order() -> None:
    names = dict(block_names("it"))
    assert names["developed_equity"] == "Azioni dei mercati sviluppati"
    assert dict(block_names("en"))["euro_cash"] == "Euro cash"
    assert next(iter(names)) == "us_equity"


def test_blocks_keep_their_order_and_take_their_weights_with_them() -> None:
    model = _example("example_future_lab.toml")
    path = ("parameters", "blocks")
    spec = _spec(model, "blocks")
    assert model.value(path) == ["developed_equity", "euro_gov_10y", "euro_cash"]
    set_blocks(model, path, spec, {"euro_cash", "developed_equity", "us_equity"})
    assert model.value(path) == ["developed_equity", "euro_cash", "us_equity"]  # new at the end
    candidates = model.value(("parameters", "candidates"))
    assert isinstance(candidates, dict)
    assert all("euro_gov_10y" not in weights for weights in candidates.values())
    history = _example("example_history_lab_plan.toml")
    set_blocks(history, path, _spec(history, "blocks"), {"jst_equity_ita"})
    assert history.value(("parameters", "weights")) == {"jst_equity_ita": 0.5}


# ------------------------------------------------------------------------------ candidates
def test_candidates_are_added_and_removed() -> None:
    model = _example("example_shock_lab.toml")
    path = ("parameters", "candidates")
    spec = _spec(model, "candidates")
    add_candidate(model, path, spec, "mine")
    assert model.value((*path, "mine")) == {}
    with pytest.raises(AppError):
        add_candidate(model, path, spec, "mine")  # already there
    assert spec.item is not None
    set_weight(model, (*path, "mine"), spec.item, "developed_equity", "100")
    assert weight_sum(model, (*path, "mine")) == pytest.approx(1.0)
    remove_candidate(model, path, "mine")
    assert not model.present((*path, "mine"))


# ------------------------------------------------------------------------------ examples
def test_example_values_are_the_unchanged_ones() -> None:
    model = _example("example_future_lab.toml")
    example = _example("example_future_lab.toml")
    every = {where for _, _, where in question_fields(model) if model.present(where)}
    assert example_paths(model, example) == every
    spec = _spec(model, "paths")
    model.set_text(("parameters", "paths"), spec, "100")
    assert ("parameters", "paths") not in example_paths(model, example)
    assert example_paths(model, None) == set()
    assert example_paths(model, _example("example_shock_lab.toml")) == set()  # another kind


# ------------------------------------------------------------------------------ the data
def test_apply_inputs_sets_the_block_files_and_keeps_the_others(tmp_path: Path) -> None:
    model = _example("example_asset_history_own.toml")
    own = model.value(("inputs", "own_series"))
    assert own is not None
    config = tmp_path / "configs" / "a.toml"
    stored = StoredInputs({"hicp": tmp_path / "data" / "ecb" / "hicp" / "x.csv"})
    apply_inputs(model, stored, config)
    inputs = model.value(("inputs",))
    assert isinstance(inputs, dict)
    assert inputs["hicp"] == "../data/ecb/hicp/x.csv"
    assert inputs["own_series"] == own  # not a block input: left as it is
    assert not (set(inputs) - {"hicp"}) & BLOCK_INPUTS  # the old block files are gone


def test_a_correlation_matrix_follows_its_blocks() -> None:
    """Out of A, B, C the block B leaves and D arrives: A and C keep their correlation."""
    model = _example("example_future_lab_typed.toml")
    path: FieldPath = ("parameters", "blocks")
    matrix: FieldPath = ("parameters", "assumptions", "correlation")
    blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]
    model.put(path, blocks)
    model.put(matrix, [[1, 0.1, 0.2], [0.1, 1, 0.3], [0.2, 0.3, 1]])
    set_blocks(model, path, _spec(model, "blocks"), {"developed_equity", "euro_cash", "us_equity"})
    assert model.value(path) == ["developed_equity", "euro_cash", "us_equity"]
    assert model.value(matrix) == [[1, 0.2, ""], [0.2, 1, ""], ["", "", 1]]
    means = model.value(("parameters", "assumptions", "means"))
    assert isinstance(means, dict)
    assert "euro_gov_10y" not in means


def test_a_correlation_matrix_follows_its_assets() -> None:
    model = _example("example_projection.toml")
    table = {"mean": 0.0, "volatility": 0.1, "weight": 0.5}
    model.put(("parameters", "assets"), {"a": table, "b": table, "c": table})
    model.put(("parameters", "correlation"), [[1, 0.1, 0.2], [0.1, 1, 0.3], [0.2, 0.3, 1]])
    remove_entry(model, ("parameters", "assets", "b"), _spec(model, "assets"))
    assert model.value(("parameters", "correlation")) == [[1, 0.2], [0.2, 1]]
