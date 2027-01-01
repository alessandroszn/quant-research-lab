"""Guided inputs: each kind's questions and its data from the raw store (14.6b, step R4)."""

from __future__ import annotations

import hashlib
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from qrlab.core.errors import ValidationError
from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments.guided import (
    BLOCK_KINDS,
    GUIDED,
    Control,
    StoredInputs,
    field_at,
    questions,
    stored_inputs,
)
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.schema import Field, FieldKind

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
BLOCK_FILES = ROOT / "examples" / "data" / "blocks"
STUDIES = {k for k in KINDS if k.startswith("study_")}


def _schema(kind: str) -> object:
    schema = KINDS[kind].schema
    assert schema is not None
    return schema


# ---------------------------------------------------------------------------- the questions
def test_every_kind_but_the_studies_has_questions() -> None:
    # the settings page took the short form's place before the backtest lab came (22.10a, 22.10b)
    assert set(GUIDED) == set(KINDS) - STUDIES - {"backtest_lab", "options_lab"}
    assert questions("study_factor_zoo") == ()
    assert questions("future_lab") == GUIDED["future_lab"]


@pytest.mark.parametrize("kind", sorted(GUIDED))
def test_each_question_points_at_a_field_it_can_ask(kind: str) -> None:
    paths = [q.path for q in GUIDED[kind]]
    assert len(paths) == len(set(paths)), "a key is asked twice"
    for question in GUIDED[kind]:
        spec = field_at(_schema(kind), question.path)  # type: ignore[arg-type]
        assert question.en.strip(), question.path
        assert question.it.strip(), question.path
        assert bool(question.help_en) == bool(question.help_it), question.path
        assert _fits(question.control, spec), (kind, question.path, spec.kind)


def _fits(control: Control, spec: Field) -> bool:
    """Whether a field holds what its control edits."""
    item = spec.item
    if control is Control.PERCENT:
        return spec.kind is FieldKind.NUMBER
    if control is Control.BLOCKS:
        return spec.kind is FieldKind.LIST and item is not None and item.kind is FieldKind.CHOICE
    if control is Control.WEIGHTS:
        return spec.kind is FieldKind.MAP and item is not None and item.kind is FieldKind.NUMBER
    if control is Control.CANDIDATES:
        inner = None if item is None else item.item
        return (
            spec.kind is FieldKind.MAP
            and item is not None
            and item.kind is FieldKind.MAP
            and inner is not None
            and inner.kind is FieldKind.NUMBER
        )
    return True


def _examples() -> list[tuple[str, dict[str, object]]]:
    out = []
    for path in sorted(CONFIGS.glob("example_*.toml")):
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        out.append((path.name, config))
    return out


@pytest.mark.parametrize(("name", "config"), _examples(), ids=[n for n, _ in _examples()])
def test_the_examples_answer_every_required_question(name: str, config: dict[str, object]) -> None:
    experiment = config["experiment"]
    assert isinstance(experiment, dict)
    kind = str(experiment["kind"])
    parameters = config["parameters"]
    for question in questions(kind):
        node: object = parameters
        required = True
        fields = _schema(kind).parameters  # type: ignore[attr-defined]
        for step in question.path:
            spec = next(f for f in fields if f.key == step)
            required = required and spec.required
            fields = spec.fields
            node = node.get(step) if isinstance(node, dict) else None
        if required:
            assert node is not None, (name, question.path)


def test_labels_and_help_by_language() -> None:
    first = GUIDED["history_lab"][1]
    assert first.text("it") == "Pesi"
    assert first.text("en") == "Weights"
    assert first.help("it").startswith("La quota di ogni mattone")
    assert GUIDED["history_lab"][4].help("en") == ""  # the label says enough


def test_field_at_refuses_what_it_cannot_reach() -> None:
    schema = _schema("future_lab")
    assert field_at(schema, ("plan", "horizon_years")).kind is FieldKind.INTEGER  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match=r"no field plan.nothing"):
        field_at(schema, ("plan", "nothing"))  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match=r"no field candidates.balanced"):
        field_at(schema, ("candidates", "balanced"))  # type: ignore[arg-type]


# -------------------------------------------------------------------------------- the data
WHEN = datetime(2026, 11, 18, 12, tzinfo=UTC)
FILES = {
    "Developed_3_Factors": "Developed_3_Factors_CSV.zip",
    "eurofxref-hist": "eurofxref-hist.zip",
    "hicp_euro_area": "hicp_euro_area.csv",
    "yc_aaa_spot_9y": "yc_aaa_spot_9y.csv",
    "yc_aaa_spot_10y": "yc_aaa_spot_10y.csv",
}


def _store(root: Path, *, skip: str = "") -> RawStore:
    store = RawStore(root)
    for dataset, name in FILES.items():
        if dataset == skip:
            continue
        content = (BLOCK_FILES / name).read_bytes()
        store.put(
            content,
            Provenance(
                source=b.source_of(dataset),
                dataset=dataset,
                url=f"file:{dataset}",
                retrieved_at=WHEN,
                sha256=hashlib.sha256(content).hexdigest(),
                size_bytes=len(content),
                terms="synthetic example data",
            ),
        )
    return store


BLOCKS = {"blocks": ["developed_equity", "euro_gov_10y"], "currency": "EUR"}


def test_the_files_a_block_analysis_reads(tmp_path: Path) -> None:
    store = _store(tmp_path)
    # Developed equity is in USD (Ken French), so EUR needs the ECB's FX rates too; the
    # 10-year bond index is built from the 10-year and 9-year yields.
    nominal = stored_inputs("history_lab", BLOCKS | {"real": False}, store)
    assert sorted(nominal.found) == ["ecb_fx", "kf_developed", "yc_10y", "yc_9y"]
    assert nominal.missing == ()
    assert nominal.found["kf_developed"] == store.latest("ken_french", "Developed_3_Factors").path
    real = stored_inputs("history_lab", BLOCKS | {"real": True}, store)
    assert sorted(real.found) == ["ecb_fx", "hicp", "kf_developed", "yc_10y", "yc_9y"]
    # The future lab always reads the HICP, whatever `real` says, unless it is typed in.
    future = stored_inputs("future_lab", BLOCKS, store)
    assert "hicp" in future.found
    typed = stored_inputs("future_lab", BLOCKS | {"assumptions": {"method": "typed"}}, store)
    assert typed == StoredInputs()


def test_what_is_missing_and_what_cannot_be_told(tmp_path: Path) -> None:
    store = _store(tmp_path, skip="eurofxref-hist")
    result = stored_inputs("asset_history", BLOCKS | {"real": False}, store)
    assert result.missing == ("eurofxref-hist",)
    assert "ecb_fx" not in result.found
    assert stored_inputs("shock_lab", BLOCKS, store) == StoredInputs()  # reads no files
    # ... unless it has a history window (16.5): then the blocks' files, in nominal terms.
    history = {"history": {"window_start": "2015-01-01", "window_end": "2021-12-31"}}
    window = stored_inputs("shock_lab", {**BLOCKS, **history}, store)
    assert sorted(window.found) == ["kf_developed", "yc_10y", "yc_9y"]
    assert window.missing == ("eurofxref-hist",)
    assert stored_inputs("risk_report", {}, store) == StoredInputs()
    unknown = stored_inputs("asset_history", {"blocks": ["nope"], "currency": "EUR"}, store)
    assert "nope" in unknown.problem
    assert stored_inputs("asset_history", {"blocks": "x", "currency": "EUR"}, store).problem
    assert stored_inputs("asset_history", {"blocks": ["euro_cash"]}, store).problem


def test_the_files_of_hedges_and_swaps(tmp_path: Path) -> None:
    """A hedge reads its two cash blocks; a swap its curve's files (design note 22.8)."""
    store = _store(tmp_path)
    hedging = {"hedging": {"blocks": ["developed_equity"], "ratio": 1.0, "cost": 0.0}}
    hedged = stored_inputs("history_lab", {**BLOCKS, "real": False, **hedging}, store)
    # developed_equity is in USD: the forward needs euro cash (EONIA, then ESTR) and US cash
    # (Ken French's risk-free rate), which this store does not hold.
    assert sorted(hedged.found) == ["ecb_fx", "kf_developed", "yc_10y", "yc_9y"]
    assert sorted(hedged.missing) == ["F-F_Research_Data_Factors", "eonia", "estr"]
    # A shock lab hedges without cash: nothing more to read.
    assert stored_inputs("shock_lab", {**BLOCKS, **hedging}, store) == StoredInputs()
    swap = {"name": "s", "curve": "euro_aaa", "maturity": 10, "side": "payer", "notional": 1.0}
    swaps = stored_inputs("shock_lab", BLOCKS | {"swaps": [swap]}, store)
    assert sorted(swaps.found) == ["yc_10y", "yc_9y"]  # the example store has these two
    assert len(swaps.missing) == 28
    assert "yc_aaa_spot_30y" in swaps.missing
    eiopa = {**swap, "curve": "eiopa_euro", "as_of": date(2026, 10, 31)}
    both = stored_inputs("shock_lab", BLOCKS | {"swaps": [eiopa]}, store)
    assert "EIOPA_RFR_20261031" in both.missing  # and the ECB's curve, for curve_check
    assert len(both.missing) == 29
    no_day = stored_inputs("shock_lab", BLOCKS | {"swaps": [{**eiopa, "as_of": None}]}, store)
    assert no_day == StoredInputs()  # the kind says what is wrong


def test_block_kinds_are_the_kinds_with_block_inputs() -> None:
    with_inputs = {k for k, kind in KINDS.items() if set(b.INPUTS) <= set(kind.optional_inputs)}
    assert with_inputs | {"factor_premia"} == BLOCK_KINDS  # it reads its own files (22.22)


def test_the_explain_lab_reads_its_factors_too(tmp_path: Path) -> None:
    store = _store(tmp_path)
    typed: dict[str, object] = {
        **BLOCKS,
        "candidates": {"a": {"developed_equity": 1.0}},
        "risk_free": "euro_cash",
        "factors": {"region": "developed", "shares": ["market", "momentum"]},
    }
    asked = stored_inputs("explain_lab", typed, store)
    names = {*asked.found, *asked.missing}
    assert {"kf_developed", "ecb_fx", "yc_10y", "yc_9y"} <= set(asked.found)
    assert {"factors_developed", "Developed_5_Factors"} & names
    assert {"momentum_developed", "Developed_Mom_Factor"} & names
    assert {"eonia", "estr"} <= names  # cash, which is not among the chosen blocks
    alone = stored_inputs("explain_lab", {**typed, "factors": {}, "risk_free": "euro_cash"}, store)
    assert not {"factors_developed", "Developed_5_Factors"} & {*alone.found, *alone.missing}


@pytest.mark.parametrize(
    "typed",
    [
        {"factors": {"region": "developed", "shares": ["market"], "blocks": ["nonsense"]}},
        {"factors": {"region": "developed", "shares": ["market"], "blocks": [""]}},
        {"risk_free": "nonsense"},
    ],
)
def test_an_unknown_factor_or_cash_block_is_said(tmp_path: Path, typed: dict[str, object]) -> None:
    settings = {**BLOCKS, "candidates": {}, "risk_free": "euro_cash", **typed}
    result = stored_inputs("explain_lab", settings, _store(tmp_path))
    assert "unknown building block" in result.problem
    assert result.found == {}
