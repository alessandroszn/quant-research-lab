"""Kind ``model_check`` end to end on the examples (design note 14.4)."""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from qrlab.core.errors import ValidationError
from qrlab.data.jst import DATASET, SOURCE, TERMS, parse_jst
from qrlab.data.provenance import Provenance
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
J = "example_model_check_jst.toml"
M = "example_model_check.toml"


def _localise(name: str, tmp: Path, **replace: str) -> Path:
    text = (CONFIGS / name).read_text(encoding="utf-8").replace('"../../', f'"{ROOT.as_posix()}/')
    raw = tomllib.loads(text)
    text = text.replace(
        f'directory = "{raw["output"]["directory"]}"', f'directory = "{(tmp / "out").as_posix()}"'
    )
    for old, new in replace.items():
        assert old in text, old
        text = text.replace(old, new)
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / name
    path.write_text(text, encoding="utf-8")
    return path


def _record(folder: Path) -> dict[str, object]:
    return json.loads((folder / "record.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_the_jst_check(tmp_path: Path) -> None:
    result = run_experiment(_localise(J, tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    record = _record(out)
    for table in ("origins", "coverage", "pit", "scores"):
        assert record["outputs"][f"{table}.csv"]["tag"] == "out_of_sample"  # type: ignore[index]
    origins = pd.read_csv(out / "origins.csv", dtype={"origin": str, "window_first": str,
                                                      "window_last": str})  # fmt: skip
    first = origins.iloc[0]
    # Decided at the end of 1921 on 1901 to 1920; the one-year horizon is 1922.
    assert (first["origin"], first["window_first"], first["window_last"]) == (
        "1921",
        "1901",
        "1920",
    )
    content = (ROOT / "examples" / "data" / "blocks" / "JSTdatasetR6.xlsx").read_bytes()
    provenance = Provenance(
        source=SOURCE, dataset=DATASET, url="file:JSTdatasetR6.xlsx",
        retrieved_at=datetime(2026, 11, 18, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content), terms=TERMS,
    )  # fmt: skip
    data = parse_jst(content, provenance).data.loc["1922-12-31"]
    eq, bonds, bills, inflation = data[
        ["ITA.eq_tr", "ITA.bond_tr", "ITA.bill_rate", "ITA.inflation"]
    ].to_numpy(dtype=float)
    gross = 0.5 * eq + 0.3 * bonds + 0.2 * bills
    assert first["realised"] == pytest.approx(math.log1p(gross) - math.log1p(inflation))
    # Coverage from the origins table; five-year horizons from every year: 5 independent.
    coverage = pd.read_csv(out / "coverage.csv")
    row = coverage[(coverage["method"] == "normal") & (coverage["horizon_years"] == 5)
                   & (coverage["band"] == 90)].iloc[0]  # fmt: skip
    five = origins[(origins["method"] == "normal") & (origins["horizon_years"] == 5)]
    assert row["observed"] == pytest.approx(five["inside_90"].mean())
    assert (row["origins"], row["independent_origins"]) == (25, 5)
    free = five[five["independent"]]
    assert row["p_value"] == pytest.approx(
        stats.binomtest(int(free["inside_90"].sum()), 5, 0.9).pvalue
    )
    assert (coverage["p_holm"] >= coverage["p_value"]).all()
    assert (coverage["tests_in_run"] == 16).all()  # 2 methods x 2 horizons x (3 bands + KS)
    pit = pd.read_csv(out / "pit.csv")
    one = pit[(pit["method"] == "blocks") & (pit["horizon_years"] == 1)].iloc[0]
    blocks = origins[(origins["method"] == "blocks") & (origins["horizon_years"] == 1)]
    assert one[[f"bin_{i}" for i in range(1, 11)]].sum() == len(blocks)
    assert one["ks_p_value"] == pytest.approx(stats.kstest(blocks["pit"], "uniform").pvalue)
    scores = pd.read_csv(out / "scores.csv")
    assert scores.loc[0, "crps_minus_first"] == 0.0  # the first method against itself
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "window ends one period before it" in notice
    assert "not rejected does not mean well calibrated" in notice
    assert "not what was known in real time" in notice


def test_the_monthly_check_with_typed_assumptions(tmp_path: Path) -> None:
    result = run_experiment(_localise(M, tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    assert _record(out)["outputs"]["coverage.csv"]["tag"] == "descriptive"  # type: ignore[index]
    origins = pd.read_csv(out / "origins.csv")
    assert set(origins["method"]) == {"estimated", "typed"}
    # Both methods see the same origins and the same realised outcomes.
    pivot = origins.pivot_table(index="origin", columns="method", values="realised")
    assert np.allclose(pivot["estimated"], pivot["typed"])
    assert "Typed assumptions are checked as they are" in (out / "NOTICE.txt").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("jst_bills_ita = 0.2", "jst_bills_ita = 0.1", "add up to 1"),
        ('engine = "normal"', 'engine = "student_t"', "student_t needs dof"),
        ('engine = "normal"', 'engine = "normal"\ndof = 5', "normal takes none"),
        ("mean_block_length = 3", "mean_block_length = 0.5", "at least 1 period"),
        ('method = "bootstrap"', 'method = "guess"', "method must be one of"),
        ("horizons_years = [1, 5]", "horizons_years = [1, 1]", "horizons_years"),
        ("bands = [50, 80, 90]", "bands = [50, 100]", "bands"),
        ("paths = 1000", "paths = 50", "paths"),
        ('blocks = ["jst_equity_ita", "jst_bonds_ita", "jst_bills_ita"]',
         'blocks = ["jst_equity_ita", "jst_bonds_usa", "jst_bills_ita"]', "one country's"),
    ],
)  # fmt: skip
def test_parameters_are_validated(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_localise(J, tmp_path, **{old: new}), kinds=KINDS)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("means = { developed_equity = 0.05, euro_gov_10y = 0.02 }",
         "means = { developed_equity = 0.05 }", "one number per block"),
        ("volatilities = { developed_equity = 0.16, euro_gov_10y = 0.07 }",
         "volatilities = { developed_equity = 0.16 }", "one number per block"),
        ("correlation = [[1.0, 0.1], [0.1, 1.0]]", "correlation = [[1.0]]", "square matrix"),
        ("inflation = 0.02", "inflation = 2.0", "between -100 % and 100 %"),
        ('currency = "EUR"', 'currency = "native"', "one currency|real terms"),
        ("developed_equity = 0.6\n", "developed_equity = 0.6\nweights_extra = 1\n",
         "not chosen|unknown"),
    ],
)  # fmt: skip
def test_typed_parameters_are_validated(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_localise(M, tmp_path, **{old: new}), kinds=KINDS)


def test_run_time_refusals(tmp_path: Path) -> None:
    long_blocks = _localise(
        J, tmp_path / "b", **{"mean_block_length = 3": "mean_block_length = 30"}
    )
    result = run_experiment(long_blocks, kinds=KINDS, overwrite=False)
    assert "longer than the window (20 periods)" in str(result.record["error"])
    too_long = _localise(J, tmp_path / "w", **{"window_years = 20": "window_years = 60"})
    result = run_experiment(too_long, kinds=KINDS, overwrite=False)
    assert "no origin fits" in str(result.record["error"])
    expanding = _localise(
        J, tmp_path / "e", **{"window_years = 20": "window_years = 20\nexpanding = true"}
    )
    result = run_experiment(expanding, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    origins = pd.read_csv(tmp_path / "e" / "out" / "origins.csv", dtype={"window_first": str})
    assert set(origins["window_first"]) == {"1901"}  # every window starts at the first year


def test_nominal_outcomes_and_too_few_independent_origins(tmp_path: Path) -> None:
    """Three-year horizons from every month of seven years: one independent origin, no test."""
    config = _localise(
        M, tmp_path,
        **{"real = true": "real = false", "horizons_years = [1]": "horizons_years = [3]"},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    coverage = pd.read_csv(tmp_path / "out" / "coverage.csv")
    assert (coverage["independent_origins"] == 1).all()
    assert coverage["p_value"].isna().all()
    assert (coverage["note"] == "not enough independent origins for a test").all()
    assert (coverage["tests_in_run"] == 0).all()
    assert pd.read_csv(tmp_path / "out" / "pit.csv")["ks_p_value"].isna().all()
    none = _localise(
        M, tmp_path / "none",
        **{"real = true": "real = false", "horizons_years = [1]": "horizons_years = [6]"},
    )  # fmt: skip
    result = run_experiment(none, kinds=KINDS, overwrite=False)
    assert "no origin fits the data" in str(result.record["error"])


def test_tables_given_as_values(tmp_path: Path) -> None:
    weights = "[parameters.weights]\ndeveloped_equity = 0.6\neuro_gov_10y = 0.4\n"
    methods_table = (
        '[parameters.methods.estimated]\nmethod = "estimated"\nengine = "student_t"\ndof = 5\n'
        '\n[parameters.methods.typed]\nmethod = "typed"\n'
        "means = { developed_equity = 0.05, euro_gov_10y = 0.02 }\n"
        "volatilities = { developed_equity = 0.16, euro_gov_10y = 0.07 }\n"
        "correlation = [[1.0, 0.1], [0.1, 1.0]]\n"
        'engine = "normal"\ninflation = 0.02\n'
    )
    for table, value, message in (
        (weights, "weights = 1", "weights must be a table"),
        (methods_table, "methods = 1", "methods must be a table"),
        (methods_table, "methods = { a = 1 }", "methods.a must be a table"),
    ):
        config = _localise(
            M, tmp_path / message.split()[0],
            **{table: "", "paths = 1000": f"paths = 1000\n{value}"},
        )  # fmt: skip
        with pytest.raises(ValidationError, match=message):
            validate_experiment(config, kinds=KINDS)
    mixed = _localise(
        M, tmp_path / "mixed",
        **{
            'blocks = ["developed_equity", "euro_gov_10y"]':
                'blocks = ["us_equity", "euro_gov_10y"]',
            "developed_equity": "us_equity",
            'currency = "EUR"': 'currency = "native"',
            "real = true": "real = false",
        },
    )  # fmt: skip
    with pytest.raises(ValidationError, match="one currency"):
        validate_experiment(mixed, kinds=KINDS)


# ------------------------------------------------------------------------------ copula (16.3b)
COPULA = {
    "window_years = 3": "window_years = 5",
    '[parameters.methods.typed]\nmethod = "typed"': (
        '[parameters.methods.copula]\nmethod = "copula"\nfamily = "t"\n\n'
        '[parameters.methods.typed]\nmethod = "typed"'
    ),
}


def test_the_copula_method_is_checked_beside_the_others(tmp_path: Path) -> None:
    result = run_experiment(_localise(M, tmp_path, **COPULA), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    origins = pd.read_csv(out / "origins.csv")
    assert set(origins["method"]) == {"estimated", "copula", "typed"}
    # Every method sees the same origins and the same realised outcomes.
    pivot = origins.pivot_table(index="origin", columns="method", values="realised")
    # The real history runs from 2015-01 to 2021-11 (83 months): with a 60-month window and a
    # 12-month horizon, the origins are 2020-01 to 2020-12.
    assert len(pivot) == 83 - 60 - 12 + 1
    assert (pivot.index[0], pivot.index[-1]) == ("2020-01", "2020-12")
    assert np.allclose(pivot["estimated"], pivot["copula"])
    copula = origins[origins["method"] == "copula"]
    assert copula["pit"].between(0, 1).all()
    assert (copula["window_last"] < copula["origin"]).all()  # calibrated on the past only
    scores = pd.read_csv(out / "scores.csv")
    assert "copula" in set(scores["method"])


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('family = "t"', 'family = "gumbel"', "family"),
        ('family = "t"', 'family = "t"\nengine = "normal"', "unknown keys"),
        ("window_years = 5", "window_years = 3", "at least 60 periods; window_years = 3 gives 36"),
    ],
)
def test_copula_parameters_are_validated_in_the_check(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    config = _localise(M, tmp_path / "base", **COPULA)
    text = config.read_text(encoding="utf-8")
    assert old in text, old
    config.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)


# ------------------------------------------------------------------------------ regimes (16.4b)
R = "example_model_check_regimes.toml"


def test_the_regime_method_against_estimated_moments(tmp_path: Path) -> None:
    # On data drawn from two regimes, the regime method comes closer on every measure, but not
    # significantly: 12 independent origins. Measured: on them, a CRPS lower by 0.0051 with a
    # standard error of 0.0050; the 90 % bands hold 75 % of the outcomes with both methods.
    result = run_experiment(_localise(R, tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "out"
    assert _record(out)["outputs"]["scores.csv"]["tag"] == "out_of_sample"  # type: ignore[index]
    origins = pd.read_csv(out / "origins.csv")
    pivot = origins.pivot_table(index="origin", columns="method", values="realised")
    assert len(pivot) == 48  # every third month from 2009-02 to 2020-11
    assert np.allclose(pivot["estimated"], pivot["regimes"])  # the same outcomes
    regimes = origins[origins["method"] == "regimes"]
    assert (regimes["window_last"] < regimes["origin"]).all()  # calibrated on the past only
    assert int(regimes["independent"].sum()) == 12
    scores = pd.read_csv(out / "scores.csv", index_col="method")
    difference = float(scores["crps_minus_first"].astype(float).to_dict()["regimes"])
    error = float(scores["crps_minus_first_se"].astype(float).to_dict()["regimes"])
    assert difference == pytest.approx(-0.00509, abs=1e-4)
    assert error == pytest.approx(0.00504, abs=1e-4)
    assert abs(difference) < 2 * error  # better, not significantly
    coverage = pd.read_csv(out / "coverage.csv")
    assert (coverage["p_holm"] > 0.05).all()  # no test rejects either method


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("regimes = 2", "regimes = 4", "2 or 3"),
        ("starts = 2", "starts = 2\nengine = \"normal\"", "unknown keys"),
        ("window_years = 10", "window_years = 5",
         "12 parameters, which needs windows of at least 120 periods; window_years = 5 gives 60"),
        ("real = false", "real = true",
         "20 parameters, which needs windows of at least 200 periods; window_years = 10 gives "
         "120"),
    ],
)  # fmt: skip
def test_regime_parameters_are_validated_in_the_check(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_localise(R, tmp_path, **{old: new}), kinds=KINDS)
