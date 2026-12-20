"""Kind ``fama_macbeth`` on synthetic Ken French-format files (design note 13.2, step 13.2b)."""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labelled import assert_labelled
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.ken_french import (
    EQUAL_WEIGHTED_MONTHLY,
    KEN_FRENCH_DATASETS,
    SOURCE,
    TERMS,
    VALUE_WEIGHTED_MONTHLY,
    parse_ken_french,
)
from qrlab.data.provenance import Provenance
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.config import file_sha256
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds._studies import ken_french_provenance
from qrlab.experiments.kinds.fama_macbeth import _excess
from qrlab.stats import fama_macbeth, grs_test, pricing_error_tests

P25, IND10 = "25_Portfolios_5x5", "10_Industry_Portfolios"
FF3, FF5, MOM = (
    "F-F_Research_Data_Factors",
    "F-F_Research_Data_5_Factors_2x3",
    "F-F_Momentum_Factor",
)
FIRST_FACTOR, FACTOR_MONTHS = "1999-01-31", 84  # the factor files: 1999-01 to 2005-12
FIRST_ASSET, ASSET_MONTHS = "2000-01-31", 60  # the portfolio files: 2000-01 to 2004-12

Edit = Callable[[str, pd.DataFrame], pd.DataFrame | None]


# ---------------------------------------------------------------------------- synthetic files
def _zip(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("file.csv", text.replace("\n", "\r\n").encode("latin-1"))
    return buffer.getvalue()


def _rows(frame: pd.DataFrame, date_format: str) -> list[str]:
    dates = pd.DatetimeIndex(frame.index).strftime(date_format)
    return [
        when + "," + ",".join(f"{v:9.2f}" for v in row)
        for when, row in zip(dates, frame.to_numpy(), strict=True)
    ]


def _factor_text(frame: pd.DataFrame) -> str:
    """Return a factor file as published: a monthly section, then the annual one."""
    annual = frame.groupby(pd.DatetimeIndex(frame.index).year).sum()
    annual.index = pd.to_datetime([f"{y}-12-31" for y in annual.index])
    return "\n".join(
        [
            "Synthetic factor file (qrlab test).",
            "",
            "," + ",".join(frame.columns),
            *_rows(frame, "%Y%m"),
            "",
            " Annual Factors: January-December ",
            "," + ",".join(frame.columns),
            *_rows(annual, "%Y"),
            "",
            "Copyright synthetic",
            "",
        ]
    )


def _portfolio_text(value: pd.DataFrame, equal: pd.DataFrame) -> str:
    """Return a portfolio file with its value- and equal-weighted monthly sections."""
    parts = ["  Synthetic portfolio file.\n  Missing data are indicated by -99.99 or -999.\n"]
    for title, frame in ((VALUE_WEIGHTED_MONTHLY, value), (EQUAL_WEIGHTED_MONTHLY, equal)):
        parts.append(
            "\n".join([f"  {title}", "," + ",".join(frame.columns), *_rows(frame, "%Y%m")])
        )
    return "\n\n".join(parts) + "\n\n"


def _write_files(
    folder: Path, rng: np.random.Generator, edit: Edit | None = None
) -> dict[str, Path]:
    """Write the five files; ``edit(dataset, frame)`` may change a frame or return a new one."""
    months = pd.date_range(FIRST_FACTOR, periods=FACTOR_MONTHS, freq="ME")
    factors = pd.DataFrame(
        rng.normal(
            [0.5, 0.2, 0.3, 0.2, 0.2, 0.6], [4.0, 3.0, 3.0, 2.0, 2.0, 4.0], (len(months), 6)
        ),
        index=months,
        columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"],
    ).round(2)
    rf = pd.Series(np.round(0.10 + 0.05 * (np.arange(len(months)) % 7), 2), index=months)
    frames = {
        FF3: factors[["Mkt-RF", "SMB", "HML"]].assign(RF=rf),
        FF5: factors[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].assign(RF=rf),
        MOM: factors[["Mom"]],
    }
    window = months[months >= pd.Timestamp(FIRST_ASSET)][:ASSET_MONTHS]
    for dataset in (P25, IND10):
        columns = list(KEN_FRENCH_DATASETS[dataset].columns)
        n = len(columns)
        betas = np.column_stack(
            [
                np.linspace(0.8, 1.3, n),
                np.linspace(1.2, -0.3, n),
                np.tile(np.linspace(-0.4, 0.8, 5), n // 5 + 1)[:n],
                rng.normal(0.0, 0.4, n),
                rng.normal(0.0, 0.4, n),
                rng.normal(0.0, 0.3, n),
            ]
        )
        drivers = factors.loc[window].to_numpy()
        excess = drivers @ betas.T + rng.normal(0.0, 2.0, (len(window), n))
        frames[dataset] = pd.DataFrame(
            excess + rf.loc[window].to_numpy()[:, None], index=window, columns=columns
        ).round(2)
    if edit is not None:
        for dataset, frame in list(frames.items()):
            changed = edit(dataset, frame)
            if changed is not None:
                frames[dataset] = changed
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for dataset, frame in frames.items():
        if dataset in (P25, IND10):
            text = _portfolio_text(frame, (frame * 1.1).round(2))
        else:
            text = _factor_text(frame)
        path = folder / f"{dataset}_CSV.zip"
        path.write_bytes(_zip(text))
        paths[dataset] = path
    return paths


PARAMETERS = """
[parameters]
test_assets = "size_bm_25"
weighting = "value"
model = "ff3"
start = 2000-01-01
end = 2004-12-31
intercept = true
hac_lags = 0
"""


def _config(
    tmp: Path,
    files: dict[str, Path],
    *,
    portfolios: str = P25,
    factors: str = FF3,
    momentum: bool = False,
    out: str = "run",
    replace: Mapping[str, str] | None = None,
) -> Path:
    inputs = {"portfolios": files[portfolios], "factors": files[factors]}
    if momentum:
        inputs["momentum"] = files[MOM]
    body = PARAMETERS
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    lines = "\n".join(f'{k} = "{v.as_posix()}"' for k, v in inputs.items())
    text = (
        '[experiment]\nname = "fm"\nkind = "fama_macbeth"\n'
        'hypothesis = "Descriptive: what the factors price in the test portfolios"\n\n'
        f"[inputs]\n{lines}\n{body}\n"
        f'[output]\ndirectory = "{(tmp / "results" / out).as_posix()}"\n'
    )
    path = tmp / f"fm-{out}.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path: Path, rng: np.random.Generator) -> dict[str, Path]:
    return _write_files(tmp_path / "data", rng)


def _parsed(path: Path, dataset: str, section: str | None = None) -> pd.DataFrame:
    provenance = ken_french_provenance(path, dataset)
    return parse_ken_french(
        path.read_bytes(), provenance, frequency=Frequency.MONTHLY, section=section
    ).data


def _read(folder: Path, table: str) -> pd.DataFrame:
    return pd.read_csv(folder / f"{table}.csv", index_col=0)


# ---------------------------------------------------------------------------- hand example 8
def test_example_8_excess_returns() -> None:
    months = pd.date_range("2000-01-31", periods=2, freq="ME")
    returns = pd.DataFrame([[0.0100, 0.0200], [-0.0050, 0.0030]], index=months, columns=["A", "B"])
    rf = pd.Series([0.0040, 0.0010], index=months)
    got = _excess(returns, rf)
    expected = [[0.0060, 0.0160], [-0.0060, 0.0020]]
    np.testing.assert_allclose(got.to_numpy(), expected, rtol=0.0, atol=1e-15)
    assert list(got.columns) == ["A", "B"]
    assert got.index.equals(months)


# ---------------------------------------------------------------------------- one route, two ways
@pytest.mark.parametrize(("intercept", "lags"), [(True, 0), (False, 3)])
def test_the_kind_equals_the_library(
    tmp_path: Path, files: dict[str, Path], intercept: bool, lags: int
) -> None:
    config = _config(
        tmp_path,
        files,
        replace={"intercept = true": f"intercept = {str(intercept).lower()}",
           "hac_lags = 0": f"hac_lags = {lags}"},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    window = slice("2000-01-31", "2004-12-31")
    portfolios = _parsed(files[P25], P25, VALUE_WEIGHTED_MONTHLY).loc[window]
    factor_file = _parsed(files[FF3], FF3).loc[window]
    excess = portfolios.sub(factor_file["RF"], axis=0)
    expected = fama_macbeth(
        excess, factor_file[["Mkt-RF", "SMB", "HML"]], intercept=intercept, hac_lags=lags
    )
    out = result.output_dir
    premia = _read(out, "premia")
    assert list(premia.index) == list(expected.table.index)
    np.testing.assert_array_equal(premia.to_numpy(), expected.table.to_numpy())
    assets = _read(out, "assets")
    assert list(assets.index) == list(excess.columns)
    np.testing.assert_array_equal(assets["mean_excess_return"], excess.mean().to_numpy())
    np.testing.assert_array_equal(
        assets["pricing_error"], expected.cross_section.pricing_errors.to_numpy()
    )
    for factor in ("Mkt-RF", "SMB", "HML"):
        np.testing.assert_array_equal(assets[f"beta_{factor}"], expected.betas[factor].to_numpy())
    per_period = _read(out, "per_period")
    np.testing.assert_array_equal(per_period.to_numpy(), expected.cross_section.gammas.to_numpy())
    assert list(per_period.index) == [f"{d:%Y-%m-%d}" for d in excess.index]
    scalars = result.record["scalars"]
    assert scalars["shanken_c"]["value"] == expected.shanken_c
    assert scalars["cross_sectional_r_squared"]["value"] == expected.cross_section.r_squared
    assert scalars["months"]["value"] == 60
    assert scalars["test_portfolios"]["value"] == 25
    assert scalars["mean_absolute_pricing_error"]["value"] == float(
        np.mean(np.abs(expected.cross_section.pricing_errors.to_numpy()))
    )


def test_cumulative_and_fitted(tmp_path: Path, files: dict[str, Path]) -> None:
    result = run_experiment(_config(tmp_path, files), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = result.output_dir
    per_period, cumulative = _read(out, "per_period"), _read(out, "cumulative")
    np.testing.assert_array_equal(cumulative.to_numpy(), per_period.cumsum().to_numpy())
    assets = _read(out, "assets")
    np.testing.assert_array_equal(
        assets["fitted"], (assets["mean_excess_return"] - assets["pricing_error"]).to_numpy()
    )


@pytest.mark.parametrize(
    ("model", "factors", "columns"),
    [
        ("ff3_mom", FF3, ["Mkt-RF", "SMB", "HML", "Mom"]),
        ("ff5_mom", FF5, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]),
        ("ff5", FF5, ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]),
        ("capm", FF3, ["Mkt-RF"]),
    ],
)
def test_every_model_equals_the_library(
    tmp_path: Path, files: dict[str, Path], model: str, factors: str, columns: list[str]
) -> None:
    momentum = model.endswith("_mom")
    config = _config(
        tmp_path, files, factors=factors, momentum=momentum, replace={'"ff3"': f'"{model}"'}
    )
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    window = slice("2000-01-31", "2004-12-31")
    portfolios = _parsed(files[P25], P25, VALUE_WEIGHTED_MONTHLY).loc[window]
    factor_file = _parsed(files[factors], factors).loc[window]
    drivers = factor_file
    if momentum:
        drivers = pd.concat([factor_file, _parsed(files[MOM], MOM).loc[window]], axis=1)
    expected = fama_macbeth(
        portfolios.sub(factor_file["RF"], axis=0), drivers[columns], intercept=True, hac_lags=0
    )
    premia = _read(result.output_dir, "premia")
    assert list(premia.index) == ["const", *columns]
    np.testing.assert_array_equal(premia.to_numpy(), expected.table.to_numpy())


def test_industries_with_equal_weights_and_the_largest_model(
    tmp_path: Path, files: dict[str, Path]
) -> None:
    # ff5_mom with an intercept has 7 coefficients, fewer than the 10 industries.
    config = _config(
        tmp_path, files, portfolios=IND10, factors=FF5, momentum=True,
        replace={'"size_bm_25"': '"industries_10"', '"value"': '"equal"', '"ff3"': '"ff5_mom"'},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    window = slice("2000-01-31", "2004-12-31")
    portfolios = _parsed(files[IND10], IND10, EQUAL_WEIGHTED_MONTHLY).loc[window]
    assets = _read(result.output_dir, "assets")
    rf = _parsed(files[FF5], FF5).loc[window, "RF"]
    np.testing.assert_array_equal(
        assets["mean_excess_return"], portfolios.sub(rf, axis=0).mean().to_numpy()
    )
    assert len(assets) == 10
    assert result.record["scalars"]["test_portfolios"]["value"] == 10


def test_outputs_are_in_sample_labelled_and_say_what_they_are(
    tmp_path: Path, files: dict[str, Path]
) -> None:
    result = run_experiment(_config(tmp_path, files), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    record = result.record
    assert_labelled(record, result.output_dir)
    for name in ("premia.csv", "assets.csv", "per_period.csv", "cumulative.csv"):
        assert record["outputs"][name]["tag"] == "in_sample"
    assert {v["tag"] for v in record["scalars"].values()} == {"in_sample"}
    notice = record["notice"]
    for words in ("in sample", "per month", "not annualised", "Shanken", "not investment advice"):
        assert words in notice, words
    assert not KINDS["fama_macbeth"].needs_seed


# ---------------------------------------------------------------------------- refusals
@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('model = "ff3"', 'model = "ff4"', "model must be one of"),
        ('"size_bm_25"', '"size_bm_100"', "test_assets must be one of"),
        ('"value"', '"market"', "weighting must be one of"),
        ("intercept = true", 'intercept = "yes"', "intercept must be true or false"),
        ("hac_lags = 0", "hac_lags = -1", "hac_lags must be an int >= 0"),
        ("end = 2004-12-31", "end = 2000-01-31", "start's month must come before end's month"),
        ("start = 2000-01-01", 'start = "2000-01"', "start must be a date"),
    ],
)
def test_parameters_are_checked(
    tmp_path: Path, files: dict[str, Path], old: str, new: str, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, files, replace={old: new}), kinds=KINDS)


def test_the_momentum_input_goes_with_the_model(tmp_path: Path, files: dict[str, Path]) -> None:
    with pytest.raises(ValidationError, match="ff3_mom needs the momentum input"):
        validate_experiment(_config(tmp_path, files, replace={'"ff3"': '"ff3_mom"'}), kinds=KINDS)
    with pytest.raises(ValidationError, match="ff3 has no momentum factor"):
        validate_experiment(_config(tmp_path, files, momentum=True), kinds=KINDS)


def _fails(config: Path, message: str) -> None:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert message in str(result.record["error"]), result.record["error"]


def test_a_factor_file_of_the_wrong_model_is_refused(
    tmp_path: Path, files: dict[str, Path]
) -> None:
    # The five-factor model given the three-factor file: its columns are not the expected ones.
    _fails(_config(tmp_path, files, replace={'"ff3"': '"ff5"'}), "unexpected columns")


def test_a_sidecar_naming_another_dataset_is_refused(
    tmp_path: Path, files: dict[str, Path]
) -> None:
    path = files[FF3]
    stat = path.stat()
    sidecar = Provenance(
        source=SOURCE,
        dataset=FF5,
        url="file:x",
        retrieved_at=datetime(2026, 12, 8, tzinfo=UTC),
        sha256=file_sha256(path),
        size_bytes=stat.st_size,
        terms=TERMS,
    )
    path.with_name(path.name + ".provenance.json").write_text(sidecar.to_json(), encoding="utf-8")
    _fails(_config(tmp_path, files), f"expected {SOURCE}/{FF3}")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "start = 2000-01-01",
            "start = 1999-06-01",
            "25_Portfolios_5x5 covers 2000-01 to 2004-12, which does not include the window "
            "1999-06 to 2004-12",
        ),
        (
            "end = 2004-12-31",
            "end = 2005-03-31",
            "25_Portfolios_5x5 covers 2000-01 to 2004-12, which does not include the window "
            "2000-01 to 2005-03",
        ),
    ],
)
def test_a_window_outside_a_file_is_refused(
    tmp_path: Path, files: dict[str, Path], old: str, new: str, message: str
) -> None:
    _fails(_config(tmp_path, files, replace={old: new}), message)


def test_a_missing_value_inside_the_window_is_refused(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    def gap(dataset: str, frame: pd.DataFrame) -> None:
        if dataset == P25:
            frame.loc["2003-04-30", "ME2 BM3"] = -99.99

    files = _write_files(tmp_path / "gap", rng, gap)
    _fails(
        _config(tmp_path, files),
        "25_Portfolios_5x5: column 'ME2 BM3' is missing in 2003-04; the test needs a balanced "
        "panel",
    )


def test_a_missing_value_outside_the_window_is_fine(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    def early(dataset: str, frame: pd.DataFrame) -> None:
        if dataset == FF3:
            frame.loc["1999-03-31", "HML"] = -99.99

    files = _write_files(tmp_path / "early", rng, early)
    result = run_experiment(_config(tmp_path, files), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]


def test_a_month_missing_inside_the_window_is_refused(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    def hole(dataset: str, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.drop(index=pd.Timestamp("2002-07-31")) if dataset == FF3 else frame

    files = _write_files(tmp_path / "hole", rng, hole)
    _fails(
        _config(tmp_path, files),
        "F-F_Research_Data_Factors does not have every month from 2000-01 to 2004-12",
    )


def test_the_librarys_refusals_reach_the_run(tmp_path: Path, rng: np.random.Generator) -> None:
    # Two identical portfolio columns are fine; a factor with zero variance is not.
    def flat(dataset: str, frame: pd.DataFrame) -> None:
        if dataset == FF3:
            frame["SMB"] = 0.25

    files = _write_files(tmp_path / "flat", rng, flat)
    _fails(_config(tmp_path, files), "factor 'SMB' has zero variance")


def test_the_record_lists_the_files_it_read(tmp_path: Path, files: dict[str, Path]) -> None:
    result = run_experiment(_config(tmp_path, files, momentum=True, replace={'"ff3"': '"ff3_mom"'}),
                            kinds=KINDS, overwrite=False)  # fmt: skip
    assert result.succeeded, result.record["error"]
    record = json.loads((result.output_dir / "record.json").read_text(encoding="utf-8"))
    assert sorted(record["inputs"]) == ["factors", "momentum", "portfolios"]
    for dataset in (P25, FF3, MOM):
        assert dataset in record["notice"]


# ---------------------------------------------------------------------------- the example
ROOT = Path(__file__).parents[3]


def test_the_synthetic_example_finds_premia_near_the_factor_means(tmp_path: Path) -> None:
    # The example's portfolios satisfy FF3 exactly (scripts/make_example_blocks.py).
    text = (ROOT / "configs" / "experiments" / "example_fama_macbeth.toml").read_text(
        encoding="utf-8"
    )
    output = 'directory = "../../results/example-fama-macbeth"'
    assert output in text
    text = text.replace(output, f'directory = "{(tmp_path / "out").as_posix()}"')
    text = text.replace('"../../', f'"{ROOT.as_posix()}/')
    config = tmp_path / "example.toml"
    config.write_text(text, encoding="utf-8")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    assert_labelled(result.record, result.output_dir)
    premia = _read(result.output_dir, "premia")
    factors = premia.drop(index="const")
    distance = (factors["premium"] - factors["factor_mean"]).abs()
    assert (distance < 3.0 * factors["std_error_shanken"]).all(), premia
    premium, error = premia.loc["const", ["premium", "std_error_shanken"]].to_numpy(dtype=float)
    assert abs(premium) < 3.0 * error


# ------------------------------------------------------------- joint tests (design note 19.2)
@pytest.mark.parametrize(("intercept", "lags"), [(True, 0), (False, 2)])
def test_the_joint_tests_equal_the_library(
    tmp_path: Path, files: dict[str, Path], intercept: bool, lags: int
) -> None:
    config = _config(
        tmp_path,
        files,
        replace={"intercept = true": f"intercept = {str(intercept).lower()}",
                 "hac_lags = 0": f"hac_lags = {lags}"},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    window = slice("2000-01-31", "2004-12-31")
    portfolios = _parsed(files[P25], P25, VALUE_WEIGHTED_MONTHLY).loc[window]
    factor_file = _parsed(files[FF3], FF3).loc[window]
    excess = portfolios.sub(factor_file["RF"], axis=0)
    factors = factor_file[["Mkt-RF", "SMB", "HML"]]
    grs = grs_test(excess, factors)
    chi2 = pricing_error_tests(excess, factors, intercept=intercept, hac_lags=lags)
    joint = pd.read_csv(result.output_dir / "joint_tests.csv", index_col=0)
    assert joint.index.tolist() == ["grs", "fm_chi2", "fm_chi2_shanken"]
    assert joint.loc["grs", "statistic"] == pytest.approx(grs.statistic, rel=1e-14)
    assert joint.loc["grs", "distribution"] == "F(25, 32)"  # T - N - K = 60 - 25 - 3
    assert joint.loc["grs", "pvalue"] == pytest.approx(grs.pvalue, rel=1e-12)
    assert joint.loc["grs", "sharpe_all"] == pytest.approx(grs.sharpe_all, rel=1e-14)
    df = 25 - (4 if intercept else 3)
    assert joint.loc["fm_chi2", "distribution"] == f"chi2({df})"
    assert joint.loc["fm_chi2", "statistic"] == pytest.approx(chi2.chi2, rel=1e-14)
    assert joint.loc["fm_chi2_shanken", "statistic"] == pytest.approx(chi2.chi2_shanken, rel=1e-14)
    assert f"{lags} Newey-West lags" in str(joint.loc["fm_chi2", "assumption"])
    scalars = result.record["scalars"]
    assert scalars["grs_pvalue"]["value"] == pytest.approx(grs.pvalue, rel=1e-12)
    assert scalars["fm_chi2_shanken_pvalue"]["value"] == pytest.approx(chi2.pvalue_shanken)
    assets = _read(result.output_dir, "assets")
    np.testing.assert_allclose(assets["time_series_alpha"], grs.alphas, rtol=0, atol=1e-15)
    np.testing.assert_allclose(assets["alpha_tvalue"], grs.alpha_tvalues, rtol=1e-12)
    assert result.record["outputs"]["joint_tests.csv"]["tag"] == "in_sample"
    assert "Joint tests of the pricing errors" in result.record["notice"]


def test_a_window_too_short_for_grs_still_runs(tmp_path: Path, files: dict[str, Path]) -> None:
    # 28 months for 25 portfolios and 3 factors: T <= N + K, so GRS is not computed.
    config = _config(tmp_path, files, replace={"end = 2004-12-31": "end = 2002-04-30"})
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    joint = pd.read_csv(result.output_dir / "joint_tests.csv", index_col=0)
    assert joint["statistic"].isna().to_dict() == {
        "grs": True, "fm_chi2": False, "fm_chi2_shanken": False
    }  # fmt: skip
    reason = str(joint["assumption"].to_dict()["grs"])
    assert "not computed: 28 periods for 25 assets and 3 factors" in reason
    assert np.isnan(result.record["scalars"]["grs_pvalue"]["value"])
    assert _read(result.output_dir, "assets")["alpha_tvalue"].isna().all()


def test_two_identical_portfolios_leave_the_joint_tests_empty(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    def twin(dataset: str, frame: pd.DataFrame) -> None:
        if dataset == P25:
            frame[frame.columns[1]] = frame[frame.columns[0]]

    files = _write_files(tmp_path / "twin", rng, twin)
    result = run_experiment(_config(tmp_path, files), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    joint = pd.read_csv(result.output_dir / "joint_tests.csv", index_col=0)
    assert joint["statistic"].isna().all()
    assert all("singular" in text for text in joint["assumption"])
