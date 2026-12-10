"""Kind ``study_volatility_managed`` end to end on synthetic Ken French-format files."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labelled import assert_labelled
from qrlab.cli import main
from qrlab.core.errors import ValidationError
from qrlab.data.errors import ParseError
from qrlab.data.ken_french import KEN_FRENCH_DATASETS, ken_french_url
from qrlab.data.provenance import Provenance
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds.study_volatility_managed import (
    DATASETS,
    FACTORS,
    INPUTS,
    REGIONS,
    read_factor,
)
from qrlab.studies.volatility_managed import inverse_variance_signal, realized_variance

COLUMNS = {
    "ff3": ("Mkt-RF", "SMB", "HML", "RF"),
    "ff5": ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"),
    "mom": ("Mom",),
}


def _zip(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("file.csv", text.replace("\n", "\r\n").encode("latin-1"))
    return buffer.getvalue()


def _section(frame: pd.DataFrame, date_format: str) -> str:
    lines = ["," + ",".join(frame.columns)]
    dates = pd.DatetimeIndex(frame.index).strftime(date_format)
    for when, row in zip(dates, frame.to_numpy(), strict=True):
        lines.append(when + "," + ",".join(f"{v:8.2f}" for v in row))
    return "\n".join(lines)


def _write_files(
    folder: Path,
    rng: np.random.Generator,
    *,
    months: int = 216,
    edit: object = None,
    mom_column: str = "Mom",
) -> dict[str, Path]:
    """Synthetic factor files: persistent monthly volatility, constant mean (percent)."""
    month_ends = pd.date_range("1990-01-31", periods=months, freq="ME")
    days = pd.bdate_range("1990-01-01", month_ends[-1])
    daily = {}
    for column in sorted({c for cols in COLUMNS.values() for c in cols}):
        state = np.zeros(len(month_ends))
        for i in range(1, len(month_ends)):
            state[i] = 0.9 * state[i - 1] + 0.4 * rng.standard_normal()
        vol = (
            pd.Series(np.exp(state), index=month_ends)
            .reindex(days + pd.offsets.MonthEnd(0))
            .to_numpy()
        )
        daily[column] = 0.03 + 0.8 * vol * rng.standard_normal(len(days))
    daily_frame = pd.DataFrame(daily, index=days).round(2)
    monthly_frame = daily_frame.groupby(days + pd.offsets.MonthEnd(0)).sum()
    if callable(edit):
        edit(daily_frame, monthly_frame)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for family, columns in COLUMNS.items():
        cols = list(columns)
        for suffix, frame, fmt in (
            ("daily", daily_frame, "%Y%m%d"),
            ("monthly", monthly_frame, "%Y%m"),
        ):
            data = frame[cols].rename(columns={"Mom": mom_column})
            text = f"Synthetic test file.\n\n{_section(data, fmt)}\n\nCopyright test\n"
            path = folder / f"{family}_{suffix}.zip"
            path.write_bytes(_zip(text))
            paths[f"{family}_{suffix}"] = path
    return paths


PARAMETERS = """
[parameters]
factors = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
start = 1990-01-01
end = 2007-12-31
demean_daily = false
hac_lags = 6
burn_in_months = 60
leverage_caps = [5.0, inf]
costs_bp = [0, 10]
significance = 0.05
bootstrap = { mean_block_length = 6.0, n_resamples = 200, confidence = 0.95 }
"""


def _config(
    tmp: Path, paths: dict[str, Path], *, name: str = "vm", out: str = "run", **replace: str
) -> Path:
    inputs = "\n".join(f'{k} = "{v.as_posix()}"' for k, v in paths.items())
    body = PARAMETERS
    for old, new in replace.items():
        assert old in body, old
        body = body.replace(old, new)
    text = (
        f'[experiment]\nname = "{name}"\nkind = "study_volatility_managed"\n'
        'hypothesis = "Real-time volatility management does not raise net Sharpe ratios"\n'
        f"seed = 7\n\n[inputs]\n{inputs}\n{body}\n"
        f'[output]\ndirectory = "{(tmp / "results" / out).as_posix()}"\n'
    )
    path = tmp / f"{name}-{out}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _record(folder: Path) -> dict[str, object]:
    return json.loads((folder / "record.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_kind_is_registered_with_the_six_files() -> None:
    kind = KINDS["study_volatility_managed"]
    assert kind.inputs == tuple(INPUTS)
    assert kind.needs_seed
    assert set(FACTORS) == {"Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"}


def test_study_runs_end_to_end_through_the_cli(
    tmp_path: Path, rng: np.random.Generator, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _write_files(tmp_path / "data", rng)
    config = _config(tmp_path, paths)
    assert main(["run", str(config)]) == 0
    out = tmp_path / "results" / "run"
    record = _record(out)
    assert_labelled(record, out)
    assert record["status"] == "success", record["error"]
    outputs = record["outputs"]
    assert outputs["in_sample.csv"]["tag"] == "in_sample"  # type: ignore[index]
    assert outputs["out_of_sample.csv"]["tag"] == "out_of_sample"  # type: ignore[index]
    assert outputs["weights.csv"]["tag"] == "out_of_sample"  # type: ignore[index]
    in_sample = pd.read_csv(out / "in_sample.csv", index_col="factor")
    assert list(in_sample.index) == list(FACTORS)
    # Months 1990-02 to 2007-12: the first month has no lagged variance.
    assert (in_sample["n"] == 215).all()
    oos = pd.read_csv(out / "out_of_sample.csv")
    assert len(oos) == 6 * 2 * 2
    assert (oos["n"] == 215 - 60).all()
    assert set(oos["cost_per_unit"]) == {0.0, 0.001}
    weights = pd.read_csv(out / "weights.csv", index_col=0)
    assert weights.filter(like="cap 5").to_numpy().max() <= 5.0
    scalars = record["scalars"]
    assert scalars["configurations_tried"] == {"value": 1.0, "tag": "descriptive"}  # type: ignore[index]
    assert scalars["dsr_trials"]["value"] == 24.0  # type: ignore[index]
    assert 0.0 <= scalars["dsr_probability"]["value"] <= 1.0  # type: ignore[index]
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Spanning regressions (in sample)" in html
    assert "no cap" in html
    assert "cap 5.0x" in html
    assert "not investment advice" in html
    assert "file:ff3_daily.zip" in html

    # A second configuration counts as a second trial; rerunning the same one does not.
    second = _config(tmp_path, paths, out="run2", **{"[5.0, inf]": "[2.0]"})
    result = run_experiment(second, kinds=KINDS, overwrite=False)
    assert result.record["scalars"]["configurations_tried"]["value"] == 2.0
    assert result.record["scalars"]["dsr_trials"]["value"] == 6 * 2 * 2
    again = run_experiment(config, kinds=KINDS, overwrite=True)
    assert again.record["scalars"]["configurations_tried"]["value"] == 2.0
    # Same seed and inputs: identical tables.
    assert again.record["outputs"]["out_of_sample.csv"] == record["outputs"]["out_of_sample.csv"]  # type: ignore[index]


def test_single_variant_has_no_deflated_sharpe(tmp_path: Path, rng: np.random.Generator) -> None:
    paths = _write_files(tmp_path / "data", rng)
    config = _config(
        tmp_path,
        paths,
        **{
            '["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]': '["Mkt-RF"]',
            "[5.0, inf]": "[inf]",
            "[0, 10]": "[0]",
            "demean_daily = false": "demean_daily = true",
        },
    )
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    assert "dsr_probability" not in result.record["scalars"]
    html = (result.output_dir / "report.html").read_text(encoding="utf-8")
    assert "Deflated Sharpe ratio not computed" in html


def test_raw_store_sidecar_is_used_and_checked(tmp_path: Path, rng: np.random.Generator) -> None:
    paths = _write_files(tmp_path / "data", rng)
    path = paths["ff3_daily"]
    content = path.read_bytes()

    def sidecar(dataset: str, sha: str) -> None:
        provenance = Provenance(
            source="ken_french",
            dataset=dataset,
            url=ken_french_url(dataset),
            retrieved_at=datetime(2026, 11, 12, tzinfo=UTC),
            sha256=sha,
            size_bytes=len(content),
            terms="test",
        )
        path.with_name(path.name + ".provenance.json").write_text(
            provenance.to_json(), encoding="utf-8"
        )

    good = hashlib.sha256(content).hexdigest()
    sidecar(INPUTS["ff3_daily"], good)
    result = run_experiment(_config(tmp_path, paths, out="a"), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    html = (result.output_dir / "report.html").read_text(encoding="utf-8")
    assert ken_french_url(INPUTS["ff3_daily"]) in html
    assert "retrieved 2026-11-12" in html

    sidecar(INPUTS["ff3_daily"], "0" * 64)
    result = run_experiment(_config(tmp_path, paths, out="b"), kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "SHA-256 differs" in str(result.record["error"])

    sidecar(INPUTS["ff5_daily"], good)
    result = run_experiment(_config(tmp_path, paths, out="c"), kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "expected ken_french/F-F_Research_Data_Factors_daily" in str(result.record["error"])


def test_leading_missing_values_are_trimmed_inner_ones_fail(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    def leading(daily: pd.DataFrame, monthly: pd.DataFrame) -> None:
        daily.loc[:"1990-03-31", "RMW"] = -99.99
        monthly.loc[:"1990-03-31", "RMW"] = -99.99

    paths = _write_files(tmp_path / "lead", rng, edit=leading)
    result = run_experiment(_config(tmp_path, paths, out="lead"), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    in_sample = pd.read_csv(result.output_dir / "in_sample.csv", index_col="factor")
    assert in_sample.loc["RMW", "start"] == "1990-05-31"
    assert in_sample.loc["Mkt-RF", "start"] == "1990-02-28"

    def inner(daily: pd.DataFrame, monthly: pd.DataFrame) -> None:
        monthly.loc["1995-06-30", "CMA"] = -99.99

    paths = _write_files(tmp_path / "inner", rng, edit=inner)
    result = run_experiment(_config(tmp_path, paths, out="inner"), kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "CMA monthly: missing values inside the sample window" in str(result.record["error"])

    paths = _write_files(tmp_path / "late", rng)
    late = _config(
        tmp_path,
        paths,
        out="late",
        **{"start = 1990-01-01": "start = 2030-01-01", "end = 2007-12-31": "end = 2031-12-31"},
    )
    result = run_experiment(late, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "no data between" in str(result.record["error"])


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"Mom"]', '"Momentum"]', "unknown factors"),
        ('["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]', '["SMB", "SMB"]', "duplicates"),
        ('["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]', "[]", "non-empty list of names"),
        ('["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]', "[1]", "non-empty list of names"),
        ("end = 2007-12-31", "end = 1989-12-31", "start must be before end"),
        ("[5.0, inf]", "[0.0]", "leverage_caps must be positive"),
        ("[5.0, inf]", "[5, 5.0]", "leverage_caps has duplicates"),
        ("[5.0, inf]", '["5"]', "leverage_caps must contain numbers or inf"),
        ("[5.0, inf]", "[nan]", "leverage_caps must contain numbers or inf"),
        ("[5.0, inf]", "5.0", "non-empty list of numbers"),
        ("[0, 10]", "[inf]", "costs_bp must contain numbers"),
        ("[0, 10]", "[-1]", "costs_bp must be >= 0"),
        ("significance = 0.05", "significance = 1.5", "significance must be in"),
        ("burn_in_months = 60", "burn_in_months = 1", "burn_in_months"),
        ("n_resamples = 200", "n_resamples = 20", "n_resamples"),
        ("significance = 0.05", 'significance = 0.05\nregion = "asia"', "region"),
        ("significance = 0.05", "significance = 0.05\nregion = 1", "region"),
    ],
)
def test_parameters_are_validated(
    tmp_path: Path, rng: np.random.Generator, old: str, new: str, message: str
) -> None:
    paths = {k: tmp_path / f"{k}.zip" for k in INPUTS}
    for path in paths.values():
        path.write_bytes(b"x")
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, paths, **{old: new}), kinds=KINDS)


# --------------------------------------------------------------------------- region (13.3b)
def _sidecars(paths: dict[str, Path], region: str) -> None:
    """Write raw-store provenance sidecars naming the region's datasets."""
    for name, path in paths.items():
        content = path.read_bytes()
        dataset = DATASETS[region][name]
        provenance = Provenance(
            source="ken_french",
            dataset=dataset,
            url=ken_french_url(dataset),
            retrieved_at=datetime(2026, 12, 8, tzinfo=UTC),
            sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
            terms="test",
        )
        path.with_name(path.name + ".provenance.json").write_text(
            provenance.to_json(), encoding="utf-8"
        )


def test_regions_map_the_six_inputs_to_their_datasets() -> None:
    """Design note 13.3, step 13.3b: the table of inputs by region."""
    assert set(DATASETS) == set(REGIONS) == {"us", "developed", "europe"}
    assert DATASETS["us"] == INPUTS
    assert dict(DATASETS["developed"]) == {
        "ff3_daily": "Developed_3_Factors_Daily",
        "ff3_monthly": "Developed_3_Factors",
        "ff5_daily": "Developed_5_Factors_Daily",
        "ff5_monthly": "Developed_5_Factors",
        "mom_daily": "Developed_Mom_Factor_Daily",
        "mom_monthly": "Developed_Mom_Factor",
    }
    assert dict(DATASETS["europe"]) == {
        k: v.replace("Developed", "Europe") for k, v in DATASETS["developed"].items()
    }
    for datasets in DATASETS.values():
        assert set(datasets) == set(INPUTS)
        assert set(datasets.values()) <= set(KEN_FRENCH_DATASETS)


def _hand_files(folder: Path, column: str) -> dict[str, Path]:
    """Two months of daily momentum: July +1 %, -1 %; August +2 %, 0, -2 % (the hand example)."""
    folder.mkdir(parents=True, exist_ok=True)
    daily = "\n".join(
        [
            f",{column}",
            "19900702,1.00",
            "19900703,-1.00",
            "19900801,2.00",
            "19900802,0.00",
            "19900803,-2.00",
        ]
    )
    monthly = f",{column}\n199007,0.00\n199008,0.00"
    paths = {}
    for name, body in (("mom_daily", daily), ("mom_monthly", monthly)):
        path = folder / f"{name}.zip"
        path.write_bytes(_zip(f"Synthetic test file.\n\n{body}\n\nCopyright test\n"))
        paths[name] = path
    return paths


def test_hand_example_europe_reads_wml_from_the_files(tmp_path: Path) -> None:
    """Realised variance 0.0002 and 0.0008, so signals 5000 (August) and 1250 (September)."""
    paths = _hand_files(tmp_path / "eu", "WML")
    daily, monthly = read_factor(paths, "Mom", region="europe")
    assert daily.tolist() == pytest.approx([0.01, -0.01, 0.02, 0.0, -0.02])
    assert len(monthly) == 2
    variance = realized_variance(daily, demean=True)
    assert variance.tolist() == pytest.approx([0.0002, 0.0008])
    signal = inverse_variance_signal(variance, lag=1)
    assert signal.loc["1990-08-31"] == pytest.approx(5000.0)
    assert signal.loc["1990-09-30"] == pytest.approx(1250.0)
    # The same files are refused as US files (the US momentum column is Mom), and vice versa.
    with pytest.raises(ParseError, match="columns"):
        read_factor(paths, "Mom", region="us")
    with pytest.raises(ParseError, match="columns"):
        read_factor(_hand_files(tmp_path / "us", "Mom"), "Mom", region="developed")


def test_read_factor_refuses_unknown_factors_and_regions(tmp_path: Path) -> None:
    paths = _hand_files(tmp_path / "eu", "WML")
    with pytest.raises(ValidationError, match="unknown factor 'WML'"):
        read_factor(paths, "WML", region="europe")
    with pytest.raises(ValidationError, match="region must be one of"):
        read_factor(paths, "Mom", region="asia")


def test_europe_run_equals_the_us_run_on_the_same_numbers(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    seed = int(rng.integers(1_000_000))
    us = _write_files(tmp_path / "us", np.random.default_rng(seed))
    eu = _write_files(tmp_path / "eu", np.random.default_rng(seed), mom_column="WML")
    _sidecars(eu, "europe")
    plain = run_experiment(_config(tmp_path, us, out="us"), kinds=KINDS, overwrite=False)
    europe = run_experiment(
        _config(
            tmp_path,
            eu,
            out="eu",
            **{"significance = 0.05": 'significance = 0.05\nregion = "europe"'},
        ),
        kinds=KINDS,
        overwrite=False,
    )
    assert plain.succeeded, plain.record["error"]
    assert europe.succeeded, europe.record["error"]
    for table in ("in_sample.csv", "out_of_sample.csv", "weights.csv"):
        assert (plain.output_dir / table).read_bytes() == (europe.output_dir / table).read_bytes()
    html = (europe.output_dir / "report.html").read_text(encoding="utf-8")
    assert "Europe (Kenneth R. French, Bloomberg data)" in html
    assert "momentum column WML" in html
    assert "every weekday" in html
    assert ken_french_url("Europe_Mom_Factor_Daily") in html
    us_html = (plain.output_dir / "report.html").read_text(encoding="utf-8")
    assert "Bloomberg data" not in us_html  # region absent: the US report as before


def test_region_us_names_itself_and_absent_region_does_not(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    paths = _write_files(tmp_path / "data", rng, months=90)
    short = {"end = 2007-12-31": "end = 1997-06-30", "burn_in_months = 60": "burn_in_months = 24"}
    explicit = run_experiment(
        _config(
            tmp_path,
            paths,
            out="explicit",
            **short,
            **{"significance = 0.05": 'significance = 0.05\nregion = "us"'},
        ),
        kinds=KINDS,
        overwrite=False,
    )
    absent = run_experiment(
        _config(tmp_path, paths, out="absent", **short), kinds=KINDS, overwrite=False
    )
    assert explicit.succeeded, explicit.record["error"]
    assert absent.succeeded, absent.record["error"]
    explicit_html = (explicit.output_dir / "report.html").read_text(encoding="utf-8")
    absent_html = (absent.output_dir / "report.html").read_text(encoding="utf-8")
    assert "US (Kenneth R. French, CRSP data)" in explicit_html
    assert "momentum column Mom" in explicit_html
    assert "CRSP data" not in absent_html
    for table in ("in_sample.csv", "out_of_sample.csv"):
        assert (explicit.output_dir / table).read_bytes() == (
            absent.output_dir / table
        ).read_bytes()


def test_a_developed_file_in_a_europe_run_is_refused(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    paths = _write_files(tmp_path / "data", rng, mom_column="WML")
    _sidecars(paths, "europe")
    _sidecars({"ff3_daily": paths["ff3_daily"]}, "developed")
    config = _config(
        tmp_path, paths, **{"significance = 0.05": 'significance = 0.05\nregion = "europe"'}
    )
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    error = str(result.record["error"])
    assert "provenance says ken_french/Developed_3_Factors_Daily" in error
    assert "expected ken_french/Europe_3_Factors_Daily" in error
