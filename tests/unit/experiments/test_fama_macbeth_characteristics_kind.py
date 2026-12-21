"""Kind ``fama_macbeth_characteristics`` on synthetic Ken French files (design note 19.3b)."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labelled import assert_labelled
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.ken_french import (
    AVERAGE_FIRM_SIZE,
    AVERAGE_MARKET_CAP,
    EQUAL_WEIGHTED_MONTHLY,
    KEN_FRENCH_DATASETS,
    NUMBER_OF_FIRMS,
    VALUE_WEIGHTED_MONTHLY,
    parse_ken_french,
    parse_ken_french_table,
)
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds._studies import ken_french_provenance
from qrlab.stats import characteristic_premia

IND49, P25, FF3 = "49_Industry_Portfolios", "25_Portfolios_5x5", "F-F_Research_Data_Factors"
FIRST, MONTHS = "1999-01-31", 84  # every file: 1999-01 to 2005-12
LATE = {"Soda": 30, "Hlth": 12}  # these industries have no firms in their first months


# ---------------------------------------------------------------------------- synthetic files
def _zip(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("file.csv", text.replace("\n", "\r\n").encode("latin-1"))
    return buffer.getvalue()


def _rows(frame: pd.DataFrame, date_format: str) -> list[str]:
    dates = pd.DatetimeIndex(frame.index).strftime(date_format)
    return [
        when + "," + ",".join("-99.99" if np.isnan(v) else f"{v:9.2f}" for v in row)
        for when, row in zip(dates, frame.to_numpy(), strict=True)
    ]


def _section(title: str, frame: pd.DataFrame) -> str:
    return "\n".join([f"  {title}", "," + ",".join(frame.columns), *_rows(frame, "%Y%m")])


def _write_files(
    folder: Path, rng: np.random.Generator, *, hole: int | None = None
) -> dict[str, Path]:
    """Write the 49 industries, the 25 portfolios and the three-factor file.

    With ``hole``, 45 industries have no return in that month (counted from 0).
    """
    months = pd.date_range(FIRST, periods=MONTHS, freq="ME")
    rf = pd.Series(np.round(0.10 + 0.05 * (np.arange(MONTHS) % 7), 2), index=months)
    factors = pd.DataFrame(
        rng.normal([0.5, 0.2, 0.3], [4.0, 3.0, 3.0], (MONTHS, 3)),
        index=months,
        columns=["Mkt-RF", "SMB", "HML"],
    ).round(2)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {FF3: folder / f"{FF3}_CSV.zip"}
    lines = ["Synthetic factor file (qrlab test).", "", "," + ",".join([*factors.columns, "RF"])]
    lines += [*_rows(factors.assign(RF=rf), "%Y%m"), "", "Copyright synthetic", ""]
    paths[FF3].write_bytes(_zip("\n".join(lines)))
    for dataset, title in ((IND49, AVERAGE_FIRM_SIZE), (P25, AVERAGE_MARKET_CAP)):
        columns = list(KEN_FRENCH_DATASETS[dataset].columns)
        n = len(columns)
        size = np.exp(rng.normal(6.0, 1.5, n) + np.cumsum(rng.normal(0, 0.05, (MONTHS, n)), 0))
        lagged = np.vstack([np.full(n, np.nan), np.log(size[:-1])])
        returns = 1.5 - 0.15 * lagged + rf.to_numpy()[:, None] + rng.normal(0, 3.0, (MONTHS, n))
        returns[0] = rng.normal(1.0, 3.0, n)
        firms = np.full((MONTHS, n), 25.0)
        if dataset == IND49:
            for name, months_out in LATE.items():
                j = columns.index(name)
                returns[:months_out, j] = size[:months_out, j] = np.nan
                firms[:months_out, j] = 0.0
            if hole is not None:
                returns[hole, :45] = np.nan
        frames = {
            VALUE_WEIGHTED_MONTHLY: returns,
            EQUAL_WEIGHTED_MONTHLY: returns * 1.1,
            NUMBER_OF_FIRMS: firms,
            title: size,
        }
        parts = ["  Synthetic portfolio file.\n  Missing data are indicated by -99.99 or -999.\n"]
        for name, values in frames.items():
            parts.append(_section(name, pd.DataFrame(values, index=months, columns=columns)))
        paths[dataset] = folder / f"{dataset}_CSV.zip"
        paths[dataset].write_bytes(_zip("\n\n".join(parts) + "\n\n"))
    return paths


PARAMETERS = """
[parameters]
test_assets = "industries_49"
weighting = "value"
characteristics = ["log_size"]
lag = 1
min_assets = 10
start = 1999-03-01
end = 2005-12-31
intercept = true
hac_lags = 0
"""


def _config(
    tmp: Path,
    files: dict[str, Path],
    *,
    portfolios: str = IND49,
    out: str = "run",
    replace: Mapping[str, str] | None = None,
) -> Path:
    body = PARAMETERS
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    text = (
        '[experiment]\nname = "fmc"\nkind = "fama_macbeth_characteristics"\n'
        'hypothesis = "Descriptive: the size premium across portfolios that enter and leave"\n\n'
        f'[inputs]\nportfolios = "{files[portfolios].as_posix()}"\n'
        f'factors = "{files[FF3].as_posix()}"\n{body}\n'
        f'[output]\ndirectory = "{(tmp / "results" / out).as_posix()}"\n'
    )
    path = tmp / f"fmc-{out}.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path: Path, rng: np.random.Generator) -> dict[str, Path]:
    return _write_files(tmp_path / "data", rng)


def _read(folder: Path, table: str) -> pd.DataFrame:
    return pd.read_csv(folder / f"{table}.csv", index_col=0)


def _expected(
    files: dict[str, Path], dataset: str, size_title: str, *, start: str, lag: int, **kwargs: object
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the excess returns and the log size the kind should build, by hand."""
    path = files[dataset]
    provenance = ken_french_provenance(path, dataset)
    content = path.read_bytes()
    returns = parse_ken_french(
        content, provenance, frequency=Frequency.MONTHLY, section=VALUE_WEIGHTED_MONTHLY
    ).data
    size = parse_ken_french_table(
        content, provenance, frequency=Frequency.MONTHLY, section=size_title
    )
    rf = parse_ken_french(
        files[FF3].read_bytes(), ken_french_provenance(files[FF3], FF3), frequency=Frequency.MONTHLY
    ).data["RF"]
    begin = pd.Timestamp(start) + pd.offsets.MonthEnd(0) - pd.offsets.MonthEnd(lag)
    window = slice(begin, "2005-12-31")
    return returns.loc[window].sub(rf.loc[window], axis=0), size.loc[window].apply(np.log)


# ---------------------------------------------------------------------------- one route, two ways
@pytest.mark.parametrize(("lag", "lags", "start"), [(1, 0, "1999-03-01"), (3, 2, "1999-05-01")])
def test_the_kind_equals_the_library(
    tmp_path: Path, files: dict[str, Path], lag: int, lags: int, start: str
) -> None:
    replace = {"lag = 1": f"lag = {lag}", "hac_lags = 0": f"hac_lags = {lags}",
               "start = 1999-03-01": f"start = {start}"}  # fmt: skip
    config = _config(tmp_path, files, replace=replace)
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    excess, log_size = _expected(files, IND49, AVERAGE_FIRM_SIZE, start=start, lag=lag)
    expected = characteristic_premia(
        excess, {"log_size": log_size}, lag=lag, intercept=True, hac_lags=lags, min_assets=10
    )
    out = result.output_dir
    premia = _read(out, "premia")
    assert list(premia.index) == ["const", "log_size"]
    np.testing.assert_array_equal(premia.to_numpy(), expected.table.to_numpy())
    per_period = _read(out, "per_period")
    assert per_period.index[0] == f"{pd.Timestamp(start) + pd.offsets.MonthEnd(0):%Y-%m-%d}"
    np.testing.assert_array_equal(
        per_period[["const", "log_size"]].to_numpy(), expected.gammas.to_numpy()
    )
    np.testing.assert_array_equal(per_period["portfolios"], expected.n_assets.to_numpy())
    np.testing.assert_array_equal(per_period["r_squared"], expected.r_squared.to_numpy())
    assets = _read(out, "assets")
    assert list(assets.index) == list(KEN_FRENCH_DATASETS[IND49].columns)
    np.testing.assert_array_equal(assets["pricing_error"], expected.pricing_errors.to_numpy())
    np.testing.assert_array_equal(assets["months"], expected.periods_per_asset.to_numpy())
    scalars = result.record["scalars"]
    assert scalars["log_size_premium"]["value"] == expected.table.loc["log_size", "premium"]
    assert scalars["log_size_tvalue"]["value"] == expected.table.loc["log_size", "tvalue"]
    assert scalars["months"]["value"] == len(expected.gammas) == (82 if lag == 1 else 80)
    assert scalars["mean_r_squared"]["value"] == expected.mean_r_squared


def test_industries_with_no_firms_are_absent_in_those_months(
    tmp_path: Path, files: dict[str, Path]
) -> None:
    result = run_experiment(_config(tmp_path, files), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    assets = _read(result.output_dir, "assets")
    # Returns from 1999-03 (month 3) to 2005-12 (month 84): 82 months, each on the size before.
    # Soda has a return from month 31 and a size from month 31, so returns from month 32 count.
    assert assets.loc["Soda", "months"] == 84 - 31
    assert assets.loc["Hlth", "months"] == 84 - 13
    assert assets.loc["Agric", "months"] == 82
    per_period = _read(result.output_dir, "per_period")
    assert per_period.loc["1999-03-31", "portfolios"] == 47
    assert per_period.loc["2005-12-31", "portfolios"] == 49
    excess, log_size = _expected(files, IND49, AVERAGE_FIRM_SIZE, start="1999-03-01", lag=1)
    soda = excess["Soda"].loc["2001-08-31":]
    assert assets.loc["Soda", "mean_excess_return"] == pytest.approx(soda.mean(), abs=1e-15)
    assert assets.loc["Soda", "mean_log_size"] == pytest.approx(
        log_size["Soda"].loc["2001-07-31":"2005-11-30"].mean(), abs=1e-12
    )


def test_short_months_are_skipped_and_listed(tmp_path: Path, files: dict[str, Path]) -> None:
    result = run_experiment(
        _config(tmp_path, files, replace={"min_assets = 10": "min_assets = 48"}),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    skipped = _read(result.output_dir, "skipped")
    # 47 industries until Hlth's first return on a known size (month 14): months 3 to 13.
    assert list(skipped.index) == [f"{d:%Y-%m-%d}" for d in pd.date_range(
        "1999-03-31", "2000-01-31", freq="ME")]  # fmt: skip
    assert skipped["reason"].str.contains("47 assets, fewer than min_assets 48").all()
    assert result.record["scalars"]["skipped_months"]["value"] == 11
    assert result.record["scalars"]["months"]["value"] == 71


def test_a_size_dated_after_a_return_changes_nothing(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    """Rewriting the last month's size, which no return follows, leaves every number alone."""
    files = _write_files(tmp_path / "a", rng)
    first = run_experiment(_config(tmp_path, files, out="a"), kinds=KINDS, overwrite=False)
    path = files[IND49]
    text = zipfile.ZipFile(path).read("file.csv").decode("latin-1")
    size_part = text.split(AVERAGE_FIRM_SIZE)[1]
    last = next(line for line in size_part.splitlines() if line.startswith("200512,"))
    changed = "200512," + ",".join("   999.00" for _ in range(49))
    path.write_bytes(_zip(text.replace(last, changed).replace("\r\n", "\n")))
    second = run_experiment(_config(tmp_path, files, out="b"), kinds=KINDS, overwrite=False)
    assert first.succeeded
    assert second.succeeded
    for table in ("premia", "per_period", "assets"):
        pd.testing.assert_frame_equal(
            _read(first.output_dir, table), _read(second.output_dir, table)
        )


def test_the_25_portfolios_use_their_market_cap(tmp_path: Path, files: dict[str, Path]) -> None:
    config = _config(tmp_path, files, portfolios=P25, replace={'"industries_49"': '"size_bm_25"'})
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    excess, log_size = _expected(files, P25, AVERAGE_MARKET_CAP, start="1999-03-01", lag=1)
    expected = characteristic_premia(
        excess, {"log_size": log_size}, lag=1, intercept=True, hac_lags=0, min_assets=10
    )
    premia = _read(result.output_dir, "premia")
    np.testing.assert_array_equal(premia.to_numpy(), expected.table.to_numpy())
    assert _read(result.output_dir, "skipped").empty


def test_outputs_are_in_sample_labelled_and_say_what_they_are(
    tmp_path: Path, files: dict[str, Path]
) -> None:
    result = run_experiment(
        _config(tmp_path, files, replace={"min_assets = 10": "min_assets = 48"}),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    record = result.record
    assert_labelled(record, result.output_dir)
    for name in ("premia", "per_period", "cumulative", "assets", "skipped"):
        assert record["outputs"][f"{name}.csv"]["tag"] == "in_sample"
    assert {v["tag"] for v in record["scalars"].values()} == {"in_sample"}
    notice = record["notice"]
    for words in (
        "in sample",
        "per month",
        "not annualised",
        "1 month(s) before",
        "no Shanken correction",
        "reversal",
        "fewer than 48",
        "not investment advice",
    ):
        assert words in notice, words  # fmt: skip


# ---------------------------------------------------------------------------- refusals
@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("lag = 1", "lag = 0", "lag"),
        ('characteristics = ["log_size"]', 'characteristics = ["book_to_market"]', "among"),
        ('characteristics = ["log_size"]', "characteristics = []", "non-empty"),
        ('characteristics = ["log_size"]', 'characteristics = ["log_size", "log_size"]', "twice"),
        ("start = 1999-03-01", "start = 2006-03-01", "before end"),
        ('"industries_49"', '"industries_12"', "test_assets"),
    ],
)
def test_bad_parameters_are_refused(
    tmp_path: Path, files: dict[str, Path], old: str, new: str, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, files, replace={old: new}), kinds=KINDS)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("start = 1999-03-01", "start = 1999-01-01", "does not include"),  # no size before
        ("min_assets = 10", "min_assets = 2", "min_assets must be above the 2 coefficients"),
        ("min_assets = 10", "min_assets = 50", "no period has min_assets 50"),
    ],
)
def test_runs_that_cannot_be_computed_fail_with_the_reason(
    tmp_path: Path, files: dict[str, Path], old: str, new: str, message: str
) -> None:
    result = run_experiment(
        _config(tmp_path, files, replace={old: new}), kinds=KINDS, overwrite=False
    )
    assert not result.succeeded
    assert message in result.record["error"]


def test_a_gap_with_newey_west_lags_is_refused(tmp_path: Path, rng: np.random.Generator) -> None:
    """A short month between kept ones is listed without lags, and refused with them."""
    files = _write_files(tmp_path / "data", rng, hole=40)
    plain = run_experiment(_config(tmp_path, files, out="plain"), kinds=KINDS, overwrite=False)
    assert plain.succeeded, plain.record["error"]
    assert list(_read(plain.output_dir, "skipped").index) == ["2002-05-31"]
    lagged = run_experiment(
        _config(tmp_path, files, out="lagged", replace={"hac_lags = 0": "hac_lags = 2"}),
        kinds=KINDS,
        overwrite=False,
    )
    assert not lagged.succeeded
    assert "a skipped period inside the kept ones (2002-05-31)" in lagged.record["error"]
