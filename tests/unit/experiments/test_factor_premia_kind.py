"""Kind ``factor_premia`` on its example, and single countries' share factors (note 22.22, D)."""

from __future__ import annotations

import csv
import io
import json
import tomllib
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.data import jkp
from qrlab.data.store import RawStore
from qrlab.experiments import run_experiment
from qrlab.experiments.answers import answer
from qrlab.experiments.examples import create_example_workspace
from qrlab.experiments.guided import stored_inputs
from qrlab.experiments.headlines import bar_plan
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _factor_files as ff
from qrlab.experiments.kinds.factor_premia import FACTORS
from qrlab.experiments.labels._economy import ALL_FACTORS, REGIONS

NOW = datetime(2026, 12, 31, tzinfo=UTC)
ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
BLOCKS = ROOT / "examples" / "data" / "blocks"
GOOD: dict[str, object] = {
    "areas": ["italy"], "factors": ["market"], "hac_lags": 0, "correction": "holm", "alpha": 0.05,
}  # fmt: skip


def _run(tmp: Path, name: str, *changes: tuple[str, str]) -> dict[str, Any]:
    text = (CONFIGS / name).read_text(encoding="utf-8")
    given = tomllib.loads(text)["output"]["directory"]
    out = tmp / "out"
    text = text.replace(f'"{given}"', f'"{out.as_posix()}"')
    text = text.replace('"../../', f'"{ROOT.as_posix()}/')
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new)
    config = tmp / name
    config.write_text(text, encoding="utf-8")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    return {**{p.stem: pd.read_csv(p) for p in out.glob("*.csv")}, "record": record, "out": out,
            "notice": (out / "NOTICE.txt").read_text(encoding="utf-8")}  # fmt: skip


def _returns(name: str, factor: str) -> list[float]:
    """Read one factor of a file without the library."""
    with zipfile.ZipFile(BLOCKS / name) as archive:
        rows = csv.DictReader(io.StringIO(archive.read(archive.namelist()[0]).decode()))
        return [float(row["ret"]) for row in rows if row["name"] == factor]


def test_the_averages_are_those_of_the_files(tmp_path: Path) -> None:
    run = _run(tmp_path, "example_factor_premia.toml")
    table = run["premia"].set_index(["area", "factor"])
    assert len(table) == 18
    assert list(table.index[:2]) == [("italy", "market"), ("italy", "low_risk")]
    italy = _returns("jkp_ita_themes.zip", "value")
    row = table.loc[("italy", "value")]
    assert row["months"] == len(italy) == 204
    assert row["premium"] == pytest.approx(12 * float(np.mean(italy)))
    assert row["volatility"] == pytest.approx(float(np.std(italy, ddof=1)) * 12**0.5)
    assert (table["adjusted_pvalue"] >= table["pvalue"]).all()
    assert (table["significant"] == (table["adjusted_pvalue"] <= 0.05)).all()
    grown = run["cumulative"].set_index(["area", "date"])["value"]
    assert grown[("italy", "2021-12-31")] == pytest.approx(float(np.prod(1 + np.array(italy))))
    periods = run["periods"].set_index(["area", "factor"]).loc[("italy", "value")]
    assert (periods["months_before"], periods["months_after"]) == (96, 108)
    assert periods["premium_after"] == pytest.approx(12 * float(np.mean(italy[96:])))
    assert run["record"]["scalars"]["averages"]["value"] == 18
    assert "allow for the 18 averages of this run (holm)" in run["notice"]
    said = answer(run["out"])
    assert said is not None
    assert "18" in said.it
    assert bar_plan("factor_premia", run["premia"]) is not None


def test_nothing_found_is_said_plainly(tmp_path: Path) -> None:
    run = _run(tmp_path, "example_factor_premia.toml", ("alpha = 0.05", "alpha = 0.0000001"),
               ("split = 2013-01-01\n", "start = 2015-01-01\nend = 2018-12-31\n"))  # fmt: skip
    assert "periods" not in run
    assert run["premia"]["months"].unique().tolist() == [48]
    said = answer(run["out"])
    assert said is not None
    assert said.en == (
        "None of the 18 averages can be told from luck, once corrected for how many are tried."
    )


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"areas": []}, "at least one"),
        ({"areas": ["mars"]}, "unknown"),
        ({"areas": ["italy", "italy"]}, "listed twice"),
        ({"areas": list(jkp.JKP_AREAS)[:7]}, "at most 6"),
        ({"factors": ["luck"]}, "unknown"),
        ({"alpha": 1.0}, "between 0 and 1"),
        ({"correction": "none"}, "correction"),
        ({"hac_lags": -1}, "hac_lags"),
    ],
)
def test_wrong_settings_are_refused(changes: dict[str, object], words: str) -> None:
    with pytest.raises(ValidationError, match=words):
        KINDS["factor_premia"].parse({**GOOD, **changes})


def test_the_files_of_the_areas_are_found(tmp_path: Path) -> None:
    store = RawStore(create_example_workspace(ROOT, tmp_path / "ws", now=NOW) / "data")
    assert set(stored_inputs("factor_premia", GOOD, store).found) == {"jkp_ita_market"}
    more = {**GOOD, "areas": ["italy", "japan"], "factors": ["value"]}
    found = stored_inputs("factor_premia", more, store)
    assert set(found.found) == {"jkp_ita_themes"}
    assert found.missing == ("jkp_jpn_themes",)
    kind = KINDS["factor_premia"]
    assert kind.check_inputs is not None
    with pytest.raises(ValidationError, match="jkp_jpn_themes"):
        kind.check_inputs(kind.parse(more), frozenset(found.found))


def test_every_area_and_factor_has_a_name() -> None:
    assert set(REGIONS) == set(jkp.JKP_AREAS)
    assert set(ALL_FACTORS) == set(FACTORS)


# ------------------------------------------------------------ the explain lab, by country
def test_a_portfolio_explained_by_one_countrys_shares(tmp_path: Path) -> None:
    files = "\n".join(
        f'{name} = "../../examples/data/blocks/{file}"'
        for name, file in (
            ("market_italy", "jkp_ita_market.zip"), ("themes_italy", "jkp_ita_themes.zip"),
            ("factors_us", "five.zip"),
        )
    )  # fmt: skip
    # The US file with the Treasury bill, made up: 0.1 % every month.
    months = [f"{y}{m:02d}" for y in range(2014, 2022) for m in range(1, 13)]
    rows = [f"{month},1.00,0.10,0.20,0.30,0.40,0.10" for month in months]
    text = "\n".join(["Made up", "", ",Mkt-RF,SMB,HML,RMW,CMA,RF", *rows, ""])
    five = tmp_path / "five.zip"
    with zipfile.ZipFile(five, "w") as archive:
        archive.writestr("F-F_Research_Data_5_Factors_2x3.csv", text)
    run = _run(
        tmp_path, "example_explain_lab.toml",
        ('factors_developed = "' + ROOT.as_posix() + '/examples/data/blocks/'
         'Developed_5_Factors_CSV.zip"', files.replace('"../../', f'"{ROOT.as_posix()}/')),
        ('momentum_developed = "' + ROOT.as_posix() + '/examples/data/blocks/'
         'Developed_Mom_Factor_CSV.zip"\n', ""),
        (f"{ROOT.as_posix()}/examples/data/blocks/five.zip", five.as_posix()),
        ('region = "developed"', 'region = "italy"'),
    )  # fmt: skip
    assert run["exposures"]["factor"].tolist()[:6] == list(ff.SHARES)
    assert "Global Factor Data's" in run["notice"]
    assert "Kenneth French's" not in run["notice"]


def test_a_single_countrys_factors_wear_the_same_names() -> None:
    assert ff.share_files("italy", ["market"]) == (
        "jkp_ita_market", "F-F_Research_Data_5_Factors_2x3",
    )  # fmt: skip
    assert "jkp_ita_themes" in ff.share_files("italy", ["market", "value"])
    assert len(ff.share_files("developed", ["market", "value"])) == 1
    assert not {"united_states", "developed"} & set(ff.SINGLE)  # Kenneth French's have them
