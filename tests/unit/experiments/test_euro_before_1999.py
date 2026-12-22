"""What stands for the euro before 1999, in the runs and the projects (design note 22.16, A1)."""

from __future__ import annotations

import tomllib
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.data.bis import BIS_CPI_DATASET, BIS_FX_DATASET
from qrlab.data.store import RawStore
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.guided import BLOCK_KINDS, stored_inputs
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.lab_projects import project_missing, read_project

EXAMPLE = Path(__file__).parents[3] / "examples" / "lab" / "example-portfolio-lab.qrlab"
BIS_HEADER = (
    "FREQ:Frequency,REF_AREA:Reference area,CURRENCY:Currency,COLLECTION:Collection,"
    "TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value"
)
AREAS = {
    "XM: Euro area": "EUR", "DE: Germany": "EUR", "IT: Italy": "EUR", "BE: Belgium": "EUR",
    "GB: United Kingdom": "GBP", "CH: Switzerland": "CHF", "JP: Japan": "JPY", "CA: Canada": "CAD",
    "AU: Australia": "AUD", "SE: Sweden": "SEK", "NO: Norway": "NOK", "DK: Denmark": "DKK",
    "NZ: New Zealand": "NZD",
}  # fmt: skip


def _zip(path: Path, member: str, text: str) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, text)
    return path


def _files(folder: Path) -> dict[str, Path]:
    """Write a US market of 2 % a month and a euro of 1.10 dollars, then 1.12 from December 1998."""
    months = [f"{m:%Y%m}" for m in pd.period_range("1998-06", "1999-03", freq="M")]
    factors = "Synthetic.\r\n\r\n,Mkt-RF,SMB,HML,RF\r\n" + "".join(
        f"{m},    1.50,    0.00,    0.00,    0.50\r\n" for m in months
    )
    days = "".join(
        f"{d:%Y-%m-%d},1.12,\n" for d in reversed(pd.bdate_range("1999-01-04", "1999-04-01"))
    )
    rates = [
        f"M: Monthly,{area},{code}: x,E: End of period,{month},"
        f"{1 / (1.12 if month >= '1998-12' else 1.10):.10f}"
        for area, code in AREAS.items()
        for month in (f"{m:%Y-%m}" for m in pd.period_range("1974-05", "1999-03", freq="M"))
    ]
    return {
        "kf_us": _zip(folder / "us.zip", "F-F_Research_Data_Factors.csv", factors),
        "ecb_fx": _zip(folder / "ecb.zip", "eurofxref-hist.csv", "Date,USD,\n" + days),
        "bis_fx": _zip(
            folder / "bis.zip", f"{BIS_FX_DATASET}_csv_flat.csv", "\n".join([BIS_HEADER, *rates])
        ),
    }


def _config(tmp: Path, euro: str | None, *, drop: str = "") -> Path:
    files = {k: v for k, v in _files(tmp).items() if k != drop}
    line = "" if euro is None else f'euro_before_1999 = "{euro}"\n'
    path = tmp / "config.toml"
    path.write_text(
        '[experiment]\nname = "a"\nkind = "asset_history"\nhypothesis = "descriptive"\n\n[inputs]\n'
        + "".join(f'{k} = "{v.as_posix()}"\n' for k, v in files.items())
        + '\n[parameters]\nblocks = ["us_equity"]\ncurrency = "EUR"\nreal = false\n'
        + line
        + f'\n[output]\ndirectory = "{(tmp / "out").as_posix()}"\n',
        encoding="utf-8",
    )
    return path


def _returns(tmp: Path) -> pd.Series:
    return pd.read_csv(tmp / "out" / "returns.csv", index_col=0)["us_equity"]


def test_a_run_in_euros_goes_back_before_1999_by_hand(tmp_path: Path) -> None:
    """The note's example: 2 % in dollars, the euro from 1.10 to 1.12: 0.17857 %."""
    result = run_experiment(_config(tmp_path, "ecu"), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    returns = _returns(tmp_path)
    assert returns.index[0] == "1998-06-30"
    assert returns["1998-11-30"] == pytest.approx(0.02)
    assert returns["1998-12-31"] == pytest.approx(1.02 * 1.10 / 1.12 - 1, abs=1e-9)
    assert returns["1998-12-31"] == pytest.approx(0.0017857, abs=1e-7)
    assert returns["1999-01-31"] == pytest.approx(0.02)  # from the BIS's December to the ECB's
    notice = (tmp_path / "out" / "NOTICE.txt").read_text(encoding="utf-8")
    assert "Nobody held a euro before 1999" in notice
    assert "the ECU, which became the euro one to one" in notice


def test_nothing_changes_unless_it_is_asked_for(tmp_path: Path) -> None:
    config = _config(tmp_path, None, drop="bis_fx")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    assert _returns(tmp_path).index[0] == "1999-02-28"
    assert "before 1999" not in (tmp_path / "out" / "NOTICE.txt").read_text(encoding="utf-8")


def test_the_choice_and_its_file_are_checked(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="euro_before_1999 must be one of"):
        validate_experiment(_config(tmp_path, "franc"), kinds=KINDS)
    with pytest.raises(ValidationError, match=r"need \['bis_fx'\]"):
        validate_experiment(_config(tmp_path, "mark", drop="bis_fx"), kinds=KINDS)


def test_every_analysis_on_blocks_takes_it(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    kinds = [k for k in BLOCK_KINDS if "currency" in KINDS[k].parameters]
    assert len(kinds) == 7
    for name in kinds:
        assert "euro_before_1999" in KINDS[name].optional_parameters, name
        schema = KINDS[name].schema
        assert schema is not None
        field = next(f for f in schema.parameters if f.key == "euro_before_1999")
        assert field.choices == ("none", "ecu", "mark", "lira")
        asked = {"blocks": ["us_equity"], "currency": "EUR", "real": True, "history": {}}
        needs = stored_inputs(name, asked | {"euro_before_1999": "lira"}, store).missing
        assert set(needs) - set(stored_inputs(name, asked, store).missing) <= {
            BIS_FX_DATASET, BIS_CPI_DATASET,
        }  # fmt: skip
        assert BIS_FX_DATASET in needs, name


# ------------------------------------------------------------------------------ a project
def _project(tmp: Path, line: str, version: int = 4) -> Path:
    text = EXAMPLE.read_text(encoding="utf-8").replace("format = 1", f"format = {version}")
    path = tmp / "p.qrlab"
    path.write_text(text.replace('currency = "EUR"', f'currency = "EUR"\n{line}'), encoding="utf-8")
    return path


def test_a_project_sets_it_for_every_analysis(tmp_path: Path) -> None:
    plain = read_project(EXAMPLE)
    assert plain.euro_before_1999 == "none"
    project = read_project(_project(tmp_path, 'euro_before_1999 = "ecu"'))
    assert project.euro_before_1999 == "ecu"
    more = set(project_missing(project, tmp_path)) - set(project_missing(plain, tmp_path))
    assert more == {BIS_FX_DATASET, BIS_CPI_DATASET}


def test_a_project_checks_the_choice_and_its_format(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match=r"euro_before_1999 needs format 4 in \[project\]"):
        read_project(_project(tmp_path, 'euro_before_1999 = "ecu"', 3))
    with pytest.raises(ValidationError, match="euro_before_1999 must be one of"):
        read_project(_project(tmp_path, 'euro_before_1999 = "franc"'))
    text = EXAMPLE.read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    assert "history" in raw["analyses"]
    path = tmp_path / "q.qrlab"
    path.write_text(
        text.replace("[analyses.history]", '[analyses.history]\neuro_before_1999 = "ecu"'),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match=r"\['euro_before_1999'\]: the project's"):
        read_project(path)
