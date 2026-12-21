"""Portfolio Lab projects: the file, the configs it stands for and the comparison (note 14.6a)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import shutil
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from qrlab.cli import CANCELLED, CONFIG_ERROR, OK, RUN_FAILED, main
from qrlab.core.errors import ValidationError
from qrlab.data.automated import AUTOMATED
from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.lab_projects import (
    ANALYSES,
    lab_comparison,
    lab_statuses,
    project_configs,
    project_workspace,
    read_project,
    write_comparison,
    write_project_configs,
)
from qrlab.experiments.workspace import create_workspace

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "examples" / "lab" / "example-portfolio-lab.qrlab"
BLOCK_FILES = ROOT / "examples" / "data" / "blocks"
FILES = {
    "Developed_3_Factors": "Developed_3_Factors_CSV.zip",
    "eurofxref-hist": "eurofxref-hist.zip",
    "eonia": "eonia.csv",
    "estr": "estr.csv",
    "hicp_euro_area": "hicp_euro_area.csv",
    "yc_aaa_spot_9y": "yc_aaa_spot_9y.csv",
    "yc_aaa_spot_10y": "yc_aaa_spot_10y.csv",
}
WHEN = datetime(2026, 11, 18, 12, tzinfo=UTC)
RUNS = [
    "history-balanced", "history-growth", "history-cautious", "future", "check-balanced",
    "check-growth", "check-cautious", "shocks", "construction",
]  # fmt: skip


def _put(store: RawStore, dataset: str, content: bytes, when: datetime = WHEN) -> Path:
    provenance = Provenance(
        source=b.source_of(dataset),
        dataset=dataset,
        url=f"file:{dataset}",
        retrieved_at=when,
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms="synthetic example data",
    )
    return store.put(content, provenance).path


def _workspace(root: Path, project_text: str | None = None, *, skip: str = "") -> Path:
    """Build a workspace with the example data in its raw store and the project in lab/."""
    create_workspace(root)
    store = RawStore(root / "data")
    for dataset, name in FILES.items():
        if dataset != skip:
            _put(store, dataset, (BLOCK_FILES / name).read_bytes())
    (root / "lab").mkdir()
    project = root / "lab" / EXAMPLE.name
    project.write_text(project_text or EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    return project


def _edit(**replace: str) -> str:
    text = EXAMPLE.read_text(encoding="utf-8")
    for old, new in replace.items():
        assert old in text, old
        text = text.replace(old, new)
    return text


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the example project after running it once from the command line."""
    root = tmp_path_factory.mktemp("ran")
    project = _workspace(root)
    assert main(["lab", str(project)]) == OK
    return project


# ------------------------------------------------------------------------------ the file
def test_read_the_example() -> None:
    project = read_project(EXAMPLE)
    assert project.id == "example-portfolio-lab"
    assert project.name == "Three candidates, euro investor"
    assert project.seed == 20261118
    assert project.blocks == ("developed_equity", "euro_gov_10y", "euro_cash")
    assert (project.currency, project.real) == ("EUR", True)
    assert list(project.candidates) == ["balanced", "growth", "cautious"]
    assert list(project.analyses) == list(ANALYSES)  # in the fixed order
    assert project.analyses["shocks"]["value"] == 100000


TABLES = '[project]\nformat = 1\nname = "p"\nseed = 1\n'


@pytest.mark.parametrize(
    ("replace", "message"),
    [
        ({"format = 1": "format = 4"}, "written in format 4; this program reads format 3"),
        ({"format = 1": "format = 0"}, "format must be a whole number"),
        ({"format = 1": 'format = "1"'}, "format must be a whole number"),
        ({'name = "Three candidates, euro investor"': 'name = " "'}, "name must be non-empty"),
        ({"seed = 20261118": "seed = -1"}, "seed must be a whole number"),
        ({"real = true": 'real = "yes"'}, "real must be true or false"),
        ({'currency = "EUR"': "currency = 3"}, "currency must be text"),
        (
            {'blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]': "blocks = []"},
            "non-empty list",
        ),
        (
            {
                'blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]': (
                    'blocks = ["developed_equity", "developed_equity"]'
                )
            },
            "listed twice",
        ),
        (
            {
                'blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]': (
                    'blocks = ["developed_equity", "euro_gov_10y", "euro_cash", "moon_rocks"]'
                )
            },
            "moon_rocks",
        ),
        (
            {
                "balanced = { developed_equity = 0.6, euro_gov_10y = 0.4 }": (
                    "balanced = { developed_equity = 0.6, euro_gov_10y = 0.3 }"
                )
            },
            "candidate balanced",
        ),
        ({"balanced = {": '"bal anced" = {'}, "a candidate's name may use"),
        ({"[analyses.history]": "[analyses.past]"}, r"unknown \['past'\]"),
        (
            {"capital_gains_tax = 0.26\ninitial_value": "currency = 'EUR'\ninitial_value"},
            r"\['currency'\]: the project's \[portfolio\]",
        ),
        (
            {"capital_gains_tax = 0.26\ninitial_value": "own_series = {}\ninitial_value"},
            "own series stay on the history lab's screen",
        ),
    ],
)
def test_refusals(tmp_path: Path, replace: dict[str, str], message: str) -> None:
    path = tmp_path / "p.qrlab"
    path.write_text(_edit(**replace), encoding="utf-8")
    with pytest.raises(ValidationError, match=message):
        read_project(path)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not toml [", "cannot be read as TOML"),
        (TABLES, "portfolio"),
        (
            "project = 3\nportfolio = 3\ncandidates = 3\nanalyses = 3\n",
            r"\[project\] must be a table",
        ),
        (
            TABLES + '[portfolio]\nblocks = ["euro_cash"]\ncurrency = "EUR"\nreal = true\n'
            "[candidates]\nc = { euro_cash = 1 }\n[analyses]\n",
            "choose at least one analysis",
        ),
        (
            TABLES + '[portfolio]\nblocks = ["euro_cash"]\ncurrency = "EUR"\nreal = true\n'
            "[candidates]\nc = { euro_cash = 1 }\n[analyses]\nshocks = 3\n",
            r"\[analyses.shocks\] must be a table",
        ),
        (
            "portfolio = 3\n" + TABLES + "[candidates]\nc = { euro_cash = 1 }\n[analyses]\n",
            r"\[portfolio\] must be a table",
        ),
    ],
)
def test_malformed_files(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "p.qrlab"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValidationError, match=message):
        read_project(path)


def test_file_names(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match=r"ends in \.qrlab"):
        read_project(tmp_path / "p.toml")
    bad = tmp_path / "my plan.qrlab"
    bad.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValidationError, match="file name may use letters"):
        read_project(bad)
    with pytest.raises(ValidationError, match="cannot be read"):
        read_project(tmp_path / "missing.qrlab")
    loose = tmp_path / "plans" / EXAMPLE.name
    loose.parent.mkdir()
    loose.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValidationError, match="not in a workspace's lab/ folder"):
        project_workspace(read_project(loose))


# --------------------------------------------------------------------------- the configs
def test_the_configs_the_project_stands_for(tmp_path: Path) -> None:
    project_path = _workspace(tmp_path / "ws")
    project = read_project(project_path)
    workspace = project_workspace(project)
    assert workspace == (tmp_path / "ws").resolve()
    texts = project_configs(project, workspace)
    assert list(texts) == [f"{run}.toml" for run in RUNS]
    assert project_configs(project, workspace) == texts  # deterministic
    # The shock lab reads no data: its config, written by hand, byte for byte.
    assert texts["shocks.toml"] == (
        "[experiment]\n"
        'name = "example-portfolio-lab-shocks"\n'
        'kind = "shock_lab"\n'
        "hypothesis = \"Portfolio Lab project 'Three candidates, euro investor': shocks\"\n"
        "\n[inputs]\n"
        "\n[parameters]\n"
        'blocks = [\n    "developed_equity",\n    "euro_gov_10y",\n    "euro_cash",\n]\n'
        'currency = "EUR"\n'
        "value = 100000\n"
        "\n[parameters.candidates.balanced]\ndeveloped_equity = 0.6\neuro_gov_10y = 0.4\n"
        "\n[parameters.candidates.growth]\ndeveloped_equity = 0.8\neuro_gov_10y = 0.2\n"
        "\n[parameters.candidates.cautious]\ndeveloped_equity = 0.3\neuro_gov_10y = 0.4\n"
        "euro_cash = 0.3\n"
        "\n[parameters.shocks.equities_down]\nequity = -0.3\n"
        "\n[parameters.shocks.rates_up]\nrates_bp = 200\n"
        "\n[parameters.shocks.dollar_down.currencies]\nUSD = -0.1\n"
        "\n[parameters.shocks.all_together]\nequity = -0.3\nrates_bp = 200\ninflation = 0.08\n"
        "\n[parameters.shocks.all_together.currencies]\nUSD = -0.1\n"
        "\n[output]\n"
        'directory = "../../../results/lab/example-portfolio-lab/shocks"\n'
    )
    # A run on one candidate holds that candidate's blocks, its weights, and the newest
    # stored file of each dataset they need, as a path relative to the config.
    history = tomllib.loads(texts["history-balanced.toml"])
    assert history["experiment"] == {
        "name": "example-portfolio-lab-history-balanced",
        "kind": "history_lab",
        "hypothesis": "Portfolio Lab project 'Three candidates, euro investor': history-balanced",
    }  # no seed: the history lab uses none
    assert history["parameters"]["blocks"] == ["developed_equity", "euro_gov_10y"]
    assert history["parameters"]["weights"] == {"developed_equity": 0.6, "euro_gov_10y": 0.4}
    assert history["parameters"]["real"] is True
    store = RawStore(workspace / "data")
    expected = store.latest("ken_french", "Developed_3_Factors").path
    configs = workspace / "lab" / "example-portfolio-lab" / "configs"
    assert (configs / history["inputs"]["kf_developed"]).resolve() == expected.resolve()
    assert "eonia" not in history["inputs"]  # no cash in this candidate
    assert history["output"]["directory"] == (
        "../../../results/lab/example-portfolio-lab/history-balanced"
    )
    # The seeded kinds get the project's seed; the future lab takes no `real`.
    future = tomllib.loads(texts["future.toml"])
    assert future["experiment"]["seed"] == 20261118
    assert "real" not in future["parameters"]
    assert "hicp" in future["inputs"]


def test_the_newest_vintage_is_used(tmp_path: Path) -> None:
    project = read_project(_workspace(tmp_path / "ws"))
    workspace = project_workspace(project)
    newer = _put(
        RawStore(workspace / "data"),
        "eonia",
        b"a newer vintage",
        datetime(2026, 11, 19, tzinfo=UTC),
    )
    text = project_configs(project, workspace)["history-cautious.toml"]
    path = tomllib.loads(text)["inputs"]["eonia"]
    configs = workspace / "lab" / "example-portfolio-lab" / "configs"
    assert (configs / path).resolve() == newer.resolve()


def test_missing_data_names_the_way_to_get_it(tmp_path: Path) -> None:
    project = read_project(_workspace(tmp_path / "a", skip="hicp_euro_area"))
    with pytest.raises(ValidationError, match="no stored hicp_euro_area, needed by history: "
                       "`qrlab fetch hicp_euro_area --data-dir data`"):  # fmt: skip
        project_configs(project, project_workspace(project))
    jst = _edit(**{
        'blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]':
            'blocks = ["jst_equity_ita", "jst_bonds_ita"]',
        'currency = "EUR"': 'currency = "native"',
        "balanced = { developed_equity = 0.6, euro_gov_10y = 0.4 }\n"
        "growth = { developed_equity = 0.8, euro_gov_10y = 0.2 }\n"
        "cautious = { developed_equity = 0.3, euro_gov_10y = 0.4, euro_cash = 0.3 }":
            "balanced = { jst_equity_ita = 0.6, jst_bonds_ita = 0.4 }",
    })  # fmt: skip
    project = read_project(_workspace(tmp_path / "b", jst))
    with pytest.raises(ValidationError, match="download the JST workbook by hand"):
        project_configs(project, project_workspace(project))


def test_typed_future_and_shocks_read_no_data(tmp_path: Path) -> None:
    typed = _edit(**{
        'method = "estimated"\nwindow_start = 2015-01-01\nwindow_end = 2021-12-31\n'
        'engine = "student_t"\ndof = 5':
            'method = "typed"\nmeans = { developed_equity = 0.05, euro_gov_10y = 0.02, '
            "euro_cash = 0.01 }\nvolatilities = { developed_equity = 0.16, euro_gov_10y = 0.07, "
            "euro_cash = 0.01 }\ncorrelation = [[1, 0.1, 0], [0.1, 1, 0], [0, 0, 1]]\n"
            'engine = "normal"\ninflation = 0.02',
    })  # fmt: skip
    project = read_project(_workspace(tmp_path / "ws", typed, skip="Developed_3_Factors"))
    workspace = project_workspace(project)
    two = dataclasses.replace(
        project,
        analyses={"future": project.analyses["future"], "shocks": project.analyses["shocks"]},
    )
    texts = {k: tomllib.loads(v) for k, v in project_configs(two, workspace).items()}  # fmt: skip
    assert texts["future.toml"]["inputs"] == {}
    assert texts["shocks.toml"]["inputs"] == {}


def test_write_validates_everything_first(tmp_path: Path) -> None:
    project_path = _workspace(tmp_path / "ws")
    project = read_project(project_path)
    workspace = project_workspace(project)
    configs = workspace / "lab" / "example-portfolio-lab" / "configs"
    configs.mkdir(parents=True)
    (configs / "old-candidate.toml").write_text("stale", encoding="utf-8")
    written = write_project_configs(project, workspace)
    assert [p.name for p in written] == [f"{run}.toml" for run in RUNS]
    assert sorted(p.name for p in configs.iterdir()) == sorted(p.name for p in written)
    assert not (configs.parent / ".staging").exists()
    # A key the kind does not know: nothing is replaced, and the error names the config.
    project_path.write_text(_edit(**{"value = 100000": "value = 100000\nmood = 1"}),
                            encoding="utf-8")  # fmt: skip
    before = {p.name: p.read_bytes() for p in configs.iterdir()}
    with pytest.raises(ValidationError, match=r"shocks\.toml: .*mood"):
        write_project_configs(read_project(project_path), workspace)
    assert {p.name: p.read_bytes() for p in configs.iterdir()} == before
    assert not (configs.parent / ".staging").exists()


def test_source_of_agrees_with_the_downloader() -> None:
    for dataset in b.INPUTS.values():
        if dataset in AUTOMATED:
            assert b.source_of(dataset) == AUTOMATED[dataset], dataset
    assert b.source_of("JSTdatasetR6") == "jst"


# ------------------------------------------------------------------------ the comparison
def test_the_comparison_copies_what_the_runs_wrote(ran: Path) -> None:
    project = read_project(ran)
    workspace = project_workspace(project)
    results = workspace / "results" / "lab" / "example-portfolio-lab"
    comparison = pd.read_csv(results / "comparison.csv", keep_default_na=False)
    assert set(comparison["status"]) == {"current"}
    assert set(comparison["candidate"]) == {"balanced", "growth", "cautious"}
    # Every value is the cell it names, and every tag is its table's tag.
    for row in comparison.itertuples():
        folder = results / str(row.run)
        frame = pd.read_csv(folder / str(row.file), keep_default_na=False, dtype=str)
        for part in filter(None, str(row.row).split(", ")):
            key, value = part.split("=", 1)
            frame = frame[frame[key] == value]
        column = {"candidates.csv": "candidate", "shocks.csv": "candidate",
                  "drawdowns.csv": "candidate",
                  "portfolios.csv": "portfolio"}.get(str(row.file))  # fmt: skip
        if column:
            frame = frame[frame[column] == row.candidate]
        assert len(frame) == 1, row
        cell = frame[str(row.measure)].iloc[0]
        shown = str(row.value)
        number = float(shown) if shown else math.nan
        assert (math.isnan(number) and cell == "") or number == float(cell), row
        record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
        assert row.tag == record["outputs"][str(row.file)]["tag"]
    # What each analysis contributes (history: 2 ledgers x 2 measures + 3 rolling windows;
    # future: 3 measures + 2 drawdowns since 17.7d), and only candidates, not constructed
    # portfolios.
    counts = comparison.groupby("analysis").size().to_dict()
    assert counts == {"history": 3 * 7, "future": 3 * 5, "check": 3 * 12, "shocks": 3 * 8,
                      "construction": 3 * 3}  # fmt: skip
    assert set(comparison[comparison["analysis"] == "history"]["row"]) >= {
        "ledger=net_real",
        "ledger=net_nominal",
    }
    # The history paths: each candidate's net value, nominal and real, copied.
    paths = pd.read_csv(results / "history_paths.csv", index_col="date")
    own = pd.read_csv(results / "history-growth" / "path.csv", index_col="date")
    assert paths["growth_net"].tolist() == own["net"].tolist()
    assert paths["growth_net_real"].tolist() == own["net_real"].tolist()
    # The periods (17.7d): the candidates share their blocks' months, so no notice.
    periods = pd.read_csv(results / "periods.csv", dtype=str)
    assert periods["candidate"].tolist() == ["balanced", "growth", "cautious"]
    assert periods["first"].nunique() == periods["last"].nunique() == 1


def test_stale_not_run_and_failed(ran: Path, tmp_path: Path) -> None:
    # Copy the run workspace, change the shocks: only the shocks become stale.
    workspace = tmp_path / "copy"
    shutil.copytree(project_workspace(read_project(ran)), workspace)
    project_path = workspace / "lab" / ran.name
    project_path.write_text(_edit(**{"value = 100000": "value = 50000"}), encoding="utf-8")
    comparison, _ = lab_comparison(read_project(project_path), workspace)
    stale = comparison[comparison["status"] == "stale"]
    assert set(stale["analysis"]) == {"shocks"}
    assert set(comparison[comparison["analysis"] != "shocks"]["status"]) == {"current"}
    # Not run yet: one empty row per candidate and analysis, and no history paths.
    fresh = _workspace(tmp_path / "fresh")
    comparison, history = lab_comparison(
        read_project(fresh), project_workspace(read_project(fresh))
    )
    assert set(comparison["status"]) == {"not run"}
    assert len(comparison) == 3 * 5
    assert comparison["value"].isna().all()
    assert history.empty
    folder = tmp_path / "fresh" / "results" / "lab" / "example-portfolio-lab"
    folder.mkdir(parents=True)
    (folder / "history_paths.csv").write_text("old", encoding="utf-8")
    written = write_comparison(read_project(fresh), tmp_path / "fresh")
    assert [p.name for p in written] == ["comparison.csv"]
    assert not (folder / "history_paths.csv").exists()


def test_a_newer_download_is_not_a_changed_project(ran: Path, tmp_path: Path) -> None:
    """Regression (22.12, B1): newer data made every run 'stale', blaming the project."""
    workspace = tmp_path / "copy"
    shutil.copytree(project_workspace(read_project(ran)), workspace)
    later = datetime(2026, 11, 20, 12, tzinfo=UTC)
    _put(RawStore(workspace / "data"), "hicp_euro_area",
         (BLOCK_FILES / FILES["hicp_euro_area"]).read_bytes() + b"\n", later)  # fmt: skip
    project_path = workspace / "lab" / ran.name
    statuses = lab_statuses(read_project(project_path), workspace)
    assert "stale" not in statuses.values()
    assert "newer data" in statuses.values()
    assert set(statuses.values()) <= {"newer data", "current"}
    # A changed setting still says the project changed, even with newer data as well.
    project_path.write_text(_edit(**{"value = 100000": "value = 50000"}), encoding="utf-8")
    statuses = lab_statuses(read_project(project_path), workspace)
    assert statuses["shocks"] == "stale"
    assert "stale" not in {k: v for k, v in statuses.items() if k != "shocks"}.values()


def test_the_comparison_says_where_a_portfolio_candidate_came_from(tmp_path: Path) -> None:
    """A candidate with a source (15.2b) gets a row in sources.csv; none, no file."""
    digest = "c" * 64
    sourced = _edit(**{"format = 1": "format = 2"}) + (
        f'\n[sources.cautious]\nreport_run = "my-report"\non = 2026-03-31\n'
        f'config_hash = "{digest}"\n'
    )
    project = _workspace(tmp_path / "ws", sourced)
    written = write_comparison(read_project(project), tmp_path / "ws")
    assert [p.name for p in written] == ["comparison.csv", "sources.csv"]
    assert written[1].read_text(encoding="utf-8") == (
        "candidate,description,report_run,on,config_hash\n"
        f"cautious,your portfolio on 2026-03-31,my-report,2026-03-31,{digest}\n"
    )
    project.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    assert [p.name for p in write_comparison(read_project(project), tmp_path / "ws")] == [
        "comparison.csv"
    ]
    assert not written[1].exists()


def test_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # A window too short for the covariance fails at run time; the others still run.
    short = _edit(**{"window_start = 2015-01-01\nwindow_end = 2021-12-31\ncovariance":
                     "window_start = 2021-11-01\nwindow_end = 2021-12-31\ncovariance"})  # fmt: skip
    project = _workspace(tmp_path / "ws", short)
    assert main(["lab", str(project), "--write-only"]) == OK
    out = capsys.readouterr().out
    assert out.count("config: ") == len(RUNS)
    assert not (tmp_path / "ws" / "results" / "lab").exists()
    assert main(["lab", str(project)]) == RUN_FAILED
    captured = capsys.readouterr()
    assert "construction: failure" in captured.out
    assert "shocks: success" in captured.out
    assert "error: construction:" in captured.err
    comparison = pd.read_csv(
        tmp_path / "ws" / "results" / "lab" / "example-portfolio-lab" / "comparison.csv",
        keep_default_na=False,
    )
    assert set(comparison[comparison["analysis"] == "construction"]["status"]) == {"failed"}
    assert main(["lab", str(project), "--summary"]) == OK
    assert "comparison: " in capsys.readouterr().out
    bad = tmp_path / "ws" / "lab" / "bad.qrlab"
    bad.write_text("[project]\n", encoding="utf-8")
    assert main(["lab", str(bad)]) == CONFIG_ERROR
    assert "error:" in capsys.readouterr().err


def test_ctrl_c_is_cancelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _workspace(tmp_path / "ws")

    def interrupted(*args: object, **kwargs: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr("qrlab.cli.run_experiment", interrupted)
    assert main(["lab", str(project)]) == CANCELLED


def test_a_nominal_project_copies_nominal_paths(tmp_path: Path) -> None:
    project_path = _workspace(tmp_path / "ws", _edit(**{"real = true": "real = false"}))
    project = read_project(project_path)
    only = dataclasses.replace(project, analyses={"history": project.analyses["history"]})
    workspace = project_workspace(project)
    for path in write_project_configs(only, workspace):
        assert main(["run", str(path)]) == OK
    _, history = lab_comparison(only, workspace)
    assert list(history.columns) == ["balanced_net", "growth_net", "cautious_net"]
