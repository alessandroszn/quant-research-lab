"""The derivatives validation page and the options guide's figures (design note 17.1b)."""

from __future__ import annotations

import shutil
from pathlib import Path

import derivatives_validation
import options_figures
import pandas as pd
import pytest

from qrlab.experiments import run_experiment
from qrlab.experiments.kinds import KINDS

ql = pytest.importorskip("QuantLib")

ROOT = Path(__file__).parents[3]
PNG = b"\x89PNG\r\n\x1a\n"


def test_the_committed_page_is_the_generated_one() -> None:
    committed = derivatives_validation.OUTPUT.read_bytes().decode("utf-8")
    assert committed == derivatives_validation.page(ql)


def test_every_published_case_agrees() -> None:
    rows = derivatives_validation.rows(ql)
    assert len(rows) == len(derivatives_validation.CASES) == 18
    for row in rows:
        assert row["rounds_to_printed"], row
        relative = row["relative_to_quantlib"]
        if relative is not None:
            assert float(relative) <= float(row["tolerance"]), row  # type: ignore[arg-type]
    assert sum(row["quantlib"] is None for row in rows) == 3


def test_the_page_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(derivatives_validation, "OUTPUT", tmp_path / "docs" / "page.md")
    monkeypatch.setattr(derivatives_validation, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    assert derivatives_validation.main([]) == 0
    assert (tmp_path / "docs" / "page.md").read_text(encoding="utf-8").startswith("# Deriv")
    assert derivatives_validation.main(["x"]) == 2


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("options")
    text = (ROOT / "configs/experiments/example_option_pricing.toml").read_text(encoding="utf-8")
    text = text.replace('directory = "../../results/example-option-pricing"',
                        f'directory = "{(folder / "run").as_posix()}"')  # fmt: skip
    config = folder / "example.toml"
    config.write_text(text, encoding="utf-8")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    return folder / "run"


def test_figures_are_png_deterministic_and_committed(run: Path) -> None:
    first = options_figures.value_figure(run)
    assert first.startswith(PNG)
    assert first == options_figures.value_figure(run)
    greeks = options_figures.greeks_figure(run)
    assert greeks.startswith(PNG)
    assert greeks == options_figures.greeks_figure(run)
    committed = ROOT / "docs/_static/options"
    assert sorted(p.name for p in committed.iterdir()) == sorted(options_figures.FIGURES)


def test_the_figures_command(run: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert options_figures.main([str(run), str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(options_figures.FIGURES)
    assert options_figures.main([]) == 2


def test_a_run_without_the_contracts_is_refused(run: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    shutil.copytree(run, other)
    profiles = pd.read_csv(other / "profiles.csv")
    profiles[profiles["contract"] != "put_4200"].to_csv(other / "profiles.csv", index=False)
    with pytest.raises(ValueError, match="no profile for"):
        options_figures.value_figure(other)
