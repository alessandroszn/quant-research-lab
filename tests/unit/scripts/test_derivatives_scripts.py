"""The derivatives validation page and the options guide's figures (design note 17.1b)."""

from __future__ import annotations

import io
import math
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import derivatives_validation
import matplotlib.image
import numpy as np
import options_figures
import pandas as pd
import pytest

from qrlab.derivatives import MAX_CELLS
from qrlab.experiments import run_experiment
from qrlab.experiments.kinds import KINDS

ql = pytest.importorskip("QuantLib")

ROOT = Path(__file__).parents[3]
PNG = b"\x89PNG\r\n\x1a\n"
LEVELS = 0.1 / 255  # the largest RMS pixel difference allowed off Windows


def _assert_committed(drawn: bytes, name: str, platform: str = sys.platform) -> None:
    """Assert that the committed figure ``name`` is the one just drawn.

    The figures are made on Windows, where the bytes must be the same. Elsewhere zlib compresses
    the same pixels differently, so the bytes differ (CI, 2026-12-02); there the decoded images
    must have the same size and differ by at most 0.1 of 255 levels in RMS. On Linux most
    figures are the same to the pixel, and one differs by one level in 25 pixels.
    """
    committed = (ROOT / "docs/_static/options" / name).read_bytes()
    if platform == "win32":
        assert drawn == committed, name
        return
    mine, theirs = (matplotlib.image.imread(io.BytesIO(png)) for png in (drawn, committed))
    assert mine.shape == theirs.shape, name
    assert float(np.sqrt(np.mean((mine - theirs) ** 2))) <= LEVELS, name


def _encoded(pixels: np.ndarray) -> bytes:
    """Return 8-bit pixels as a PNG compressed at level 1, unlike matplotlib's default 6."""
    buffer = io.BytesIO()
    matplotlib.image.imsave(buffer, pixels, format="png", pil_kwargs={"compress_level": 1})
    return buffer.getvalue()


def test_off_windows_a_figure_is_compared_by_its_pixels() -> None:
    """Regression (CI, 2026-12-02): the same pixels compressed otherwise are the same figure."""
    name = "smiles.png"
    committed = (ROOT / "docs/_static/options" / name).read_bytes()
    pixels = np.round(matplotlib.image.imread(io.BytesIO(committed)) * 255).astype(np.uint8)
    recompressed = _encoded(pixels)
    assert recompressed != committed
    _assert_committed(recompressed, name, platform="linux")
    with pytest.raises(AssertionError):
        _assert_committed(recompressed, name, platform="win32")
    changed = pixels.copy()
    changed[:40, :40, :3] = 255 - changed[:40, :40, :3]  # a 40-pixel square, inverted
    with pytest.raises(AssertionError):
        _assert_committed(_encoded(changed), name, platform="linux")
    with pytest.raises(AssertionError):
        _assert_committed(_encoded(pixels[:, :-1]), name, platform="linux")


def test_the_committed_page_is_the_generated_one() -> None:
    committed = derivatives_validation.OUTPUT.read_bytes().decode("utf-8")
    assert committed == derivatives_validation.page(ql)
    # 21.1: the page's own random options, cached, so that they are valued once
    trials = derivatives_validation.heston_grid_trials()
    assert trials["trials"] == trials["covered"] == derivatives_validation.HESTON_GRID_TRIALS
    assert trials["largest_share"] < 0.5
    early = derivatives_validation.heston_american_trials()  # 21.2, cached too
    assert early["trials"] == early["covered"] == derivatives_validation.HESTON_AMERICAN_TRIALS
    # 21.6, cached too: the fitted cases reprice the surface, the extreme one is caught
    known, fitted, extreme = derivatives_validation.stochastic_local_rows()
    assert (known["within"], fitted["within"], extreme["within"]) == (True, True, False)
    assert max(abs(known["error"]), abs(fitted["error"])) < 0.3 < 2 < abs(extreme["error"])
    for row in (known, fitted):
        call = row["values"][0].price
        assert abs(call.value - 8.993) < 4 * call.standard_error
    assert fitted["values"][1].price.value > known["values"][1].price.value + 0.6
    assert early["largest_share"] < 0.5


def test_every_published_case_agrees() -> None:
    rows = derivatives_validation.rows(ql)
    assert len(rows) == len(derivatives_validation.CASES) == 33
    for row in rows:
        assert row["rounds_to_printed"] is not False, row
        relative = row["relative_to_quantlib"]
        if relative is not None:
            assert float(relative) <= float(row["tolerance"]), row  # type: ignore[arg-type]
    assert sum(row["quantlib"] is None for row in rows) == 3
    assert sum(row["printed"] is None for row in rows) == 3  # 17.4a: QuantLib only


def test_every_monte_carlo_case_agrees() -> None:
    rows = derivatives_validation.monte_carlo_rows(ql)
    assert len(rows) == len(derivatives_validation.MONTE_CARLO_CASES) == 6
    for row in rows:
        assert row["covered"], row
        ratio = row["error_ratio"]
        if ratio is not None:
            assert 0.95 <= float(ratio) <= 1.05, row  # type: ignore[arg-type]
    assert sum(row["quantlib"] is None for row in rows) == 2


def test_the_barriers_watched_on_dates() -> None:
    rows = derivatives_validation.discrete_barrier_rows()
    assert len(rows) == len(derivatives_validation.DISCRETE_BARRIERS) == 6
    gaps = []
    for row in rows:
        paths, dates = int(str(row["paths"])), int(str(row["dates"]))
        assert paths * dates <= MAX_CELLS
        exact, continuous = float(str(row["monte_carlo"])), float(str(row["continuous"]))
        assert exact > continuous, row  # watched on dates, a knock-out is worth more
        gaps.append(float(str(row["gap"])))
    assert all(abs(gap) < 4 for gap in gaps[:3])  # the down-and-out: within the error
    assert gaps[3] > 10  # the up-and-out struck below, at 12 dates: BGK's hard case
    bgk_errors = [float(str(row["bgk"])) - float(str(row["monte_carlo"])) for row in rows[3:]]
    assert bgk_errors[0] > bgk_errors[1] > 0  # it falls as the dates grow


def test_every_svi_slice_agrees() -> None:
    rows = derivatives_validation.svi_rows(ql)
    assert len(rows) == len(derivatives_validation.SVI_SLICES) == 3
    for row in rows:
        assert float(row["largest_gap"]) < 1e-14  # type: ignore[arg-type]
    assert [row["passed"] for row in rows] == [False, True, True]
    assert float(rows[0]["minimum"]) < 0 < float(rows[1]["minimum"])  # type: ignore[arg-type]


def test_the_local_volatility_rows() -> None:
    points, contracts = derivatives_validation.local_vol_rows(ql)
    assert len(points) == len(derivatives_validation.LOCAL_POINTS) == 9
    for point in points:
        assert float(point["ours"]) == pytest.approx(float(point["quantlib"]), abs=1e-5)  # type: ignore[arg-type]
    assert len(contracts) == len(derivatives_validation.LOCAL_CONTRACTS) == 6
    for row in contracts:
        # QuantLib's grid converges at first order for the barriers: 1.3e-2 off at 200 steps
        loose = 1e-2 if row["barrier"] is None else 2e-2
        assert float(row["ours"]) == pytest.approx(float(row["quantlib"]), abs=loose)  # type: ignore[arg-type]
        if row["barrier"] is None:
            assert float(row["ours"]) == pytest.approx(float(row["exact"]), abs=2e-4)  # type: ignore[arg-type]
            assert float(row["recovered"]) == pytest.approx(float(row["implied"]), abs=1e-5)  # type: ignore[arg-type]
            spread = 4 * float(row["standard_error"]) + 2 * abs(float(row["bias"]))  # type: ignore[arg-type]
            assert abs(float(row["monte_carlo"]) - float(row["exact"])) < spread  # type: ignore[arg-type]
    by_name = {(row["case"], row["strike"]): float(row["ours"]) for row in contracts}  # type: ignore[arg-type]
    parity = by_name[("Call", 100.0)] - by_name[("Down-and-out call", 100.0)]
    assert by_name[("Down-and-in call", 100.0)] == pytest.approx(parity, abs=1e-12)


def test_the_heston_rows() -> None:
    rows = derivatives_validation.heston_rows(ql)
    assert len(rows) == len(derivatives_validation.HESTON_CASES) == 7
    for row in rows:
        cos, lewis = float(row["cos"]), float(row["lewis"])  # type: ignore[arg-type]
        assert cos == pytest.approx(lewis, abs=1e-8)
        assert lewis == pytest.approx(float(row["analytic"]), abs=1e-8)  # type: ignore[arg-type]
        if row["printed"] is not None:
            assert lewis == pytest.approx(float(row["printed"]), abs=2e-9)  # type: ignore[arg-type]
    gap = float(rows[0]["quantlib_cos"]) - float(rows[0]["lewis"])  # type: ignore[arg-type]
    assert gap == pytest.approx(-7.37e-7, abs=0.01e-7)  # QuantLib's COS at its defaults


def test_andersens_table_is_reproduced() -> None:
    rows = derivatives_validation.andersen_rows()
    assert len(rows) == 9
    for row in rows:
        ours, printed = float(row["ours"]), float(row["printed"])  # type: ignore[arg-type]
        error = math.hypot(float(row["ours_error"]), float(row["printed_error"]))  # type: ignore[arg-type]
        assert abs(ours - printed) < 3.5 * error, row


def test_the_calibration_rows() -> None:
    assert derivatives_validation._below(1e-12) == "below 1e-09"
    assert derivatives_validation._below(0.5) == "5.00e-01"
    recovered, compared = derivatives_validation.calibration_rows(ql)
    assert [row["start"] for row in recovered] == [1, 2]
    for row in recovered:
        assert float(row["largest_gap"]) < 1e-9  # type: ignore[arg-type]
        assert float(row["rmse_points"]) < 1e-10  # type: ignore[arg-type]
    by = {row["quantity"]: row for row in compared}
    assert float(by["kappa"]["ours"]) == pytest.approx(float(by["kappa"]["quantlib"]), abs=1e-4)  # type: ignore[arg-type]
    for name in ("v0", "theta", "sigma", "rho"):
        assert float(by[name]["ours"]) == pytest.approx(float(by[name]["quantlib"]), abs=1e-5)  # type: ignore[arg-type]
    assert float(by["rmse_points"]["ours"]) == pytest.approx(0.434, abs=0.001)  # type: ignore[arg-type]


def test_the_heston_path_rows() -> None:
    vanillas, barriers = derivatives_validation.heston_path_rows(ql)
    for row in vanillas:
        ours, theirs = float(row["ours"]), float(row["quantlib"])  # type: ignore[arg-type]
        error = math.hypot(float(row["ours_error"]), float(row["quantlib_error"]))  # type: ignore[arg-type]
        assert abs(ours - theirs) < 3.5 * error, row
    finest = barriers[-1]
    assert finest["steps"] == 64
    price, grid = float(finest["price"]), float(finest["grid"])  # type: ignore[arg-type]
    assert abs(price - grid) < 3.5 * float(finest["price_error"])  # type: ignore[arg-type]
    # with the control the bias is visible: it falls with the step
    gaps = [float(row["price"]) - grid for row in barriers]  # type: ignore[arg-type]
    assert gaps[0] > gaps[1] > gaps[2] > 0
    first, last = float(barriers[0]["bias"]), float(finest["bias"])  # type: ignore[arg-type]
    assert abs(last) < abs(first)


def test_the_heston_grid_rows() -> None:
    cases = derivatives_validation.heston_grid_rows()
    assert len(cases) == len(derivatives_validation.HESTON_GRID_CASES) == 5
    exact, others = derivatives_validation.heston_grid_barrier_rows(ql)
    assert (len(exact), len(others)) == (4, 2)
    for row in (*cases, *exact):
        coarse, middle, fine = (abs(e) for e in row["errors"])  # type: ignore[attr-defined]
        assert coarse > 2.5 * middle > 2.5 * 2.5 * fine, row
        assert fine < 8e-3, row
    for row in others:
        ours, theirs = row["ours"][-1], row["quantlib"][-1]  # type: ignore[index]
        assert ours == pytest.approx(theirs, abs=3e-2), row
    by_scheme = {row["scheme"]: row["errors"] for row in
                 derivatives_validation.heston_grid_time_rows()}  # fmt: skip
    assert by_scheme["douglas"][0] / by_scheme["douglas"][1] == pytest.approx(2, abs=0.2)  # type: ignore[index]
    for scheme in ("craig_sneyd", "hundsdorfer_verwer"):
        assert by_scheme[scheme][0] / by_scheme[scheme][1] > 2.8  # type: ignore[index]


def test_the_heston_american_rows() -> None:
    puts = derivatives_validation.heston_american_puts()
    for v0, printed in derivatives_validation.AMERICAN_PUTS.items():
        for row in printed:
            assert puts[v0] == pytest.approx(row, abs=4e-4)
    for case in derivatives_validation.heston_american_limits():
        assert case["ours"][-1] == pytest.approx(case["other"], abs=2e-3), case  # type: ignore[index]
    for case in derivatives_validation.heston_american_printed(ql):
        assert case["ours"] == pytest.approx(case["quantlib"], abs=2.5e-3), case


def test_the_heston_american_paths_hold_the_grid() -> None:
    for row in derivatives_validation.heston_american_paths():
        value = {k: float(v) for k, v in row.items() if k != "contract"}  # type: ignore[arg-type]
        assert value["european"] < value["low"] < value["high"]
        assert value["low"] - 4 * value["low_error"] < value["grid"], row
        assert value["grid"] < value["high"] + 4 * value["high_error"], row


def test_the_bates_rows() -> None:
    for row in derivatives_validation.bates_rows():
        assert row["ours"] == pytest.approx(row["printed"], abs=5.1e-5), row
    found = derivatives_validation.bates_published()
    assert found["call"] == pytest.approx(6.7578, abs=5e-5)
    assert abs(found["knock_out"] - 5.1731) < 3 * math.hypot(0.0345, found["knock_out_error"])
    trials = derivatives_validation.bates_trials(ql)
    assert trials["trials"] == derivatives_validation.BATES_TRIALS
    assert max(trials["quantlib"], trials["lewis"]) < 1e-6


def test_the_bates_barriers_are_exact_at_any_step() -> None:
    for row in derivatives_validation.bates_barrier_rows():
        for value, error in row["ours"]:  # type: ignore[attr-defined]
            band = 3.9 * math.hypot(error, float(row["exact_error"]))  # type: ignore[arg-type]
            assert abs(value - float(row["exact"])) < band, row  # type: ignore[arg-type]


def test_the_new_barriers_rows() -> None:
    for row in derivatives_validation.double_barrier_rows():
        assert row["ours"] == pytest.approx(row["printed"], abs=1e-4), row
    rows = derivatives_validation.new_barrier_rows(ql)
    assert len(rows) == 8
    assert sum(row["quantlib"] is None for row in rows) == 1
    for row in rows:
        value = {k: float(v) for k, v in row.items() if k != "contract" and v is not None}  # type: ignore[arg-type]
        assert value["ours"] == pytest.approx(value["second"], abs=1e-10), row
        assert value["ours"] == pytest.approx(value["grid"], abs=3e-3), row
        assert abs(value["ours"] - value["paths"]) < 4 * value["error"], row
        assert value.get("quantlib", value["ours"]) == pytest.approx(value["ours"], abs=1e-3), row
    trials = derivatives_validation.new_barrier_trials()
    assert trials["compared"] > 900
    assert max(trials["double"], trials["partial"]) < 1e-9


def test_the_hedging_rows() -> None:
    widths, identity = derivatives_validation.hedging_rows()
    assert [row["steps"] for row in widths] == [12, 52, 252]
    for row in widths:
        assert row["within"]
        simulated, leading = float(row["simulated"]), float(row["leading"])  # type: ignore[arg-type]
        assert simulated < leading < 1.06 * simulated  # the leading order is above, and near
        assert float(row["derman_kamal"]) == pytest.approx(leading, rel=3e-3)  # type: ignore[arg-type]
    assert all(row["within"] for row in identity)
    assert float(identity[0]["gap"]) == pytest.approx(-1.982078, abs=1e-6)  # type: ignore[arg-type]
    # hedged at the world's volatility, the width is about half the one at the implied
    assert float(identity[1]["sd"]) < 0.6 * float(identity[0]["sd"])  # type: ignore[arg-type]
    assert float(identity[2]["mean"]) == pytest.approx(0.6727145450, rel=1e-9)  # type: ignore[arg-type]


def test_the_other_hedgers_rows() -> None:
    """Note 21.5: every mean meets the identity, and the bands beat dates at the same cost."""
    bands = derivatives_validation.band_rows()
    assert all(row["within"] for row in bands)
    assert all(row["width"] < 0.75 * row["same"] for row in bands[1:])
    assert bands[0]["width"] < bands[0]["same"]  # Leland's, by little at this cost


def test_the_heston_hedgers_rows() -> None:
    rows = derivatives_validation.heston_hedge_rows()
    assert all(row["within"] for row in rows)
    black_scholes, model, minimum, second = (row["width"] for row in rows)
    assert model > 1.1 * black_scholes
    assert minimum < 0.95 * black_scholes
    assert second < 0.35 * minimum
    for row in derivatives_validation.surface_gaps():
        assert row["value"] < 1e-3
        assert row["delta"] < 2e-3


def test_the_published_hedge_rows() -> None:
    """A comparison, not a proof: one interval of a table whose others are not explained."""
    rows = derivatives_validation.published_hedge_rows()
    assert [row["years"] for row in rows] == [0.005, 0.005, 0.01, 0.01, 0.1, 0.1]
    for row in rows[:2]:
        assert row["width"] == pytest.approx(row["printed"], rel=0.06)


def test_the_page_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(derivatives_validation, "OUTPUT", tmp_path / "docs" / "page.md")
    monkeypatch.setattr(derivatives_validation, "ROOT", tmp_path)
    trials = {"trials": 1.0, "covered": 1.0, "largest_share": 0.1, "median_error": 0.1,
              "largest_error": 0.1}  # fmt: skip
    # the committed page's test runs the 300; this one checks the command
    monkeypatch.setattr(derivatives_validation, "heston_grid_trials", lambda: trials)
    monkeypatch.setattr(derivatives_validation, "heston_american_trials", lambda: trials)
    monkeypatch.setattr(derivatives_validation, "heston_american_paths", list)
    monkeypatch.setattr(derivatives_validation, "_stochastic_local_section", lambda _: [])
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
    expected = (options_figures.FIGURES + options_figures.NUMERICAL_FIGURES
                + options_figures.MONTE_CARLO_FIGURES + options_figures.EXOTIC_FIGURES
                + options_figures.SURFACE_FIGURES + options_figures.HESTON_FIGURES
                + options_figures.HEDGING_FIGURES + options_figures.PROTECTION_FIGURES
                + options_figures.POSITION_FIGURES
                + options_figures.HEDGER_FIGURES
                + options_figures.MIXING_FIGURES)  # fmt: skip
    assert sorted(p.name for p in committed.iterdir()) == sorted(expected)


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


def _run_example(folder: Path, name: str) -> Path:
    source = ROOT / f"configs/experiments/{name}.toml"
    text = source.read_text(encoding="utf-8")
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + f'directory = "{(folder / name).as_posix()}"' + text[end + 1 :]
    text = text.replace('"../../', f'"{ROOT.as_posix()}/')  # inputs, for the examples with files
    config = folder / f"{name}.toml"
    config.write_text(text, encoding="utf-8")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    return folder / name


def test_the_numerical_figures(run: Path, tmp_path: Path) -> None:
    grid = _run_example(tmp_path, "example_option_pricing_american")
    tree = _run_example(tmp_path, "example_option_pricing_trees")
    draws: list[Callable[[], bytes]] = [
        lambda: options_figures.convergence_figure(grid, tree),
        lambda: options_figures.boundary_figure(grid),
        lambda: options_figures.american_figure(grid),
    ]
    for draw in draws:
        first = draw()
        assert first.startswith(PNG)
        assert first == draw()
    out = tmp_path / "all"
    assert options_figures.main([str(run), str(out), str(grid), str(tree)]) == 0
    expected = options_figures.FIGURES + options_figures.NUMERICAL_FIGURES
    assert sorted(p.name for p in out.iterdir()) == sorted(expected)


def test_the_monte_carlo_figures(run: Path, tmp_path: Path) -> None:
    grid = _run_example(tmp_path, "example_option_pricing_american")
    tree = _run_example(tmp_path, "example_option_pricing_trees")
    pseudo = _run_example(tmp_path, "example_option_pricing_monte_carlo")
    sobol = _run_example(tmp_path, "example_option_pricing_sobol")
    draws: list[Callable[[], bytes]] = [
        lambda: options_figures.monte_carlo_error_figure(pseudo, sobol),
        lambda: options_figures.variance_figure(pseudo),
        lambda: options_figures.estimators_figure(pseudo, sobol),
    ]
    for draw in draws:
        first = draw()
        assert first.startswith(PNG)
        assert first == draw()
    out = tmp_path / "all"
    args = [str(run), str(out), str(grid), str(tree), str(pseudo), str(sobol)]
    assert options_figures.main(args) == 0
    expected = (options_figures.FIGURES + options_figures.NUMERICAL_FIGURES
                + options_figures.MONTE_CARLO_FIGURES)  # fmt: skip
    assert sorted(p.name for p in out.iterdir()) == sorted(expected)


def test_the_exotic_figures(run: Path, tmp_path: Path) -> None:
    exotic = _run_example(tmp_path, "example_option_pricing_exotics_mc")
    draws: list[Callable[[], bytes]] = [
        lambda: options_figures.monitoring_figure(exotic),
        lambda: options_figures.control_figure(exotic),
        lambda: options_figures.digital_figure(exotic),
    ]
    for draw in draws:
        first = draw()
        assert first.startswith(PNG)
        assert first == draw()
    runs = [_run_example(tmp_path, name) for name in (
        "example_option_pricing_american", "example_option_pricing_trees",
        "example_option_pricing_monte_carlo", "example_option_pricing_sobol")]  # fmt: skip
    out = tmp_path / "all"
    assert options_figures.main([str(run), str(out), *map(str, runs), str(exotic)]) == 0
    expected = (options_figures.FIGURES + options_figures.NUMERICAL_FIGURES
                + options_figures.MONTE_CARLO_FIGURES + options_figures.EXOTIC_FIGURES)  # fmt: skip
    assert sorted(p.name for p in out.iterdir()) == sorted(expected)
    for name in options_figures.EXOTIC_FIGURES:  # the committed figures are these
        _assert_committed((out / name).read_bytes(), name)


def test_the_surface_figures(run: Path, tmp_path: Path) -> None:
    ssvi = _run_example(tmp_path, "example_vol_surface")
    svi = _run_example(tmp_path, "example_vol_surface_svi")
    draws: list[Callable[[], bytes]] = [
        lambda: options_figures.smiles_figure(svi),
        lambda: options_figures.arbitrage_figure(svi, ssvi),
        lambda: options_figures.local_figure(ssvi),
    ]
    for draw in draws:
        first = draw()
        assert first.startswith(PNG)
        assert first == draw()
    runs = [_run_example(tmp_path, name) for name in (
        "example_option_pricing_american", "example_option_pricing_trees",
        "example_option_pricing_monte_carlo", "example_option_pricing_sobol",
        "example_option_pricing_exotics_mc")]  # fmt: skip
    out = tmp_path / "all"
    assert options_figures.main([str(run), str(out), *map(str, runs), str(ssvi), str(svi)]) == 0
    for name in options_figures.SURFACE_FIGURES:  # the committed figures are these
        _assert_committed((out / name).read_bytes(), name)


def test_the_heston_figures(run: Path, tmp_path: Path) -> None:
    paths = _run_example(tmp_path, "example_option_pricing_heston_mc")
    surface = _run_example(tmp_path, "example_vol_surface_heston")
    draws: list[Callable[[], bytes]] = [
        options_figures.cos_range_figure,
        lambda: options_figures.scheme_bias_figure(paths),
        lambda: options_figures.heston_surface_figure(surface),
    ]
    for draw in draws:
        first = draw()
        assert first.startswith(PNG)
        assert first == draw()
    runs = [_run_example(tmp_path, name) for name in (
        "example_option_pricing_american", "example_option_pricing_trees",
        "example_option_pricing_monte_carlo", "example_option_pricing_sobol",
        "example_option_pricing_exotics_mc", "example_vol_surface",
        "example_vol_surface_svi")]  # fmt: skip
    gbm = _run_example(tmp_path, "example_hedging_lab")  # 17.7a
    world = _run_example(tmp_path, "example_hedging_lab_heston")
    hedging: list[Callable[[], bytes]] = [
        lambda: options_figures.hedging_frontier_figure(gbm, world),
        lambda: options_figures.hedging_distribution_figure(gbm),
    ]
    for draw in hedging:
        first = draw()
        assert first.startswith(PNG)
        assert first == draw()
    protected = _run_example(tmp_path, "example_history_lab_protection")  # 17.7b
    figure = options_figures.protection_figure(protected)
    assert figure.startswith(PNG)
    assert figure == options_figures.protection_figure(protected)
    out = tmp_path / "all"
    args = [str(run), str(out), *map(str, runs), str(paths), str(surface), str(gbm), str(world)]
    assert options_figures.main(args) == 0
    assert not (out / options_figures.PROTECTION_FIGURES[0]).exists()
    assert options_figures.main([*args, str(protected)]) == 0
    assert not (out / options_figures.POSITION_FIGURES[0]).exists()
    position = _run_example(tmp_path, "example_option_pricing_position")  # 17.7c
    drawn = options_figures.position_figure(position)
    assert drawn.startswith(PNG)
    assert drawn == options_figures.position_figure(position)
    assert options_figures.main([*args, str(protected), str(position)]) == 0
    assert not (out / options_figures.HEDGER_FIGURES[0]).exists()
    # The committed figures are these, except the calibration's: its last digits depend on the
    # SciPy version, which the lock resolves differently for Python 3.11 and 3.13.
    for name in (*options_figures.HESTON_FIGURES[:2], *options_figures.HEDGING_FIGURES,
                 *options_figures.PROTECTION_FIGURES,
                 *options_figures.POSITION_FIGURES):  # fmt: skip
        _assert_committed((out / name).read_bytes(), name)
    assert (out / options_figures.HESTON_FIGURES[2]).read_bytes().startswith(PNG)


def test_the_hedgers_figure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Note 21.5. The other figures have their own tests: here the command only passes by them."""
    hedgers = [_run_example(tmp_path, name) for name in (
        "example_hedging_lab_costs", "example_hedging_lab_heston_hedgers")]  # fmt: skip
    drawn = options_figures.hedgers_figure(*hedgers)
    assert drawn.startswith(PNG)
    assert drawn == options_figures.hedgers_figure(*hedgers)
    others = [name for name in vars(options_figures)
              if name.endswith("_figure") and name != "hedgers_figure"]  # fmt: skip
    for name in others:
        monkeypatch.setattr(options_figures, name, lambda *_: PNG)
    out = tmp_path / "all"
    args = ["unused", str(out), *["unused"] * 13, *map(str, hedgers)]
    assert options_figures.main(args) == 0
    name = options_figures.HEDGER_FIGURES[0]
    assert (out / name).read_bytes() == drawn
    _assert_committed(drawn, name)


def test_the_mixing_figure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Note 21.6: as the hedgers' figure, alone."""
    run = _run_example(tmp_path, "example_vol_surface_stochastic_local")
    drawn = options_figures.mixing_figure(run)
    assert drawn.startswith(PNG)
    assert drawn == options_figures.mixing_figure(run)
    others = [name for name in vars(options_figures)
              if name.endswith("_figure") and name != "mixing_figure"]  # fmt: skip
    for name in others:
        monkeypatch.setattr(options_figures, name, lambda *_: PNG)
    out = tmp_path / "all"
    assert options_figures.main(["unused", str(out), *["unused"] * 15, str(run)]) == 0
    name = options_figures.MIXING_FIGURES[0]
    assert (out / name).read_bytes() == drawn
    _assert_committed(drawn, name)


def test_a_paths_run_without_a_scheme_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "paths"
    folder.mkdir()
    pd.DataFrame({"contract": ["call_100"], "years": [10.0]}).set_index("contract").to_csv(
        folder / "prices.csv")  # fmt: skip
    pd.DataFrame({"steps": [10], "contract": ["call_100"], "scheme": ["qe_m"],
                  "difference": [0.1], "standard_error": [0.01]}).to_csv(
        folder / "step_bias.csv", index=False)  # fmt: skip
    with pytest.raises(ValueError, match="no step_bias rows for call_100 by euler"):
        options_figures.scheme_bias_figure(folder)
