"""Draw the options guide's figures from an ``option_pricing`` run (design note 17.1).

Usage, from the repository root, after running the examples:
``uv run qrlab run configs/experiments/example_option_pricing.toml`` (and ``_american``,
``_trees``, ``_monte_carlo``, ``_sobol``), then
``uv run python scripts/options_figures.py results/example-option-pricing docs/_static/options
results/example-option-pricing-american results/example-option-pricing-trees
results/example-option-pricing-monte-carlo results/example-option-pricing-sobol
results/example-option-pricing-exotics-mc results/example-vol-surface
results/example-vol-surface-svi results/example-option-pricing-heston-mc
results/example-vol-surface-heston results/example-hedging-lab
results/example-hedging-lab-heston results/example-history-lab-protection
results/example-option-pricing-position results/example-hedging-lab-costs
results/example-hedging-lab-heston-hedgers``

The last folders are optional: with the next two, the three figures of the numerical methods
(17.2c) are drawn too; with the two after, the three of Monte Carlo (17.3b); with the next,
the three of the exotic options (17.4c); with the next two, the three of the volatility
surfaces (17.5c), from the SSVI and the raw SVI example; with the last two, the three of
Heston (17.6c), from the paths example and the surface example with Heston; with the
two after, the two of delta hedging (17.7a), from the GBM and the Heston examples; with the
next, the protected sleeve through history (17.7b); with the next, a collar as one position
across the spot (17.7c); with two more, the hedgers' width against their cost (21.5); with the
last, the values between local volatility and Heston, and the leverage function (21.6).

The figures are drawn only from the runs' tables, so they show exactly what the runs wrote;
the surfaces' g is recomputed from the fitted parameters the ``fit`` table holds, and Heston's
smiles from the parameters the ``heston`` table holds. One figure is the library's own: COS's
error against its terms, at a fixed number of terms and range, which no run writes. The PNG
files are deterministic: the same table gives the same bytes.
"""

from __future__ import annotations

import io
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")  # before pyplot is imported: no display is ever needed
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from qrlab.derivatives import (
    COS_WIDTH,
    HestonParameters,
    OptionType,
    SviSlice,
    heston_cumulants,
    heston_lewis,
    heston_smile,
)
from qrlab.derivatives.heston import _series  # the series at a fixed N and range

__all__ = [
    "EXOTIC_FIGURES",
    "FIGURES",
    "HEDGING_FIGURES",
    "HESTON_FIGURES",
    "MONTE_CARLO_FIGURES",
    "NUMERICAL_FIGURES",
    "POSITION_FIGURES",
    "PROTECTION_FIGURES",
    "SURFACE_FIGURES",
    "american_figure",
    "arbitrage_figure",
    "boundary_figure",
    "control_figure",
    "convergence_figure",
    "cos_range_figure",
    "digital_figure",
    "estimators_figure",
    "greeks_figure",
    "heston_surface_figure",
    "local_figure",
    "main",
    "monitoring_figure",
    "monte_carlo_error_figure",
    "protection_figure",
    "scheme_bias_figure",
    "smiles_figure",
    "value_figure",
    "variance_figure",
]

FIGURES = ("value-and-payoff.png", "delta-and-gamma.png")
NUMERICAL_FIGURES = ("convergence.png", "exercise-boundary.png", "american-and-european.png")
MONTE_CARLO_FIGURES = ("monte-carlo-error.png", "variance-reduction.png",
                       "pathwise-and-likelihood.png")  # fmt: skip
EXOTIC_FIGURES = ("monitoring-matters.png", "geometric-control.png", "digital-across-spot.png")
SURFACE_FIGURES = ("smiles.png", "arbitrage-found.png", "local-and-implied.png")
HESTON_FIGURES = ("cos-range.png", "scheme-bias.png", "heston-and-surface.png")
HEDGING_FIGURES = ("hedging-frontier.png", "hedging-distributions.png")
PROTECTION_FIGURES = ("protection-history.png",)
POSITION_FIGURES = ("position-collar.png",)
HEDGER_FIGURES = ("hedgers-compared.png",)
MIXING_FIGURES = ("mixing-and-leverage.png",)
_SURFACE_EXPIRY = "2027-01-02"  # the examples' one-year expiry
_BAND = 3.890592  # the normal 99.99 % interval's half-width in standard errors (17.3's checks)
_DOWN_AND_OUT = ("down_and_out_monthly", "down_and_out_weekly", "down_and_out_daily")
_SHORT = {
    "pseudo-random": "pseudo-random,\nplain",
    "pseudo-random, antithetic": "antithetic",
    "pseudo-random, control": "geometric\ncontrol",
    "pseudo-random, control (terminal price)": "terminal price\nas control",
    "pseudo-random, antithetic and control": "antithetic and\ngeometric control",
    "Sobol": "Sobol",
    "Sobol, control": "Sobol and\ngeometric control",
}  # the arithmetic Asian's techniques, as the control figure names them
_EXACT_SD = 14.719404  # the textbook call's discounted payoff, standard deviation (note 17.3)
_CONTRACTS = ("call_4200", "put_4200")
_MIXED = {"call_100": "Call", "down_and_out": "Down-and-out at 85",
          "up_and_out_120": "Up-and-out at 120"}  # fmt: skip
_NAMES = {"call_4200": "Call, strike 4,200", "put_4200": "Put, strike 4,200"}


def _png(figure: Figure) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110, metadata={"Software": None})
    plt.close(figure)
    return buffer.getvalue()


def _profiles(folder: Path) -> pd.DataFrame:
    frame = pd.read_csv(folder / "profiles.csv")
    missing = sorted(set(_CONTRACTS) - set(frame["contract"]))
    if missing:
        raise ValueError(f"the run has no profile for {missing}")
    return frame


def value_figure(folder: Path) -> bytes:
    """Draw each contract's model value today and its payoff at expiry, across the spot."""
    frame = _profiles(folder)
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    for axis, name in zip(axes, _CONTRACTS, strict=True):
        rows = frame[frame["contract"] == name]
        axis.plot(rows["spot"], rows["value"], label="Model value today", linewidth=2)
        axis.plot(rows["spot"], rows["payoff_at_expiry"], label="Payoff at expiry",
                  linestyle="--", linewidth=1.5)  # fmt: skip
        axis.set_title(_NAMES[name])
        axis.set_xlabel("Spot")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("EUR")
    axes[0].legend(frameon=False)
    figure.tight_layout()
    return _png(figure)


def greeks_figure(folder: Path) -> bytes:
    """Draw each contract's delta and gamma across the spot."""
    frame = _profiles(folder)
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for name in _CONTRACTS:
        rows = frame[frame["contract"] == name]
        axes[0].plot(rows["spot"], rows["delta"], label=_NAMES[name], linewidth=2)
        axes[1].plot(rows["spot"], rows["gamma"], label=_NAMES[name], linewidth=2)
    axes[0].set_title("Delta")
    axes[1].set_title("Gamma (the same for the call and the put)")
    for axis in axes:
        axis.set_xlabel("Spot")
        axis.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    figure.tight_layout()
    return _png(figure)


def convergence_figure(grid_run: Path, tree_run: Path) -> bytes:
    """Draw the European put's value as the steps grow: the tree, the grid, the closed form."""
    figure, axis = plt.subplots(figsize=(9.0, 3.8))
    exact = None
    for run, label, marker in ((tree_run, "Binomial tree (CRR)", "o"),
                               (grid_run, "Crank-Nicolson grid", "s")):  # fmt: skip
        table = pd.read_csv(run / "convergence.csv")
        rows = table[table["contract"] == "put_european"]
        axis.plot(rows["steps"], rows["value"], marker=marker, label=label, linewidth=1.5)
        exact = float(rows["reference"].iloc[0])
    assert exact is not None
    axis.axhline(exact, color="0.3", linestyle="--", linewidth=1.0, label="Black-Scholes")
    axis.set_xscale("log", base=2)
    axis.set_xlabel("Steps (spot steps for the grid)")
    axis.set_ylabel("Value of the European put")
    axis.grid(alpha=0.3)
    axis.legend(frameon=False)
    figure.tight_layout()
    return _png(figure)


def boundary_figure(grid_run: Path) -> bytes:
    """Draw the American put's early-exercise boundary over time."""
    table = pd.read_csv(grid_run / "exercise_boundary.csv")
    rows = table[table["contract"] == "put_american"].dropna()
    figure, axis = plt.subplots(figsize=(9.0, 3.6))
    axis.plot(rows["years"], rows["critical_spot"], linewidth=2, label="Critical spot")
    axis.axhline(50.0, color="0.3", linestyle="--", linewidth=1.0, label="Strike")
    axis.fill_between(rows["years"], 0, rows["critical_spot"], alpha=0.12,
                      label="Exercise now")  # fmt: skip
    axis.set_ylim(bottom=float(rows["critical_spot"].min()) * 0.9, top=52.0)
    axis.set_xlabel("Years from today")
    axis.set_ylabel("Spot")
    axis.grid(alpha=0.3)
    axis.legend(frameon=False, loc="lower right")
    figure.tight_layout()
    return _png(figure)


def american_figure(grid_run: Path) -> bytes:
    """Draw the American and the European put across the spot, with the payoff."""
    table = pd.read_csv(grid_run / "profiles.csv")
    american = table[table["contract"] == "put_american"]
    european = table[table["contract"] == "put_european"]
    figure, axis = plt.subplots(figsize=(9.0, 3.8))
    axis.plot(american["spot"], american["value"], linewidth=2, label="American put")
    axis.plot(european["spot"], european["value"], linewidth=2, label="European put")
    axis.plot(american["spot"], american["payoff_at_expiry"], linestyle="--", linewidth=1.2,
              color="0.3", label="Payoff")  # fmt: skip
    axis.set_xlabel("Spot")
    axis.set_ylabel("USD")
    axis.grid(alpha=0.3)
    axis.legend(frameon=False)
    figure.tight_layout()
    return _png(figure)


def monte_carlo_error_figure(pseudo_run: Path, sobol_run: Path) -> bytes:
    """Draw the textbook call's standard error against the numbers drawn, on log-log axes."""
    figure, axis = plt.subplots(figsize=(9.0, 4.0))
    pseudo = pd.read_csv(pseudo_run / "convergence.csv")
    pseudo = pseudo[pseudo["contract"] == "call_100"]
    sobol = pd.read_csv(sobol_run / "convergence.csv")
    sobol = sobol[sobol["contract"] == "call_100"]
    scramblings = int(pd.read_csv(sobol_run / "prices.csv")["replications"].iloc[0])
    numbers = np.asarray(pseudo["paths"], dtype=float)
    axis.plot(numbers, _EXACT_SD / np.sqrt(numbers), color="0.3", linestyle="--", linewidth=1.0,
              label="Pseudo-random, plain: exact, 1/\u221aN")  # fmt: skip
    axis.plot(numbers, pseudo["standard_error"], marker="o", linewidth=1.5,
              label="Pseudo-random, antithetic and control")  # fmt: skip
    axis.plot(np.asarray(sobol["paths"], dtype=float) * scramblings, sobol["standard_error"],
              marker="s", linewidth=1.5,
              label=f"Sobol, {scramblings} scramblings, control")  # fmt: skip
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("Numbers drawn (paths, times the scramblings)")
    axis.set_ylabel("Standard error of the call")
    axis.grid(alpha=0.3, which="both")
    axis.legend(frameon=False)
    figure.tight_layout()
    return _png(figure)


def variance_figure(pseudo_run: Path) -> bytes:
    """Draw what each technique saves: the variance ratios of ``variance_reduction``."""
    table = pd.read_csv(pseudo_run / "variance_reduction.csv")
    figure, axis = plt.subplots(figsize=(9.0, 4.2))
    techniques = list(dict.fromkeys(table["technique"]))
    width = 0.38
    for offset, (name, label) in zip((-width / 2, width / 2),
                                     (("call_100", "Call, strike 100"),
                                      ("put_90", "Put, strike 90")), strict=True):  # fmt: skip
        rows = table[table["contract"] == name].set_index("technique")
        axis.bar(np.arange(len(techniques)) + offset, rows.loc[techniques, "variance_ratio"],
                 width, label=label)  # fmt: skip
    axis.set_yscale("log")
    axis.set_xticks(np.arange(len(techniques)))
    axis.set_xticklabels([t.replace(", ", ",\n") for t in techniques], fontsize=8)
    axis.set_ylabel("Variance ratio (times fewer paths)")
    axis.axhline(1.0, color="0.3", linewidth=0.8)
    axis.grid(alpha=0.3, axis="y", which="both")
    axis.legend(frameon=False)
    figure.tight_layout()
    return _png(figure)


def estimators_figure(pseudo_run: Path, sobol_run: Path) -> bytes:
    """Draw how many times the paths the likelihood ratio needs against pathwise, per Greek."""
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
    greeks = ("delta", "gamma", "vega")
    for axis, run, title in ((axes[0], sobol_run, "Sobol, with the control"),
                             (axes[1], pseudo_run,
                              "Pseudo-random, antithetic and control")):  # fmt: skip
        table = pd.read_csv(run / "greeks.csv")
        rows = table[table["contract"] == "call_100"]
        ratios = []
        for greek in greeks:
            mine = rows[rows["greek"] == greek].set_index("estimator")["variance_per_path"]
            ratios.append(float(mine["likelihood ratio"]) / float(mine.drop("likelihood ratio")
                                                                  .iloc[0]))  # fmt: skip
        colours = ["#c0504d" if r > 1 else "#4f81bd" for r in ratios]
        axis.bar(greeks, ratios, color=colours)
        axis.axhline(1.0, color="0.3", linewidth=0.8)
        axis.set_yscale("log")
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.3, axis="y", which="both")
    axes[0].set_ylabel("Likelihood ratio's variance over pathwise")
    figure.tight_layout()
    return _png(figure)


def monitoring_figure(exotic_run: Path) -> bytes:
    """Draw the down-and-out call watched on 12, 52 and 252 dates: exact, BGK, continuous."""
    prices = pd.read_csv(exotic_run / "prices.csv", index_col=0)
    rows = prices.loc[list(_DOWN_AND_OUT)]
    dates = np.asarray(rows["dates"], dtype=float)
    figure, axis = plt.subplots(figsize=(9.0, 4.0))
    axis.errorbar(dates, rows["price"], yerr=_BAND * rows["price_standard_error"], fmt="o",
                  capsize=4, linewidth=1.5,
                  label="Monte Carlo on the dates, exact (99.99 % interval)")  # fmt: skip
    axis.plot(dates, rows["closed_form"], marker="x", linestyle="", markersize=9,
              label="Broadie-Glasserman-Kou, an approximation")  # fmt: skip
    continuous = float(prices["closed_form"]["down_and_out_continuous"])
    axis.axhline(continuous, color="0.3", linestyle="--", linewidth=1.0,
                 label="Watched continuously (closed form)")  # fmt: skip
    axis.set_xscale("log")
    axis.minorticks_off()
    axis.set_xticks(dates)
    axis.set_xticklabels([f"{int(d)}" for d in dates])
    axis.set_xlabel("Monitoring dates in the year (monthly, weekly, daily)")
    axis.set_ylabel("Down-and-out call, barrier 90")
    axis.grid(alpha=0.3, which="both")
    axis.legend(frameon=False)
    figure.tight_layout()
    return _png(figure)


def control_figure(exotic_run: Path) -> bytes:
    """Draw the arithmetic Asian's variance ratio by technique, the two controls side by side."""
    table = pd.read_csv(exotic_run / "variance_reduction.csv")
    rows = table[table["contract"] == "asian_arithmetic"].set_index("technique")
    rows = rows[rows["variance_ratio"].notna()]
    techniques = list(rows.index)
    colours = ["#c0504d" if rows.loc[t, "control"] == "geometric" else "#4f81bd"
               for t in techniques]  # fmt: skip
    figure, axis = plt.subplots(figsize=(9.0, 4.2))
    axis.bar(np.arange(len(techniques)), rows["variance_ratio"], color=colours)
    axis.set_yscale("log")
    axis.set_xticks(np.arange(len(techniques)))
    axis.set_xticklabels([_SHORT.get(t, t) for t in techniques], fontsize=8)
    axis.set_ylabel("Variance ratio (times fewer paths)")
    axis.axhline(1.0, color="0.3", linewidth=0.8)
    axis.grid(alpha=0.3, axis="y", which="both")
    axis.set_title("Arithmetic Asian call, 12 fixings: red bars use the geometric average",
                   fontsize=10)  # fmt: skip
    figure.tight_layout()
    return _png(figure)


def digital_figure(exotic_run: Path) -> bytes:
    """Draw the cash digital across the spot: value and delta, Monte Carlo and the closed form."""
    table = pd.read_csv(exotic_run / "profiles.csv")
    rows = table[table["contract"] == "cash_digital"]
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    spot = np.asarray(rows["spot"], dtype=float)
    for axis, value, error, exact, name in (
        (axes[0], "value", "standard_error", "closed_form", "Value today"),
        (axes[1], "delta", "delta_standard_error", "closed_form_delta",
         "Delta (likelihood ratio)"),
    ):  # fmt: skip
        axis.plot(spot, rows[exact], color="0.3", linewidth=1.0, label="Closed form")
        axis.errorbar(spot, rows[value], yerr=_BAND * rows[error], fmt="o", markersize=4,
                      capsize=3, label="Monte Carlo (99.99 % interval)")  # fmt: skip
        axis.set_xlabel("Spot")
        axis.set_title(name, fontsize=10)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Cash digital call, strike 100, pays 10")
    axes[0].legend(frameon=False)
    figure.tight_layout()
    return _png(figure)


def _slice(row: pd.Series) -> SviSlice:
    return SviSlice(
        time=float(row["time"]),
        a=float(row["a"]),
        b=float(row["b"]),
        m=float(row["m"]),
        rho=float(row["rho"]),
        sigma=float(row["sigma"]),
    )


def smiles_figure(svi_run: Path) -> bytes:
    """Draw each expiry's synthetic quotes, bid to ask, with its raw SVI fit."""
    quotes = pd.read_csv(svi_run / "quotes.csv")
    quotes = quotes[quotes["used"].astype(bool)]
    fit = pd.read_csv(svi_run / "fit.csv")
    figure, axes = plt.subplots(1, len(fit), figsize=(12.0, 3.6), sharey=True)
    for axis, (_, row) in zip(axes, fit.iterrows(), strict=True):
        mine = quotes[quotes["expiry"] == row["expiry"]]
        k = mine["log_moneyness"].to_numpy(dtype=float)
        mid = 100 * mine["mid_volatility"].to_numpy(dtype=float)
        low = mid - 100 * mine["bid_volatility"].to_numpy(dtype=float)
        high = 100 * mine["ask_volatility"].to_numpy(dtype=float) - mid
        axis.errorbar(k, mid, yerr=[low, high], fmt="o", markersize=3, capsize=2,
                      label="Synthetic quotes, bid to ask")  # fmt: skip
        grid = np.linspace(k.min() - 0.1, k.max() + 0.1, 200)
        axis.plot(grid, 100 * _slice(row).implied_volatility(grid), linewidth=1.5,
                  label="Raw SVI fit")  # fmt: skip
        axis.set_title(str(row["expiry"]), fontsize=10)
        axis.set_xlabel("Log-moneyness k")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Implied volatility (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    figure.suptitle("SYNTHETIC quotes: an SSVI surface with seeded noise, fitted by raw SVI",
                    fontsize=10)  # fmt: skip
    figure.tight_layout()
    return _png(figure)


def arbitrage_figure(svi_run: Path, ssvi_run: Path) -> bytes:
    """Draw g at the one-year expiry: raw SVI's below zero beyond the quotes, SSVI's above."""
    figure, axis = plt.subplots(figsize=(9.0, 4.0))
    grid = np.linspace(-1.5, 2.0, 701)
    for run, label in ((svi_run, "Raw SVI per expiry"), (ssvi_run, "SSVI")):
        fit = pd.read_csv(run / "fit.csv")
        row = fit[fit["expiry"] == _SURFACE_EXPIRY].iloc[0]
        axis.plot(grid, _slice(row).density_factor(grid), linewidth=1.5, label=label)
    fit = pd.read_csv(svi_run / "fit.csv")
    row = fit[fit["expiry"] == _SURFACE_EXPIRY].iloc[0]
    axis.axvspan(float(row["lowest_strike_k"]), float(row["highest_strike_k"]), color="0.9",
                 label="Quoted strikes")  # fmt: skip
    axis.axhline(0.0, color="0.3", linewidth=1.0)
    axis.set_xlabel("Log-moneyness k")
    axis.set_ylabel("g(k): below zero, a negative density")
    axis.set_title(f"Butterfly check at the {_SURFACE_EXPIRY} expiry (synthetic quotes)",
                   fontsize=10)  # fmt: skip
    axis.grid(alpha=0.3)
    axis.legend(frameon=False)
    figure.tight_layout()
    return _png(figure)


def local_figure(ssvi_run: Path) -> bytes:
    """Draw local against implied volatility across k at one year, and local across time."""
    local = pd.read_csv(ssvi_run / "local_volatility.csv")
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    year = local[local["expiry"] == _SURFACE_EXPIRY]
    k = year["log_moneyness"].to_numpy(dtype=float)
    left.plot(k, 100 * year["local_volatility"], linewidth=1.5, label="Local (Dupire)")
    left.plot(k, 100 * year["implied_volatility"], linewidth=1.5, linestyle="--",
              label="Implied")  # fmt: skip
    left.set_xlabel("Log-moneyness k")
    left.set_ylabel("Volatility (%)")
    left.set_title(f"At the {_SURFACE_EXPIRY} expiry", fontsize=10)
    left.grid(alpha=0.3)
    left.legend(frameon=False)
    for point in (-0.2, 0.0):
        path = local[np.isclose(local["log_moneyness"], point)]
        right.plot(path["time"], 100 * path["local_volatility"], marker="o", markersize=4,
                   linestyle="", label=f"k = {point:g}")  # fmt: skip
    for when in sorted(set(local.loc[local["expiry"].notna(), "time"])):
        right.axvline(float(when), color="0.8", linewidth=0.8)
    right.set_xlabel("Years (expiries marked)")
    right.set_ylabel("Local volatility (%)")
    right.set_title("Across time, sampled at and between the expiries", fontsize=10)
    right.grid(alpha=0.3)
    right.legend(frameon=False)
    figure.suptitle("SYNTHETIC quotes fitted by SSVI", fontsize=10)
    figure.tight_layout()
    return _png(figure)


_FO = HestonParameters(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
_CASE_I = HestonParameters(v0=0.04, kappa=0.5, theta=0.04, sigma=1.0, rho=-0.9)
_TERMS = tuple(2**k for k in range(5, 14))


def _cos_error(parameters: HestonParameters, time: float, half: float, terms: int) -> float:
    """Return COS's call at the money at ``terms`` terms and half-width ``half``, less Lewis's."""
    c1 = heston_cumulants(time, parameters).c1
    value = _series(OptionType.CALL, forward=100.0, strikes=np.array([100.0]), time=time,
                    discount=1.0, parameters=parameters, lower=np.array([c1 - half]),
                    length=2.0 * half, terms=terms).price[0]  # fmt: skip
    exact = heston_lewis(OptionType.CALL, forward=100.0, strike=100.0, time=time, discount=1.0,
                         parameters=parameters).price  # fmt: skip
    return abs(float(value) - exact)


def cos_range_figure() -> bytes:
    """Draw COS's error against its terms, with the range from c2 alone and from c2 and c4.

    Computed by the library at a fixed number of terms and range, not read from a run: the
    run's COS doubles its terms until they settle, which is what this figure explains.
    """
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    cases = ((_FO, 1.0, "Fang and Oosterlee's benchmark, one year"),
             (_CASE_I, 10.0, "Andersen's case I, ten years"))  # fmt: skip
    for axis, (parameters, time, title) in zip(axes, cases, strict=True):
        c = heston_cumulants(time, parameters)
        for half, label in ((COS_WIDTH * math.sqrt(c.c2), "range from c2 alone"),
                            (COS_WIDTH * math.sqrt(c.c2 + math.sqrt(c.c4)),
                             "range from c2 and c4 (ours)")):  # fmt: skip
            errors = [max(_cos_error(parameters, time, half, n), 1e-16) for n in _TERMS]
            axis.loglog(_TERMS, errors, marker="o", markersize=4, linewidth=1.5, label=label)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("COS terms N")
        axis.grid(alpha=0.3, which="both")
        axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("|COS - Lewis| at the money")
    figure.suptitle("A range too narrow leaves an error that more terms never remove (L = 12)",
                    fontsize=10)  # fmt: skip
    figure.tight_layout()
    return _png(figure)


def scheme_bias_figure(paths_run: Path) -> bytes:
    """Draw the call's path value less COS as the step shrinks: QE-M against Euler."""
    table = pd.read_csv(paths_run / "step_bias.csv")
    prices = pd.read_csv(paths_run / "prices.csv", index_col=0)
    years = float(prices["years"].loc["call_100"])
    figure, axis = plt.subplots(figsize=(9.0, 4.2))
    names = {"qe_m": "QE with the martingale correction", "euler": "Full-truncation Euler"}
    for scheme, label in names.items():
        rows = table[(table["contract"] == "call_100") & (table["scheme"] == scheme)]
        if rows.empty:
            raise ValueError(f"no step_bias rows for call_100 by {scheme}")
        step = years / rows["steps"].to_numpy(dtype=float)
        axis.errorbar(step, rows["difference"], yerr=1.96 * rows["standard_error"], marker="o",
                      markersize=4, capsize=3, linewidth=1.5, label=label)  # fmt: skip
    axis.axhline(0.0, color="0.3", linewidth=1.0)
    axis.set_xscale("log")
    ticks = sorted({years / float(s) for s in table["steps"]})
    axis.set_xticks(ticks, [f"{x:.3g}" for x in ticks])
    axis.minorticks_off()
    axis.set_xlabel("Step (years)")
    axis.set_ylabel("Paths less COS (95 % interval)")
    axis.set_title("Andersen's case I, ten years, K = 100: the bias shown, not quoted",
                   fontsize=10)  # fmt: skip
    axis.grid(alpha=0.3, which="both")
    axis.legend(frameon=False)
    figure.tight_layout()
    return _png(figure)


def heston_surface_figure(surface_run: Path) -> bytes:
    """Draw the quotes with Heston's calibrated smiles, and the redraws' kappa and sigma."""
    fit = pd.read_csv(surface_run / "heston_fit.csv")
    best = pd.read_csv(surface_run / "heston.csv").iloc[0]
    forwards = pd.read_csv(surface_run / "forwards.csv").set_index("expiry")
    stability = pd.read_csv(surface_run / "heston_stability.csv")
    names = ("v0", "kappa", "theta", "sigma", "rho")
    parameters = HestonParameters(**{name: float(best[name]) for name in names})
    expiries = list(dict.fromkeys(fit["expiry"]))
    figure = plt.figure(figsize=(12.0, 7.0))
    grid = figure.add_gridspec(2, len(expiries))
    for column, expiry in enumerate(expiries):
        axis = figure.add_subplot(grid[0, column])
        mine = fit[fit["expiry"] == expiry]
        k = mine["log_moneyness"].to_numpy(dtype=float)
        mid = 100 * mine["quote_volatility"].to_numpy(dtype=float)
        low = mid - 100 * mine["bid_volatility"].to_numpy(dtype=float)
        high = 100 * mine["ask_volatility"].to_numpy(dtype=float) - mid
        axis.errorbar(k, mid, yerr=[low, high], fmt="o", markersize=3, capsize=2,
                      label="Synthetic quotes, bid to ask")  # fmt: skip
        carry = forwards.loc[expiry]
        span = np.linspace(k.min() - 0.05, k.max() + 0.05, 61)
        smile = heston_smile(forward=float(carry["forward"]),
                             strikes=float(carry["forward"]) * np.exp(span),
                             time=float(carry["time"]), discount=float(carry["discount"]),
                             parameters=parameters)  # fmt: skip
        axis.plot(span, 100 * smile, linewidth=1.5, label="Heston, calibrated")
        axis.set_title(str(expiry), fontsize=10)
        axis.set_xlabel("Log-moneyness k")
        axis.grid(alpha=0.3)
        if column == 0:
            axis.set_ylabel("Implied volatility (%)")
            axis.legend(frameon=False, fontsize=7, loc="lower left")
    bottom = figure.add_subplot(grid[1, :])
    redraws = stability[stability["part"] == "redraw"]
    starts = stability[stability["part"] == "start"]
    label = f"{len(redraws)} redraws within the spread, each recalibrated"
    bottom.scatter(redraws["kappa"], redraws["sigma"], s=14, alpha=0.7, label=label)
    bottom.scatter(starts["kappa"], starts["sigma"], marker="x", s=60, color="0.2",
                   label="The starts' end points")  # fmt: skip
    bottom.scatter([best["kappa"]], [best["sigma"]], marker="*", s=160, color="C3",
                   label="Best fit")  # fmt: skip
    bottom.set_xlabel("kappa, the speed of mean reversion")
    bottom.set_ylabel("sigma, the volatility of variance")
    bottom.set_title("What the quotes pin down least: kappa and sigma move together",
                     fontsize=10)  # fmt: skip
    bottom.grid(alpha=0.3)
    bottom.legend(frameon=False, fontsize=8)
    figure.suptitle("SYNTHETIC quotes (an SSVI surface with seeded noise) and Heston "
                    "calibrated to them", fontsize=10)  # fmt: skip
    figure.tight_layout()
    return _png(figure)


def _percent(value: float) -> str:
    return f"{100 * value:.4g} %"


def hedging_frontier_figure(gbm_run: Path, heston_run: Path) -> bytes:
    """Draw the width against the cost (GBM), and the width against the dates (both worlds)."""
    gbm = pd.read_csv(gbm_run / "frontier.csv", index_col=0)
    world = pd.read_csv(heston_run / "frontier.csv", index_col=0)
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for volatility, rows in gbm.groupby("hedge_volatility", sort=True):
        theory = rows["leading_sd"].notna().all()
        name = f"Hedged at {_percent(float(str(volatility)))}" + (
            " (the world's)" if theory else " (the implied)"
        )
        left.plot(rows["mean_cost"], rows["sd_pnl"], marker="o", linewidth=1.5, label=name)
        for dates, row in rows.iterrows():
            left.annotate(f"{dates}", (row["mean_cost"], row["sd_pnl"]), fontsize=7,
                          xytext=(4, 4), textcoords="offset points")  # fmt: skip
        right.plot(rows.index, rows["sd_pnl"], marker="o", linewidth=1.5, label=f"GBM, {name}")
        if theory:
            right.plot(rows.index, rows["leading_sd"], linestyle="--", color="0.4",
                       label="GBM, leading order")  # fmt: skip
    right.plot(world.index, world["sd_pnl"], marker="s", linewidth=1.5,
               label="Heston world, Black-Scholes hedge")  # fmt: skip
    left.set_xlabel("Mean cost (discounted)")
    left.set_ylabel("Standard deviation of the P&L")
    left.set_title("GBM world at 25 %: hedging more often trades width for cost (dates marked)",
                   fontsize=9)  # fmt: skip
    right.set_xscale("log")
    right.set_yscale("log")
    for axis_ in (right.xaxis, right.yaxis):
        axis_.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axis_.set_minor_formatter(mpl.ticker.NullFormatter())
    right.set_yticks([0.5, 1, 2, 3, 4])
    right.set_xlabel("Rebalancing dates")
    right.set_ylabel("Standard deviation of the P&L")
    right.set_title("The width falls as 1/sqrt(N) only when the hedge knows the world",
                    fontsize=9)  # fmt: skip
    for axis in (left, right):
        axis.grid(alpha=0.3, which="both")
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return _png(figure)


def hedging_distribution_figure(gbm_run: Path) -> bytes:
    """Draw the P&L's density weekly and daily, at the implied and at the world's volatility."""
    table = pd.read_csv(gbm_run / "distribution.csv", index_col=0)
    scalars = json.loads((gbm_run / "record.json").read_text(encoding="utf-8"))["scalars"]
    identity = float(scalars["premium"]["value"]) - float(scalars["world_value"]["value"])
    figure, axis = plt.subplots(figsize=(9.0, 4.4))
    for series, rows in table.groupby("series", sort=False):
        if int(rows["every_days"].iloc[0]) not in (1, 5):
            continue
        style = "-" if int(rows["every_days"].iloc[0]) == 1 else ":"
        axis.plot(rows.index, rows["density"], linestyle=style, linewidth=1.5, label=str(series))
    axis.axvline(identity, color="0.3", linewidth=1.0,
                 label="Premium less the world's value (the mean without costs)")  # fmt: skip
    axis.set_xlim(identity - 6.0, identity + 4.0)
    axis.set_xlabel("P&L of the seller, discounted, costs paid")
    axis.set_ylabel("Density")
    axis.set_title("Sold at 20 % in a world at 25 %: the loss is the price gap; the right "
                   "volatility narrows it", fontsize=9)  # fmt: skip
    axis.grid(alpha=0.3)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return _png(figure)


def hedgers_figure(costs_run: Path, heston_run: Path) -> bytes:
    """Draw each hedger's width against its mean cost, in a GBM and in a Heston world (21.5)."""
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    titles = (
        "Constant volatility: the bands are below the fixed dates at every cost",
        "Heston world: only a second option takes away the risk of the volatility",
    )
    for axis, run, title in zip(axes, (costs_run, heston_run), titles, strict=True):
        # Rounded: the last digits depend on the NumPy version, and would move a few pixels.
        table = pd.read_csv(run / "hedgers.csv").round({"mean_cost": 9, "sd_pnl": 9})
        for name, rows in table.groupby("hedger", sort=False):
            fixed = name == "Fixed dates"
            axis.plot(rows["mean_cost"], rows["sd_pnl"], marker="o", linewidth=1.5,
                      color="0.35" if fixed else None, linestyle="--" if fixed else "-",
                      label="Fixed dates, Black-Scholes" if fixed else str(name))  # fmt: skip
        axis.set_xscale("log")
        axis.xaxis.set_major_locator(mpl.ticker.FixedLocator([0.08, 0.1, 0.15, 0.2, 0.3, 0.5]))
        axis.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        axis.set_ylim(bottom=0.0)
        axis.set_xlabel("Mean cost (discounted)")
        axis.set_ylabel("Standard deviation of the P&L")
        axis.set_title(title, fontsize=9)
        axis.grid(alpha=0.3)
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return _png(figure)


def mixing_figure(mixing_run: Path) -> bytes:
    """Draw the contracts' values over the mixing weight, and the leverage function (21.6)."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    # Rounded: the calibration's last digits depend on the SciPy version.
    prices = pd.read_csv(mixing_run / "mixing_prices.csv").round(3)
    for name, rows in prices.groupby("contract", sort=False):
        base = rows["local_volatility_value"]
        line = left.errorbar(rows["mixing"], rows["value"] - base, yerr=2 * rows["standard_error"],
                             marker="o", capsize=3, label=_MIXED[str(name)])  # fmt: skip
        left.plot([1.12], [(rows["heston_value"] - base).iloc[0]], marker="D",
                  color=line.lines[0].get_color())  # fmt: skip
    left.axhline(0.0, color="0.35", linewidth=0.8)
    left.set_xticks([0.0, 0.5, 1.0, 1.12], ["0", "0.5", "1", "Heston\nalone"])
    left.set_xlabel("Mixing weight")
    left.set_ylabel("Value less local volatility's")
    left.set_title("Same surface, other barriers (bars: two standard errors)", fontsize=9)
    leverage = pd.read_csv(mixing_run / "leverage.csv").round(3)
    chosen = leverage[(leverage["mixing"] == 1.0) & leverage["expiry"].notna()]
    for expiry, rows in chosen.groupby("expiry", sort=False):
        right.plot(rows["strike"], rows["leverage"], marker=".", label=str(expiry))
    right.axhline(1.0, color="0.35", linewidth=0.8)
    right.set_xlabel("Price")
    right.set_ylabel("Leverage")
    right.set_title("The leverage at a weight of 1: where Heston misses the surface", fontsize=9)
    for axis in (left, right):
        axis.grid(alpha=0.3)
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return _png(figure)


def protection_figure(history_run: Path) -> bytes:
    """Draw a protected sleeve against its block through history, with its rolls marked."""
    path = pd.read_csv(history_run / "path.csv", index_col=0, parse_dates=True)
    rolls = pd.read_csv(history_run / "rolls.csv", index_col=0)
    real = "net_real" in path.columns
    with_, without = ("net_real", "net_real_without") if real else ("net", "net_without")
    dates = pd.to_datetime(rolls["date"]) + pd.offsets.MonthEnd(0)
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10.0, 6.4), sharex=True,
                                         gridspec_kw={"height_ratios": [2.2, 1.0]})  # fmt: skip
    start = path[with_].iloc[0]
    top.plot(path.index, path[without] / start, linewidth=1.5, label="The block, unprotected")
    top.plot(path.index, path[with_] / start, linewidth=1.5,
             label="The sleeve: the block with a 90 % put rolled every quarter")  # fmt: skip
    paid = rolls["put_payoff"].fillna(0.0) > 0
    for day in dates[paid.to_numpy()]:
        top.axvline(day, color="0.6", linewidth=0.8, linestyle=":")
    top.set_ylabel("Value" + (" in real terms" if real else "") + " (1 at the first roll)")
    top.set_title("Rolls whose put paid off are dotted: the premium is paid every quarter, the "
                  "payoff only after a fall", fontsize=9)  # fmt: skip
    width = 60.0  # days
    bottom.bar(dates, -100 * rolls["premium"], width=width, label="Premium paid")
    bottom.bar(dates, 100 * rolls["put_payoff"].fillna(0.0), width=width,
               label="Payoff at expiry (dated at its roll)")  # fmt: skip
    bottom.axhline(0.0, color="0.3", linewidth=0.8)
    bottom.set_ylabel("Share of the sleeve (%)")
    for axis in (top, bottom):
        axis.grid(alpha=0.3)
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return _png(figure)


def position_figure(position_run: Path) -> bytes:
    """Draw a position's value today and payoff at expiry across the spot, and its delta."""
    position = pd.read_csv(position_run / "position.csv", index_col="spot")
    summary = pd.read_csv(position_run / "position_summary.csv", index_col="measure")
    values = {str(k): float(v) for k, v in summary["value"].items()}
    prices = pd.read_csv(position_run / "prices.csv", index_col="contract")
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10.0, 6.4), sharex=True,
                                         gridspec_kw={"height_ratios": [2.2, 1.0]})  # fmt: skip
    top.plot(position.index, position["value"], linewidth=1.5, label="Value today")
    top.plot(position.index, position["payoff_at_expiry"], linewidth=1.5, linestyle="--",
             label="Payoff at expiry")  # fmt: skip
    cost = values["cost"]
    top.axhline(cost, color="0.5", linewidth=0.8, linestyle=":",
                label=f"Cost today, {cost:,.0f}")  # fmt: skip
    for strike in prices["strike"]:
        for axis in (top, bottom):
            axis.axvline(float(strike), color="0.75", linewidth=0.8)
    breaks = [v for k, v in values.items() if k.startswith("break_even")]
    for point in breaks:
        top.plot([point], [cost], marker="o", color="0.2", linestyle="none")
    gain, loss = values["max_gain"], values["max_loss"]
    top.set_title(f"Largest gain at expiry {gain:,.0f}, largest loss {loss:,.0f}, break-even "
                  f"{', '.join(f'{p:,.0f}' for p in breaks)} (at face value); strikes in grey",
                  fontsize=9)  # fmt: skip
    top.set_ylabel("Value of the position")
    bottom.plot(position.index, position["delta"], linewidth=1.5, color="#009E73",
                label="Delta today")  # fmt: skip
    bottom.set_ylabel("Delta")
    bottom.set_xlabel("Spot")
    for axis in (top, bottom):
        axis.grid(alpha=0.3)
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return _png(figure)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the figures from the runs' folders into the output folder."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) not in (2, 4, 6, 7, 9, 11, 13, 14, 15, 17, 18):
        print("usage: options_figures.py RUN_FOLDER OUTPUT_FOLDER [GRID_RUN TREE_RUN "
              "[MONTE_CARLO_RUN SOBOL_RUN [EXOTIC_MONTE_CARLO_RUN [SSVI_RUN SVI_RUN "
              "[HESTON_PATHS_RUN HESTON_SURFACE_RUN [HEDGING_RUN HEDGING_HESTON_RUN "
              "[PROTECTION_RUN [POSITION_RUN [HEDGERS_RUN HEDGERS_HESTON_RUN [MIXING_RUN]]]]]]]]]]",
              file=sys.stderr)  # fmt: skip
        return 2
    run, out = Path(args[0]), Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    (out / FIGURES[0]).write_bytes(value_figure(run))
    (out / FIGURES[1]).write_bytes(greeks_figure(run))
    if len(args) >= 4:
        grid, tree = Path(args[2]), Path(args[3])
        (out / NUMERICAL_FIGURES[0]).write_bytes(convergence_figure(grid, tree))
        (out / NUMERICAL_FIGURES[1]).write_bytes(boundary_figure(grid))
        (out / NUMERICAL_FIGURES[2]).write_bytes(american_figure(grid))
    if len(args) >= 6:
        pseudo, sobol = Path(args[4]), Path(args[5])
        (out / MONTE_CARLO_FIGURES[0]).write_bytes(monte_carlo_error_figure(pseudo, sobol))
        (out / MONTE_CARLO_FIGURES[1]).write_bytes(variance_figure(pseudo))
        (out / MONTE_CARLO_FIGURES[2]).write_bytes(estimators_figure(pseudo, sobol))
    if len(args) >= 7:
        exotic = Path(args[6])
        (out / EXOTIC_FIGURES[0]).write_bytes(monitoring_figure(exotic))
        (out / EXOTIC_FIGURES[1]).write_bytes(control_figure(exotic))
        (out / EXOTIC_FIGURES[2]).write_bytes(digital_figure(exotic))
    if len(args) >= 9:
        ssvi, svi = Path(args[7]), Path(args[8])
        (out / SURFACE_FIGURES[0]).write_bytes(smiles_figure(svi))
        (out / SURFACE_FIGURES[1]).write_bytes(arbitrage_figure(svi, ssvi))
        (out / SURFACE_FIGURES[2]).write_bytes(local_figure(ssvi))
    if len(args) >= 11:
        paths, surface = Path(args[9]), Path(args[10])
        (out / HESTON_FIGURES[0]).write_bytes(cos_range_figure())
        (out / HESTON_FIGURES[1]).write_bytes(scheme_bias_figure(paths))
        (out / HESTON_FIGURES[2]).write_bytes(heston_surface_figure(surface))
    if len(args) >= 13:
        gbm, world = Path(args[11]), Path(args[12])
        (out / HEDGING_FIGURES[0]).write_bytes(hedging_frontier_figure(gbm, world))
        (out / HEDGING_FIGURES[1]).write_bytes(hedging_distribution_figure(gbm))
    if len(args) >= 14:
        (out / PROTECTION_FIGURES[0]).write_bytes(protection_figure(Path(args[13])))
    if len(args) >= 15:
        (out / POSITION_FIGURES[0]).write_bytes(position_figure(Path(args[14])))
    if len(args) >= 17:
        (out / HEDGER_FIGURES[0]).write_bytes(hedgers_figure(Path(args[15]), Path(args[16])))
    if len(args) == 18:
        (out / MIXING_FIGURES[0]).write_bytes(mixing_figure(Path(args[17])))
    return 0


if __name__ == "__main__":  # pragma: no cover - run by hand after the example
    raise SystemExit(main())
