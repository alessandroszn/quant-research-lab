"""Draw the options guide's figures from an ``option_pricing`` run (design note 17.1).

Usage, from the repository root, after running the example:
``uv run qrlab run configs/experiments/example_option_pricing.toml``
``uv run python scripts/options_figures.py results/example-option-pricing docs/_static/options``

The figures are drawn only from the run's ``profiles.csv``, so they show exactly what the run
wrote. The PNG files are deterministic: the same table gives the same bytes.
"""

from __future__ import annotations

import io
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # before pyplot is imported: no display is ever needed
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

__all__ = ["FIGURES", "greeks_figure", "main", "value_figure"]

FIGURES = ("value-and-payoff.png", "delta-and-gamma.png")
_CONTRACTS = ("call_4200", "put_4200")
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


def main(argv: Sequence[str] | None = None) -> int:
    """Write the figures from the run's folder into the output folder."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: options_figures.py RUN_FOLDER OUTPUT_FOLDER", file=sys.stderr)
        return 2
    run, out = Path(args[0]), Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    (out / FIGURES[0]).write_bytes(value_figure(run))
    (out / FIGURES[1]).write_bytes(greeks_figure(run))
    return 0


if __name__ == "__main__":  # pragma: no cover - run by hand after the example
    raise SystemExit(main())
