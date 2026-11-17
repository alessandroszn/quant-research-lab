"""Write the synthetic source files of the ``asset_history`` example (design note 14.1).

Usage, from the repository root: ``uv run python scripts/make_example_blocks.py``

The files have the exact formats of the real sources (Ken French zips, the ECB's reference-rate
zip and Data Portal CSVs), so the example runs the real parsers, but every number is made up:
seeded random returns and rates, no real data. A test checks that the committed files equal
this script's output.
"""

from __future__ import annotations

import io
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from qrlab.core.calendar import target2_calendar

__all__ = ["FILES", "OUTPUT", "files", "main"]

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "examples" / "data" / "blocks"
FILES = (
    "F-F_Research_Data_Factors_CSV.zip",
    "Developed_3_Factors_CSV.zip",
    "eurofxref-hist.zip",
    "eonia.csv",
    "estr.csv",
    "hicp_euro_area.csv",
    "yc_aaa_spot_9y.csv",
    "yc_aaa_spot_10y.csv",
)
_SEED = 20261117
_FIRST, _LAST = "2014-12-01", "2021-12-31"
_SWITCH = pd.Timestamp("2019-10-01")
_SDMX = "KEY,FREQ,TIME_PERIOD,OBS_VALUE,OBS_STATUS,UNIT_MEASURE,UNIT,UNIT_MULT,UNIT_INDEX_BASE"


def _zip(name: str, text: str) -> bytes:
    """One member with a fixed timestamp, so the bytes never change."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 11, 17, 0, 0, 0)), text)
    return buffer.getvalue()


def _ken_french(title: str, months: pd.DatetimeIndex, rng: np.random.Generator) -> str:
    lines = [title, "", ",Mkt-RF,SMB,HML,RF"]
    for month in months:
        market, smb, hml = rng.normal([0.6, 0.1, 0.0], [4.0, 2.0, 2.0])
        lines.append(f"{month:%Y%m},{market:8.2f},{smb:8.2f},{hml:8.2f},{0.10:8.2f}")
    return "\r\n".join([*lines, "", "Synthetic data for the qrlab example; not real.", ""])


def _sdmx(key: str, unit: tuple[str, str], rows: list[tuple[str, float]], base: str = "") -> str:
    measure, unit_code = unit
    body = [
        f"{key},X,{period},{value:.6f},A,{measure},{unit_code},0,{base}" for period, value in rows
    ]
    return "\n".join([_SDMX, *body, ""])


def files() -> dict[str, bytes]:
    """Return every example file's name and bytes."""
    rng = np.random.default_rng(_SEED)
    months = pd.date_range(_FIRST, _LAST, freq="ME")
    calendar = target2_calendar(range(2014, 2023))
    days = calendar.business_days(pd.Timestamp(_FIRST).date(), pd.Timestamp(_LAST).date())
    us = _ken_french("Synthetic US factors (qrlab example).", months, rng)
    developed = _ken_french("Synthetic developed factors (qrlab example).", months, rng)
    usd = 1.10 * np.exp(np.cumsum(rng.normal(0.0, 0.004, len(days))))
    fx_lines = ["Date,USD,JPY,"] + [
        f"{d:%Y-%m-%d},{v:.4f},130.00," for d, v in zip(days[::-1], usd[::-1], strict=True)
    ]
    short = 0.0050 + np.cumsum(rng.normal(0.0, 0.0003, len(days)))
    long = short + 0.0010
    eonia_days = days[days < _SWITCH]
    estr_days = days[days >= _SWITCH]
    hicp = 100.0 * np.cumprod(1.0 + rng.normal(0.0012, 0.002, len(months)))
    return {
        "F-F_Research_Data_Factors_CSV.zip": _zip("F-F_Research_Data_Factors.csv", us),
        "Developed_3_Factors_CSV.zip": _zip("Developed_3_Factors.csv", developed),
        "eurofxref-hist.zip": _zip("eurofxref-hist.csv", "\n".join(fx_lines) + "\n"),
        "eonia.csv": _sdmx(
            "EON.D.EONIA_TO.RATE", ("", "PC"), [(f"{d:%Y-%m-%d}", -0.30) for d in eonia_days]
        ).encode(),
        "estr.csv": _sdmx(
            "EST.B.EU000A2X2A25.WT", ("PC", ""), [(f"{d:%Y-%m-%d}", -0.55) for d in estr_days]
        ).encode(),
        "hicp_euro_area.csv": _sdmx(
            "HICP.M.U2.N.000000.4D0.INX",
            ("", "IX"),
            [(f"{m:%Y-%m}", v) for m, v in zip(months, hicp, strict=True)],
            base="2025 = 100",
        ).encode(),
        "yc_aaa_spot_9y.csv": _sdmx(
            "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_9Y",
            ("", "PCPA"),
            [(f"{d:%Y-%m-%d}", 100 * v) for d, v in zip(days, short, strict=True)],
        ).encode(),
        "yc_aaa_spot_10y.csv": _sdmx(
            "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y",
            ("", "PCPA"),
            [(f"{d:%Y-%m-%d}", 100 * v) for d, v in zip(days, long, strict=True)],
        ).encode(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Write the files; return 0, or 2 when called with arguments."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        print(__doc__)
        return 2
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, content in files().items():
        (OUTPUT / name).write_bytes(content)
    print(f"wrote {len(FILES)} files to {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - the command line
    raise SystemExit(main())
