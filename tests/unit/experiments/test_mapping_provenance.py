"""A mapped file's provenance names the mapping's source (design note 15.3).

The full portfolio-report example is run with three of its mappings naming a source: the EUR
prices (Amundi), the holdings (Invesco) and the tracking file (Euronext). Its *Sources* table
then holds those three lines of terms, and every other file keeps the user's line.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

from qrlab.data import HAND_SOURCES
from qrlab.experiments import run_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds._params import local_provenance

ROOT = Path(__file__).parents[3]
FULL = ROOT / "configs/experiments/example_portfolio_report_full.toml"
USER_TERMS = "user-supplied file; stays in the git-ignored data folder"


def test_a_file_without_a_source_keeps_the_user_line(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_bytes(b"x")
    provenance = local_provenance(path, dataset="prices")
    assert provenance.source == "user"
    assert provenance.terms == USER_TERMS


def test_a_file_with_a_source_takes_its_key_and_terms(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_bytes(b"x")
    provenance = local_provenance(path, dataset="prices", source=HAND_SOURCES["amundi"])
    assert provenance.source == "amundi"
    assert provenance.terms == HAND_SOURCES["amundi"].terms
    assert provenance.url == "file:prices.csv"
    assert provenance.dataset == "prices"


def _named(tmp: Path, original: Path, key: str) -> str:
    path = tmp / f"{key}_{original.name}"
    path.write_text(f'source = "{key}"\n' + original.read_text(encoding="utf-8"), "utf-8")
    return path.as_posix()


def _config(tmp: Path) -> Path:
    text = FULL.read_text(encoding="utf-8")
    text = text.replace('"../../', f'"{ROOT.as_posix()}/').replace(
        '"../', f'"{(ROOT / "configs").as_posix()}/'
    )
    replacements = {
        "examples/data/prices_mapping.toml": "amundi",
        "configs/csv_mappings/example_holdings.toml": "invesco",
        "examples/data/tracking_world_mapping.toml": "euronext",
    }
    for relative, key in replacements.items():
        original = (ROOT / relative).as_posix()
        assert text.count(f'"{original}"') == 1, relative
        text = text.replace(f'"{original}"', f'"{_named(tmp, ROOT / relative, key)}"')
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + f'directory = "{(tmp / "out").as_posix()}"' + text[end + 1 :]
    config = tmp / "config.toml"
    config.write_text(text, encoding="utf-8")
    return config


def _sources(report: Path) -> list[list[str]]:
    """Return the rows of the report's sources table, as text cells."""
    page = report.read_text(encoding="utf-8")
    table = page[page.index("<th>Condizioni</th>") :]
    table = table[: table.index("</table>")]
    rows = re.findall(r"<tr>(.*?)</tr>", table, flags=re.S)
    return [
        [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<td.*?</td>", r)]
        for r in rows
        if "<td" in r
    ]


def test_the_report_names_each_mapped_source(tmp_path: Path) -> None:
    result = run_experiment(_config(tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record.get("error")
    rows = {(row[0], row[1]): row[-1] for row in _sources(result.output_dir / "report.html")}
    assert rows[("amundi", "prices")] == HAND_SOURCES["amundi"].terms
    assert rows[("invesco", "holdings_IE0000000012")] == HAND_SOURCES["invesco"].terms
    assert rows[("euronext", "tracking_IE0000000012")] == HAND_SOURCES["euronext"].terms
    assert rows[("user", "prices_usd")] == USER_TERMS
    assert rows[("user", "transactions")] == USER_TERMS
