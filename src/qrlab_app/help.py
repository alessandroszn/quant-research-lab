"""Help on every screen: what it answers, what to keep in mind, where to read more (14.6b, R11).

The help of a screen is written in Markdown from three sources:

- the screen's question and a sentence on what it does (``strings``, both languages);
- the limits its analyses declare in the library (``qrlab.experiments.labels.kind_notes``),
  the same points as the results' notice;
- links to the methodology pages (``docs/methodology``), which open in the same window. They
  are in English only, and the help says so.

From a source checkout the pages are read from the repository; the Windows program ships them
under ``methodology/`` (``packaging/qrlab.spec``). Sphinx roles become plain code, so a page reads
the same without Sphinx.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

from qrlab.experiments.labels import kind_notes
from qrlab_app.strings import tr

__all__ = ["HELP_PAGES", "help_markdown", "methodology_folder", "page_markdown", "plain_markdown"]

HELP_PAGES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "nav.home": (),
        "nav.guide": (),
        "nav.catalogue": ("overfitting", "look-ahead-bias"),
        "nav.try": ("overfitting", "projections", "survivorship-bias"),
        "nav.compare": ("overfitting", "projections", "look-ahead-bias"),
        "nav.portfolios": ("personal-data", "currency-errors"),
        "nav.portfolio": (
            "performance-measures",
            "currency-errors",
            "stale-look-through",
            "dividends",
        ),
        "nav.risk": ("annualisation", "look-ahead-bias", "numerical-errors"),
        "nav.projections": ("projections", "annualisation"),
        "nav.assets": ("survivorship-bias", "currency-errors", "dividends", "annualisation"),
        "nav.lab": (
            "look-ahead-bias",
            "costs-and-taxes",
            "survivorship-bias",
            "return-misalignment",
        ),
        "nav.future": ("projections", "overfitting"),
        "nav.check": ("projections", "data-leakage", "overfitting"),
        "nav.shocks": ("projections", "currency-errors"),
        "nav.construction": ("overfitting", "numerical-errors"),
        "nav.optimiser": ("overfitting", "data-leakage", "numerical-errors"),
        "nav.options": ("numerical-errors",),
        "nav.economy": ("look-ahead-bias", "overfitting"),
        "nav.premia": ("cross-sectional-tests", "overfitting"),
        "nav.explain": ("overfitting", "currency-errors", "benchmark-mismatch"),
        "nav.backtests": (
            "look-ahead-bias",
            "overfitting",
            "data-leakage",
            "costs-and-taxes",
            "benchmark-mismatch",
        ),
        "nav.data": ("personal-data", "survivorship-bias"),
        "nav.activity": (),
        "nav.settings": ("personal-data",),
    }
)
"""Screen -> the methodology pages its help links to, most relevant first."""

_ROLE = re.compile(r"\{[a-z]+(?::[a-z]+)?\}`([^`]+)`")


def methodology_folder() -> Path | None:
    """Return the folder of the methodology pages, or None when this installation has none."""
    bundle = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and bundle is not None:
        folder = Path(bundle) / "methodology"
    else:
        folder = Path(__file__).resolve().parents[2] / "docs" / "methodology"
    return folder if folder.is_dir() else None


def plain_markdown(text: str) -> str:
    """Turn Sphinx roles into plain code: ``{py:func}`qrlab.x``` becomes ```qrlab.x```."""
    return _ROLE.sub(r"`\1`", text)


def page_markdown(folder: Path, page: str) -> str | None:
    """Return a methodology page as plain Markdown, or None when it is not there."""
    path = Path(folder) / f"{page}.md"
    return plain_markdown(path.read_text(encoding="utf-8")) if path.is_file() else None


def help_markdown(key: str, kinds: Sequence[str], language: str, folder: Path | None) -> str:
    """Return the help of the screen ``key`` (showing ``kinds``) as Markdown."""
    lines = [
        f"## {tr(key, language)}",
        "",
        f"*{tr(f'{key}.question', language)}*",
        "",
        tr(f"help.{key}", language),
    ]
    notes: list[str] = []
    for kind in kinds:
        notes += [n for n in kind_notes(kind, language) if n not in notes]
    if notes:
        lines += ["", f"### {tr('help.limits', language)}", ""]
        lines += [f"- {note}" for note in notes]
    pages = HELP_PAGES.get(key, ())
    if pages:
        lines += ["", f"### {tr('help.more', language)}", ""]
        if folder is None:
            lines.append(tr("help.no_pages", language))
        else:
            for page in pages:
                text = page_markdown(folder, page)
                if text is not None:
                    title = text.splitlines()[0].removeprefix("# ").strip()
                    lines.append(f"- [{title}](page:{page})")
    return "\n".join(lines) + "\n"
