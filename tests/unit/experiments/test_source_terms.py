"""The Italian summaries of the sources' terms (design note 22.22, C6)."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

from qrlab.data import bis, jkp, jst, ken_french
from qrlab.experiments.source_terms import terms_text

ROOT = Path(__file__).parents[3]


def test_every_source_we_download_from_has_its_terms_in_italian() -> None:
    checked = 0
    for path in sorted((ROOT / "src" / "qrlab" / "data").glob("*.py")):
        if re.search(r"^TERMS = ", path.read_text(encoding="utf-8"), re.M) is None:
            continue
        terms = importlib.import_module(f"qrlab.data.{path.stem}").TERMS
        said = terms_text(terms, "it")
        assert said != terms, path.stem
        assert said.endswith(".")
        assert terms_text(terms, "en") == terms  # in English, the source's own words
        checked += 1
    assert checked >= 20


def test_a_condition_is_not_lost_in_the_summary() -> None:
    for terms in (bis.TERMS, jkp.TERMS, jst.TERMS):
        said = terms_text(terms, "it")
        assert "non commercial" in said
        assert "citando" in said
    assert "non ridistribuire" in terms_text(ken_french.TERMS, "it")
    assert terms_text("a licence nobody knows", "it") == "a licence nobody knows"
