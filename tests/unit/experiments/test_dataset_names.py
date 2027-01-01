"""The building blocks' datasets in plain words (design note 14.6b, step R11)."""

from __future__ import annotations

import pytest

from qrlab.data.jkp import JKP_DATASETS
from qrlab.experiments.dataset_names import DATASET_NAMES, dataset_name
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _economy_files as ef
from qrlab.experiments.kinds import _factor_files as ff


@pytest.mark.parametrize(
    ("dataset", "language", "expected"),
    [
        ("hicp_euro_area", "it", "Inflazione dell'area euro, HICP (BCE)"),
        ("hicp_euro_area", "en", "Euro-area inflation, HICP (ECB)"),
        ("yc_aaa_spot_10y", "it", "Rendimento dei titoli di Stato AAA in euro, 10 anni (BCE)"),
        ("yc_aaa_spot_1y", "it", "Rendimento dei titoli di Stato AAA in euro, 1 anno (BCE)"),
        ("bund_spot_1y", "en", "German government yield, 1 year (Bundesbank)"),
        ("bund_spot_20y", "en", "German government yield, 20 years (Bundesbank)"),
        ("estr", "en", "\N{EURO SIGN}STR overnight rate (ECB)"),
        ("my_prices", "it", "my_prices"),  # not declared: its code
        ("yc_aaa_spot_xy", "en", "yc_aaa_spot_xy"),  # not a maturity
    ],
)
def test_names_written_by_hand(dataset: str, language: str, expected: str) -> None:
    assert dataset_name(dataset, language) == expected


def test_every_building_block_dataset_has_a_name() -> None:
    # The explain lab's factors too (22.19), the economy's files and the areas' factors (22.22).
    read = {*b.INPUTS.values(), *ff.INPUTS.values(), *ef.INPUTS.values(), *JKP_DATASETS}
    for dataset in sorted(read):
        for language in ("en", "it"):
            assert dataset_name(dataset, language) != dataset, (dataset, language)
    assert set(DATASET_NAMES) <= read  # no name for a dataset no analysis on blocks reads
