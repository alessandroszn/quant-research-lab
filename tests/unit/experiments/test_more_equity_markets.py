"""The files of design note 22.1 as the building-block kinds load them.

Synthetic files in the library's layout: the section the blocks must read holds 1.25 %, every
other section holds another number, so loading the wrong section cannot pass.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from qrlab.blocks import CATALOGUE, block
from qrlab.data.automated import AUTOMATED
from qrlab.data.ken_french import KEN_FRENCH_DATASETS
from qrlab.experiments.dataset_names import DATASET_NAMES
from qrlab.experiments.kinds import _blocks as b

NEW_INPUTS = {
    "kf_japan": "Japan_3_Factors",
    "kf_asia_pacific": "Asia_Pacific_ex_Japan_3_Factors",
    "kf_north_america": "North_America_3_Factors",
    "kf_world_ex_us": "Developed_ex_US_3_Factors",
    "kf_countries": "F-F_International_Countries",
    "kf_industries": "10_Industry_Portfolios",
    "kf_size_value": "6_Portfolios_2x3",
    "kf_size": "Portfolios_Formed_on_ME",
}


def _store(path: Path, text: str) -> Path:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("file.csv", text)
    path.write_bytes(buffer.getvalue())
    return path


def test_every_new_file_has_an_input_a_name_and_a_download() -> None:
    for name, dataset in NEW_INPUTS.items():
        assert b.INPUTS[name] == dataset
        assert b.source_of(dataset) == "ken_french"
        assert AUTOMATED[dataset] == "ken_french"
        assert dataset in DATASET_NAMES
    needed = {d for item in CATALOGUE.values() for d in item.datasets}
    assert needed <= set(b.INPUT_OF)


@pytest.mark.parametrize(
    ("dataset", "title", "block_id"),
    [
        ("10_Industry_Portfolios", "Average Value Weighted Returns -- Monthly",
         "us_industry_energy"),
        ("6_Portfolios_2x3", "Average Value Weighted Returns -- Monthly", "us_small_value"),
        ("Portfolios_Formed_on_ME", "Average Value Weight Returns -- Monthly",
         "us_small_equity"),
    ],
)  # fmt: skip
def test_the_value_weighted_monthly_section_is_loaded(
    tmp_path: Path, dataset: str, title: str, block_id: str
) -> None:
    columns = KEN_FRENCH_DATASETS[dataset].columns
    header = "," + ",".join(columns)

    def section(name: str, value: str) -> str:
        return f"  {name}\n{header}\n202610" + f",{value}" * len(columns) + "\n"

    text = "\n".join(
        [
            section(title, "   1.25"),
            section("Average Equal Weighted Returns -- Monthly", "   2.00"),
            section("Number of Firms in Portfolios", "     30"),
        ]
    )
    loaded = b.load(_store(tmp_path / "file.zip", text), dataset)
    assert block(block_id).returns({dataset: loaded}).tolist() == pytest.approx([0.0125])
