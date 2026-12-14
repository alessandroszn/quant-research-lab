"""Data access, provenance and point-in-time handling.

Invariants: raw source data is stored byte-for-byte, read-only and never overwritten; every
dataset records where it came from (:class:`Provenance`) and, where known, when each value
became available; units, currency and total- vs. price-return treatment are declared, never
implied; parsers are strict and never guess formats.

Modules:

- ``store``, ``provenance``, ``fetch``: raw store with vintages, provenance records, the
  :class:`Dataset` container and an HTTPS fetcher.
- ``ken_french``: Fama-French and momentum factors.
- ``ecb``: euro reference FX rates, €STR, euro-area HICP and the AAA yield curve.
- ``open_asset_pricing``: Open Source Asset Pricing long-short returns and signal
  documentation (Chen and Zimmermann, CC BY 4.0), at a pinned revision (``OSAP_REVISION``).
- ``user_csv``: user price files read through explicit mappings.
- ``hand_sources``: the sources of files downloaded by hand whose terms were read, named
  by a mapping's ``source`` (design note 15.3).
- ``bundesbank``: the term structure of German Federal securities, monthly since 1972.
- ``jst``: the Jorda-Schularick-Taylor Macrohistory Database, release 6 (annual, 1870-2020),
  downloaded by hand.
- ``automated``: the Ken French, ECB and Bundesbank datasets ``qrlab fetch`` downloads by
  itself.

Downloading (network) and parsing (pure functions of bytes) are always separate.
"""

from qrlab.data.bundesbank import (
    BUNDESBANK_SERIES,
    download_bundesbank_series,
    parse_bundesbank_curve,
)
from qrlab.data.ecb import (
    ECB_SERIES,
    download_ecb_fx,
    download_ecb_series,
    fx_rate,
    parse_ecb_fx,
    parse_estr,
    parse_hicp,
    parse_yield_curve,
)
from qrlab.data.errors import DataNotFoundError, FetchError, IntegrityError, ParseError
from qrlab.data.fetch import Fetcher, RetryingFetcher, UrlFetcher
from qrlab.data.hand_sources import HAND_SOURCES, Decision, HandSource, hand_source
from qrlab.data.ken_french import (
    KEN_FRENCH_DATASETS,
    download_ken_french,
    parse_ken_french,
    parse_ken_french_table,
)
from qrlab.data.open_asset_pricing import (
    OSAP_FILES,
    download_osap,
    parse_long_short_returns,
    parse_signal_doc,
)
from qrlab.data.open_asset_pricing import REVISION as OSAP_REVISION
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.sheets import FileFormat, read_spreadsheetml_rows, read_xlsx_rows
from qrlab.data.store import RawStore, StoredFile, download
from qrlab.data.user_csv import (
    ColumnSpec,
    CsvMapping,
    PriceData,
    PriceType,
    import_local_file,
    load_csv_mapping,
    parse_price_csv,
)

__all__ = [
    "BUNDESBANK_SERIES",
    "ECB_SERIES",
    "HAND_SOURCES",
    "KEN_FRENCH_DATASETS",
    "OSAP_FILES",
    "OSAP_REVISION",
    "ColumnSpec",
    "CsvMapping",
    "DataNotFoundError",
    "Dataset",
    "Decision",
    "FetchError",
    "Fetcher",
    "FileFormat",
    "HandSource",
    "IntegrityError",
    "ParseError",
    "PriceData",
    "PriceType",
    "Provenance",
    "RawStore",
    "RetryingFetcher",
    "StoredFile",
    "Unit",
    "UrlFetcher",
    "download",
    "download_bundesbank_series",
    "download_ecb_fx",
    "download_ecb_series",
    "download_ken_french",
    "download_osap",
    "fx_rate",
    "hand_source",
    "import_local_file",
    "load_csv_mapping",
    "parse_bundesbank_curve",
    "parse_ecb_fx",
    "parse_estr",
    "parse_hicp",
    "parse_ken_french",
    "parse_ken_french_table",
    "parse_long_short_returns",
    "parse_price_csv",
    "parse_signal_doc",
    "parse_yield_curve",
    "read_spreadsheetml_rows",
    "read_xlsx_rows",
]
