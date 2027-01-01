"""Data access, provenance and point-in-time handling.

Invariants: raw source data is stored byte-for-byte, read-only and never overwritten; every
dataset records where it came from (:class:`Provenance`) and, where known, when each value
became available; units, currency and total- vs. price-return treatment are declared, never
implied; parsers are strict and never guess formats.

Modules:

- ``store``, ``provenance``, ``fetch``: raw store with vintages, provenance records, the
  :class:`Dataset` container and an HTTPS fetcher.
- ``ken_french``: Fama-French and momentum factors, and portfolios.
- ``ken_french_countries``: the market returns of single countries, from the same library.
- ``ecb``: euro reference FX rates, €STR, euro-area HICP, the AAA yield curve and the
  Eurosystem's gold reserves.
- ``open_asset_pricing``: Open Source Asset Pricing long-short returns and signal
  documentation (Chen and Zimmermann, CC BY 4.0), at a pinned revision (``OSAP_REVISION``).
- ``user_csv``: user price files read through explicit mappings.
- ``hand_sources``: the sources of files downloaded by hand whose terms were read, named
  by a mapping's ``source`` (design note 15.3).
- ``bundesbank``: the term structure of German Federal securities, monthly since 1972.
- ``federal_reserve``, ``bank_of_england``, ``snb``: the government bond curves of the United
  States (daily, nominal and real), the United Kingdom (monthly, nominal and real) and
  Switzerland (monthly), and SONIA;
  ``snb`` also the Swiss National Bank's gold reserves.
- ``nbb``, ``mof_japan``, ``bde``: published government bond yields of Belgium, Japan and Spain
  (design note 22.4), from which the library builds bond blocks.
- ``eiopa``: EIOPA's monthly risk-free curve of the euro, built from swaps, one ZIP a month
  downloaded by hand (design note 22.8).
- ``bls``, ``ons``: the US CPI-U (by POST, one file per decade), the UK CPI and the UK RPI.
- ``bis``: exchange rates before the euro, policy rates and long consumer price series of the
  Bank for International Settlements (design note 22.16).
- ``bis_economy``, ``ecb_stress``, ``world_bank``: houses, debts and effective exchange rates by
  country, the ECB's indicators of financial stress and commodity prices, for the economy page;
  ``federal_reserve`` also has the excess bond premium of US companies (design note 22.22).
- ``jkp``: monthly factor returns by country from Global Factor Data (Jensen, Kelly and Pedersen,
  CC BY-NC 4.0; design note 22.22).
- ``us_treasury``: the US Treasury's month-end curve of corporate bonds (HQM), from old ``.xls``
  files; ``boj``, ``bank_of_canada``: the overnight rates of the yen and the Canadian dollar
  (``snb`` has the franc's); ``eurostat``: consumer prices by country (22.16).
- ``jst``: the Jorda-Schularick-Taylor Macrohistory Database, release 6 (annual, 1870-2020),
  downloaded by hand.
- ``automated``: the datasets ``qrlab fetch`` downloads by itself, all from the Ken French
  library, the central banks, the BIS, the World Bank, Global Factor Data, the US Treasury,
  Japan's Ministry of Finance and the statistics offices above.

Downloading (network) and parsing (pure functions of bytes) are always separate.
"""

from qrlab.data.bank_of_england import (
    BANK_OF_ENGLAND_DATASETS,
    download_bank_of_england,
    parse_sonia,
    parse_uk_curve,
)
from qrlab.data.bls import CPI_DATASETS, cpi_index, download_cpi, parse_cpi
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
    parse_eurosystem_gold,
    parse_hicp,
    parse_yield_curve,
)
from qrlab.data.eiopa import EIOPA_MATURITIES, eiopa_dataset, parse_eiopa_curve
from qrlab.data.errors import DataNotFoundError, FetchError, IntegrityError, ParseError
from qrlab.data.federal_reserve import (
    download_us_curve,
    download_us_real_curve,
    parse_us_curve,
    parse_us_real_curve,
)
from qrlab.data.fetch import Fetcher, Poster, RetryingFetcher, UrlFetcher
from qrlab.data.hand_sources import HAND_SOURCES, Decision, HandSource, hand_source
from qrlab.data.ken_french import (
    KEN_FRENCH_DATASETS,
    download_ken_french,
    parse_ken_french,
    parse_ken_french_table,
)
from qrlab.data.ken_french_countries import (
    download_ken_french_countries,
    parse_ken_french_countries,
)
from qrlab.data.ons import download_uk_cpi, parse_uk_cpi
from qrlab.data.open_asset_pricing import (
    OSAP_FILES,
    download_osap,
    parse_long_short_returns,
    parse_signal_doc,
)
from qrlab.data.open_asset_pricing import REVISION as OSAP_REVISION
from qrlab.data.price_layouts import (
    PriceLayout,
    RecognisedPrices,
    first_difference,
    join_prices,
    price_layouts,
    price_mapping_text,
    recognise_prices,
)
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.sheets import (
    FileFormat,
    read_spreadsheetml_rows,
    read_xlsx_rows,
    read_xlsx_values_rows,
)
from qrlab.data.snb import (
    download_gold_reserves,
    download_swiss_curve,
    parse_gold_reserves,
    parse_swiss_curve,
)
from qrlab.data.store import RawStore, StoredFile, download
from qrlab.data.user_csv import (
    ColumnSpec,
    CsvMapping,
    PriceData,
    PriceType,
    StatedCell,
    csv_mapping_of,
    import_local_file,
    load_csv_mapping,
    parse_price_csv,
    read_stated,
)

__all__ = [
    "BANK_OF_ENGLAND_DATASETS",
    "BUNDESBANK_SERIES",
    "CPI_DATASETS",
    "ECB_SERIES",
    "EIOPA_MATURITIES",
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
    "Poster",
    "PriceData",
    "PriceLayout",
    "PriceType",
    "Provenance",
    "RawStore",
    "RecognisedPrices",
    "RetryingFetcher",
    "StatedCell",
    "StoredFile",
    "Unit",
    "UrlFetcher",
    "cpi_index",
    "csv_mapping_of",
    "download",
    "download_bank_of_england",
    "download_bundesbank_series",
    "download_cpi",
    "download_ecb_fx",
    "download_ecb_series",
    "download_gold_reserves",
    "download_ken_french",
    "download_ken_french_countries",
    "download_osap",
    "download_swiss_curve",
    "download_uk_cpi",
    "download_us_curve",
    "download_us_real_curve",
    "eiopa_dataset",
    "first_difference",
    "fx_rate",
    "hand_source",
    "import_local_file",
    "join_prices",
    "load_csv_mapping",
    "parse_bundesbank_curve",
    "parse_cpi",
    "parse_ecb_fx",
    "parse_eiopa_curve",
    "parse_estr",
    "parse_eurosystem_gold",
    "parse_gold_reserves",
    "parse_hicp",
    "parse_ken_french",
    "parse_ken_french_countries",
    "parse_ken_french_table",
    "parse_long_short_returns",
    "parse_price_csv",
    "parse_signal_doc",
    "parse_sonia",
    "parse_swiss_curve",
    "parse_uk_cpi",
    "parse_uk_curve",
    "parse_us_curve",
    "parse_us_real_curve",
    "parse_yield_curve",
    "price_layouts",
    "price_mapping_text",
    "read_spreadsheetml_rows",
    "read_stated",
    "read_xlsx_rows",
    "read_xlsx_values_rows",
    "recognise_prices",
]
