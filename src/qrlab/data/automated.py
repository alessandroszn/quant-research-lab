"""The datasets qrlab downloads by itself, for ``qrlab fetch`` (design note 14.1).

Only sources whose recorded terms allow an automated download for local research are listed:
the Kenneth R. French Data Library, the ECB, from 14.1b the Deutsche Bundesbank and, from 22.2,
the Federal Reserve Board, the Bank of England and the Swiss National Bank, from 22.2b the
Bureau of Labor Statistics and the Office for National Statistics, from 22.4 the National Bank of
Belgium, Japan's Ministry of Finance and the Banco de España, and from 22.16 the Bank for
International Settlements, Eurostat, the US Treasury, the Bank of Japan and the Bank of Canada
(``docs/guides/data-sources.md``); from 22.22 the World Bank and Global Factor Data too.
Every other file, issuers' files above all, is downloaded by hand and imported, as before; qrlab
has no code that downloads it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType

from qrlab.core.errors import ValidationError
from qrlab.data import (
    bank_of_canada,
    bank_of_england,
    bde,
    bis,
    bls,
    boj,
    bundesbank,
    ecb,
    ecb_stress,
    eurostat,
    federal_reserve,
    jkp,
    ken_french,
    ken_french_countries,
    mof_japan,
    nbb,
    ons,
    snb,
    us_treasury,
    world_bank,
)
from qrlab.data.errors import FetchError
from qrlab.data.fetch import Fetcher, Poster
from qrlab.data.store import RawStore, StoredFile

__all__ = ["AUTOMATED", "fetch_dataset"]

AUTOMATED: Mapping[str, str] = MappingProxyType(
    {
        **dict.fromkeys(sorted(ken_french.KEN_FRENCH_DATASETS), ken_french.SOURCE),
        ken_french_countries.COUNTRIES_DATASET: ken_french.SOURCE,
        ecb.FX_DATASET: ecb.SOURCE,
        **dict.fromkeys(sorted(ecb.ECB_SERIES), ecb.SOURCE),
        **dict.fromkeys(bundesbank.BUNDESBANK_SERIES, bundesbank.SOURCE),
        federal_reserve.US_CURVE_DATASET: federal_reserve.SOURCE,
        federal_reserve.US_REAL_CURVE_DATASET: federal_reserve.SOURCE,
        **dict.fromkeys(bls.CPI_DATASETS, bls.SOURCE),
        ons.UK_CPI_DATASET: ons.SOURCE,
        ons.UK_RPI_DATASET: ons.SOURCE,
        **dict.fromkeys(bank_of_england.BANK_OF_ENGLAND_DATASETS, bank_of_england.SOURCE),
        snb.SWISS_CURVE_DATASET: snb.SOURCE,
        snb.GOLD_DATASET: snb.SOURCE,
        snb.SARON_DATASET: snb.SOURCE,
        nbb.OLO_CURVE_DATASET: nbb.SOURCE,
        **dict.fromkeys(mof_japan.JGB_DATASETS, mof_japan.SOURCE),
        bde.SPAIN_YIELDS_DATASET: bde.SOURCE,
        **dict.fromkeys(bis.BIS_DATASETS, bis.SOURCE),
        eurostat.COUNTRY_HICP_DATASET: eurostat.SOURCE,
        **dict.fromkeys(us_treasury.HQM_DATASETS, us_treasury.SOURCE),
        boj.CALL_RATE_DATASET: boj.SOURCE,
        bank_of_canada.CORRA_DATASET: bank_of_canada.SOURCE,
        ecb_stress.STRESS_DATASET: ecb.SOURCE,
        federal_reserve.BOND_PREMIUM_DATASET: federal_reserve.SOURCE,
        world_bank.COMMODITY_DATASET: world_bank.SOURCE,
        **dict.fromkeys(jkp.JKP_DATASETS, jkp.SOURCE),
    }
)
"""Dataset -> source, for every dataset ``qrlab fetch`` may download."""


def fetch_dataset(
    fetcher: Fetcher, store: RawStore, dataset: str, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download one listed dataset into the raw store, with its provenance and terms.

    Parameters
    ----------
    fetcher
        Performs the download (a fake in tests). The Bureau of Labor Statistics answers only to
        POST, so its datasets need a fetcher that is also a :class:`~qrlab.data.fetch.Poster`.
    store
        Destination store; an unchanged file is not stored twice.
    dataset
        A key of :data:`AUTOMATED`; anything else is refused before any download.
    now
        Clock returning the current UTC time.
    """
    source = AUTOMATED.get(dataset)
    if source is None:
        raise ValidationError(
            f"qrlab does not download {dataset!r}: only datasets of the Ken French "
            "library, the central banks, the BIS, the World Bank, the finance ministries of "
            "Japan and the US, Global Factor Data and three statistics offices "
            "(qrlab fetch --list) are downloaded automatically; "
            "download other files by hand and import them"
        )
    if dataset == ken_french_countries.COUNTRIES_DATASET:
        return ken_french_countries.download_ken_french_countries(fetcher, store, now=now)
    if source == ken_french.SOURCE:
        return ken_french.download_ken_french(fetcher, store, dataset, now=now)
    if source == bundesbank.SOURCE:
        return bundesbank.download_bundesbank_series(fetcher, store, dataset, now=now)
    if dataset == federal_reserve.BOND_PREMIUM_DATASET:
        return federal_reserve.download_bond_premium(fetcher, store, now=now)
    if dataset == federal_reserve.US_REAL_CURVE_DATASET:
        return federal_reserve.download_us_real_curve(fetcher, store, now=now)
    if source == federal_reserve.SOURCE:
        return federal_reserve.download_us_curve(fetcher, store, now=now)
    if source == bls.SOURCE:
        if not isinstance(fetcher, Poster):
            raise FetchError(f"{dataset}: the Bureau of Labor Statistics answers only to POST")
        return bls.download_cpi(fetcher, store, dataset, now=now)
    if dataset == ons.UK_RPI_DATASET:
        return ons.download_uk_rpi(fetcher, store, now=now)
    if source == ons.SOURCE:
        return ons.download_uk_cpi(fetcher, store, now=now)
    if source == bank_of_england.SOURCE:
        return bank_of_england.download_bank_of_england(fetcher, store, dataset, now=now)
    if dataset == snb.GOLD_DATASET:
        return snb.download_gold_reserves(fetcher, store, now=now)
    if dataset == snb.SARON_DATASET:
        return snb.download_saron(fetcher, store, now=now)
    if source == snb.SOURCE:
        return snb.download_swiss_curve(fetcher, store, now=now)
    if source == nbb.SOURCE:
        return nbb.download_olo_curve(fetcher, store, now=now)
    if source == mof_japan.SOURCE:
        return mof_japan.download_jgb_curve(fetcher, store, dataset, now=now)
    if source == bde.SOURCE:
        return bde.download_spain_yields(fetcher, store, now=now)
    if source == bis.SOURCE:
        return bis.download_bis(fetcher, store, dataset, now=now)
    if source == eurostat.SOURCE:
        return eurostat.download_country_hicp(fetcher, store, now=now)
    if source == us_treasury.SOURCE:
        return us_treasury.download_hqm(fetcher, store, dataset, now=now)
    if source == boj.SOURCE:
        return boj.download_call_rate(fetcher, store, now=now)
    if source == bank_of_canada.SOURCE:
        return bank_of_canada.download_corra(fetcher, store, now=now)
    if source == world_bank.SOURCE:
        return world_bank.download_commodities(fetcher, store, now=now)
    if source == jkp.SOURCE:
        return jkp.download_jkp(fetcher, store, dataset, now=now)
    if dataset == ecb_stress.STRESS_DATASET:
        return ecb_stress.download_stress(fetcher, store, now=now)
    if dataset == ecb.FX_DATASET:
        return ecb.download_ecb_fx(fetcher, store, now=now)
    return ecb.download_ecb_series(fetcher, store, dataset, now=now)
