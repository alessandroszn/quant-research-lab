"""The datasets qrlab downloads by itself, for ``qrlab fetch`` (design note 14.1).

Only sources whose recorded terms allow an automated download for local research are listed:
the Kenneth R. French Data Library, the ECB and, from 14.1b, the Deutsche Bundesbank
(``docs/guides/data-sources.md``). Every other
file, issuers' files above all, is downloaded by hand and imported, as before; qrlab has no
code that downloads it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType

from qrlab.core.errors import ValidationError
from qrlab.data import bundesbank, ecb, ken_french
from qrlab.data.fetch import Fetcher
from qrlab.data.store import RawStore, StoredFile

__all__ = ["AUTOMATED", "fetch_dataset"]

AUTOMATED: Mapping[str, str] = MappingProxyType(
    {
        **dict.fromkeys(sorted(ken_french.KEN_FRENCH_DATASETS), ken_french.SOURCE),
        ecb.FX_DATASET: ecb.SOURCE,
        **dict.fromkeys(sorted(ecb.ECB_SERIES), ecb.SOURCE),
        **dict.fromkeys(bundesbank.BUNDESBANK_SERIES, bundesbank.SOURCE),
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
        Performs the download (a fake in tests).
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
            f"qrlab does not download {dataset!r}: only Ken French, ECB and Bundesbank "
            "datasets are downloaded automatically; download other files by hand and import them"
        )
    if source == ken_french.SOURCE:
        return ken_french.download_ken_french(fetcher, store, dataset, now=now)
    if source == bundesbank.SOURCE:
        return bundesbank.download_bundesbank_series(fetcher, store, dataset, now=now)
    if dataset == ecb.FX_DATASET:
        return ecb.download_ecb_fx(fetcher, store, now=now)
    return ecb.download_ecb_series(fetcher, store, dataset, now=now)
