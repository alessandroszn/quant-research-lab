"""The sources' terms of use in Italian, for the page *Dati* (design note 22.22, C6).

A summary to read, never the terms: those are the source's own words, recorded with each file
and always shown with it.
"""

from __future__ import annotations

from collections.abc import Mapping

from qrlab.data import (
    bank_of_canada,
    bank_of_england,
    bde,
    bis,
    bls,
    boj,
    bundesbank,
    ecb,
    eiopa,
    eurostat,
    federal_reserve,
    jkp,
    jst,
    ken_french,
    mof_japan,
    nbb,
    ons,
    open_asset_pricing,
    snb,
    us_treasury,
    world_bank,
)

__all__ = ["terms_text"]

_ITALIAN: Mapping[str, str] = {
    bank_of_canada.TERMS: "Uso, copia e distribuzione gratuiti, citando la fonte.",
    bank_of_england.TERMS: "Uso personale o interno non commerciale, citando la fonte.",
    bank_of_england.SONIA_TERMS: "Licenza Open Government 3.0: uso libero, citando la fonte.",
    bde.TERMS: "Riuso consentito senza alterare i dati, citando la fonte.",
    bis.TERMS: "Download e ridistribuzione consentiti per usi non commerciali, citando la fonte.",
    bls.TERMS: "Uso libero, citando la fonte e la data. Il BLS non garantisce le analisi fatte "
    "con i suoi dati.",
    boj.TERMS: "Copia consentita per usi non commerciali, citando la fonte.",
    bundesbank.TERMS: "Uso personale o professionale senza modifiche, citando la fonte; esclusi "
    "i dati di terzi.",
    ecb.TERMS: "Riuso gratuito se riprodotti fedelmente, citando la BCE.",
    eiopa.TERMS: "Riproduzione autorizzata, citando la fonte.",
    eurostat.TERMS: "Riuso autorizzato (CC BY 4.0), citando la fonte.",
    federal_reserve.TERMS: "Pubblico dominio salvo diversa indicazione; è un prodotto dei "
    "ricercatori, non una statistica ufficiale.",
    jkp.TERMS: "CC BY-NC 4.0: uso non commerciale, citando Jensen, Kelly e Pedersen (2023).",
    jst.TERMS: "CC BY-NC-SA 4.0: uso non commerciale, citando gli articoli indicati; "
    "condivisione solo con la stessa licenza.",
    ken_french.TERMS: "Nessuna licenza pubblicata: uso locale per ricerca, citando la fonte; "
    "non ridistribuire i file.",
    mof_japan.TERMS: "Licenza Public Data 1.0, citando la fonte.",
    nbb.TERMS: "Riuso libero per usi non commerciali, citando la fonte.",
    ons.TERMS: "Licenza Open Government 3.0: uso libero, citando la fonte.",
    open_asset_pricing.TERMS: "CC BY 4.0, citando Chen e Zimmermann (2022); non ridistribuire i "
    "file.",
    snb.TERMS: "Uso non commerciale consentito, citando la fonte.",
    us_treasury.TERMS: "Nessuna condizione dichiarata: ricerca privata, la curva non viene "
    "ripubblicata.",
    world_bank.TERMS: "CC BY 4.0, tranne i dati indicati come di terzi; citare la fonte.",
    "Board of Governors of the Federal Reserve System: public domain unless stated otherwise": (
        "Pubblico dominio salvo diversa indicazione."
    ),  # files stored before the staff research products had terms of their own
    "U.S. Commodity Futures Trading Commission: public domain; acknowledge the CFTC": (
        "Pubblico dominio, citando la CFTC."
    ),
    "\N{COPYRIGHT SIGN} 2026 Federal Reserve Bank of New York. Content from the New York Fed "
    "subject to the Terms of Use at newyorkfed.org.": "Contenuti della Fed di New York, soggetti "
    "alle condizioni pubblicate su newyorkfed.org.",
    "user-supplied file; stays in the git-ignored data folder": "File tuo: resta nella cartella "
    "dei dati.",
}  # fmt: skip


def terms_text(terms: str, language: str) -> str:
    """Return a source's terms in ``language``; its own words when there is no summary of them."""
    return _ITALIAN.get(terms, terms) if language == "it" else terms
