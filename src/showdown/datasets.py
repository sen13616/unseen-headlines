"""Test items as contestants see them: ``{id, ticker, company_name, text}`` and nothing else.

An :class:`Item` carries no gold label, date or source, so no contestant can be
handed one by mistake. ``public_text`` says whether the text may appear in a
committed file: smoke and news headlines may; posts on X (post IDs only, D34) and
PhraseBank sentences (licence, D8) may not.

``company_name`` is what the LLM prompt names alongside the ticker (D64). Fresh-set
items take it from ``config/universe.csv`` (:func:`company_names`); the synthetic
smoke items carry their made-up names in ``smoke.csv``; PhraseBank items have neither
ticker nor name.

Until the freeze gate exists (Phase 4) and passes, only ``smoke`` can be loaded.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from showdown.common import ROOT, load_yaml, sha256_text

DATASETS = ("smoke", "fresh", "phrasebank")
GATED = ("fresh", "phrasebank")


class FreezeGateError(RuntimeError):
    pass


@dataclass(frozen=True)
class Item:
    id: str
    ticker: str | None
    company_name: str | None
    text: str
    public_text: bool

    @property
    def text_sha256(self) -> str:
        return sha256_text(self.text)


def load_smoke(path: Path | None = None) -> list[Item]:
    path = ROOT / load_yaml("config/datasets.yaml")["smoke"]["path"] if path is None else Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [Item(id=r["id"], ticker=r["ticker"] or None, company_name=r["company_name"] or None,
                 text=r["headline"], public_text=True) for r in rows]


def company_names(path: Path | None = None) -> dict[str, str]:
    """``{ticker: company_name}`` from ``config/universe.csv``, names exactly as written there."""
    path = ROOT / "config" / "universe.csv" if path is None else Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        return {r["ticker"]: r["company_name"] for r in csv.DictReader(f)}


def load_items(dataset: str, **kw) -> list[Item]:
    if dataset == "smoke":
        return load_smoke(**kw)
    if dataset in GATED:
        raise FreezeGateError(
            f"refusing to load '{dataset}': no contestant may see a real test item until the "
            "freeze gate passes (HARNESS_SPEC §7). freeze.py arrives in Phase 4; only 'smoke' runs now."
        )
    raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
