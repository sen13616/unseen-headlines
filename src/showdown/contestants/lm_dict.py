"""Contestant 2, ``lm_dict``: Loughran-McDonald Master Dictionary word counts.

The dictionary CSV is not committed (D25). ``python -m showdown.tools.fetch lm_dict``
downloads it on the run PC; its SHA-256 is pinned in ``config/contestants.yaml``
before the freeze (D60). An unpinned file is accepted for ``smoke`` only.

Tokeniser (D53): runs of ASCII letters, upper-cased, so ``company's`` gives
``COMPANY`` and ``S``, and ``cost-cutting`` gives ``COST`` and ``CUTTING``.
A word counts as positive (negative) if its ``Positive`` (``Negative``) column
holds a year > 0; a negative year means the word was removed that year.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from showdown.common import ROOT
from showdown.contestants.base import Contestant, FatalError, timed
from showdown.datasets import Item
from showdown.fresh import sha256_file

TOKEN = re.compile(r"[A-Za-z]+")


def load_dictionary(path: Path) -> tuple[frozenset[str], frozenset[str]]:
    pos, neg = set(), set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"Word", "Positive", "Negative"} - set(reader.fieldnames or [])
        if missing:
            raise FatalError(f"{path.name}: missing columns {sorted(missing)}")
        for r in reader:
            word = r["Word"].strip().upper()
            if word and float(r["Positive"] or 0) > 0:
                pos.add(word)
            if word and float(r["Negative"] or 0) > 0:
                neg.add(word)
    return frozenset(pos), frozenset(neg)


def tokens(text: str) -> list[str]:
    return [t.upper() for t in TOKEN.findall(text)]


def lm_label(pos: int, neg: int) -> tuple[str, float]:
    label = "positive" if pos > neg else "negative" if neg > pos else "neutral"
    return label, abs(pos - neg) / (pos + neg + 1)


class LMDict(Contestant):
    kind = "lexicon"

    def __init__(self, cid, cfg, ctx, path: Path | None = None):
        super().__init__(cid, cfg, ctx)
        self.path = Path(path) if path else ROOT / cfg["local_path"]
        self.sha256: str | None = None

    @property
    def model(self) -> str:
        return f"{self.cfg['file']}@sha256:{self.sha256}"

    def settings(self) -> dict:
        return {"tokeniser": "[A-Za-z]+ upper-cased", "count": "Positive/Negative year > 0",
                "mapping": self.cfg["mapping"], "confidence": self.cfg["confidence"]}

    def setup(self) -> None:
        if not self.path.exists():
            raise FatalError(f"LM dictionary not found at {self.path}. Download it: "
                             "uv run python -m showdown.tools.fetch lm_dict")
        self.sha256 = sha256_file(self.path)
        pinned = self.cfg.get("sha256")
        if pinned and pinned != self.sha256:
            raise FatalError(f"LM dictionary SHA-256 {self.sha256} does not match the pinned {pinned}")
        if not pinned and self.ctx.dataset != "smoke":
            raise FatalError("LM dictionary SHA-256 is not pinned in config/contestants.yaml; "
                             "only the smoke set may run with an unpinned dictionary (D60)")
        self.pos, self.neg = load_dictionary(self.path)
        self.info = {"dictionary_sha256": self.sha256, "sha256_pinned": bool(pinned),
                     "n_positive": len(self.pos), "n_negative": len(self.neg)}

    def compute(self, item: Item, run_index, key) -> dict:
        def score():
            toks = tokens(item.text)
            return sum(t in self.pos for t in toks), sum(t in self.neg for t in toks)

        (pos, neg), ms = timed(score)
        label, conf = lm_label(pos, neg)
        return {"label": label, "confidence": conf, "parse_ok": True, "attempts": [],
                "latency_ms": ms, "transport": "local", "extra": {"pos": pos, "neg": neg}}
