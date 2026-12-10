"""Contestant 1, ``vader``: the VADER general lexicon (local, deterministic)."""

from __future__ import annotations

import importlib.metadata as md

from showdown.contestants.base import Contestant, timed
from showdown.datasets import Item

THRESHOLD = 0.05


def vader_label(compound: float) -> str:
    if compound >= THRESHOLD:
        return "positive"
    if compound <= -THRESHOLD:
        return "negative"
    return "neutral"


class Vader(Contestant):
    kind = "lexicon"

    @property
    def model(self) -> str:
        return self.cfg["package"]

    def settings(self) -> dict:
        return {"mapping": self.cfg["mapping"], "confidence": self.cfg["confidence"], "input": "headline"}

    def setup(self) -> None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        installed = md.version("vadersentiment")
        pinned = self.cfg["package"].split("==")[1]
        if installed != pinned:
            from showdown.contestants.base import FatalError
            raise FatalError(f"vadersentiment {installed} installed, config pins {pinned}")
        self.sia = SentimentIntensityAnalyzer()
        self.info = {"vadersentiment": installed}

    def compute(self, item: Item, run_index, key) -> dict:
        scores, ms = timed(lambda: self.sia.polarity_scores(item.text))
        c = float(scores["compound"])
        return {"label": vader_label(c), "confidence": abs(c), "parse_ok": True, "attempts": [],
                "latency_ms": ms, "transport": "local", "extra": {"compound": c}}
