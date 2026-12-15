"""Common interface for the eight contestants (HARNESS_SPEC §3).

Every contestant takes an :class:`~showdown.datasets.Item` (ticker, company name, text) and gives
``{label: positive|neutral|negative, confidence: [0, 1]}``, or ``label = None``
(scored wrong) after an LLM parse failure. :meth:`Contestant.run` handles the
cache, concurrency and bookkeeping; a subclass implements :meth:`compute` for one
item and declares what defines its behaviour in :meth:`settings` (part of the
cache key).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from showdown.cache import Cache, make_key
from showdown.common import ROOT, utc_now
from showdown.datasets import Item
from showdown.pricing import Price

LABELS = ("positive", "neutral", "negative")
RECORD_SCHEMA = 1


class FatalError(RuntimeError):
    """Configuration or request error: stop the run (a retry would not help)."""


class TransportExhausted(RuntimeError):
    """Transient errors (429/5xx/timeouts) outlasted the retries: item left uncached."""


@dataclass
class RunContext:
    dataset: str
    cache: Cache
    prices: dict[str, Price]
    env: dict[str, str] = field(default_factory=dict)
    concurrency: int = 1
    device: str | None = None              # FinBERT override; smoke only
    claude_transport: str = "sync"         # "sync" or "batch"
    batch_dir: Path = ROOT / "outputs" / "private" / "batches"
    poll_seconds: float = 30.0
    max_retries: int = 6                   # transient-error retries per call
    sleep: Callable[[float], None] = time.sleep
    clients: dict[str, Any] = field(default_factory=dict)   # injected fakes (tests)
    log: Callable[[str], None] = print


PRED_COLUMNS = [
    "id", "ticker", "input_sha256", "label", "confidence", "parse_ok", "attempts",
    "input_tokens", "output_tokens", "reasoning_tokens", "cost_usd", "cost_usd_actual",
    "latency_ms", "transport", "from_cache", "cache_key", "error",
]


@dataclass
class Prediction:
    id: str
    ticker: str | None
    input_sha256: str
    label: str | None
    confidence: float | None
    parse_ok: bool
    attempts: int
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost_usd: float
    cost_usd_actual: float
    latency_ms: float | None
    transport: str
    from_cache: bool
    cache_key: str
    error: str = ""

    def row(self) -> dict:
        return asdict(self)


class Contestant:
    kind = "?"
    max_concurrency = 1          # local models run one item at a time
    prompt = None                # LLMs only

    def __init__(self, cid: str, cfg: dict, ctx: RunContext):
        self.id = cid
        self.cfg = cfg
        self.ctx = ctx
        self.info: dict = {}     # facts for the run log (versions, device, digests)

    # ---------------------------------------------------------------- identity
    @property
    def model(self) -> str:
        """Model identifier for the cache key and run log."""
        raise NotImplementedError

    @property
    def pricing_model(self) -> str | None:
        return None              # local contestants are free

    def settings(self) -> dict:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"id": self.id, "kind": self.kind, "model": self.model, "settings": self.settings(),
                "prompt_version": getattr(self.prompt, "version", None),
                "prompt_sha256": getattr(self.prompt, "sha256", None), **self.info}

    # ---------------------------------------------------------------- lifecycle
    def setup(self) -> None:
        pass

    def warmup(self) -> None:
        pass

    def compute(self, item: Item, run_index: int | str, key: str) -> dict:
        raise NotImplementedError

    # ---------------------------------------------------------------- running
    def key(self, item: Item, run_index: int | str) -> str:
        return make_key(contestant=self.id, model=self.model, settings=self.settings(),
                        prompt_version=getattr(self.prompt, "version", None),
                        prompt_sha256=getattr(self.prompt, "sha256", None),
                        ticker=item.ticker, company_name=item.company_name, text=item.text,
                        run_index=run_index)

    def _finalise(self, body: dict, item: Item, run_index: int | str, key: str) -> dict:
        return {
            "schema": RECORD_SCHEMA,
            "key": key,
            "contestant": self.id,
            "model": self.model,
            "settings": self.settings(),
            "prompt_version": getattr(self.prompt, "version", None),
            "prompt_sha256": getattr(self.prompt, "sha256", None),
            "run_index": run_index,
            "ticker": item.ticker,
            "company_name": item.company_name,
            "input_sha256": item.text_sha256,
            "timestamp_utc": utc_now(),
            **body,
        }

    def store(self, item: Item, run_index: int | str, key: str, body: dict) -> dict:
        rec = self._finalise(body, item, run_index, key)
        self.ctx.cache.put(self.id, key, rec, guard_text=None if item.public_text else item.text)
        return rec

    @staticmethod
    def to_prediction(item: Item, rec: dict, from_cache: bool) -> Prediction:
        return Prediction(
            id=item.id, ticker=item.ticker, input_sha256=item.text_sha256,
            label=rec["label"], confidence=rec["confidence"], parse_ok=rec["parse_ok"],
            attempts=len(rec.get("attempts", [])) or 1,
            input_tokens=rec.get("input_tokens", 0), output_tokens=rec.get("output_tokens", 0),
            reasoning_tokens=rec.get("reasoning_tokens", 0),
            cost_usd=rec.get("cost_usd", 0.0), cost_usd_actual=rec.get("cost_usd_actual", 0.0),
            latency_ms=rec.get("latency_ms"), transport=rec.get("transport", "local"),
            from_cache=from_cache, cache_key=rec["key"],
        )

    @staticmethod
    def failed_prediction(item: Item, key: str, error: str) -> Prediction:
        return Prediction(id=item.id, ticker=item.ticker, input_sha256=item.text_sha256, label=None,
                          confidence=None, parse_ok=False, attempts=0, input_tokens=0, output_tokens=0,
                          reasoning_tokens=0, cost_usd=0.0, cost_usd_actual=0.0, latency_ms=None,
                          transport="", from_cache=False, cache_key=key, error=error)

    def run(self, items: list[Item], run_index: int | str, concurrency: int | None = None) -> list[Prediction]:
        cache = self.ctx.cache
        out: dict[str, Prediction] = {}
        todo: list[tuple[Item, str]] = []
        for it in items:
            k = self.key(it, run_index)
            rec = cache.get(self.id, k)
            if rec is not None:
                out[it.id] = self.to_prediction(it, rec, from_cache=True)
            else:
                todo.append((it, k))

        def work(pair: tuple[Item, str]) -> Prediction:
            it, k = pair
            try:
                rec = self.store(it, run_index, k, self.compute(it, run_index, k))
            except TransportExhausted as e:
                return self.failed_prediction(it, k, f"transport: {e}")
            return self.to_prediction(it, rec, from_cache=False)

        n = min(concurrency or self.ctx.concurrency, self.max_concurrency)
        if n > 1 and len(todo) > 1:
            with ThreadPoolExecutor(max_workers=n) as pool:
                results = list(pool.map(work, todo))
        else:
            results = [work(p) for p in todo]
        for p in results:
            out[p.id] = p
        return [out[it.id] for it in items]


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    t0 = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - t0) * 1000.0
