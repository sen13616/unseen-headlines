"""The LLM protocol shared by contestants 4, 5, 6 and 8 (HARNESS_SPEC §4).

* One frozen prompt (``prompts/v1``), same input for all four.
* Output must parse strictly (D52): a JSON object with exactly the keys ``label``
  (one of positive/neutral/negative, exact lower case) and ``confidence`` (a number,
  not a boolean, in [0, 1]); surrounding whitespace is allowed, nothing else (no
  code fences, no extra keys).
* A response that did not finish normally (refusal, max tokens, safety stop) or
  does not parse is a parse failure: the identical request is sent once more; if
  that fails too, ``label = None`` (scored wrong). Both attempts are logged and
  billed.
* Transport errors (429, 5xx, 529, timeouts, dropped connections) are retried with
  exponential backoff and are not parse failures. If they outlast the retries the
  item is left uncached and reported, so a re-run fills it in (D57).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from showdown.cache import store_raw
from showdown.common import utc_now
from showdown.contestants.base import LABELS, Contestant, FatalError, TransportExhausted
from showdown.datasets import Item
from showdown.pricing import price_for
from showdown.prompts import Prompt

# Synthetic warm-up input (smoke set s12): sent once before a latency pass, never cached or scored.
WARMUP = {"ticker": "SOYL", "company_name": "Soylent Co",
          "headline": "Soylent Co to present at investor conference next week"}
TRANSIENT_STATUS = {408, 409, 425, 429}
TRANSIENT_NAMES = {"APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout",
                   "ReadTimeout", "WriteTimeout", "PoolTimeout", "RemoteProtocolError", "ReadError"}


def parse_output(text: str | None) -> tuple[str | None, float | None, str | None]:
    """Return (label, confidence, error). ``error`` is None on success."""
    if text is None or not text.strip():
        return None, None, "empty"
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None, None, "invalid_json"
    if not isinstance(obj, dict):
        return None, None, "not_an_object"
    if set(obj) != {"label", "confidence"}:
        return None, None, f"keys:{','.join(sorted(map(str, obj)))}"
    label, conf = obj["label"], obj["confidence"]
    if label not in LABELS:
        return None, None, "label_not_allowed"
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        return None, None, "confidence_not_a_number"
    if not math.isfinite(conf) or not 0 <= conf <= 1:
        return None, None, "confidence_out_of_range"
    return label, float(conf), None


def is_transient(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int) or status <= 0:
        status = getattr(exc, "code", None)
    if isinstance(status, int) and status > 0:
        return status in TRANSIENT_STATUS or status >= 500
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    return type(exc).__name__ in TRANSIENT_NAMES


@dataclass
class Attempt:
    """One provider response, normalised. ``output_tokens`` counts every billed output
    token, reasoning included; ``reasoning_tokens`` is the reasoning share where exposed."""
    text: str | None
    complete: bool
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    latency_ms: float | None
    transport: str
    extra: dict = field(default_factory=dict)


class LLMContestant(Contestant):
    kind = "llm"
    max_concurrency = 64

    def __init__(self, cid, cfg, ctx, prompt: Prompt):
        super().__init__(cid, cfg, ctx)
        self.prompt = prompt

    @property
    def model(self) -> str:
        return self.cfg["model"]

    @property
    def pricing_model(self) -> str:
        return self.cfg["model"]

    def request_text(self, item: Item) -> tuple[str, str]:
        return self.prompt.system, self.prompt.render(ticker=item.ticker, company_name=item.company_name,
                                                      headline=item.text)

    def call(self, system: str, user: str) -> Attempt:
        raise NotImplementedError

    def warmup(self) -> None:
        a = self.call_with_backoff(self.prompt.system, self.prompt.render(**WARMUP))
        price = price_for(self.pricing_model, self.ctx.prices)
        self.info["warmup_cost_usd"] = price.list_cost(a.input_tokens, a.output_tokens)

    def call_with_backoff(self, system: str, user: str) -> Attempt:
        for i in range(self.ctx.max_retries + 1):
            try:
                return self.call(system, user)
            except FatalError:
                raise
            except Exception as e:  # noqa: BLE001 - classified below
                if not is_transient(e):
                    raise FatalError(f"{self.id}: {type(e).__name__}: {e}") from e
                if i == self.ctx.max_retries:
                    raise TransportExhausted(f"{type(e).__name__} after {i + 1} tries") from e
                self.ctx.log(f"  {self.id}: {type(e).__name__}, retrying in {min(60, 2 ** i)} s")
                self.ctx.sleep(min(60, 2 ** i))
        raise AssertionError("unreachable")

    def attempt_record(self, a: Attempt, n: int, key: str, item: Item) -> tuple[dict, tuple]:
        label, conf, err = parse_output(a.text) if a.complete else (None, None, f"stop:{a.stop_reason}")
        price = price_for(self.pricing_model, self.ctx.prices)
        rec = {
            "n": n,
            "timestamp_utc": utc_now(),
            "transport": a.transport,
            "stop_reason": a.stop_reason,
            "complete": a.complete,
            "parse_error": err,
            "input_tokens": a.input_tokens,
            "output_tokens": a.output_tokens,
            "reasoning_tokens": a.reasoning_tokens,
            "latency_ms": a.latency_ms,
            "cost_usd": price.list_cost(a.input_tokens, a.output_tokens),
            "cost_usd_actual": price.actual_cost(a.input_tokens, a.output_tokens, a.transport),
            "extra": a.extra,
            **store_raw(self.ctx.cache, self.id, key, n, a.text, parsed=err is None,
                        public_text=item.public_text),
        }
        return rec, (label, conf, err)

    @staticmethod
    def assemble(attempts: list[dict], label: str | None, conf: float | None) -> dict:
        lat = [a["latency_ms"] for a in attempts]
        return {
            "label": label,
            "confidence": conf,
            "parse_ok": label is not None,
            "attempts": attempts,
            "input_tokens": sum(a["input_tokens"] for a in attempts),
            "output_tokens": sum(a["output_tokens"] for a in attempts),
            "reasoning_tokens": sum(a["reasoning_tokens"] for a in attempts),
            "cost_usd": sum(a["cost_usd"] for a in attempts),
            "cost_usd_actual": sum(a["cost_usd_actual"] for a in attempts),
            "latency_ms": None if any(x is None for x in lat) else sum(lat),
            "transport": attempts[-1]["transport"],
        }

    def compute(self, item: Item, run_index, key) -> dict:
        system, user = self.request_text(item)
        attempts: list[dict] = []
        label = conf = None
        for n in (1, 2):   # first try + one identical retry on a parse failure
            rec, (label, conf, err) = self.attempt_record(self.call_with_backoff(system, user), n, key, item)
            attempts.append(rec)
            if err is None:
                break
        return self.assemble(attempts, label, conf)
