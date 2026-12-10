"""Contestants 5 and 6: Claude Haiku 5.5 and Claude Opus 5.5 (Anthropic API).

Request = exactly the configured settings: ``model``, ``max_tokens``, ``thinking``,
``output_config`` (effort + JSON-schema format), the system prompt and one user
message. No sampling parameters, no tools, no fallbacks (D9, D22). The SDK's own
retries are off (``max_retries=0``) so every retry is counted here.

Only text blocks are kept. Thinking text is never stored (Opus 5.5 returns it
omitted by default anyway); ``usage.output_tokens`` includes thinking tokens and
``usage.output_tokens_details.thinking_tokens`` gives their share.

Transports (D50): ``sync`` (``messages.create``) for the smoke set and the latency
pass; ``batch`` (Message Batches API, 50% off) for scored runs. Anthropic's docs
(checked 2026-12-10) list only ``stream``, ``speed``, ``fallbacks`` and
``max_tokens: 0`` as unsupported in batches; thinking, effort and structured
outputs are supported, so the requests are identical. Batch progress is saved under
``outputs/private/batches/`` so an interrupted run resumes the same batch instead of
paying for a new one.
"""

from __future__ import annotations

import json
from pathlib import Path

from showdown.common import atomic_write_json, utc_now
from showdown.contestants.base import FatalError, Prediction
from showdown.contestants.llm import Attempt, LLMContestant
from showdown.datasets import Item

MAX_BATCH_ROUNDS = 8   # first round + parse-failure retry + resubmits of errored/expired items


class Claude(LLMContestant):

    def settings(self) -> dict:
        s = self.cfg["settings"]
        return {"max_tokens": s["max_tokens"], "thinking": s["thinking"], "output_config": s["output_config"]}

    def setup(self) -> None:
        self.client = self.ctx.clients.get("anthropic")
        if self.client is None:
            import anthropic

            key = self.ctx.env.get("ANTHROPIC_API_KEY")
            if not key:
                raise FatalError("ANTHROPIC_API_KEY is not set in .env")
            self.client = anthropic.Anthropic(api_key=key, max_retries=0, timeout=300.0)
        import anthropic._constants as c

        self.info = {"anthropic_version_header": c.ANTHROPIC_API_VERSION}

    def params(self, item: Item) -> dict:
        system, user = self.request_text(item)
        return {"model": self.model, **self.settings(), "system": system,
                "messages": [{"role": "user", "content": user}]}

    @staticmethod
    def to_attempt(msg, latency_ms: float | None, transport: str) -> Attempt:
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text") or None
        u = msg.usage
        details = getattr(u, "output_tokens_details", None)
        reasoning = getattr(details, "thinking_tokens", 0) or 0
        return Attempt(text=text, complete=msg.stop_reason == "end_turn", stop_reason=msg.stop_reason,
                       input_tokens=u.input_tokens, output_tokens=u.output_tokens, reasoning_tokens=reasoning,
                       latency_ms=latency_ms, transport=transport,
                       extra={"message_id": msg.id, "model_returned": msg.model})

    def call(self, system: str, user: str) -> Attempt:
        from showdown.contestants.base import timed

        params = {"model": self.model, **self.settings(), "system": system,
                  "messages": [{"role": "user", "content": user}]}
        msg, ms = timed(lambda: self.client.messages.create(**params))
        return self.to_attempt(msg, ms, "sync")

    # ---------------------------------------------------------------- batches
    def run(self, items, run_index, concurrency=None):
        if self.ctx.claude_transport == "batch" and run_index != "latency":
            return self.run_batch(items, run_index)
        return super().run(items, run_index, concurrency)

    def _state_path(self, run_index) -> Path:
        return Path(self.ctx.batch_dir) / f"{self.id}__{self.ctx.dataset}__run{run_index}.json"

    def run_batch(self, items: list[Item], run_index) -> list[Prediction]:
        cache, log = self.ctx.cache, self.ctx.log
        out: dict[str, Prediction] = {}
        by_key: dict[str, Item] = {}
        for it in items:
            k = self.key(it, run_index)
            rec = cache.get(self.id, k)
            if rec is not None:
                out[it.id] = self.to_prediction(it, rec, from_cache=True)
            else:
                by_key[k] = it
        todo = set(by_key)
        if todo:
            path = self._state_path(run_index)
            state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"batches": [], "partial": {}}

            def save():
                atomic_write_json(path, state)

            def finish(b: dict) -> None:
                self._wait(b["id"])
                for res in self.client.messages.batches.results(b["id"]):
                    k = res.custom_id
                    if k not in todo:
                        continue
                    r = res.result
                    if r.type == "succeeded":
                        it = by_key[k]
                        partial = state["partial"].get(k, [])
                        att, (label, conf, err) = self.attempt_record(
                            self.to_attempt(r.message, None, "batch"), len(partial) + 1, k, it)
                        if err is None or len(partial) + 1 >= 2:
                            rec = self.store(it, run_index, k, self.assemble(partial + [att], label, conf))
                            out[it.id] = self.to_prediction(it, rec, from_cache=False)
                            todo.discard(k)
                            state["partial"].pop(k, None)
                        else:
                            state["partial"][k] = partial + [att]
                    elif r.type == "errored" and getattr(r.error.error, "type", "") == "invalid_request_error":
                        raise FatalError(f"{self.id}: batch request rejected: {r.error.error.message}")
                    # other errors, canceled, expired: the item stays in `todo` and is resubmitted
                b["processed"] = True
                save()

            for b in state["batches"]:
                if not b.get("processed"):
                    log(f"  {self.id}: resuming batch {b['id']}")
                    finish(b)
            rounds = len(state["batches"])
            while todo and rounds < MAX_BATCH_ROUNDS:
                keys = sorted(todo)
                batch = self.client.messages.batches.create(
                    requests=[{"custom_id": k, "params": self.params(by_key[k])} for k in keys])
                b = {"id": batch.id, "n": len(keys), "created_utc": utc_now(), "processed": False}
                state["batches"].append(b)
                save()
                rounds += 1
                log(f"  {self.id}: submitted batch {batch.id} ({len(keys)} requests)")
                finish(b)
        for k in todo:   # still unanswered after MAX_BATCH_ROUNDS
            out[by_key[k].id] = self.failed_prediction(by_key[k], k, "transport: batch rounds exhausted")
        return [out[it.id] for it in items]

    def _wait(self, batch_id: str) -> None:
        last = None
        while True:
            b = self.client.messages.batches.retrieve(batch_id)
            if b.processing_status == "ended":
                return
            counts = getattr(b, "request_counts", None)
            msg = f"  {self.id}: batch {batch_id} {b.processing_status}"
            if counts is not None:
                msg += f" (processing {counts.processing}, succeeded {counts.succeeded}, errored {counts.errored})"
            if msg != last:
                self.ctx.log(msg)
                last = msg
            self.ctx.sleep(self.ctx.poll_seconds)
