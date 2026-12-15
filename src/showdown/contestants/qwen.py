"""Contestant 4: Qwen3.5 9B (Q4_K_M) on Ollama, on the run PC's RTX 5060 (D43).

Request = the system and user messages, ``format`` (the shared JSON schema),
``think: false``, ``options`` {temperature 0, seed, num_predict}. ``keep_alive``
keeps the model in VRAM between calls; it is not a sampling setting.

Checks before any item (D56), each a hard stop:
* the tag is installed and its digest starts with the pinned prefix;
* after one warm-up call on a synthetic headline (never cached or scored),
  ``ollama ps`` shows the model 100% in VRAM.
The server version, digest and VRAM share go in the run log. The host is logged
only as ``localhost`` or ``remote``.

One request at a time (``max_concurrency = 1``): parallel slots on one GPU could
change results and would distort latency.
"""

from __future__ import annotations

from showdown.contestants.base import FatalError, timed
from showdown.contestants.llm import WARMUP, Attempt, LLMContestant

DEFAULT_HOST = "http://localhost:11434"


def _parse_host(host: str) -> str:
    try:
        from ollama._client import _parse_host as ph

        return ph(host)
    except Exception:  # noqa: BLE001
        return host if "://" in host else f"http://{host}"


class Qwen(LLMContestant):
    max_concurrency = 1

    def settings(self) -> dict:
        s = self.cfg["settings"]
        return {"think": s["think"], "format": s["format"], "options": s["options"]}

    def setup(self) -> None:
        host = self.ctx.env.get("OLLAMA_HOST") or DEFAULT_HOST
        self.client = self.ctx.clients.get("ollama")
        version = self.ctx.clients.get("ollama_version")
        if self.client is None:
            import httpx
            import ollama

            self.client = ollama.Client(host=host, timeout=300)
            try:
                version = httpx.get(_parse_host(host) + "/api/version", timeout=10).json().get("version")
            except Exception as e:  # noqa: BLE001
                raise FatalError(f"cannot reach Ollama ({type(e).__name__}); is it running on the PC?") from e
        tag = self.cfg["model"]
        models = {m.model: m for m in self.client.list().models}
        if tag not in models:
            raise FatalError(f"Ollama has no model {tag!r}. On the PC: ollama pull {tag}")
        digest = models[tag].digest or ""
        prefix = self.cfg["expected_digest_prefix"]
        if not digest.startswith(prefix):
            raise FatalError(f"{tag} digest {digest[:12]} does not match the pinned {prefix}")
        local = any(h in _parse_host(host) for h in ("localhost", "127.0.0.1", "[::1]"))
        self.info = {"ollama_server_version": version, "digest": digest,
                     "host": "localhost" if local else "remote"}
        self.warmup()

    def warmup(self) -> None:
        system, user = self.prompt.system, self.prompt.render(**WARMUP)
        self.call_with_backoff(system, user)
        running = {m.model: m for m in self.client.ps().models}
        m = running.get(self.cfg["model"])
        share = (m.size_vram / m.size) if m is not None and m.size else 0.0
        self.info["vram_share"] = round(share, 4)
        if self.cfg.get("require_full_gpu", True) and share < 0.999:
            raise FatalError(f"{self.cfg['model']} is {share:.0%} in VRAM, not 100%; "
                             "close other GPU programs and check `ollama ps` on the PC")

    def call(self, system: str, user: str) -> Attempt:
        s = self.settings()
        r, ms = timed(lambda: self.client.chat(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            format=s["format"], think=s["think"], options=s["options"], keep_alive=self.cfg.get("keep_alive")))
        return Attempt(text=r.message.content or None, complete=r.done_reason == "stop", stop_reason=r.done_reason,
                       input_tokens=r.prompt_eval_count or 0, output_tokens=r.eval_count or 0, reasoning_tokens=0,
                       latency_ms=ms, transport="local",
                       extra={"total_duration_ms": (r.total_duration or 0) / 1e6,
                              "load_duration_ms": (r.load_duration or 0) / 1e6})
