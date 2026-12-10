"""Contestant 8: Gemini 4 Carbon (Gemini API, ``generateContent``).

Config = system instruction, ``thinking_config.thinking_level = LOW``,
``response_mime_type = application/json`` and ``response_json_schema`` (the JSON
Schema field; D54), ``max_output_tokens``. No sampling parameters (Google: ignored
on this model), no tools, no grounding, safety settings left at their defaults.

Only non-thought text parts are kept; thought summaries are not requested. Billed
output = ``candidates_token_count + thoughts_token_count``.
"""

from __future__ import annotations

from showdown.contestants.base import FatalError, timed
from showdown.contestants.llm import Attempt, LLMContestant


def _name(v) -> str | None:
    return None if v is None else getattr(v, "name", str(v))


class Gemini(LLMContestant):

    def settings(self) -> dict:
        s = self.cfg["settings"]
        return {"thinking_config": s["thinking_config"], "response_mime_type": s["response_mime_type"],
                "response_json_schema": s["response_json_schema"], "max_output_tokens": s["max_output_tokens"]}

    def setup(self) -> None:
        self.client = self.ctx.clients.get("google")
        if self.client is None:
            from google import genai
            from google.genai import types

            key = self.ctx.env.get("GEMINI_API_KEY")
            if not key:
                raise FatalError("GEMINI_API_KEY is not set in .env")
            self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=300_000))

    def config(self, system: str):
        from google.genai import types

        s = self.settings()
        return types.GenerateContentConfig(
            system_instruction=system,
            thinking_config=types.ThinkingConfig(**s["thinking_config"]),
            response_mime_type=s["response_mime_type"],
            response_json_schema=s["response_json_schema"],
            max_output_tokens=s["max_output_tokens"],
        )

    def call(self, system: str, user: str) -> Attempt:
        cfg = self.config(system)
        resp, ms = timed(lambda: self.client.models.generate_content(model=self.model, contents=user, config=cfg))
        cand = resp.candidates[0] if resp.candidates else None
        finish = _name(cand.finish_reason) if cand is not None else None
        parts = (cand.content.parts or []) if cand is not None and cand.content is not None else []
        text = "".join(p.text for p in parts if p.text and not p.thought) or None
        um = resp.usage_metadata
        thoughts = (um.thoughts_token_count or 0) if um else 0
        cands = (um.candidates_token_count or 0) if um else 0
        block = _name(resp.prompt_feedback.block_reason) if resp.prompt_feedback else None
        return Attempt(text=text, complete=finish == "STOP", stop_reason=finish or (f"blocked:{block}" if block else None),
                       input_tokens=(um.prompt_token_count or 0) if um else 0, output_tokens=cands + thoughts,
                       reasoning_tokens=thoughts, latency_ms=ms, transport="sync",
                       extra={"model_version": resp.model_version, "block_reason": block})
