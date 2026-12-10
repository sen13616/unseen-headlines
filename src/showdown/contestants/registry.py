"""Build contestants from ``config/contestants.yaml``."""

from __future__ import annotations

from showdown.contestants.base import Contestant, RunContext
from showdown.prompts import Prompt

ORDER = ["vader", "lm_dict", "finbert_argmax", "sentientmarkets_prod", "qwen35_9b",
         "claude_haiku_55", "claude_opus_55", "gemini_4_carbon"]


def build(ids: list[str], config: dict, ctx: RunContext, prompt: Prompt) -> list[Contestant]:
    from showdown.contestants.claude import Claude
    from showdown.contestants.finbert import FinbertContestant, FinbertModel
    from showdown.contestants.gemini import Gemini
    from showdown.contestants.lm_dict import LMDict
    from showdown.contestants.qwen import Qwen
    from showdown.contestants.vader import Vader

    allc = config["contestants"]
    unknown = [i for i in ids if i not in allc]
    if unknown:
        raise ValueError(f"unknown contestant(s): {unknown}")
    shared = None
    out: list[Contestant] = []
    for cid in sorted(ids, key=ORDER.index):
        cfg = dict(allc[cid])
        if cid in ("finbert_argmax", "sentientmarkets_prod"):
            base = allc["finbert_argmax"]
            cfg = {**base, **cfg} if cid == "sentientmarkets_prod" else cfg
            if shared is None:
                shared = FinbertModel(base, ctx, prob_fn=ctx.clients.get("finbert_prob_fn"))
            out.append(FinbertContestant(cid, cfg, ctx, shared))
        elif cid == "vader":
            out.append(Vader(cid, cfg, ctx))
        elif cid == "lm_dict":
            out.append(LMDict(cid, cfg, ctx, path=ctx.clients.get("lm_dict_path")))
        elif cfg.get("provider") == "anthropic":
            out.append(Claude(cid, cfg, ctx, prompt))
        elif cfg.get("provider") == "google":
            out.append(Gemini(cid, cfg, ctx, prompt))
        elif cfg.get("provider") == "ollama":
            out.append(Qwen(cid, cfg, ctx, prompt))
        else:
            raise ValueError(f"don't know how to run {cid}")
    return out
