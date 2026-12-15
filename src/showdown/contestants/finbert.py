"""Contestants 3 and 7: ProsusAI/finbert, two mappings of ONE forward pass.

``finbert_argmax`` takes the most probable class. ``sentientmarkets_prod`` scores
P(positive) − P(negative) with a ±0.04 band. Both read the same probabilities from
the shared ``finbert_probs`` cache namespace, so FinBERT runs once per headline
(HARNESS_SPEC §3).

Device (D46): CUDA on the run PC, required. If torch can't see CUDA the run stops;
there is no silent CPU fallback. ``--device cpu|mps`` is accepted for ``smoke``
only (Mac development; no weights are downloaded on the Mac). The device, GPU
name, compute capability, driver and CUDA versions go in the run log.

One headline per forward pass (D55): no padding, so the batch a headline lands in
can't shift its probabilities; fp32 with TF32 off.
"""

from __future__ import annotations

from typing import Callable

from showdown.cache import make_key
from showdown.contestants.base import Contestant, FatalError, RunContext, timed
from showdown.datasets import Item

PROBS_NAMESPACE = "finbert_probs"
BAND = 0.04


class FinbertModel:
    """Loads the pinned model once and serves cached class probabilities."""

    def __init__(self, cfg: dict, ctx: RunContext, prob_fn: Callable[[str], dict] | None = None):
        self.cfg = cfg
        self.ctx = ctx
        self.prob_fn = prob_fn          # tests inject a fake; no weights are loaded
        self.device: str | None = None
        self.info: dict = {}
        self._loaded = False

    @property
    def model_id(self) -> str:
        return f"{self.cfg['hf_model']}@{self.cfg['revision']}"

    def settings(self) -> dict:
        return {"dtype": self.cfg["dtype"], "batch_size": self.cfg["batch_size"], "device": self.device,
                "max_length": 512}

    @staticmethod
    def resolve_device(requested: str | None, configured: str, dataset: str,
                       cuda_available: bool, mps_available: bool) -> str:
        device = requested or configured
        if device != configured and dataset != "smoke":
            raise FatalError(f"FinBERT must run on {configured} for dataset '{dataset}'; "
                             "--device is accepted for the smoke set only")
        if device == "cuda" and not cuda_available:
            raise FatalError("CUDA is not available to torch, so FinBERT will not run (no CPU fallback). "
                             "Check the GPU with: uv run python -m showdown.tools.doctor")
        if device == "mps" and not mps_available:
            raise FatalError("MPS requested but not available")
        if device not in ("cuda", "mps", "cpu"):
            raise FatalError(f"unknown device {device!r}")
        return device

    def load(self) -> None:
        if self._loaded:
            return
        if self.prob_fn is not None:
            self.device = self.ctx.device or "fake"
            self.info = {"device": self.device, "fake": True}
            self._loaded = True
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from showdown.runinfo import torch_device_info

        self.device = self.resolve_device(self.ctx.device, self.cfg["device"], self.ctx.dataset,
                                          torch.cuda.is_available(), torch.backends.mps.is_available())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        rev = self.cfg["revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["hf_model"], revision=rev)
        model = AutoModelForSequenceClassification.from_pretrained(self.cfg["hf_model"], revision=rev,
                                                                   dtype=torch.float32)
        id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
        expected = {int(k): v for k, v in self.cfg["id2label"].items()}
        if id2label != expected:
            raise FatalError(f"FinBERT id2label {id2label} differs from config {expected}")
        self.id2label = id2label
        self.model = model.eval().to(self.device)
        self.info = torch_device_info(self.device)
        self._loaded = True

    def _forward(self, text: str) -> dict[str, float]:
        if self.prob_fn is not None:
            return self.prob_fn(text)
        import torch

        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[0].tolist()
        if self.device == "cuda":
            torch.cuda.synchronize()
        return {self.id2label[i]: float(p) for i, p in enumerate(probs)}

    def probs(self, item: Item, run_index: int | str) -> dict:
        """Probability record for one headline, computed once and cached."""
        self.load()
        cache = self.ctx.cache
        key = make_key(contestant=PROBS_NAMESPACE, model=self.model_id, settings=self.settings(),
                       prompt_version=None, prompt_sha256=None, ticker=None, company_name=None, text=item.text,
                       run_index=run_index)
        rec = cache.get(PROBS_NAMESPACE, key)
        if rec is None:
            probs, ms = timed(lambda: self._forward(item.text))
            rec = {"key": key, "model": self.model_id, "settings": self.settings(), "run_index": run_index,
                   "input_sha256": item.text_sha256, "probs": probs, "latency_ms": ms}
            cache.put(PROBS_NAMESPACE, key, rec, guard_text=None if item.public_text else item.text)
        return rec


def argmax_label(probs: dict[str, float], order: list[str]) -> tuple[str, float]:
    best = max(order, key=lambda lab: probs[lab])   # first of equal maxima, in id2label order
    return best, probs[best]


def prod_label(probs: dict[str, float]) -> tuple[str, float]:
    score = probs["positive"] - probs["negative"]
    label = "positive" if score > BAND else "negative" if score < -BAND else "neutral"
    return label, abs(score)


class FinbertContestant(Contestant):
    kind = "fine_tuned"

    def __init__(self, cid, cfg, ctx, shared: FinbertModel):
        super().__init__(cid, cfg, ctx)
        self.shared = shared
        self.mode = "prod" if "derived_from" in cfg else "argmax"

    @property
    def model(self) -> str:
        return self.shared.model_id

    def settings(self) -> dict:
        return {**self.shared.settings(), "mapping": self.cfg["mapping"], "confidence":
                self.cfg.get("confidence", "probability of that class")}

    def setup(self) -> None:
        self.shared.load()
        self.info = dict(self.shared.info)

    def warmup(self) -> None:
        from showdown.contestants.llm import WARMUP

        self.shared.load()
        self.shared._forward(WARMUP["headline"])   # not cached, not scored

    def compute(self, item: Item, run_index, key) -> dict:
        rec = self.shared.probs(item, run_index)
        probs = rec["probs"]
        if self.mode == "argmax":
            order = [v for _, v in sorted({int(k): v for k, v in self.cfg["id2label"].items()}.items())]
            label, conf = argmax_label(probs, order)
        else:
            label, conf = prod_label(probs)
        return {"label": label, "confidence": conf, "parse_ok": True, "attempts": [],
                "latency_ms": rec["latency_ms"], "transport": "local",
                "extra": {"probs": probs, "probs_key": rec["key"]}}
