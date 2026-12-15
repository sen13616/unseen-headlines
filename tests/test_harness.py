"""Phase 2: adapters, cache, logging, run CLI. Everything is mocked: no API call, no
model weights, no real test item. Inputs are the synthetic smoke headlines or
made-up strings."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from anthropic.types import Message
from google.genai import types as gtypes

from showdown import run as runmod
from showdown.cache import Cache, PrivacyError, make_key
from showdown.common import ROOT, load_yaml, sha256_text
from showdown.contestants.base import FatalError, RunContext
from showdown.contestants.claude import Claude
from showdown.contestants.finbert import FinbertModel, argmax_label, prod_label
from showdown.contestants.llm import parse_output
from showdown.contestants.registry import ORDER, build
from showdown.datasets import FreezeGateError, Item, company_names, load_items, load_smoke
from showdown.pricing import load_prices
from showdown.prompts import PromptError, load_prompt

CFG = load_yaml("config/contestants.yaml")
SCHEMA = CFG["output_schema"]
GOOD = '{"label": "positive", "confidence": 0.8}'
SECRET_TEXT = "Zorblax Holdings posts record quarterly revenue in synthetic test"


# ---------------------------------------------------------------- fakes

def claude_msg(text=GOOD, stop="end_turn", inp=120, out=12, think=0, model="claude-haiku-5-5"):
    return Message.model_validate({
        "id": "msg_test", "type": "message", "role": "assistant", "model": model,
        "content": [{"type": "thinking", "thinking": "", "signature": "sig"}] * bool(think)
        + ([{"type": "text", "text": text}] if text is not None else []),
        "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": inp, "output_tokens": out, "output_tokens_details": {"thinking_tokens": think}},
    })


class Status(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.status_code = code


class FakeAnthropic:
    """``responses``: list consumed in order (Message or Exception); if empty, ``default``."""

    def __init__(self, responses=(), default=None):
        self.responses = list(responses)
        self.default = default or (lambda kw: claude_msg(model=kw["model"]))
        self.calls = []
        self.messages = SimpleNamespace(create=self.create, batches=None)

    def create(self, **kw):
        self.calls.append(kw)
        r = self.responses.pop(0) if self.responses else self.default(kw)
        if isinstance(r, Exception):
            raise r
        return r


class FakeBatches:
    """Each round's results come from ``plan(custom_id, round_no)`` -> result namespace."""

    def __init__(self, plan):
        self.plan = plan
        self.created = []
        self.polls = 0

    def create(self, requests):
        self.created.append(requests)
        return SimpleNamespace(id=f"batch_{len(self.created)}")

    def retrieve(self, batch_id):
        self.polls += 1
        return SimpleNamespace(processing_status="ended", request_counts=None)

    def results(self, batch_id):
        n = int(batch_id.split("_")[1])
        for req in self.created[n - 1]:
            yield SimpleNamespace(custom_id=req["custom_id"], result=self.plan(req["custom_id"], n))


def ok(msg):
    return SimpleNamespace(type="succeeded", message=msg)


def errored(kind):
    return SimpleNamespace(type="errored", error=SimpleNamespace(error=SimpleNamespace(type=kind, message="x")))


def gemini_resp(text=GOOD, finish=gtypes.FinishReason.STOP, inp=150, cand=10, thoughts=40):
    return gtypes.GenerateContentResponse(
        candidates=[gtypes.Candidate(content=gtypes.Content(role="model", parts=[gtypes.Part(text=text)]),
                                     finish_reason=finish)],
        usage_metadata=gtypes.GenerateContentResponseUsageMetadata(
            prompt_token_count=inp, candidates_token_count=cand, thoughts_token_count=thoughts),
        model_version="gemini-4-carbon-test",
    )


class FakeGemini:
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self.responses.pop(0) if self.responses else gemini_resp()


QWEN_TAG = CFG["contestants"]["qwen35_9b"]["model"]
QWEN_DIGEST = CFG["contestants"]["qwen35_9b"]["expected_digest_prefix"] + "0" * 52


class FakeOllama:
    def __init__(self, digest=QWEN_DIGEST, vram_share=1.0, content=GOOD):
        self.digest, self.vram_share, self.content = digest, vram_share, content
        self.calls = []

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=QWEN_TAG, digest=self.digest)])

    def ps(self):
        return SimpleNamespace(models=[SimpleNamespace(model=QWEN_TAG, size=1000, size_vram=int(1000 * self.vram_share))])

    def chat(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(message=SimpleNamespace(content=self.content), done_reason="stop",
                               prompt_eval_count=140, eval_count=15, total_duration=2e8, load_duration=1e6)


def fake_probs(text):
    # deterministic fake probabilities from the text hash
    h = int(sha256_text(text)[:8], 16)
    a, b = (h % 97) / 97, ((h // 97) % 89) / 89
    p = [a + 0.05, b + 0.05, 1.0]
    s = sum(p)
    return {"positive": p[0] / s, "negative": p[1] / s, "neutral": p[2] / s}


@pytest.fixture
def lm_path(tmp_path):
    p = tmp_path / "lm.csv"
    p.write_text("Word,Positive,Negative\nBEATS,2009,0\nRAISES,2009,0\nCUTS,0,2009\nFALL,0,2009\n"
                 "RESIGNS,0,2009\nGAIN,-2012,0\n", encoding="utf-8")
    return p


@pytest.fixture
def ctx(tmp_path, lm_path):
    return RunContext(
        dataset="smoke", cache=Cache(tmp_path / "cache", tmp_path / "private"), prices=load_prices(),
        env={}, concurrency=4, batch_dir=tmp_path / "batches", sleep=lambda s: None, log=lambda m: None,
        clients={"anthropic": FakeAnthropic(), "google": FakeGemini(), "ollama": FakeOllama(),
                 "ollama_version": "0.40.0", "finbert_prob_fn": fake_probs, "lm_dict_path": lm_path},
    )


def one(cid, ctx):
    [c] = build([cid], CFG, ctx, load_prompt("v1"))
    c.setup()
    return c


# ---------------------------------------------------------------- prompt

def test_prompt_v1_is_the_approved_wording_and_renders_safely():
    p = load_prompt("v1")
    assert p.system == ("You classify the sentiment of financial news headlines and social media posts "
                        "for the stock of one named company.")
    assert "read only this text, would you expect" in p.user_template
    assert "Use only the text itself." in p.user_template
    assert "headline" not in p.user_template.replace("{headline}", "")
    assert p.user_template.endswith('{"label": "positive" | "neutral" | "negative", "confidence": <number between 0 and 1>}')
    out = p.render(ticker="ACME", company_name="Acme {ticker} Corp", headline="Acme beats on {ticker} revenue")
    # One pass: braces inside the name or the text are never re-expanded.
    assert "\nCompany: Acme {ticker} Corp (ticker: ACME)\nText: Acme beats on {ticker} revenue\n" in out
    assert '{"label": "positive"' in out
    pb = p.render(ticker=None, company_name=None, headline="Operating profit rose")     # PhraseBank
    assert "\nCompany: N/A\nText: Operating profit rose\n" in pb and "ticker:" not in pb


def test_prompt_refuses_a_ticker_without_its_company_name():
    p = load_prompt("v1")
    for name in (None, "", "  "):
        with pytest.raises(PromptError, match="no company name for ticker ACME"):
            p.render(ticker="ACME", company_name=name, headline="Acme beats")
    with pytest.raises(PromptError, match="without a ticker"):
        p.render(ticker=None, company_name="Acme Corp", headline="Acme beats")


def test_company_names_come_from_the_universe_and_smoke_carries_its_own():
    names = company_names()
    assert len(names) == 503
    assert names["VYLR"] == "Vylor" and names["AAPL"] == "Apple Inc." and names["RMD"] == "ResMed"
    assert all(n and n == n.strip() for n in names.values())
    smoke = load_smoke()
    assert all(it.ticker and it.company_name for it in smoke)
    assert {it.ticker: it.company_name for it in smoke}["SOYL"] == "Soylent Co"


def test_prompt_rejects_crlf_and_missing_placeholders(tmp_path):
    d = tmp_path / "v9"
    d.mkdir()
    (d / "system.txt").write_bytes(b"sys\r\n")
    (d / "user.txt").write_bytes(b"{company_name} (ticker: {ticker}) {headline}\n")
    with pytest.raises(PromptError, match="carriage return"):
        load_prompt("v9", root=tmp_path)
    (d / "system.txt").write_bytes(b"sys\n")
    assert load_prompt("v9", root=tmp_path).render(ticker="T", company_name="N", headline="h") == "N (ticker: T) h"
    (d / "user.txt").write_bytes(b"{company_name} (ticker: {ticker}) only\n")
    with pytest.raises(PromptError, match="headline"):
        load_prompt("v9", root=tmp_path)
    (d / "user.txt").write_bytes(b"{ticker} {headline}\n")
    with pytest.raises(PromptError, match="company_name"):
        load_prompt("v9", root=tmp_path)
    (d / "user.txt").write_bytes(b"{company_name} {ticker} {headline}\n")     # both present, span broken
    with pytest.raises(PromptError, match="exactly once"):
        load_prompt("v9", root=tmp_path)


def test_prompt_files_have_lf_and_gitattributes_pins_lf():
    for f in ["prompts/v1/system.txt", "prompts/v1/user.txt", "docs/PREREGISTRATION.md"]:
        assert b"\r" not in (ROOT / f).read_bytes(), f
    ga = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in ga and "*.csv -text" in ga


# ---------------------------------------------------------------- parsing

@pytest.mark.parametrize("text,expected", [
    (GOOD, ("positive", 0.8, None)),
    ('  {"confidence": 1, "label": "neutral"}\n', ("neutral", 1.0, None)),
    ('{"label": "negative", "confidence": 0}', ("negative", 0.0, None)),
    ('```json\n' + GOOD + '\n```', (None, None, "invalid_json")),
    ('{"label": "Positive", "confidence": 0.5}', (None, None, "label_not_allowed")),
    ('{"label": "positive", "confidence": 1.5}', (None, None, "confidence_out_of_range")),
    ('{"label": "positive", "confidence": true}', (None, None, "confidence_not_a_number")),
    ('{"label": "positive", "confidence": "0.5"}', (None, None, "confidence_not_a_number")),
    ('{"label": "positive", "confidence": 0.5, "why": "x"}', (None, None, "keys:confidence,label,why")),
    ('["positive", 0.5]', (None, None, "not_an_object")),
    ('', (None, None, "empty")),
    (None, (None, None, "empty")),
])
def test_parse_output_is_strict(text, expected):
    assert parse_output(text) == expected


# ---------------------------------------------------------------- cache

def test_cache_key_depends_on_every_field():
    base = dict(contestant="c", model="m", settings={"a": 1}, prompt_version="v1", prompt_sha256="p",
                ticker="T", company_name="T Corp", text="headline", run_index=0)
    k = make_key(**base)
    assert k == make_key(**dict(base))
    for field, val in [("contestant", "d"), ("model", "n"), ("settings", {"a": 2}), ("prompt_version", "v2"),
                       ("prompt_sha256", "q"), ("ticker", "U"), ("company_name", "T Inc."), ("text", "headline!"),
                       ("run_index", 1)]:
        assert make_key(**{**base, field: val}) != k, field
    assert make_key(**{**base, "settings": {"b": 1, "a": 1}}) == make_key(**{**base, "settings": {"a": 1, "b": 1}})


def test_cache_refuses_non_public_text(tmp_path):
    c = Cache(tmp_path / "c", tmp_path / "p")
    with pytest.raises(PrivacyError):
        c.put("x", "k", {"raw": f"I think '{SECRET_TEXT}' is good"}, guard_text=SECRET_TEXT)
    c.put("x", "k", {"raw": f"I think '{SECRET_TEXT}' is good"}, guard_text=None)   # public text: allowed


# ---------------------------------------------------------------- local contestants

def test_vader_and_lm_dict(ctx):
    items = load_smoke()
    v = one("vader", ctx)
    preds = v.run(items, 0)
    assert len(preds) == 14 and all(p.label in ("positive", "neutral", "negative") for p in preds)
    assert all(0 <= p.confidence <= 1 and p.cost_usd == 0 for p in preds)
    lm = one("lm_dict", ctx)
    by = {p.id: p for p in lm.run(items, 0)}
    assert by["s11"].label == "negative" and by["s11"].confidence == pytest.approx(1 / 2)   # RESIGNS
    assert by["s12"].label == "neutral" and by["s12"].confidence == 0
    assert by["s2"].label == "neutral"   # BEATS vs CUTS: tie
    rec = ctx.cache.get("lm_dict", by["s1"].cache_key)
    assert rec["extra"] == {"pos": 1, "neg": 0}   # RAISES; 'GAIN' (negative year = removed) is not in the text


def test_lm_dict_pinning(ctx, lm_path):
    cfg = CFG["contestants"]["lm_dict"]
    from showdown.contestants.lm_dict import LMDict

    fresh_ctx = RunContext(**{**ctx.__dict__, "dataset": "fresh"})
    with pytest.raises(FatalError, match="not pinned"):
        LMDict("lm_dict", {**cfg, "sha256": None}, fresh_ctx, path=lm_path).setup()
    with pytest.raises(FatalError, match="does not match"):
        LMDict("lm_dict", {**cfg, "sha256": "0" * 64}, ctx, path=lm_path).setup()
    from showdown.fresh import sha256_file

    LMDict("lm_dict", {**cfg, "sha256": sha256_file(lm_path)}, fresh_ctx, path=lm_path).setup()


def test_finbert_one_forward_pass_feeds_both_mappings(ctx):
    calls = []
    ctx.clients["finbert_prob_fn"] = lambda t: calls.append(t) or fake_probs(t)
    cs = build(["finbert_argmax", "sentientmarkets_prod"], CFG, ctx, load_prompt("v1"))
    for c in cs:
        c.setup()
    items = load_smoke()
    a, b = (c.run(items, 0) for c in cs)
    assert len(calls) == len(items)                       # FinBERT ran once per headline
    for pa, pb, it in zip(a, b, items):
        probs = fake_probs(it.text)
        assert (pa.label, pa.confidence) == argmax_label(probs, ["positive", "negative", "neutral"])
        assert (pb.label, pb.confidence) == prod_label(probs)


def test_finbert_mappings_and_band():
    assert prod_label({"positive": 0.52, "negative": 0.47, "neutral": 0.01})[0] == "positive"
    assert prod_label({"positive": 0.50, "negative": 0.47, "neutral": 0.03})[0] == "neutral"
    assert prod_label({"positive": 0.40, "negative": 0.45, "neutral": 0.15})[0] == "negative"
    assert argmax_label({"positive": 0.2, "negative": 0.2, "neutral": 0.6}, ["positive", "negative", "neutral"]) == ("neutral", 0.6)


def test_finbert_requires_cuda_outside_smoke():
    r = FinbertModel.resolve_device
    with pytest.raises(FatalError, match="no CPU fallback"):
        r(None, "cuda", "smoke", cuda_available=False, mps_available=True)
    with pytest.raises(FatalError, match="smoke set only"):
        r("cpu", "cuda", "fresh", cuda_available=False, mps_available=False)
    assert r(None, "cuda", "fresh", cuda_available=True, mps_available=False) == "cuda"
    assert r("cpu", "cuda", "smoke", cuda_available=False, mps_available=False) == "cpu"


# ---------------------------------------------------------------- Claude

def test_claude_request_is_exactly_the_configured_settings(ctx):
    for cid, thinking in [("claude_haiku_55", {"type": "disabled"}), ("claude_opus_55", {"type": "adaptive"})]:
        fake = FakeAnthropic()
        ctx.clients["anthropic"] = fake
        c = one(cid, ctx)
        c.run(load_smoke()[:1], 0)
        [kw] = fake.calls
        assert set(kw) == {"model", "max_tokens", "thinking", "output_config", "system", "messages"}
        assert kw["thinking"] == thinking
        assert kw["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}
        assert kw["system"] == load_prompt("v1").system
        assert kw["messages"][0]["content"].count("\nCompany: Acme Corp (ticker: ACME)\n") == 1


def test_claude_parse_failure_retries_once_then_null(ctx):
    ctx.clients["anthropic"] = FakeAnthropic([claude_msg(None, stop="refusal"), claude_msg("not json")])
    [p] = one("claude_haiku_55", ctx).run(load_smoke()[:1], 0)
    assert p.label is None and not p.parse_ok and p.attempts == 2 and p.error == ""
    rec = ctx.cache.get("claude_haiku_55", p.cache_key)
    assert [a["parse_error"] for a in rec["attempts"]] == ["stop:refusal", "invalid_json"]
    assert rec["input_tokens"] == 240 and p.cost_usd == pytest.approx((240 * 0.10 + 24 * 0.50) / 1e6)


def test_claude_retry_can_succeed_and_tokens_cost(ctx):
    ctx.clients["anthropic"] = FakeAnthropic([claude_msg("oops"), claude_msg(GOOD, inp=100, out=500, think=400)])
    [p] = one("claude_opus_55", ctx).run(load_smoke()[:1], 0)
    assert (p.label, p.confidence, p.attempts) == ("positive", 0.8, 2)
    assert p.reasoning_tokens == 400 and p.output_tokens == 512
    assert p.cost_usd == pytest.approx((220 * 4 + 512 * 20) / 1e6)
    assert p.cost_usd == p.cost_usd_actual   # sync: no discount


def test_transient_errors_back_off_and_fatal_errors_stop(ctx):
    sleeps = []
    ctx.sleep = sleeps.append
    ctx.clients["anthropic"] = FakeAnthropic([Status(429), Status(529), claude_msg()])
    [p] = one("claude_haiku_55", ctx).run(load_smoke()[:1], 0)
    assert p.label == "positive" and p.attempts == 1 and sleeps == [1, 2]
    ctx.clients["anthropic"] = FakeAnthropic([Status(400)])
    with pytest.raises(FatalError):
        one("claude_haiku_55", ctx).run(load_smoke()[1:2], 0)


def test_transport_exhaustion_leaves_item_uncached(ctx):
    ctx.max_retries = 2
    ctx.clients["anthropic"] = FakeAnthropic(default=lambda kw: Status(503))
    [p] = one("claude_haiku_55", ctx).run(load_smoke()[:1], 0)
    assert p.error.startswith("transport") and ctx.cache.get("claude_haiku_55", p.cache_key) is None
    ctx.clients["anthropic"] = FakeAnthropic()
    [p2] = one("claude_haiku_55", ctx).run(load_smoke()[:1], 0)
    assert p2.label == "positive" and not p2.from_cache


def test_non_public_raw_output_stays_private(ctx, tmp_path):
    item = Item(id="x1", ticker="ZORB", company_name="Zorblax Holdings", text=SECRET_TEXT, public_text=False)
    echo = f"The headline '{SECRET_TEXT}' sounds good"
    ctx.clients["anthropic"] = FakeAnthropic([claude_msg(echo), claude_msg(echo)])
    [p] = one("claude_haiku_55", ctx).run([item], 0)
    assert p.label is None
    blob = ctx.cache.path("claude_haiku_55", p.cache_key).read_text(encoding="utf-8")
    assert SECRET_TEXT not in blob
    rec = json.loads(blob)
    assert all(a["raw"] is None and a["raw_private"] and a["raw_sha256"] for a in rec["attempts"])
    assert len(list((tmp_path / "private").rglob("*.json"))) == 2


def test_claude_batch_round_trip_resume_and_cache(ctx):
    items = load_smoke()[:3]
    c = one("claude_haiku_55", ctx)
    keys = [c.key(it, 0) for it in items]

    def plan(cid, rnd):
        if rnd == 1:
            return {keys[0]: ok(claude_msg()), keys[1]: ok(claude_msg("bad")), keys[2]: errored("overloaded_error")}[cid]
        return ok(claude_msg('{"label": "negative", "confidence": 0.6}'))

    fake = FakeAnthropic()
    fake.messages.batches = FakeBatches(plan)
    ctx.clients["anthropic"] = fake
    ctx.claude_transport = "batch"
    c = one("claude_haiku_55", ctx)
    preds = c.run(items, 0)
    assert [p.label for p in preds] == ["positive", "negative", "negative"]
    assert [p.attempts for p in preds] == [1, 2, 1]         # parse retry for item 2; item 3 resubmitted
    assert all(p.transport == "batch" and p.latency_ms is None for p in preds)
    assert preds[0].cost_usd_actual == pytest.approx(preds[0].cost_usd / 2)
    assert len(fake.messages.batches.created) == 2
    sync_params = {"model": "claude-haiku-5-5", **c.settings(), "system": c.prompt.system,
                   "messages": [{"role": "user", "content": c.prompt.render(ticker=items[0].ticker, company_name=items[0].company_name,
                                                                    headline=items[0].text)}]}
    assert fake.messages.batches.created[0][0]["params"] == sync_params or \
        sync_params in [r["params"] for r in fake.messages.batches.created[0]]
    again = one("claude_haiku_55", ctx).run(items, 0)        # all cached: no new batch
    assert all(p.from_cache for p in again) and len(fake.messages.batches.created) == 2


def test_claude_batch_resumes_unfinished_batch_without_resubmitting(ctx):
    items = load_smoke()[:2]
    ctx.claude_transport = "batch"
    c = one("claude_haiku_55", ctx)
    keys = sorted(c.key(it, 0) for it in items)
    batches = FakeBatches(lambda cid, rnd: ok(claude_msg()))
    batches.created.append([{"custom_id": k} for k in keys])   # submitted by a run that crashed
    fake = FakeAnthropic()
    fake.messages.batches = batches
    ctx.clients["anthropic"] = fake
    state = {"batches": [{"id": "batch_1", "n": 2, "created_utc": "x", "processed": False}], "partial": {}}
    p = Path(ctx.batch_dir) / "claude_haiku_55__smoke__run0.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(state), encoding="utf-8")
    preds = one("claude_haiku_55", ctx).run(items, 0)
    assert all(x.label == "positive" for x in preds) and len(batches.created) == 1


# ---------------------------------------------------------------- Gemini, Qwen

def test_gemini_config_usage_and_finish_reason(ctx):
    fake = FakeGemini([gemini_resp(), gemini_resp(finish=gtypes.FinishReason.MAX_TOKENS), gemini_resp(text="{")])
    ctx.clients["google"] = fake
    c = one("gemini_4_carbon", ctx)
    [p] = c.run(load_smoke()[:1], 0)
    cfg = fake.calls[0]["config"]
    assert cfg.thinking_config.thinking_level == gtypes.ThinkingLevel.LOW
    assert cfg.response_mime_type == "application/json" and cfg.response_json_schema == SCHEMA
    assert cfg.response_schema is None and cfg.temperature is None and cfg.tools is None
    assert cfg.system_instruction == load_prompt("v1").system
    assert p.output_tokens == 50 and p.reasoning_tokens == 40
    assert p.cost_usd == pytest.approx((150 * 4 + 50 * 20) / 1e6)
    [q] = c.run(load_smoke()[1:2], 0)
    rec = ctx.cache.get("gemini_4_carbon", q.cache_key)
    assert q.label is None and [a["parse_error"] for a in rec["attempts"]] == ["stop:MAX_TOKENS", "invalid_json"]


def test_qwen_checks_digest_vram_and_sends_settings(ctx):
    ctx.clients["ollama"] = FakeOllama(digest="fdf5fd4cd409" + "0" * 52)
    with pytest.raises(FatalError, match="digest"):
        one("qwen35_9b", ctx)
    ctx.clients["ollama"] = FakeOllama(vram_share=0.7)
    with pytest.raises(FatalError, match="VRAM"):
        one("qwen35_9b", ctx)
    fake = FakeOllama()
    ctx.clients["ollama"] = fake
    c = one("qwen35_9b", ctx)
    assert c.info["vram_share"] == 1.0 and c.info["host"] == "localhost"
    preds = c.run(load_smoke(), 0, concurrency=8)
    assert c.max_concurrency == 1 and all(p.label == "positive" for p in preds)
    kw = fake.calls[-1]
    s = CFG["contestants"]["qwen35_9b"]["settings"]
    assert kw["think"] is False and kw["format"] == SCHEMA and kw["options"] == s["options"]
    assert kw["options"]["temperature"] == 0 and kw["model"] == QWEN_TAG
    assert len(fake.calls) == 15    # 1 warm-up (not cached) + 14 items


# ---------------------------------------------------------------- run CLI

def test_run_refuses_gated_datasets(capsys):
    for ds in ("fresh", "phrasebank"):
        with pytest.raises(FreezeGateError):
            load_items(ds)
        assert runmod.main(["--dataset", ds, "--dry-run"]) == 2
        assert "REFUSED" in capsys.readouterr().err


def test_run_all_eight_on_smoke_then_everything_is_cached(ctx, tmp_path):
    out = tmp_path / "out"
    log = runmod.run("smoke", ORDER, [0], ctx=ctx, out_root=out, log=lambda m: None)
    files = sorted(p.name for p in (out / "predictions" / "smoke").glob("*.csv"))
    assert files == sorted(f"{c}__run0.csv" for c in ORDER)
    with open(out / "predictions" / "smoke" / "claude_opus_55__run0.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 14 and "headline" not in rows[0] and rows[0]["input_sha256"] == sha256_text(load_smoke()[0].text)
    assert log["totals"]["new_cost_usd_list"] > 0
    assert {c["id"] for c in log["contestants"]} == set(ORDER)
    blob = json.dumps(log)
    for secret in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        assert secret not in blob
    again = runmod.run("smoke", ORDER, [0], ctx=ctx, out_root=out, log=lambda m: None)
    assert all(s["new_calls"] == 0 and s["cached"] == 14 for s in again["summary"])
    assert again["totals"]["new_cost_usd_list"] == 0


def test_latency_pass_uses_concurrency_one_and_separate_cache(ctx, tmp_path):
    out = tmp_path / "out"
    runmod.run("smoke", ["vader", "claude_haiku_55"], [0], ctx=ctx, out_root=out, log=lambda m: None)
    log = runmod.run("smoke", ["vader", "claude_haiku_55"], [0], latency=True, ctx=ctx, out_root=out,
                     log=lambda m: None)
    assert log["concurrency"] == 1
    assert all(s["run_index"] == "latency" and s["cached"] == 0 for s in log["summary"])
    assert (out / "predictions" / "smoke" / "claude_haiku_55__latency.csv").exists()


def test_latency_sample_is_seeded():
    items = [Item(id=str(i), ticker="T", company_name="T Corp", text=f"h{i}", public_text=True)
             for i in range(1, 451)]
    a = runmod.latency_sample(items, 123, 100)
    assert len(a) == 100 and a == runmod.latency_sample(list(reversed(items)), 123, 100)
    assert a != runmod.latency_sample(items, 124, 100)


# ---------------------------------------------------------------- tools

def test_check_commit_rules_and_repo_is_clean():
    from showdown.tools.check_commit import check, private_reason

    for p in [".env", ".env.local", "data/fresh/collected.csv", "data/fresh/private/labels.csv", "data/fresh/private/v1/labels.csv",
              "data/fresh/private/v1/MANIFEST.json", "data/fresh/private/labels.csv.20261215T120000Z.bak", "data/fresh/private/collect_v2_log.jsonl",
              "data/fresh/labels.csv.bak", "data/backup.zip", "data/fresh/labels copy.csv",
              "data/external/lm_dict/x.csv", "outputs/private/raw/a.json", "data/x/labels (1).csv"]:
        assert private_reason(p), p
    for p in [".env.example", "data/fresh/labels.csv", "data/fresh/samples/second_ids.txt",
              "data/smoke/smoke.csv", "outputs/cache/vader/k.json", "src/showdown/run.py"]:
        assert private_reason(p) is None, p
    assert check() == []


def test_private_backups_are_gitignored():
    import subprocess

    for p in ["data/fresh_backup.zip", "data/fresh/private/old.tar.gz", "data/fresh/labels.csv.bak",
              "data/fresh/labels copy.csv", "data/FinancialPhraseBank-v1.0.zip", "outputs/private/raw/x.json"]:
        assert subprocess.run(["git", "check-ignore", "-q", "--no-index", p], cwd=ROOT).returncode == 0, p


def test_doctor_reports_keys_without_values(tmp_path):
    from showdown.tools.doctor import check_env

    env = tmp_path / ".env"
    env.write_bytes("﻿ANTHROPIC_API_KEY=sk-ant-fake-123\nGEMINI_API_KEY=\n".encode("utf-8"))
    res = check_env(env)
    assert ("PASS", "ANTHROPIC_API_KEY", "set") in res and ("FAIL", "GEMINI_API_KEY", "not set") in res
    assert "sk-ant-fake-123" not in repr(res)


def test_fetch_lm_dict_validates_and_hashes(tmp_path):
    from showdown.tools.fetch import fetch_lm_dict

    rows = ["Word,Positive,Negative"] + [f"POS{i},2009,0" for i in range(120)] + [f"NEG{i},0,2009" for i in range(600)]
    body = ("\n".join(rows) + "\n").encode()
    cfg = {**CFG["contestants"]["lm_dict"], "sha256": None}
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=body)))
    sha = fetch_lm_dict(client, tmp_path / "lm.csv", cfg)
    assert sha == sha256_text(body.decode()) and (tmp_path / "lm.csv").read_bytes() == body
    html = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"<!DOCTYPE html><html>")))
    with pytest.raises(SystemExit, match="HTML"):
        fetch_lm_dict(html, tmp_path / "lm2.csv", cfg)


def test_torch_takes_cuda_build_on_windows_only():
    import tomllib

    py = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    [src] = py["tool"]["uv"]["sources"]["torch"]
    assert src == {"index": "pytorch-cu132", "marker": "sys_platform == 'win32'"}
    [idx] = py["tool"]["uv"]["index"]
    assert idx["url"] == "https://download.pytorch.org/whl/cu132" and idx["explicit"] is True
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'version = "2.15.0+cu132"' in lock and "torch-2.15.0%2Bcu132-cp311-cp311-win_amd64.whl" in lock
    assert "torch-2.15.0-cp311-cp311-macosx_14_0_arm64.whl" in lock
