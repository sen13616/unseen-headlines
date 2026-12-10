"""Collector tests. Every HTTP call goes to an in-process mock (httpx.MockTransport);
all data is synthetic. No real Finnhub or X request is ever made."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import re

import httpx
import numpy as np
import pytest

from showdown import fresh
from showdown.tools import collect as C

UTC = dt.timezone.utc
FAKE_FINNHUB = "test-finnhub-key-123"
FAKE_BEARER = "test-bearer-token-456"


# ---------------------------------------------------------------- fixtures

def uniq_text(*parts) -> str:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return " ".join("w" + h[i:i + 6] for i in range(0, 48, 6))


def snowflake(t: dt.datetime, seq: int) -> str:
    ms = int(t.timestamp() * 1000)
    return str(((ms - C.SNOWFLAKE_EPOCH_MS) << 22) + seq)


class MockApis:
    """Synthetic Finnhub and X. Records every request."""

    def __init__(self, x_mode: str = "ok", news_per_symbol: int = 3):
        self.requests: list[httpx.Request] = []
        self.x_mode = x_mode
        self.news_per_symbol = news_per_symbol
        self.fail_once: dict[str, int] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if self.fail_once.get(path):
            self.fail_once[path] -= 1
            return httpx.Response(429, headers={"retry-after": "1"}, json={"title": "Too Many Requests"})
        q = request.url.params
        if path.endswith("/company-news"):
            sym, frm = q["symbol"], q["from"]
            d0 = dt.date.fromisoformat(frm)
            base = dt.datetime(d0.year, d0.month, d0.day, 12, tzinfo=UTC)
            items = [{"id": hash((sym, frm, k)) & 0xFFFFFF, "headline": uniq_text(sym, frm, k),
                      "datetime": int((base + dt.timedelta(hours=k)).timestamp()),
                      "source": "SynthWire", "url": f"https://news.example/{sym}/{frm}/{k}",
                      "category": "company", "related": sym, "summary": "", "image": ""}
                     for k in range(self.news_per_symbol)]
            items.append({"id": 1, "headline": "", "datetime": int(base.timestamp()), "source": "S", "url": "u0"})
            items.append({"id": 2, "headline": uniq_text("old", sym), "datetime": 1_600_000_000,
                          "source": "S", "url": "u1"})
            return httpx.Response(200, json=items)
        if path == "/2/tweets/search/all":
            start = dt.datetime.fromisoformat(q["start_time"].replace("Z", "+00:00"))
            n = int(q["max_results"])
            tag = re.findall(r"\$[A-Z.]+", q["query"])[0]
            data = []
            for k in range(n):
                pid = snowflake(start + dt.timedelta(minutes=10 * k + 1), k)
                if self.x_mode == "spam":
                    text = f"{tag} $AAA $BBB $CCC buy now"
                elif self.x_mode == "empty":
                    continue
                else:
                    text = f"{tag} " + uniq_text(q["query"], q["start_time"], k) + " &amp; more"
                data.append({"id": pid, "text": text, "edit_history_tweet_ids": [pid], "author_id": "424242"})
            return httpx.Response(200, json={"data": data, "meta": {"result_count": len(data)}})
        return httpx.Response(404, json={"error": "not found"})


@pytest.fixture
def cfg():
    c = copy.deepcopy(fresh.load_yaml("config/collect.yaml"))
    c["total_target"] = 30
    c["news"]["min_interval_s"] = 0
    c["x"]["min_interval_s"] = 0
    return c


@pytest.fixture
def companies(tmp_path):
    p = tmp_path / "universe.csv"
    rows = [{"ticker": f"T{i:02d}", "company_name": f"Synthetic {i}", "gics_sector": "X", "cik": "",
             "company_group": f"T{i:02d}"} for i in range(20)]
    rows += [{"ticker": t, "company_name": "Dual", "gics_sector": "X", "cik": "", "company_group": "DUA+DUAB"}
             for t in ("DUA", "DUAB")]
    fresh.write_rows(p, rows, list(rows[0]))
    return C.load_universe(p)


def run(cfg, companies, api, cache_dir, end=dt.date(2026, 9, 20), max_reads=None):
    plan = C.make_plan(cfg, 1234, end)
    log: list[dict] = []
    client = httpx.Client(transport=httpx.MockTransport(api))
    http = C.Http(client, cache_dir, sleep=lambda s: None)
    xs = C.XSource(cfg["x"], http, FAKE_BEARER, len(plan.weeks), max_reads or cfg["x"]["max_post_reads"])
    sources = {"news": C.NewsSource(cfg["news"], http, FAKE_FINNHUB), "x": xs}
    rows = C.collect(cfg, plan, companies, sources, 1234, log.append, out=lambda *a: None)
    return plan, rows, log, xs, http


# ---------------------------------------------------------------- pure functions

def test_iso_weeks_cover_window_and_clip():
    weeks = C.iso_weeks(dt.date(2026, 9, 1), dt.date(2026, 12, 9))
    assert len(weeks) == 15
    assert (weeks[0].key, weeks[0].start, weeks[0].end) == ("2026-W36", dt.date(2026, 9, 1), dt.date(2026, 9, 6))
    assert (weeks[-1].key, weeks[-1].start, weeks[-1].end) == ("2026-W50", dt.date(2026, 12, 7), dt.date(2026, 12, 9))
    days = sum(w.n_days for w in weeks)
    assert days == (dt.date(2026, 12, 9) - dt.date(2026, 9, 1)).days + 1
    with pytest.raises(ValueError):
        C.iso_weeks(dt.date(2026, 9, 2), dt.date(2026, 9, 1))


def test_targets_and_even_quotas():
    assert C.source_targets(450, 0.70) == {"news": 315, "x": 135}
    q = C.allocate(135, 15, np.random.default_rng(1))
    assert sum(q) == 135 and max(q) - min(q) <= 1
    q2 = C.allocate(137, 15, np.random.default_rng(1))
    assert q2 == C.allocate(137, 15, np.random.default_rng(1))          # seeded
    assert sum(q2) == 137 and max(q2) - min(q2) == 1


def test_spam_filters():
    f = dict(max_cashtags=3, min_words=5, max_link_fraction=0.5)
    assert C.spam_reason("$AAA $BBB $CCC $DDD are all ripping today", **f) == "too_many_cashtags"
    assert C.spam_reason("$AAA $BBB $CCC are all ripping today", **f) is None
    assert C.spam_reason("$AAA to the moon", **f) == "too_few_words"
    assert C.spam_reason("$AAA wow https://a.example/x https://b.example/y", **f) == "too_few_words"
    long_links = "$AAA look at this now https://example.com/" + "x" * 80
    assert C.spam_reason(long_links, **f) == "mostly_links"
    assert C.spam_reason("Price was $1.12 vs $0.98 expected for $AAA today", **f) is None   # dollar amounts aren't cashtags


def test_dedup_exact_and_near():
    d = C.Deduper(0.8)
    d.add("Acme raises full-year guidance after strong quarter https://t.co/abc")
    assert d.reason("ACME raises full year guidance after strong quarter!!") == "exact_duplicate"
    assert d.reason("$ACME Acme raises full-year guidance after strong quarter") == "exact_duplicate"
    assert d.reason("Acme raises full-year guidance after a strong quarter") == "near_duplicate"
    assert d.reason("Acme cuts guidance as demand weakens in Europe") is None
    assert d.reason("https://t.co/only $ACME") == "empty_after_normalising"


def test_snowflake_roundtrip():
    t = dt.datetime(2026, 10, 5, 14, 30, 0, tzinfo=UTC)
    assert C.snowflake_time(snowflake(t, 7)) == t


def test_real_universe_groups_dual_class():
    companies = C.load_universe(fresh.ROOT / "config/universe.csv")
    assert len(companies) == 500
    by_group = {c.group: c.tickers for c in companies}
    assert set(by_group["GOOG+GOOGL"]) == {"GOOG", "GOOGL"}


def test_x_query_uses_all_cashtags_with_parentheses(cfg, companies):
    xs = C.XSource(cfg["x"], None, FAKE_BEARER, 3, 6000)
    dual = next(c for c in companies if c.group == "DUA+DUAB")
    assert xs.query(dual) == "($DUA OR $DUAB) lang:en -is:retweet -is:reply"
    t00 = next(c for c in companies if c.group == "T00")
    assert xs.query(t00) == "$T00 lang:en -is:retweet -is:reply"
    assert xs.ticker_for(dual, "why is $duab down") == "DUAB"


# ---------------------------------------------------------------- mocked end-to-end

def test_collect_end_to_end(cfg, companies, tmp_path):
    api = MockApis()
    plan, rows, log, xs, http = run(cfg, companies, api, tmp_path / "raw")
    assert len(plan.weeks) == 3
    assert len(rows) == 30
    news = [r for r in rows if r["source_type"] == "news"]
    social = [r for r in rows if r["source_type"] == "social"]
    assert (len(news), len(social)) == (21, 9)
    # per-week quotas met for both sources
    for src, label in (("news", "news"), ("x", "social")):
        for w, quota in zip(plan.weeks, plan.quotas[src]):
            got = [r for r in rows if r["source_type"] == label and w.start.isoformat() <= r["date"] <= w.end.isoformat()]
            assert len(got) == quota
    # schema and content rules
    assert [r["id"] for r in rows] == [str(i) for i in range(1, 31)]
    for r in rows:
        assert set(r) == set(fresh.COLUMNS)
        assert r["label"] == r["tags"] == r["notes"] == r["labeller"] == ""
        assert "2026-09-01" <= r["date"] <= "2026-09-20"
    for r in social:
        assert r["source"] == "X" and r["post_id"] and r["url"] == f"https://x.com/i/status/{r['post_id']}"
        assert "&amp;" not in r["headline"] and "& more" in r["headline"]
        assert C.snowflake_time(r["post_id"]).strftime("%Y-%m-%dT%H:%M:%SZ") == r["published_at"]
    for r in news:
        assert r["source"] == "SynthWire" and r["post_id"] == ""
    # one row per company per week per source
    seen = [(r["source_type"], r["ticker"], dt.date.fromisoformat(r["date"]).isocalendar()[:2]) for r in rows]
    assert len(seen) == len(set(seen))
    # requests: keys only in headers, X page size 10, every X request inside the window
    for req in api.requests:
        assert FAKE_BEARER not in str(req.url) and FAKE_FINNHUB not in str(req.url)
        if req.url.path == "/2/tweets/search/all":
            assert req.headers["authorization"] == f"Bearer {FAKE_BEARER}"
            assert req.url.params["max_results"] == "10"
            assert "lang:en -is:retweet -is:reply" in req.url.params["query"]
            assert "tweet.fields" not in req.url.params and "expansions" not in req.url.params
        else:
            assert req.headers["x-finnhub-token"] == FAKE_FINNHUB
    # reads counted per post returned
    n_x_requests = sum(1 for r in api.requests if r.url.path == "/2/tweets/search/all")
    assert xs.reads_total == xs.reads_billed_this_run == 10 * n_x_requests
    # log: one record per week per source, with draws and drop reasons; never text or keys
    weeks = [e for e in log if e["event"] == "week"]
    assert len(weeks) == 6
    assert all(e["companies_drawn"] for e in weeks)
    assert any("outside_week" in e["dropped"] for e in weeks if e["source"] == "news")
    blob = json.dumps(log)
    assert FAKE_BEARER not in blob and FAKE_FINNHUB not in blob
    assert not any(r["headline"] in blob for r in rows)
    # the raw cache never stores author data
    cached = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "raw").rglob("*.json"))
    assert "author_id" not in cached and "424242" not in cached


def test_collect_is_deterministic(cfg, companies, tmp_path):
    _, a, _, _, _ = run(cfg, companies, MockApis(), tmp_path / "a")
    _, b, _, _, _ = run(cfg, companies, MockApis(), tmp_path / "b")
    assert a == b


def test_cache_means_rerun_never_rebills(cfg, companies, tmp_path):
    _, first, _, _, _ = run(cfg, companies, MockApis(), tmp_path / "raw")

    def no_network(request):
        raise AssertionError(f"network call on re-run: {request.url.path}")

    _, second, _, xs, http = run(cfg, companies, no_network, tmp_path / "raw")
    assert second == first
    assert xs.reads_billed_this_run == 0 and xs.reads_total > 0
    assert sum(http.calls.values()) == 0


def test_x_budget_stops_cleanly(cfg, companies, tmp_path):
    # Every post is spam, so nothing is kept and the X budget runs out.
    api = MockApis(x_mode="spam")
    plan, rows, log, xs, _ = run(cfg, companies, api, tmp_path / "raw", max_reads=45)
    assert xs.reads_total <= 45
    per_week = {e["week"]: e["x_post_reads"] for e in log if e["event"] == "week" and e["source"] == "x"}
    assert all(r <= 45 // 3 for r in per_week.values())          # equal weekly share (15 -> one page)
    assert [e["stopped"] for e in log if e["source"] == "x"] == ["week_budget"] * 3
    x_weeks = [e for e in log if e["event"] == "week" and e["source"] == "x"]
    assert all(e["dropped"].get("too_many_cashtags") for e in x_weeks)
    assert all(r["source_type"] == "news" for r in rows)


def test_total_budget_stops_all_later_weeks(cfg, companies, tmp_path):
    api = MockApis(x_mode="spam")
    cfg["x"]["max_results"] = 10
    plan = C.make_plan(cfg, 1234, dt.date(2026, 9, 20))
    http = C.Http(httpx.Client(transport=httpx.MockTransport(api)), None, sleep=lambda s: None)
    xs = C.XSource(cfg["x"], http, FAKE_BEARER, len(plan.weeks), 60)
    xs.week_cap = 60                                             # isolate the total cap
    log = []
    C.collect(cfg, plan, companies, {"news": C.NewsSource(cfg["news"], http, FAKE_FINNHUB), "x": xs},
              1234, log.append, out=lambda *a: None)
    x_weeks = [e for e in log if e["source"] == "x"]
    assert xs.reads_total == 60
    assert x_weeks[0]["stopped"] == "budget"
    assert all(e["companies_drawn"] == [] for e in x_weeks[1:])


def test_retry_on_429_then_success(cfg, companies, tmp_path):
    api = MockApis()
    api.fail_once["/2/tweets/search/all"] = 1
    sleeps = []
    plan = C.make_plan(cfg, 1234, dt.date(2026, 9, 6))
    http = C.Http(httpx.Client(transport=httpx.MockTransport(api)), None, sleep=sleeps.append)
    xs = C.XSource(cfg["x"], http, FAKE_BEARER, len(plan.weeks), 6000)
    company = companies[0]
    f = xs.fetch(company, plan.weeks[0], np.random.default_rng(0))
    assert f.reads == 10 and 1.0 in sleeps


def test_auth_error_aborts_without_leaking_key(cfg, companies):
    def unauthorised(request):
        return httpx.Response(401, json={"title": "Unauthorized", "detail": "bad token"})

    http = C.Http(httpx.Client(transport=httpx.MockTransport(unauthorised)), None, sleep=lambda s: None)
    xs = C.XSource(cfg["x"], http, FAKE_BEARER, 1, 6000)
    with pytest.raises(C.ApiError) as e:
        xs.fetch(companies[0], C.iso_weeks(dt.date(2026, 9, 1), dt.date(2026, 9, 6))[0], np.random.default_rng(0))
    assert e.value.status == 401 and FAKE_BEARER not in str(e.value)


def test_rejected_query_skips_company(cfg, companies):
    def bad_query(request):
        return httpx.Response(400, json={"title": "Invalid Request", "detail": "bad cashtag"})

    http = C.Http(httpx.Client(transport=httpx.MockTransport(bad_query)), None, sleep=lambda s: None)
    xs = C.XSource(cfg["x"], http, FAKE_BEARER, 1, 6000)
    f = xs.fetch(companies[0], C.iso_weeks(dt.date(2026, 9, 1), dt.date(2026, 9, 6))[0], np.random.default_rng(0))
    assert f.dropped["query_rejected_400"] == 1 and f.reads == 0


# ---------------------------------------------------------------- CLI

@pytest.fixture
def tmp_config(tmp_path, cfg):
    cfg["total_target"] = 20
    cfg["outputs"] = {"collected": str(tmp_path / "collected.csv"), "log": str(tmp_path / "log.jsonl"),
                      "raw_cache": str(tmp_path / "raw")}
    p = tmp_path / "collect.yaml"
    import yaml
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")
    return p, empty_env


def test_dry_run_makes_no_calls_and_writes_nothing(tmp_config, tmp_path, monkeypatch, capsys):
    p, empty_env = tmp_config
    monkeypatch.setattr(C.httpx, "Client", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    assert C.main(["--dry-run", "--end", "2026-12-09", "--config", str(p), "--env-file", str(empty_env)]) == 0
    out = capsys.readouterr().out
    assert "15 ISO weeks" in out and "14 news + 6 X" in out
    assert "6,000 reads = $30.00" in out and "MISSING" in out
    assert not (tmp_path / "collected.csv").exists() and not (tmp_path / "log.jsonl").exists()


def test_cli_full_run_on_mocks(tmp_config, tmp_path, monkeypatch, capsys):
    p, _ = tmp_config
    env = tmp_path / "fake.env"
    env.write_text(f"FINNHUB_API_KEY={FAKE_FINNHUB}\nX_BEARER_TOKEN={FAKE_BEARER}\n", encoding="utf-8")
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    real_client = httpx.Client
    monkeypatch.setattr(C.httpx, "Client", lambda **k: real_client(transport=httpx.MockTransport(MockApis())))
    args = ["--end", "2026-09-13", "--config", str(p), "--env-file", str(env)]
    assert C.main(args) == 0
    rows = fresh.read_rows(tmp_path / "collected.csv")
    assert len(rows) == 20 and list(rows[0]) == fresh.COLUMNS
    out = capsys.readouterr().out
    assert "X post reads:" in out and "Estimated X cost this run: $" in out
    log = (tmp_path / "log.jsonl").read_text(encoding="utf-8")
    assert FAKE_BEARER not in log and FAKE_FINNHUB not in log and FAKE_BEARER not in out
    assert C.main(args) == 2                                     # refuses to overwrite
    assert C.main(args + ["--force"]) == 0                       # replays the cache


def test_cli_refuses_without_keys(tmp_config, monkeypatch):
    p, empty_env = tmp_config
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    assert C.main(["--end", "2026-09-13", "--config", str(p), "--env-file", str(empty_env)]) == 2


def test_news_pick_within_company_week_is_seeded_random(cfg, tmp_path):
    """With many headlines for one company in its sampled week, the kept one is chosen by
    the seeded RNG: not the first, latest or most prominent item Finnhub returns."""
    p = tmp_path / "one.csv"
    fresh.write_rows(p, [{"ticker": "ONE", "company_name": "One", "gics_sector": "X", "cik": "",
                          "company_group": "ONE"}], ["ticker", "company_name", "gics_sector", "cik", "company_group"])
    one = C.load_universe(p)
    cfg["total_target"], cfg["news_share"] = 1, 1.0           # one news row, no X
    end = dt.date(2026, 9, 6)

    def pick(seed):
        api = MockApis(news_per_symbol=20)                     # items come back oldest -> newest
        plan = C.make_plan(cfg, seed, end)
        http = C.Http(httpx.Client(transport=httpx.MockTransport(api)), None, sleep=lambda s: None)
        rows = C.collect(cfg, plan, one, {"news": C.NewsSource(cfg["news"], http, FAKE_FINNHUB),
                                          "x": C.XSource(cfg["x"], http, FAKE_BEARER, 1, 6000)},
                         seed, lambda e: None, out=lambda *a: None)
        assert len(rows) == 1 and not any(r.url.path.endswith("/search/all") for r in api.requests)
        return rows[0]["headline"]

    candidates = [uniq_text("ONE", "2026-09-01", k) for k in range(20)]
    picks = [pick(seed) for seed in range(12)]
    assert all(h in candidates for h in picks)
    assert picks == [pick(seed) for seed in range(12)]                     # same seed, same pick
    assert len(set(picks)) >= 5                                            # varies with the seed
    assert {candidates.index(h) for h in picks} - {0, 19}                  # not just first or latest
    # exactly the item the seeded permutation puts first
    for seed, h in zip(range(12), picks):
        first = np.random.default_rng([seed, 0, C.SOURCE_CODE["news"], 1]).permutation(20)[0]
        assert h == candidates[int(first)]
