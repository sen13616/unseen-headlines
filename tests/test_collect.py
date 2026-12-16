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


def v1_mechanics(c: dict) -> dict:
    """The real config with the v2 pre-screens switched off: the v1 collection rules."""
    c["news"]["prescreen"] = {"require_mention": False}
    c["x"]["prescreen"] = {"drop_urls": False, "require_mention": False}
    return c


@pytest.fixture
def cfg():
    c = v1_mechanics(copy.deepcopy(fresh.load_yaml("config/collect.yaml")))
    c["total_target"] = 30
    c["news"]["min_interval_s"] = 0
    c["x"]["min_interval_s"] = 0
    return c


@pytest.fixture
def cfg_v2():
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
    mentions = C.Mentions(cfg["mention"])
    xs = C.XSource(cfg["x"], http, FAKE_BEARER, len(plan.weeks), max_reads or cfg["x"]["max_post_reads"], mentions)
    sources = {"news": C.NewsSource(cfg["news"], http, FAKE_FINNHUB, mentions), "x": xs}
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

def isolate(cfg: dict, d) -> dict:
    """Point every path the CLI reads or writes into the temp folder ``d``: the CLI must never
    touch the real data/fresh in a test."""
    cfg["outputs"] = {"collected": str(d / "collected.csv"), "labels": str(d / "private" / "labels.csv"),
                      "log": str(d / "private" / "log.jsonl"), "raw_cache": str(d / "raw")}
    cfg["archive"] = {"dir": str(d / "private" / "v1"),
                      "files": [str(d / "collected.csv"), str(d / "private" / "labels.csv"),
                                str(d / "private" / "collect_log.jsonl"), str(d / "private" / "second_packet.csv")],
                      "v1_log": str(d / "private" / "collect_log.jsonl")}
    return cfg


@pytest.fixture
def tmp_config(tmp_path, cfg):
    cfg["total_target"] = 20
    isolate(cfg, tmp_path)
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
    assert "4,000 reads = $20.00" in out and "MISSING" in out
    assert "0 news company-weeks, 0 X pages in the cache" in out
    assert "v1 archive: the real run will move 0 file(s)" in out
    assert not (tmp_path / "collected.csv").exists() and not (tmp_path / "private").exists()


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
    log = (tmp_path / "private" / "log.jsonl").read_text(encoding="utf-8")
    assert FAKE_BEARER not in log and FAKE_FINNHUB not in log and FAKE_BEARER not in out
    assert C.main(args) == 2                                     # refuses to overwrite
    assert C.main(args + ["--force"]) == 0                       # replays the cache
    assert list((tmp_path / "private").glob("labels.csv.*.bak"))  # the labels file was backed up first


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


# ================================================================ re-collection v2 (synthetic text only)

REAL = {c.group: c for c in C.load_universe(fresh.ROOT / "config/universe.csv")}


@pytest.fixture
def mentions():
    return C.Mentions(fresh.load_yaml("config/collect.yaml")["mention"])


def test_real_v2_config_is_480_rows_over_the_same_15_weeks():
    cfg = fresh.load_yaml("config/collect.yaml")
    assert cfg["version"] == 2 and cfg["seed"] == "collect_sample_v2"
    assert cfg["seed"] in fresh.seeds() and fresh.seeds()["collect_sample_v2"] != fresh.seeds()["collect_sample"]
    assert C.source_targets(cfg["total_target"], cfg["news_share"]) == {"news": 336, "x": 144}
    plan = C.make_plan(cfg, fresh.seeds()["collect_sample_v2"], dt.date.fromisoformat(cfg["window_end"]))
    assert len(plan.weeks) == 15 and plan.weeks[0].start == dt.date(2026, 9, 1)
    assert plan.weeks[-1].end == dt.date(2026, 12, 9)
    assert sum(plan.quotas["news"]) == 336 and sum(plan.quotas["x"]) == 144
    assert cfg["news"]["prescreen"] == {"require_mention": True}
    assert cfg["x"]["prescreen"] == {"drop_urls": True, "require_mention": True}
    assert cfg["x"]["spam_filters"]["max_cashtags"] == 3 and cfg["x"]["spam_filters"]["min_words"] == 5
    assert cfg["mention"]["ticker_min_length"] == 3                    # D73: 1-2 character tickers never count
    common = set(cfg["mention"]["ticker_common_words"])
    assert {"A", "T", "V", "IT", "ON", "SO", "BE", "ALL", "NOW"} <= common   # the author's examples
    universe_tickers = {t for c in REAL.values() for t in c.tickers}
    assert common <= universe_tickers, common - universe_tickers       # no typos: every entry is a real ticker
    assert set(cfg["mention"]["no_suffix_strip"]) == {"NWS+NWSA", "SO"}
    assert cfg["outputs"]["raw_cache"] == "data/fresh/private/raw"    # shared with v1, so exact repeats are free
    assert cfg["archive"]["dir"] == "data/fresh/private/v1"
    assert all(f.startswith("data/fresh/") for f in cfg["archive"]["files"])


def test_universe_aliases_and_no_cross_company_names(mentions):
    assert REAL["GOOG+GOOGL"].aliases == ("Google",)
    assert set(REAL["META"].aliases) == {"Meta", "Facebook"} and REAL["BRK.B"].aliases == ("Berkshire",)
    owners: dict[str, set] = {}
    for c in REAL.values():
        assert mentions.names(c), c.group                         # every company has a name to match
        for n in mentions.names(c) | {t.lower() for t in mentions.ticker_needles(c)}:
            owners.setdefault(n, set()).add(c.group)
    assert {n for n, g in owners.items() if len(g) > 1} == {"honeywell"}   # HON and HONA, on purpose


@pytest.mark.parametrize("name,expected", [
    ("Apple Inc.", "Apple"), ("Tesla, Inc.", "Tesla"), ("Walt Disney Company (The)", "Walt Disney"),
    ("KKR & Co.", "KKR"), ("Booking Holdings", "Booking"), ("UnitedHealth Group", "UnitedHealth"),
    ("Aon plc", "Aon"), ("Chubb Limited", "Chubb"), ("TKO Group Holdings", "TKO"), ("Alphabet Inc. (Class A)", "Alphabet"),
    ("Lilly (Eli)", "Lilly"), ("Northern Trust", "Northern Trust"), ("PulteGroup", "PulteGroup"),
    ("Packaging Corporation of America", "Packaging Corporation of America"), ("3M", "3M"),
])
def test_strip_suffixes(name, expected):
    sfx = {s.lower() for s in fresh.load_yaml("config/collect.yaml")["mention"]["strip_suffixes"]}
    assert C.strip_suffixes(name, sfx) == expected


@pytest.mark.parametrize("group,text,named", [
    ("AAPL", "APPLE unveils new chip", True),                     # case-insensitive name
    ("AAPL", "Apple's quarter beats", True),                       # possessive
    ("AAPL", "AAPL slides premarket", True),                       # ticker, as written
    ("AAPL", "aapl slides premarket", False),                      # tickers are case-sensitive (D73)
    ("AAPL", "Aapl slides premarket", False),
    ("AAPL", "$AAPL and NVDA's rally", True),                      # cashtag and possessive are whole words
    ("AAPL", "AAPLX fund adds shares", False),                     # whole words only
    ("AAPL", "Pineapple prices jump", False),                      # whole words only
    ("AAPL", "iPhone maker sees strong demand", False),            # not named
    ("GOOG+GOOGL", "Google wins cloud deal", True),                # alias
    ("GOOG+GOOGL", "Alphabet reshuffles bets", True),              # name, suffix and class stripped
    ("GOOG+GOOGL", "GOOGL hits record", True),                     # either dual-class ticker
    ("GOOG+GOOGL", "Waymo expands to new city", False),
    ("FOX+FOXA", "Fox Corp beats estimates", True),
    ("NWS+NWSA", "News roundup: markets fall", False),             # "News Corp" is never stripped to "News"
    ("NWS+NWSA", "News Corp explores sale of unit", True),
    ("MCD", "McDonald’s raises prices", True),               # curly apostrophe
    ("MCD", "McDonalds raises prices", True),                      # apostrophe dropped
    ("KO", "Coca Cola hikes dividend", True),                      # hyphen vs space
    ("EL", "Estee Lauder names CEO", True),                        # accent dropped
    ("JBHT", "JB Hunt misses on volumes", True),                   # dots
    ("PG", "Procter and Gamble raises outlook", True),             # & vs and
    ("PG", "P&G raises outlook", True),                            # alias with &
    ("BRK.B", "BRK.B tops $500", True),                            # dotted ticker in its exact form
    ("BRK.B", "BRK-B tops $500", False),                           # ... and only that form (D73)
    ("BRK.B", "BRKB tops $500", False),
    ("BRK.B", "brk.b tops $500", False),
    ("BRK.B", "Berkshire tops $500", True),                        # alias
    ("BF.B", "BF.B slips after results", True),                    # dotted: 4 characters, counts
    ("FOX+FOXA", "FOXA climbs on ad sales", True),                 # FOX is a common word, FOXA still counts
    ("META", "Facebook parent faces probe", True),
    ("HON", "Honeywell splits off unit", True),
    ("DHI", "D.R. Horton orders slow", True),
    # Short tickers never count (D73): only the name or an alias names the company
    ("T", "T shares fall after outage", False),
    ("T", "AT&T raises dividend", True),
    ("T", "at&t raises dividend", True),                           # names stay case-insensitive
    ("V", "V beats on cross-border volumes", False),
    ("V", "VISA beats on cross-border volumes", True),
    ("ON", "Rates weigh on chip stocks", False),
    ("ON", "ON shares jump after guidance", False),
    ("ON", "onsemi shares jump", True),
    ("A", "A deal for a lab", False),
    ("A", "Agilent lifts outlook", True),
    ("GM", "GM recalls trucks", True),                             # alias (D74)
    ("WM", "WM tops estimates", True),                             # alias (D74)
    ("GE", "GE raises engine outlook", True),                      # alias (D74)
    ("SO", "SO cuts outlook", False),
    ("SO", "Southern Co. raises dividend", True),                  # alias (D74)
    ("SO", "Southern Company files rate case", True),              # full name: SO is never suffix-stripped
    ("SO", "Southern California wildfire spreads", False),         # "Southern" alone no longer counts
    # Common-word tickers never count either
    ("NOW", "NOW raises subscription guidance", False),
    ("NOW", "ServiceNow raises subscription guidance", True),
    ("ALL", "ALL insurers face storm losses", False),
    ("ALL", "Allstate faces storm losses", True),
    ("ICE", "ICE expands operations in Texas", False),
    ("ICE", "Intercontinental Exchange volumes rise", True),
    ("AMP", "Ameriprise beats estimates", True),                   # alias (D74)
    ("KEY", "KeyBank to cut branches", True),                      # alias (D74)
])
def test_news_prescreen_names(mentions, group, text, named):
    assert (mentions.news_reason(REAL[group], text) is None) is named


def test_which_tickers_count(mentions):
    """D73: a ticker counts only if it has 3+ characters and is not a listed common word."""
    assert [t for t in ("AAPL", "MSFT", "BRK.B", "BF.B", "UNH", "FOXA", "GOOGL") if mentions.ticker_counts(t)] \
        == ["AAPL", "MSFT", "BRK.B", "BF.B", "UNH", "FOXA", "GOOGL"]
    assert not any(mentions.ticker_counts(t) for t in ("A", "T", "V", "GM", "GE", "IT", "ON", "SO", "BE"))
    assert not any(mentions.ticker_counts(t) for t in ("ALL", "NOW", "ICE", "KEY", "LOW", "FOX", "WELL"))
    assert mentions.ticker_needles(REAL["FOX+FOXA"]) == {"FOXA"}
    assert mentions.ticker_needles(REAL["T"]) == set() and mentions.ticker_needles(REAL["NOW"]) == set()
    # Every company whose tickers all fail still has a name or alias to match.
    for c in REAL.values():
        assert mentions.ticker_needles(c) or mentions.names(c), c.group


def test_common_word_list_is_case_insensitive_and_old_switch_is_refused():
    cfg = fresh.load_yaml("config/collect.yaml")["mention"]
    m = C.Mentions({**cfg, "ticker_common_words": ["aapl"]})
    assert not m.ticker_counts("AAPL")
    assert m.news_reason(REAL["AAPL"], "AAPL slides") == "company_not_named"
    assert m.news_reason(REAL["AAPL"], "Apple slides") is None
    with pytest.raises(ValueError, match="D73"):
        C.Mentions({**cfg, "ticker_case_sensitive": True})
    with pytest.raises(ValueError, match="quote"):
        C.Mentions({**cfg, "ticker_common_words": ["NOW", True]})   # what YAML makes of a bare ON


def test_x_prescreen_unchanged_by_ticker_rule(mentions):
    """The X pre-screen accepts the company's cashtag, even for short or common-word tickers."""
    assert mentions.x_reason(REAL["T"], "Loading up on $T before earnings, dividend looks safe", ["T"]) is None
    assert mentions.x_reason(REAL["NOW"], "$now looks cheap after the selloff today honestly", ["NOW"]) is None
    assert mentions.x_reason(REAL["T"], "T is cheap after the selloff today honestly", ["T"]) == "company_not_named"


def test_x_prescreen_drops_links_and_unnamed_posts(mentions):
    xcfg = fresh.load_yaml("config/collect.yaml")["x"]
    xs = C.XSource(xcfg, None, FAKE_BEARER, 15, 4000, mentions)
    aapl = REAL["AAPL"]

    def cand(text):
        return C.Candidate("AAPL", text, dt.datetime(2026, 10, 1, tzinfo=UTC), "X", "u", "1")

    assert xs.screen(aapl, cand("$aapl looking strong into the close today")) is None      # cashtag, any case
    assert xs.screen(aapl, cand("Apple is quietly winning the services war")) is None      # name, no cashtag
    assert xs.screen(aapl, cand("$AAPL breakout confirmed see chart https://t.co/abc")) == "contains_url"
    assert xs.screen(aapl, cand("$AAPL breakout confirmed see www.example.com now")) == "contains_url"
    assert xs.screen(aapl, cand("$MSFT is the better buy this year honestly")) == "company_not_named"
    assert xs.screen(aapl, cand("$AAPL to the moon")) == "too_few_words"
    assert xs.screen(aapl, cand("$AAPL $MSFT $NVDA $AMZN all ripping today")) == "too_many_cashtags"


def test_prescreen_needs_a_matcher(cfg_v2):
    with pytest.raises(ValueError):
        C.NewsSource(cfg_v2["news"], None, FAKE_FINNHUB)
    with pytest.raises(ValueError):
        C.XSource(cfg_v2["x"], None, FAKE_BEARER, 1, 10)


class MockApisV2(MockApis):
    """Like MockApis, but only some news items name their company and some posts carry links."""

    def __call__(self, request):
        resp = super().__call__(request)
        if resp.status_code != 200:
            return resp
        body = resp.json()
        if request.url.path.endswith("/company-news"):
            sym = request.url.params["symbol"]
            for k, item in enumerate(body):
                if item["headline"] and k == 1:
                    item["headline"] = f"{sym} " + item["headline"]          # only item 1 names the company
        else:
            # Synthetic tickers like T00 aren't valid cashtags (X cashtags are letters), so the
            # link-free posts name the company instead ("Synthetic 0", "Dual").
            tag = re.findall(r"\$([A-Z0-9.]+)", request.url.params["query"])[0]
            name = f"Synthetic {int(tag[1:])}" if tag[1:].isdigit() else "Dual"
            for k, post in enumerate(body["data"]):
                post["text"] += " https://t.co/x" if k % 2 == 0 else f" says {name}"
        return httpx.Response(200, json=body)


def test_collect_v2_keeps_only_prescreened_rows_and_draws_on(cfg_v2, companies, tmp_path, mentions):
    api = MockApisV2()
    plan, rows, log, xs, _ = run(cfg_v2, companies, api, tmp_path / "raw")
    assert len(rows) == 30
    m = C.Mentions(cfg_v2["mention"])
    by_group = {t: c for c in companies for t in c.tickers}
    for r in rows:
        if r["source_type"] == "news":
            assert m.news_reason(by_group[r["ticker"]], r["headline"]) is None
        else:
            assert not C.URL_RE.search(r["headline"])
    weeks = [e for e in log if e["event"] == "week"]
    assert all(e["dropped"].get("company_not_named") for e in weeks if e["source"] == "news")
    assert all(e["dropped"].get("contains_url") for e in weeks if e["source"] == "x")


def test_collect_v2_draws_the_next_company_when_none_pass(cfg_v2, companies, tmp_path):
    class Some(MockApisV2):
        def __call__(self, request):                     # only even-numbered companies name themselves
            resp = super().__call__(request)
            sym = request.url.params.get("symbol", "")
            if request.url.path.endswith("/company-news") and sym[-1:].isdigit() and int(sym[-1]) % 2:
                body = [dict(i, headline=i["headline"].replace(f"{sym} ", "")) for i in resp.json()]
                return httpx.Response(200, json=body)
            return resp

    plan, rows, log, _, _ = run(cfg_v2, companies, Some(), tmp_path / "raw")
    news = [r for r in rows if r["source_type"] == "news"]
    assert len(news) == 21
    assert all(not (r["ticker"][-1:].isdigit() and int(r["ticker"][-1]) % 2) for r in news)
    assert any(e["dropped"].get("company_had_no_usable_item") for e in log if e.get("source") == "news")


def test_archive_moves_v1_files_once_with_checked_hashes(tmp_path):
    cfg = isolate({}, tmp_path)
    (tmp_path / "private").mkdir()
    (tmp_path / "collected.csv").write_text("id,headline\n1,synthetic\n", encoding="utf-8")
    (tmp_path / "private" / "labels.csv").write_text("id,label\n1,Positive\n", encoding="utf-8")
    want = {p.name: fresh.sha256_file(p) for p in (tmp_path / "collected.csv", tmp_path / "private" / "labels.csv")}
    _, manifest, pending = C.archive_status(cfg, tmp_path)
    assert manifest is None and {p.name for p in pending} == set(want)
    manifest = C.archive_v1(cfg, tmp_path, out=lambda *a: None)
    adir = tmp_path / "private" / "v1"
    assert {v["archived_as"]: v["sha256"] for v in manifest["files"].values()} == want
    assert {p.name: fresh.sha256_file(p) for p in adir.glob("*.csv")} == want      # copies untouched
    assert not (tmp_path / "collected.csv").exists() and not (tmp_path / "private" / "labels.csv").exists()
    # Second call: archive already done, new files at the old paths are v2's and are left alone.
    (tmp_path / "collected.csv").write_text("v2\n", encoding="utf-8")
    assert C.archive_v1(cfg, tmp_path, out=lambda *a: None) == manifest
    assert (tmp_path / "collected.csv").read_text(encoding="utf-8") == "v2\n"
    assert {p.name: fresh.sha256_file(p) for p in adir.glob("*.csv")} == want


def test_archive_refuses_to_overwrite_an_unrecorded_copy(tmp_path):
    cfg = isolate({}, tmp_path)
    (tmp_path / "private" / "v1").mkdir(parents=True)
    (tmp_path / "private" / "labels.csv").write_text("new\n", encoding="utf-8")
    (tmp_path / "private" / "v1" / "labels.csv").write_text("old\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no MANIFEST"):
        C.archive_v1(cfg, tmp_path, out=lambda *a: None)
    assert (tmp_path / "private" / "labels.csv").read_text(encoding="utf-8") == "new\n"


def test_carry_over_needs_exact_text_and_the_same_company():
    group_of = C.group_lookup(list(REAL.values()))
    old = [
        {"id": "1", "ticker": "AAPL", "headline": "Synthetic Apple text one", "label": "Positive", "tags": "analyst",
         "notes": "", "labeller": "AS"},
        {"id": "2", "ticker": "GOOG", "headline": "Synthetic Google text", "label": "Negative", "tags": "",
         "notes": "added row: same text as id 9; odd", "labeller": "AS"},
        {"id": "3", "ticker": "MSFT", "headline": "Synthetic shared text", "label": "Neutral", "tags": "",
         "notes": "", "labeller": "AS"},
        {"id": "4", "ticker": "NVDA", "headline": "Synthetic unlabelled text", "label": "", "tags": "",
         "notes": "", "labeller": ""},
        {"id": "5", "ticker": "TSLA", "headline": "Synthetic excluded text", "label": "Excluded", "tags": "",
         "notes": "names no company", "labeller": "AS"},
    ]
    new = [{"id": str(i), "ticker": t, "headline": h, "label": "", "tags": "", "notes": "", "labeller": ""}
           for i, (t, h) in enumerate([
               ("AAPL", "Synthetic Apple text one"),        # exact match, same ticker
               ("GOOGL", "Synthetic Google text"),          # same company group, other class
               ("AMZN", "Synthetic shared text"),           # same text, another company: not carried
               ("NVDA", "Synthetic unlabelled text"),       # never labelled
               ("AAPL", "Synthetic Apple text one."),       # not exact
               ("TSLA", "Synthetic excluded text"),         # Excluded is a label too
           ], start=1)]
    stats = C.carry_over(new, old, group_of)
    assert [r["carried_over"] for r in new] == ["true", "true", "", "", "", "true"]
    assert (new[0]["label"], new[0]["tags"], new[0]["labeller"]) == ("Positive", "analyst", "AS")
    assert new[1]["label"] == "Negative" and "added row: same text as id" not in new[1]["notes"]
    assert new[1]["notes"] == "v1 added row (same text as v1 id 9); odd"
    assert (new[5]["label"], new[5]["notes"]) == ("Excluded", "names no company")
    assert all(r["label"] == "" for r in new[2:5])
    assert stats["carried_over"] == 3 and stats["text_match_other_company"] == 1


def test_cache_estimate_rescreens_cached_responses_without_network(cfg, cfg_v2, companies, tmp_path):
    run(cfg, companies, MockApisV2(), tmp_path / "raw")                     # v1 rules fill the cache
    plan = C.make_plan(cfg_v2, 1234, dt.date(2026, 9, 20))
    http = C.Http(None, tmp_path / "raw")                                   # no client: any request would fail
    m = C.Mentions(cfg_v2["mention"])
    est = C.cache_estimate(plan, companies, http, C.NewsSource(cfg_v2["news"], http, "", m),
                           C.XSource(cfg_v2["x"], http, "", len(plan.weeks), 4000, m))
    assert est["news_company_weeks"] > 0 and est["news_company_weeks_passing"] == est["news_company_weeks"]
    assert est["x_pages"] > 0 and est["x_posts"] == 10 * est["x_pages"]
    assert est["x_pages_passing"] == est["x_pages"]                         # odd posts carry no link
    assert sum(http.calls.values()) == 0


def test_cli_v2_dry_run_estimates_from_cache_and_counts_v1_labels(tmp_path, cfg, cfg_v2, companies, monkeypatch,
                                                                     capsys):
    plan = C.make_plan(cfg, fresh.seeds()["collect_sample_v2"], dt.date(2026, 9, 20))
    http = C.Http(httpx.Client(transport=httpx.MockTransport(MockApisV2())), tmp_path / "raw", sleep=lambda s: None)
    C.collect(cfg, plan, companies, {"news": C.NewsSource(cfg["news"], http, FAKE_FINNHUB),
                                     "x": C.XSource(cfg["x"], http, FAKE_BEARER, 3, 6000)},
              fresh.seeds()["collect_sample_v2"], lambda e: None, out=lambda *a: None)
    isolate(cfg_v2, tmp_path)
    cfg_v2["universe"] = str(tmp_path / "universe.csv")                   # the synthetic universe
    (tmp_path / "private").mkdir()
    fresh.write_rows(tmp_path / "private" / "labels.csv",
                     [{"id": "1", "headline": "synthetic", "label": "Neutral"}, {"id": "2", "headline": "s2"}],
                     fresh.COLUMNS)
    (tmp_path / "private" / "collect_log.jsonl").write_text(
        json.dumps({"event": "end", "x_post_reads_billed_this_run": 1200}) + "\n", encoding="utf-8")
    cp = tmp_path / "collect.yaml"
    import yaml
    cp.write_text(yaml.safe_dump(cfg_v2), encoding="utf-8")
    monkeypatch.setattr(C.httpx, "Client", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    assert C.main(["--dry-run", "--end", "2026-09-20", "--config", str(cp), "--env-file", str(tmp_path / "none")]) == 0
    out = capsys.readouterr().out
    assert "Config version 2, seed 'collect_sample_v2'" in out
    assert "X drop_urls=True, require_mention=True" in out
    assert "of pages have a post passing" in out and "of company-weeks have a headline passing" in out
    assert "Already billed in v1 (from its log): 1,200 reads = $6.00" in out
    assert "the real run will move 2 file(s)" in out and "2 rows, 1 labelled" in out
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before   # nothing written or moved


def test_cli_v2_real_run_archives_v1_and_carries_labels_over(tmp_path, cfg_v2, monkeypatch, capsys):
    """Full v2 run on mocks: first without v1 files to learn what the mock returns, then again
    in a fresh folder whose v1 labels contain one of those rows, labelled."""
    import yaml
    real_client = httpx.Client
    monkeypatch.setattr(C.httpx, "Client", lambda **k: real_client(transport=httpx.MockTransport(MockApisV2())))
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    env = tmp_path / "fake.env"
    env.write_text(f"FINNHUB_API_KEY={FAKE_FINNHUB}\nX_BEARER_TOKEN={FAKE_BEARER}\n", encoding="utf-8")
    cfg_v2["total_target"] = 20

    def setup(d):
        c = isolate(copy.deepcopy(cfg_v2), d)
        c["outputs"]["raw_cache"] = str(tmp_path / "raw")                 # shared cache, like v1 and v2
        p = d / "collect.yaml"
        d.mkdir(exist_ok=True)
        p.write_text(yaml.safe_dump(c), encoding="utf-8")
        return ["--end", "2026-09-13", "--config", str(p), "--env-file", str(env)]

    first = tmp_path / "first"
    assert C.main(setup(first)) == 0
    rows = fresh.read_rows(first / "collected.csv")
    assert len(rows) == 20 and all(r["carried_over"] == "" for r in rows)

    second = tmp_path / "second"
    args = setup(second)
    (second / "private").mkdir()
    v1_rows = [dict(rows[3], id="77", label="Negative", tags="mixed", notes="v1 note", labeller="AS"),
               dict(rows[5], id="78", ticker="ZZZZ", label="Positive", labeller="AS")]    # other company
    fresh.write_rows(second / "private" / "labels.csv", v1_rows, fresh.COLUMNS)
    fresh.write_rows(second / "collected.csv", v1_rows, fresh.COLUMNS)
    v1_hash = fresh.sha256_file(second / "private" / "labels.csv")
    assert C.main(args) == 0
    out = capsys.readouterr().out
    assert "Archived 2 v1 file(s)" in out and "Carried over 1 labels from v1" in out
    assert fresh.sha256_file(second / "private" / "v1" / "labels.csv") == v1_hash
    labels = fresh.read_rows(second / "private" / "labels.csv")
    assert [r["headline"] for r in labels] == [r["headline"] for r in rows]   # same draws: cache replayed
    carried = [r for r in labels if r["carried_over"] == "true"]
    assert len(carried) == 1 and carried[0]["headline"] == rows[3]["headline"]
    assert (carried[0]["label"], carried[0]["tags"], carried[0]["notes"]) == ("Negative", "mixed", "v1 note")
    assert all(r["label"] == "" for r in labels if r["carried_over"] != "true")
    collected = fresh.read_rows(second / "collected.csv")
    assert all(r["label"] == "" and r["carried_over"] == "" for r in collected)   # collector output stays unlabelled
    assert C.main(args) == 2                                     # the v2 labels file is never overwritten silently
