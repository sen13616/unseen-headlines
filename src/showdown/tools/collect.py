"""Headline collector for the fresh set.

Writes about 450 unlabelled rows to ``data/fresh/collected.csv`` (gitignored, because it
holds the text of posts on X): about 70% news headlines from Finnhub and 30% posts
on X, spread evenly over every ISO week from 2026-09-01 to the day before the run.

Rules (docs/DECISIONS.md D28-D33):

* Each week, companies are drawn in a seeded random order (``collect_sample`` seed),
  separately for news and for X. A company_group (e.g. GOOG+GOOGL) is one company.
  At most one row per company per week per source.
* Only mechanical rules apply. News: inside the week, non-empty headline.
  X: lang:en, no retweets or replies (server-side), at most 3 cashtags, at least 5 words,
  not mostly links. Exact and near-duplicate text is dropped across the whole set.
  Relevance is judged by the labeller (Labelling Guidelines rule 11), never here.
* X reads are counted the way X bills them (per post returned) against a hard budget.
  Each ISO week gets an equal share of it. Raw responses are cached under
  ``data/fresh/private/raw`` so a re-run never pays twice.
* The log (per week: companies drawn, rows kept, rows dropped and why) goes to a
  gitignored JSONL file. It never contains text, author data or keys.

Usage::

    uv run python -m showdown.tools.collect --dry-run   # no API calls, no spend
    uv run python -m showdown.tools.collect             # real run
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import html
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx
import numpy as np

from showdown import fresh

UTC = dt.timezone.utc
SNOWFLAKE_EPOCH_MS = 1288834974657          # X post IDs encode their creation time
SOURCE_CODE = {"news": 0, "x": 1}           # separates the RNG streams of the two sources

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
CASHTAG_RE = re.compile(r"(?<![\w$])\$[A-Za-z]{1,6}(?:\.[A-Za-z]{1,2})?(?![A-Za-z0-9])")


# ===================================================================== universe

@dataclass(frozen=True)
class Company:
    group: str
    tickers: tuple[str, ...]


def load_universe(path: Path) -> list[Company]:
    """One Company per company_group, tickers in file order, sorted by group name."""
    groups: dict[str, list[str]] = collections.OrderedDict()
    for row in fresh.read_rows(Path(path)):
        groups.setdefault(row["company_group"], []).append(row["ticker"])
    return [Company(g, tuple(t)) for g, t in sorted(groups.items())]


# ===================================================================== weeks and quotas

@dataclass(frozen=True)
class Week:
    key: str            # e.g. 2026-W36
    start: dt.date      # first day inside the window
    end: dt.date        # last day inside the window (inclusive)

    @property
    def n_days(self) -> int:
        return (self.end - self.start).days + 1


def iso_weeks(start: dt.date, end: dt.date) -> list[Week]:
    """Every ISO week (Monday-Sunday) touching [start, end], clipped to it."""
    if end < start:
        raise ValueError(f"window end {end} is before window start {start}")
    weeks = []
    monday = start - dt.timedelta(days=start.weekday())
    while monday <= end:
        y, w, _ = monday.isocalendar()
        weeks.append(Week(f"{y}-W{w:02d}", max(monday, start), min(monday + dt.timedelta(days=6), end)))
        monday += dt.timedelta(days=7)
    return weeks


def allocate(total: int, n: int, rng: np.random.Generator) -> list[int]:
    """Equal shares; the remainder goes to weeks chosen at random (seeded)."""
    base, rem = divmod(total, n)
    quotas = [base] * n
    for i in rng.choice(n, size=rem, replace=False):
        quotas[int(i)] += 1
    return quotas


def source_targets(total: int, news_share: float) -> dict[str, int]:
    news = round(total * news_share)
    return {"news": news, "x": total - news}


# ===================================================================== text rules

def normalise(text: str) -> str:
    t = URL_RE.sub(" ", text)
    t = CASHTAG_RE.sub(" ", t)
    t = re.sub(r"[^0-9a-z]+", " ", t.lower())
    return " ".join(t.split())


class Deduper:
    """Exact duplicate = same normalised text. Near duplicate = word-set Jaccard >= threshold."""

    def __init__(self, near_jaccard: float):
        self.near = near_jaccard
        self.exact: set[str] = set()
        self.wordsets: list[frozenset[str]] = []

    def reason(self, text: str) -> str | None:
        norm = normalise(text)
        if not norm:
            return "empty_after_normalising"
        if norm in self.exact:
            return "exact_duplicate"
        ws = frozenset(norm.split())
        for other in self.wordsets:
            union = len(ws | other)
            if union and len(ws & other) / union >= self.near:
                return "near_duplicate"
        return None

    def add(self, text: str) -> None:
        norm = normalise(text)
        self.exact.add(norm)
        self.wordsets.append(frozenset(norm.split()))


def spam_reason(text: str, max_cashtags: int, min_words: int, max_link_fraction: float) -> str | None:
    """Mechanical spam filters for posts on X (D31). Returns the drop reason or None."""
    if len(CASHTAG_RE.findall(text)) > max_cashtags:
        return "too_many_cashtags"
    tokens = text.split()
    words = [t for t in tokens if not URL_RE.match(t)]
    if len(words) < min_words:
        return "too_few_words"
    chars = sum(len(t) for t in tokens)
    link_chars = sum(len(m) for m in URL_RE.findall(text))
    if chars and link_chars / chars > max_link_fraction:
        return "mostly_links"
    return None


def snowflake_time(post_id: str) -> dt.datetime:
    ms = (int(post_id) >> 22) + SNOWFLAKE_EPOCH_MS
    return dt.datetime.fromtimestamp(ms / 1000, tz=UTC)


def iso_z(t: dt.datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def day_start(d: dt.date) -> dt.datetime:
    return dt.datetime(d.year, d.month, d.day, tzinfo=UTC)


# ===================================================================== HTTP

class ApiError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


class Http:
    """GET with a disk cache, a minimum interval between calls, and backoff on 429/5xx.

    Secrets are only ever in request headers, so URLs and errors never contain them.
    """

    def __init__(self, client: httpx.Client, cache_dir: Path | None, *,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.client = client
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.sleep = sleep
        self.clock = clock
        self._last: dict[str, float] = {}
        self.calls = collections.Counter()      # network calls per source (not cache hits)

    def _cache_path(self, source: str, url: str, params: dict) -> Path | None:
        if not self.cache_dir:
            return None
        key = hashlib.sha256(json.dumps([url, sorted(params.items())]).encode()).hexdigest()[:32]
        return self.cache_dir / source / f"{key}.json"

    def get_json(self, source: str, url: str, params: dict, headers: dict, *,
                 min_interval: float, max_retries: int,
                 sanitise: Callable[[object], object] = lambda x: x) -> tuple[object, bool]:
        cp = self._cache_path(source, url, params)
        if cp and cp.exists():
            return json.loads(cp.read_text(encoding="utf-8")), True
        for attempt in range(max_retries + 1):
            wait = min_interval - (self.clock() - self._last.get(source, -1e9))
            if wait > 0:
                self.sleep(wait)
            self._last[source] = self.clock()
            self.calls[source] += 1
            try:
                resp = self.client.get(url, params=params, headers=headers)
            except httpx.TransportError as e:
                if attempt == max_retries:
                    raise ApiError(f"{source}: network error after {attempt + 1} tries ({type(e).__name__})") from None
                self.sleep(min(60.0, 2.0 ** attempt))
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == max_retries:
                    raise ApiError(f"{source}: HTTP {resp.status_code} after {attempt + 1} tries", resp.status_code)
                retry_after = resp.headers.get("retry-after")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 2.0 ** (attempt + 1)
                self.sleep(min(900.0, delay))
                continue
            if resp.status_code != 200:
                raise ApiError(f"{source}: HTTP {resp.status_code} for {httpx.URL(url).path}: {_safe_detail(resp)}",
                               resp.status_code)
            data = sanitise(resp.json())
            if cp:
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_text(json.dumps(data), encoding="utf-8")
            return data, False
        raise AssertionError("unreachable")


def _safe_detail(resp: httpx.Response) -> str:
    """Short error detail from the body. Never echoes request headers."""
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:200]
    if isinstance(body, dict):
        for k in ("detail", "title", "error", "message"):
            if body.get(k):
                return str(body[k])[:200]
        if body.get("errors"):
            return str(body["errors"])[:200]
    return str(body)[:200]


# ===================================================================== sources

@dataclass
class Candidate:
    ticker: str
    text: str
    published_at: dt.datetime
    source: str
    url: str
    post_id: str = ""


@dataclass
class Fetch:
    candidates: list[Candidate] = field(default_factory=list)
    dropped: collections.Counter = field(default_factory=collections.Counter)
    reads: int = 0
    stop: str | None = None        # "budget" when the X budget forbids another request


class NewsSource:
    name = "news"

    def __init__(self, cfg: dict, http: Http, api_key: str):
        self.cfg, self.http, self.key = cfg, http, api_key

    def fetch(self, company: Company, week: Week, rng: np.random.Generator) -> Fetch:
        out, seen = Fetch(), set()
        lo, hi = day_start(week.start), day_start(week.end) + dt.timedelta(days=1)
        for ticker in company.tickers:
            try:
                data, _ = self.http.get_json(
                    "finnhub", self.cfg["base_url"] + self.cfg["path"],
                    {"symbol": ticker, "from": week.start.isoformat(), "to": week.end.isoformat()},
                    {self.cfg["auth_header"]: self.key},
                    min_interval=self.cfg["min_interval_s"], max_retries=self.cfg["max_retries"])
            except ApiError as e:
                if e.status in (400, 404, 422):          # this symbol only; 401/403 abort the run
                    out.dropped[f"symbol_rejected_{e.status}"] += 1
                    continue
                raise
            if not isinstance(data, list):
                raise ApiError(f"finnhub: unexpected response type {type(data).__name__} for {ticker}")
            for item in data:
                ident = item.get("id") or item.get("url")
                if ident in seen:
                    continue
                seen.add(ident)
                headline = str(item.get("headline") or "")      # exact text, not edited
                ts = item.get("datetime")
                if not headline.strip():
                    out.dropped["empty_headline"] += 1
                    continue
                if not isinstance(ts, (int, float)) or ts <= 0:
                    out.dropped["no_timestamp"] += 1
                    continue
                t = dt.datetime.fromtimestamp(ts / 1000 if ts > 1e11 else ts, tz=UTC)
                if not (lo <= t < hi):
                    out.dropped["outside_week"] += 1
                    continue
                out.candidates.append(Candidate(ticker, headline, t, str(item.get("source") or ""),
                                                str(item.get("url") or "")))
        return out


def _sanitise_x(body: object) -> object:
    """Keep only what we use. Drops anything about authors, should it ever appear."""
    if not isinstance(body, dict):
        return body
    keep = {"id", "text", "created_at"}
    data = [{k: v for k, v in p.items() if k in keep} for p in body.get("data") or []]
    meta = {k: v for k, v in (body.get("meta") or {}).items() if k in {"result_count", "next_token"}}
    return {"data": data, "meta": meta}


class XSource:
    name = "x"

    def __init__(self, cfg: dict, http: Http, bearer: str, n_weeks: int, max_post_reads: int):
        self.cfg, self.http, self.bearer = cfg, http, bearer
        self.max_reads = max_post_reads
        self.week_cap = max_post_reads // n_weeks
        self.reads_total = 0                 # every post returned, cached or not (all were billed once)
        self.reads_billed_this_run = 0       # posts returned by network calls in this run
        self.week_reads: collections.Counter = collections.Counter()
        self.sf = cfg["spam_filters"]

    def cashtags(self, company: Company) -> list[str]:
        tags = []
        for t in company.tickers:
            tags += self.cfg.get("cashtag_overrides", {}).get(t, [t])
        return tags

    def query(self, company: Company) -> str:
        tags = [f"${t}" for t in self.cashtags(company)]
        core = tags[0] if len(tags) == 1 else "(" + " OR ".join(tags) + ")"
        return f"{core} {self.cfg['query_suffix']}"

    def cannot_request(self, week: Week) -> str | None:
        """'budget' when the total X budget can't cover another page, 'week_budget' when this
        week's equal share can't. Checked the same way for cached replays, so runs are repeatable."""
        n = self.cfg["max_results"]
        if self.reads_total + n > self.max_reads:
            return "budget"
        if self.week_reads[week.key] + n > self.week_cap:
            return "week_budget"
        return None

    def fetch(self, company: Company, week: Week, rng: np.random.Generator) -> Fetch:
        out = Fetch()
        day = week.start + dt.timedelta(days=int(rng.integers(week.n_days)))
        params = {"query": self.query(company), "start_time": iso_z(day_start(day)),
                  "end_time": iso_z(day_start(day) + dt.timedelta(days=1)),
                  "max_results": self.cfg["max_results"]}
        for _ in range(self.cfg["max_pages_per_company_week"]):
            why = self.cannot_request(week)
            if why:
                out.stop = why
                break
            try:
                body, cached = self.http.get_json(
                    "x", self.cfg["base_url"] + self.cfg["path"], params,
                    {"Authorization": f"Bearer {self.bearer}"},
                    min_interval=self.cfg["min_interval_s"], max_retries=self.cfg["max_retries"],
                    sanitise=_sanitise_x)
            except ApiError as e:
                if e.status == 400:                      # e.g. a cashtag X won't parse: skip this company
                    out.dropped["query_rejected_400"] += 1
                    break
                raise
            posts = body.get("data") or []
            n = int((body.get("meta") or {}).get("result_count", len(posts)))
            out.reads += n
            self.reads_total += n
            self.week_reads[week.key] += n
            if not cached:
                self.reads_billed_this_run += n
            for p in posts:
                text = html.unescape(p["text"])          # X escapes &, < and > in post text
                out.candidates.append(Candidate(
                    self.ticker_for(company, text), text,
                    snowflake_time(p["id"]), fresh.X_SOURCE, fresh.x_url(p["id"]), p["id"]))
            token = (body.get("meta") or {}).get("next_token")
            if not token:
                break
            params = {**params, "next_token": token}
        return out

    def ticker_for(self, company: Company, text: str) -> str:
        found = {m[1:].upper() for m in CASHTAG_RE.findall(text)}
        for t in company.tickers:
            if any(c.upper() in found for c in self.cfg.get("cashtag_overrides", {}).get(t, [t])):
                return t
        return company.tickers[0]

    def screen(self, c: Candidate) -> str | None:
        return spam_reason(c.text, self.sf["max_cashtags"], self.sf["min_words"], self.sf["max_link_fraction"])


# ===================================================================== collection

@dataclass
class Plan:
    window_start: dt.date
    window_end: dt.date
    weeks: list[Week]
    targets: dict[str, int]
    quotas: dict[str, list[int]]


def make_plan(cfg: dict, seed: int, window_end: dt.date) -> Plan:
    start = dt.date.fromisoformat(cfg["window_start"])
    weeks = iso_weeks(start, window_end)
    targets = source_targets(cfg["total_target"], cfg["news_share"])
    quotas = {src: allocate(targets[src], len(weeks), np.random.default_rng([seed, 99, SOURCE_CODE[src]]))
              for src in ("news", "x")}
    return Plan(start, window_end, weeks, targets, quotas)


def collect(cfg: dict, plan: Plan, companies: list[Company], sources: dict, seed: int,
            log: Callable[[dict], None], out=print) -> list[dict]:
    """Run both sources over every week. Returns the rows (fresh-set schema, unlabelled)."""
    dedup = Deduper(cfg["dedup"]["near_jaccard"])
    k = cfg["per_company_week"]
    kept_rows: list[tuple[str, Candidate]] = []
    for src in ("news", "x"):
        source = sources[src]
        out_of_budget = False
        for wi, week in enumerate(plan.weeks):
            quota = plan.quotas[src][wi]
            draw_rng = np.random.default_rng([seed, wi, SOURCE_CODE[src], 0])
            pick_rng = np.random.default_rng([seed, wi, SOURCE_CODE[src], 1])
            fetch_rng = np.random.default_rng([seed, wi, SOURCE_CODE[src], 2])
            drawn, kept, dropped, reads, stopped = [], 0, collections.Counter(), 0, None
            for ci in draw_rng.permutation(len(companies)):
                if kept >= quota or out_of_budget:
                    break
                company = companies[int(ci)]
                f = source.fetch(company, week, fetch_rng)
                reads += f.reads
                dropped.update(f.dropped)
                if f.stop:                      # no request was made for this company
                    stopped = f.stop
                    out_of_budget = f.stop == "budget"
                    break
                drawn.append(company.group)
                passing = []
                for c in f.candidates:
                    why = source.screen(c) if hasattr(source, "screen") else None
                    why = why or dedup.reason(c.text)
                    if why:
                        dropped[why] += 1
                    else:
                        passing.append(c)
                if not passing:
                    dropped["company_had_no_usable_item"] += 1
                    continue
                taken = 0
                for j in pick_rng.permutation(len(passing)):
                    c = passing[int(j)]
                    if taken >= k or kept >= quota:
                        dropped["not_picked"] += 1
                        continue
                    why = dedup.reason(c.text)          # re-check against rows picked just now
                    if why:
                        dropped[why] += 1
                        continue
                    dedup.add(c.text)
                    kept_rows.append((src, c))
                    taken += 1
                    kept += 1
            log({"event": "week", "source": src, "week": week.key, "start": week.start.isoformat(),
                 "end": week.end.isoformat(), "quota": quota, "kept": kept,
                 "shortfall": max(0, quota - kept), "companies_drawn": drawn,
                 "dropped": dict(sorted(dropped.items())), "x_post_reads": reads if src == "x" else None,
                 "stopped": stopped})
            out(f"  {src:4s} {week.key} ({week.start}..{week.end}): kept {kept}/{quota}, "
                f"drew {len(drawn)} companies" + (f", {reads} X reads" if src == "x" else "")
                + (f"  [stopped: {stopped}]" if stopped else ""))
    rows = []
    for src, c in sorted(kept_rows, key=lambda sc: (sc[1].published_at, sc[0], sc[1].ticker)):
        rows.append({
            "date": c.published_at.date().isoformat(), "published_at": iso_z(c.published_at),
            "source": c.source, "source_type": "news" if src == "news" else "social",
            "ticker": c.ticker, "headline": c.text, "url": c.url, "post_id": c.post_id,
            "label": "", "tags": "", "notes": "", "labeller": ""})
    for i, r in enumerate(rows, start=1):
        r["id"] = str(i)
    return rows


# ===================================================================== CLI

def dry_run_report(cfg: dict, plan: Plan, companies: list[Company], max_reads: int, env: dict, out=print) -> None:
    x = cfg["x"]
    price = x["price_per_post_read_usd"]
    best = plan.targets["x"] * x["max_results"]
    tickers_per_company = sum(len(c.tickers) for c in companies) / len(companies)
    out("DRY RUN: no API calls, nothing written.")
    out(f"Window: {plan.window_start} .. {plan.window_end} (UTC), {len(plan.weeks)} ISO weeks")
    out(f"Universe: {len(companies)} companies ({sum(len(c.tickers) for c in companies)} tickers)")
    out(f"Targets: {plan.targets['news']} news + {plan.targets['x']} X = {sum(plan.targets.values())} rows")
    out("Week        days  news  x")
    for w, n, q in zip(plan.weeks, plan.quotas["news"], plan.quotas["x"]):
        out(f"{w.key}  {w.n_days:>4}  {n:>4}  {q:>2}")
    out(f"Finnhub: at least {round(plan.targets['news'] * tickers_per_company)} calls "
        f"(one per ticker per company drawn; more when a company has no usable headline). No per-call charge on your plan.")
    out(f"X: page size {x['max_results']}, one page per company draw, {x['min_interval_s']} s between requests.")
    out(f"X reads, best case (every draw keeps a post): {best:,} reads = ${best * price:,.2f}")
    out(f"X reads, hard cap: {max_reads:,} reads = ${max_reads * price:,.2f} "
        f"(at most {max_reads // len(plan.weeks):,} per week)")
    out("Expect somewhere between the two: draws with no usable post still cost their reads.")
    out("Billing counts each post once per UTC day even if returned twice, so actual spend can be lower.")
    for k in (cfg["news"]["key_env"], x["key_env"]):
        out(f"{k}: {'set' if env.get(k) else 'MISSING'}")


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(fresh.ROOT))
    except ValueError:
        return str(p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m showdown.tools.collect", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="plan and estimate X reads and cost; no API calls")
    ap.add_argument("--end", help="last day of the window, YYYY-MM-DD (default: yesterday, UTC)")
    ap.add_argument("--max-post-reads", type=int, help="override the X budget in config/collect.yaml")
    ap.add_argument("--force", action="store_true", help="overwrite an existing collected.csv")
    ap.add_argument("--config", default="config/collect.yaml")
    ap.add_argument("--env-file", default=str(fresh.ROOT / ".env"))
    args = ap.parse_args(argv)

    cfg = fresh.load_yaml(args.config)
    seed = fresh.seeds()["collect_sample"]
    end = dt.date.fromisoformat(args.end) if args.end else dt.datetime.now(UTC).date() - dt.timedelta(days=1)
    plan = make_plan(cfg, seed, end)
    companies = load_universe(fresh.ROOT / cfg["universe"])
    max_reads = args.max_post_reads if args.max_post_reads is not None else cfg["x"]["max_post_reads"]

    from dotenv import dotenv_values
    env = {**dotenv_values(args.env_file), **os.environ} if Path(args.env_file).exists() else dict(os.environ)

    if args.dry_run:
        dry_run_report(cfg, plan, companies, max_reads, env)
        return 0

    out_path = fresh.ROOT / cfg["outputs"]["collected"]
    if out_path.exists() and not args.force:
        print(f"{_rel(out_path)} already exists. Use --force to overwrite.", file=sys.stderr)
        return 2
    keys = {k: env.get(k) for k in (cfg["news"]["key_env"], cfg["x"]["key_env"])}
    missing = [k for k, v in keys.items() if not v]
    if missing:
        print(f"Missing in .env: {', '.join(missing)}", file=sys.stderr)
        return 2

    log_path = fresh.ROOT / cfg["outputs"]["log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = dt.datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    def log(rec: dict) -> None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"run": run_id, **rec}) + "\n")

    with httpx.Client(timeout=30.0) as client:
        http = Http(client, fresh.ROOT / cfg["outputs"]["raw_cache"])
        xs = XSource(cfg["x"], http, keys[cfg["x"]["key_env"]], len(plan.weeks), max_reads)
        sources = {"news": NewsSource(cfg["news"], http, keys[cfg["news"]["key_env"]]), "x": xs}
        log({"event": "start", "window": [plan.window_start.isoformat(), plan.window_end.isoformat()],
             "targets": plan.targets, "max_post_reads": max_reads, "seed": seed})
        print(f"Collecting {plan.window_start}..{plan.window_end}, {len(plan.weeks)} weeks")
        try:
            rows = collect(cfg, plan, companies, sources, seed, log)
        finally:
            cost = xs.reads_billed_this_run * cfg["x"]["price_per_post_read_usd"]
            summary = {"event": "end", "x_post_reads_total": xs.reads_total,
                       "x_post_reads_billed_this_run": xs.reads_billed_this_run,
                       "x_cost_this_run_usd_estimate": round(cost, 4),
                       "network_calls": dict(http.calls)}
            log(summary)
            print(f"X post reads: {xs.reads_billed_this_run:,} billed this run "
                  f"({xs.reads_total:,} including cached replays), budget {max_reads:,}")
            print(f"Estimated X cost this run: ${cost:,.2f} at ${cfg['x']['price_per_post_read_usd']}/read "
                  f"(upper bound; X counts a post once per UTC day)")

    fresh.write_rows(out_path, rows, fresh.COLUMNS)
    n = collections.Counter(r["source_type"] for r in rows)
    print(f"Wrote {len(rows)} rows ({n['news']} news, {n['social']} X) to "
          f"{_rel(out_path)}. Log: {_rel(log_path)}")
    short = sum(plan.targets.values()) - len(rows)
    if short > 0:
        print(f"Short of target by {short}; see the log's per-week shortfall.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
