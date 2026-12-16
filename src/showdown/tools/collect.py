"""Headline collector for the fresh set.

Writes unlabelled rows to ``data/fresh/collected.csv`` (gitignored, because it holds the
text of posts on X): 70% news headlines from Finnhub and 30% posts on X, spread evenly
over every ISO week of the window. The settings live in ``config/collect.yaml``; the
current one is re-collection v2 (480 rows, 2026-09-01 to 2026-12-09, 15 weeks).

Rules (docs/DECISIONS.md D28-D33; v2 additions D65-D71):

* Each week, companies are drawn in a seeded random order (the seed named in the config),
  separately for news and for X. A company_group (e.g. GOOG+GOOGL) is one company.
  At most one row per company per week per source. When a drawn company has nothing
  usable that week, the next company is drawn.
* Only mechanical rules apply. News: inside the week, non-empty headline, and (v2) the
  headline names the company: a ticker, a name with legal suffixes stripped, or an alias.
  X: lang:en, no retweets or replies (server-side), at most 3 cashtags, at least 5 words,
  and (v2) no URL and the company's cashtag or name. Exact and near-duplicate text is
  dropped across the whole set. Everything else is the labeller's call (Guidelines rule 11).
* X reads are counted the way X bills them (per post returned) against a hard budget.
  Each ISO week gets an equal share of it. Raw responses are cached under
  ``data/fresh/private/raw`` so a re-run, or any request repeated exactly, never pays twice.
* v2 only: the first real run moves v1's private files into ``data/fresh/private/v1/``
  (copied, SHA-256 checked, then removed) and writes the labelling file
  ``data/fresh/private/labels.csv``. A new row whose text exactly matches a row labelled
  in v1, for the same company, takes that row's label, tags and notes, with
  ``carried_over=true``.
* The log (per week: companies drawn, rows kept, rows dropped and why) goes to a
  gitignored JSONL file. It never contains text, author data or keys.

Usage::

    uv run python -m showdown.tools.collect --dry-run   # no API calls, no spend, writes nothing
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
import shutil
import sys
import time
import unicodedata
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
    names: tuple[str, ...] = ()       # company_name of each ticker in the group (deduplicated)
    aliases: tuple[str, ...] = ()     # common short names from the `aliases` column (D67)


def load_universe(path: Path) -> list[Company]:
    """One Company per company_group, tickers in file order, sorted by group name."""
    groups: dict[str, dict[str, list[str]]] = collections.OrderedDict()
    for row in fresh.read_rows(Path(path)):
        g = groups.setdefault(row["company_group"], {"tickers": [], "names": [], "aliases": []})
        g["tickers"].append(row["ticker"])
        if row.get("company_name") and row["company_name"] not in g["names"]:
            g["names"].append(row["company_name"])
        for a in (row.get("aliases") or "").split(";"):
            if a.strip() and a.strip() not in g["aliases"]:
                g["aliases"].append(a.strip())
    return [Company(k, tuple(g["tickers"]), tuple(g["names"]), tuple(g["aliases"]))
            for k, g in sorted(groups.items())]


# ===================================================================== company mentions (v2 pre-screen)

_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'"})
_PAREN_RE = re.compile(r"\s*\([^)]*\)")


def match_text(text: str, lower: bool = True) -> str:
    """Normal form both a headline and every name are reduced to before matching: accents
    dropped, curly apostrophes made straight, dots deleted (so "J.B. Hunt" = "JB Hunt"),
    every other character except letters, digits, &, ' and $ turned into a space (so
    "Coca-Cola" = "Coca Cola"), spaces collapsed. Lower-cased unless ``lower`` is False."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).translate(_QUOTES)
    if lower:
        t = t.lower()
    t = t.replace(".", "")
    t = re.sub(r"[^0-9A-Za-z&'$]+", " ", t)
    return " ".join(t.split())


def strip_suffixes(name: str, suffixes: set[str]) -> str:
    """'Walt Disney Company (The)' -> 'Walt Disney'; 'KKR & Co.' -> 'KKR'; 'Tesla, Inc.' -> 'Tesla'.
    Parentheticals go first; then trailing legal-form words, '&' and commas, while more than one
    word is left."""
    tokens = _PAREN_RE.sub("", name).replace(",", " ").split()
    while len(tokens) > 1 and (tokens[-1] == "&" or tokens[-1].lower().strip(".") in suffixes):
        tokens.pop()
    return " ".join(tokens)


def _variants(name: str) -> set[str]:
    out = set()
    for v in (name, name.replace("'", "").replace("\u2019", ""), name.replace("&", " and ")):
        m = match_text(v)
        if m:
            out.add(m)
    return out


def _pattern(needles: set[str]) -> re.Pattern | None:
    if not needles:
        return None
    alts = "|".join(re.escape(n) for n in sorted(needles, key=lambda s: (-len(s), s)))
    return re.compile(rf"(?<![0-9A-Za-z])(?:{alts})(?![0-9A-Za-z])")


class Mentions:
    """Does a text name a company? (v2 pre-screen, docs/DECISIONS.md D66-D68, D73-D74)

    A company is named by any of its company names with legal-form suffixes stripped, or any
    alias from the universe's `aliases` column, matched case-insensitively as whole words on
    :func:`match_text` forms. In news, one of the group's tickers also names it, but only a
    ticker of at least ``ticker_min_length`` characters that is not in ``ticker_common_words``,
    matched case-sensitively, as a whole word, in its exact form ("BRK.B", not "BRK-B";
    D73). X uses cashtags instead of bare tickers (D67).
    """

    def __init__(self, cfg: dict):
        self.suffixes = {s.lower().strip(".") for s in cfg["strip_suffixes"]}
        self.no_strip = set(cfg.get("no_suffix_strip") or [])
        if "ticker_case_sensitive" in cfg:
            raise ValueError("mention.ticker_case_sensitive was replaced by ticker_min_length and "
                             "ticker_common_words (docs/DECISIONS.md D73)")
        self.min_len = int(cfg["ticker_min_length"])
        bad = [w for w in cfg["ticker_common_words"] if not isinstance(w, str)]
        if bad:   # YAML reads a bare ON, OFF, YES or NO as a boolean: quote it
            raise ValueError(f"mention.ticker_common_words entries must be strings (quote them): {bad}")
        self.common = {w.upper() for w in cfg["ticker_common_words"]}
        self._cache: dict[str, tuple] = {}

    def names(self, company: Company) -> set[str]:
        """Name and alias needles, in match_text form."""
        out = set()
        for n in company.names:
            out |= _variants(_PAREN_RE.sub("", n) if company.group in self.no_strip
                             else strip_suffixes(n, self.suffixes))
        for a in company.aliases:
            out |= _variants(a)
        return out

    def ticker_counts(self, ticker: str) -> bool:
        """Can a bare ticker name the company in a news headline? Not if it is short or a
        common word (A, T, IT, ON, NOW, ...): then only a name or alias does."""
        return len(ticker) >= self.min_len and ticker.upper() not in self.common

    def ticker_needles(self, company: Company) -> set[str]:
        """Tickers that count, exactly as written in the universe (upper case, dots kept)."""
        return {t for t in company.tickers if self.ticker_counts(t)}

    def _compiled(self, company: Company):
        if company.group not in self._cache:
            self._cache[company.group] = (_pattern(self.names(company)), _pattern(self.ticker_needles(company)))
        return self._cache[company.group]

    def names_company(self, company: Company, text: str) -> bool:
        pat, _ = self._compiled(company)
        return bool(pat and pat.search(match_text(text)))

    def names_ticker(self, company: Company, text: str) -> bool:
        """Case-sensitive, whole word, on the text as written (only compatibility forms such as
        full-width letters are folded), so "BRK.B" matches and "BRK-B" or "brk.b" do not."""
        _, pat = self._compiled(company)
        return bool(pat and pat.search(unicodedata.normalize("NFKC", text)))

    def news_reason(self, company: Company, text: str) -> str | None:
        """News: the headline must contain a ticker that counts, or a name or alias."""
        if self.names_ticker(company, text) or self.names_company(company, text):
            return None
        return "company_not_named"

    def x_reason(self, company: Company, text: str, cashtags: list[str]) -> str | None:
        """X: the post must contain one of the company's cashtags or a name of the company."""
        found = {m[1:].upper() for m in CASHTAG_RE.findall(text)}
        if found & {c.upper() for c in cashtags} or self.names_company(company, text):
            return None
        return "company_not_named"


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

    def __init__(self, cfg: dict, http: Http, api_key: str, mentions: Mentions | None = None):
        self.cfg, self.http, self.key = cfg, http, api_key
        self.require_mention = bool((cfg.get("prescreen") or {}).get("require_mention"))
        if self.require_mention and mentions is None:
            raise ValueError("news.prescreen.require_mention needs a Mentions matcher")
        self.mentions = mentions

    def screen(self, company: Company, c: Candidate) -> str | None:
        """v2 pre-screen (D66). v1 had none: every in-week, non-empty headline was usable."""
        if self.require_mention:
            return self.mentions.news_reason(company, c.text)
        return None

    def params(self, ticker: str, week: Week) -> dict:
        return {"symbol": ticker, "from": week.start.isoformat(), "to": week.end.isoformat()}

    def fetch(self, company: Company, week: Week, rng: np.random.Generator) -> Fetch:
        out, seen = Fetch(), set()
        for ticker in company.tickers:
            try:
                data, _ = self.http.get_json(
                    "finnhub", self.cfg["base_url"] + self.cfg["path"], self.params(ticker, week),
                    {self.cfg["auth_header"]: self.key},
                    min_interval=self.cfg["min_interval_s"], max_retries=self.cfg["max_retries"])
            except ApiError as e:
                if e.status in (400, 404, 422):          # this symbol only; 401/403 abort the run
                    out.dropped[f"symbol_rejected_{e.status}"] += 1
                    continue
                raise
            if not isinstance(data, list):
                raise ApiError(f"finnhub: unexpected response type {type(data).__name__} for {ticker}")
            self.parse(data, ticker, week, out, seen)
        return out

    def parse(self, data: list, ticker: str, week: Week, out: Fetch, seen: set) -> None:
        """Mechanical rules only: inside the week, non-empty headline (D29)."""
        lo, hi = day_start(week.start), day_start(week.end) + dt.timedelta(days=1)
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

    def __init__(self, cfg: dict, http: Http, bearer: str, n_weeks: int, max_post_reads: int,
                 mentions: Mentions | None = None):
        self.cfg, self.http, self.bearer = cfg, http, bearer
        pre = cfg.get("prescreen") or {}
        self.drop_urls = bool(pre.get("drop_urls"))
        self.require_mention = bool(pre.get("require_mention"))
        if self.require_mention and mentions is None:
            raise ValueError("x.prescreen.require_mention needs a Mentions matcher")
        self.mentions = mentions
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

    def params(self, company: Company, day: dt.date) -> dict:
        return {"query": self.query(company), "start_time": iso_z(day_start(day)),
                "end_time": iso_z(day_start(day) + dt.timedelta(days=1)),
                "max_results": self.cfg["max_results"]}

    def fetch(self, company: Company, week: Week, rng: np.random.Generator) -> Fetch:
        out = Fetch()
        day = week.start + dt.timedelta(days=int(rng.integers(week.n_days)))
        params = self.params(company, day)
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
            out.candidates += self.parse(body, company)
            token = (body.get("meta") or {}).get("next_token")
            if not token:
                break
            params = {**params, "next_token": token}
        return out

    def parse(self, body: dict, company: Company) -> list[Candidate]:
        out = []
        for p in body.get("data") or []:
            text = html.unescape(p["text"])              # X escapes &, < and > in post text
            out.append(Candidate(self.ticker_for(company, text), text,
                                 snowflake_time(p["id"]), fresh.X_SOURCE, fresh.x_url(p["id"]), p["id"]))
        return out

    def ticker_for(self, company: Company, text: str) -> str:
        found = {m[1:].upper() for m in CASHTAG_RE.findall(text)}
        for t in company.tickers:
            if any(c.upper() in found for c in self.cfg.get("cashtag_overrides", {}).get(t, [t])):
                return t
        return company.tickers[0]

    def screen(self, company: Company, c: Candidate) -> str | None:
        """Spam filters (D31), then the v2 pre-screens (D67): no links, company named."""
        if self.drop_urls and URL_RE.search(c.text):
            return "contains_url"
        why = spam_reason(c.text, self.sf["max_cashtags"], self.sf["min_words"], self.sf["max_link_fraction"])
        if why is None and self.require_mention:
            why = self.mentions.x_reason(company, c.text, self.cashtags(company))
        return why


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
                    why = source.screen(company, c) or dedup.reason(c.text)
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
            "label": "", "tags": "", "notes": "", "labeller": "", "carried_over": ""})
    for i, r in enumerate(rows, start=1):
        r["id"] = str(i)
    return rows


# ===================================================================== v2: archive v1, carry labels over

ADDED_ROW_RE = re.compile(r"added row: same text as id (\d+)")


def _utc_stamp() -> str:
    return dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def archive_status(cfg: dict, root: Path = fresh.ROOT) -> tuple[Path, dict | None, list[Path]]:
    """(archive dir, manifest if archiving is done, v1 files still waiting to be archived)."""
    adir = root / cfg["archive"]["dir"]
    mp = adir / "MANIFEST.json"
    manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None
    pending = [] if manifest else [root / f for f in cfg["archive"]["files"] if (root / f).exists()]
    return adir, manifest, pending


def archive_v1(cfg: dict, root: Path = fresh.ROOT, out=print) -> dict:
    """Move v1's private files into the archive folder, once. Each file is copied (with its
    timestamps), its SHA-256 compared with the original's, and only then is the original
    removed. MANIFEST.json records what was archived; once it exists this does nothing."""
    adir, manifest, pending = archive_status(cfg, root)
    if manifest is not None:
        return manifest
    names = [p.name for p in pending]
    if len(set(names)) != len(names):
        raise RuntimeError(f"archive file names collide: {names}")
    adir.mkdir(parents=True, exist_ok=True)
    files = {}
    for src in pending:
        dst = adir / src.name
        if dst.exists():
            raise RuntimeError(f"{_rel(dst)} already exists but there is no MANIFEST.json; check by hand")
        shutil.copy2(src, dst)
        h = fresh.sha256_file(src)
        if fresh.sha256_file(dst) != h:
            dst.unlink()
            raise RuntimeError(f"copy of {_rel(src)} does not match the original; nothing removed")
        key = src.relative_to(root).as_posix() if src.is_relative_to(root) else str(src)
        files[key] = {"archived_as": dst.name, "sha256": h}
    manifest = {"archived_at_utc": _utc_stamp(), "files": files}
    tmp = adir / "MANIFEST.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, adir / "MANIFEST.json")
    for src in pending:
        src.unlink()
    out(f"Archived {len(files)} v1 file(s) to {_rel(adir)} (SHA-256 checked): {', '.join(sorted(names)) or 'none'}")
    return manifest


def group_lookup(companies: list[Company]):
    by_ticker = {t: c.group for c in companies for t in c.tickers}
    return lambda ticker: by_ticker.get(ticker, ticker)


def carry_over(rows: list[dict], old_rows: list[dict], group_of) -> collections.Counter:
    """Copy label, tags, notes and labeller from an already-labelled v1 row whose text is
    exactly the same and which is about the same company (company_group), and set
    ``carried_over=true``. A label is for one company (Guidelines rule 1), so the same text
    for a different company is not carried over. A v1 "added row" marker in the notes points
    at a v1 id, so it is rewritten and never read as a parent link by label.py."""
    by_text: dict[str, list[dict]] = {}
    for o in old_rows:
        if (o.get("label") or "").strip() and (o.get("headline") or ""):
            by_text.setdefault(o["headline"], []).append(o)
    stats: collections.Counter = collections.Counter()
    for r in rows:
        r["carried_over"] = ""
        matches = by_text.get(r["headline"])
        if not matches:
            continue
        same = [o for o in matches if group_of(o["ticker"]) == group_of(r["ticker"])]
        if not same:
            stats["text_match_other_company"] += 1
            continue
        o = sorted(same, key=lambda o: (o["ticker"] != r["ticker"], _int_or(o.get("id"))))[0]
        notes = ADDED_ROW_RE.sub(r"v1 added row (same text as v1 id \1)", o.get("notes") or "")
        r.update(label=o["label"], tags=o.get("tags") or "", notes=notes, labeller=o.get("labeller") or "",
                 carried_over="true")
        stats["carried_over"] += 1
        stats[f"carried_{o['label']}"] += 1
    return stats


def _int_or(x, default: int = 1 << 30) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


# ===================================================================== dry-run estimate from the cache

def cache_estimate(plan: Plan, companies: list[Company], http: Http, news: "NewsSource", xs: "XSource") -> dict:
    """Re-screen every cached response that this plan could request (exact same parameters)
    with the current rules. No network. Returns counts only, never text."""
    news_url = news.cfg["base_url"] + news.cfg["path"]
    x_url = xs.cfg["base_url"] + xs.cfg["path"]
    est = collections.Counter()
    for week in plan.weeks:
        for c in companies:
            paths = [http._cache_path("finnhub", news_url, news.params(t, week)) for t in c.tickers]
            if paths and all(p and p.exists() for p in paths):
                f, seen = Fetch(), set()
                for tk, p in zip(c.tickers, paths):
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(data, list):
                        news.parse(data, tk, week, f, seen)
                est["news_company_weeks"] += 1
                est["news_company_weeks_passing"] += any(news.screen(c, x) is None for x in f.candidates)
            for k in range(week.n_days):
                p = http._cache_path("x", x_url, xs.params(c, week.start + dt.timedelta(days=k)))
                if not (p and p.exists()):
                    continue
                body = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(body, dict):
                    continue
                cands = xs.parse(body, c)
                est["x_pages"] += 1
                est["x_posts"] += int((body.get("meta") or {}).get("result_count", len(cands)))
                est["x_pages_passing"] += any(xs.screen(c, x) is None for x in cands)
    return dict(est)


def v1_x_billed(cfg: dict, root: Path = fresh.ROOT) -> int | None:
    """X reads billed by the v1 runs, from v1's log (archived, or still in place). None if no log."""
    if "archive" not in cfg or not cfg["archive"].get("v1_log"):
        return None
    log = root / cfg["archive"]["v1_log"]
    for path in (root / cfg["archive"]["dir"] / log.name, log):
        if path.exists():
            total = 0
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("event") == "end":
                    total += int(e.get("x_post_reads_billed_this_run") or 0)
            return total
    return None


# ===================================================================== CLI

def dry_run_report(cfg: dict, plan: Plan, companies: list[Company], max_reads: int, env: dict, out=print,
                   estimate: dict | None = None, v1_billed: int | None = None,
                   archive: tuple | None = None) -> None:
    x = cfg["x"]
    price = x["price_per_post_read_usd"]
    best = plan.targets["x"] * x["max_results"]
    tickers_per_company = sum(len(c.tickers) for c in companies) / len(companies)
    out("DRY RUN: no API calls, nothing written.")
    out(f"Config version {cfg.get('version', 1)}, seed '{cfg.get('seed', 'collect_sample')}'")
    out(f"Window: {plan.window_start} .. {plan.window_end} (UTC), {len(plan.weeks)} ISO weeks")
    out(f"Universe: {len(companies)} companies ({sum(len(c.tickers) for c in companies)} tickers)")
    out(f"Targets: {plan.targets['news']} news + {plan.targets['x']} X = {sum(plan.targets.values())} rows")
    out("Week        days  news  x")
    for w, n, q in zip(plan.weeks, plan.quotas["news"], plan.quotas["x"]):
        out(f"{w.key}  {w.n_days:>4}  {n:>4}  {q:>2}")
    pre_n, pre_x = (cfg["news"].get("prescreen") or {}), (x.get("prescreen") or {})
    out(f"Pre-screens: news require_mention={bool(pre_n.get('require_mention'))}; "
        f"X drop_urls={bool(pre_x.get('drop_urls'))}, require_mention={bool(pre_x.get('require_mention'))}")
    out(f"Finnhub: at least {round(plan.targets['news'] * tickers_per_company)} calls "
        f"(one per ticker per company drawn; more when a company has no usable headline). No per-call charge on your plan.")
    out(f"X: page size {x['max_results']}, one page per company draw, {x['min_interval_s']} s between requests.")
    out(f"X reads, best case (every draw keeps a post): {best:,} reads = ${best * price:,.2f}")
    if estimate is not None:
        e = estimate
        out(f"Estimate from cached responses re-screened with these rules ({e.get('news_company_weeks', 0)} news "
            f"company-weeks, {e.get('x_pages', 0)} X pages in the cache):")
        if e.get("news_company_weeks"):
            pn = e["news_company_weeks_passing"] / e["news_company_weeks"]
            out(f"  news: {pn:.0%} of company-weeks have a headline passing"
                + (f" -> about {plan.targets['news'] / pn:,.0f} company draws, "
                   f"{plan.targets['news'] / pn * tickers_per_company:,.0f} Finnhub calls" if pn else ""))
        if e.get("x_pages"):
            px, per_page = e["x_pages_passing"] / e["x_pages"], e["x_posts"] / e["x_pages"]
            if px:
                exp = plan.targets["x"] / px * per_page
                out(f"  X: {px:.0%} of pages have a post passing, {per_page:.1f} posts per page -> about "
                    f"{plan.targets['x'] / px:,.0f} draws, {exp:,.0f} reads = ${exp * price:,.2f}"
                    + ("" if exp <= max_reads else "  [ABOVE the hard cap: some weeks will fall short]"))
            else:
                out("  X: no cached page has a post passing; the estimate is not usable")
        out("  (Duplicates and the one-row-per-company rule are not modelled. A new seed means most requests are new.)")
    out(f"X reads, hard cap: {max_reads:,} reads = ${max_reads * price:,.2f} "
        f"(at most {max_reads // len(plan.weeks):,} per week)")
    out("Draws with no usable post still cost their reads. X counts a post once per UTC day, so spend can be lower.")
    if v1_billed is not None:
        out(f"Already billed in v1 (from its log): {v1_billed:,} reads = ${v1_billed * price:,.2f}")
    if archive is not None:
        adir, manifest, pending = archive
        if manifest is not None:
            out(f"v1 archive: done ({_rel(adir)}, {len(manifest['files'])} file(s)).")
        else:
            out(f"v1 archive: the real run will move {len(pending)} file(s) to {_rel(adir)}: "
                + ", ".join(p.name for p in pending))
            labels = [p for p in pending if p.name == "labels.csv"]
            if labels:
                rows = fresh.read_rows(labels[0])
                done = sum(1 for r in rows if (r.get("label") or "").strip())
                out(f"  v1 labels file: {len(rows)} rows, {done} labelled (candidates for carry-over).")
    for k in (cfg["news"]["key_env"], x["key_env"]):
        out(f"{k}: {'set' if env.get(k) else 'MISSING'}")


def _rel(p: Path) -> str:
    try:
        return str(Path(p).relative_to(fresh.ROOT))
    except ValueError:
        return str(p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m showdown.tools.collect", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="plan, re-screen the cache and estimate X reads and cost; no API calls, nothing written")
    ap.add_argument("--end", help="last day of the window, YYYY-MM-DD (default: window_end in the config, "
                                  "else yesterday, UTC)")
    ap.add_argument("--max-post-reads", type=int, help="override the X budget in config/collect.yaml")
    ap.add_argument("--force", action="store_true", help="overwrite existing output files")
    ap.add_argument("--config", default="config/collect.yaml")
    ap.add_argument("--env-file", default=str(fresh.ROOT / ".env"))
    args = ap.parse_args(argv)

    cfg = fresh.load_yaml(args.config)
    seed = fresh.seeds()[cfg.get("seed", "collect_sample")]
    if args.end:
        end = dt.date.fromisoformat(args.end)
    elif cfg.get("window_end"):
        end = dt.date.fromisoformat(cfg["window_end"])
    else:
        end = dt.datetime.now(UTC).date() - dt.timedelta(days=1)
    plan = make_plan(cfg, seed, end)
    companies = load_universe(fresh.ROOT / cfg["universe"])
    mentions = Mentions(cfg["mention"]) if cfg.get("mention") else None
    max_reads = args.max_post_reads if args.max_post_reads is not None else cfg["x"]["max_post_reads"]
    v2 = "archive" in cfg
    root = fresh.ROOT

    from dotenv import dotenv_values
    env = {**dotenv_values(args.env_file), **os.environ} if Path(args.env_file).exists() else dict(os.environ)

    if args.dry_run:
        http = Http(None, root / cfg["outputs"]["raw_cache"])   # cache lookups only; no client, no network
        news = NewsSource(cfg["news"], http, "", mentions)
        xs = XSource(cfg["x"], http, "", len(plan.weeks), max_reads, mentions)
        dry_run_report(cfg, plan, companies, max_reads, env, estimate=cache_estimate(plan, companies, http, news, xs),
                       v1_billed=v1_x_billed(cfg, root), archive=archive_status(cfg, root) if v2 else None)
        return 0

    out_path = root / cfg["outputs"]["collected"]
    labels_path = root / cfg["outputs"]["labels"] if cfg["outputs"].get("labels") else None
    if v2:
        adir, manifest, _ = archive_status(cfg, root)
        # Before archiving, the files at these paths are v1's and get archived. After, they are v2's.
        existing = [p for p in (out_path, labels_path) if manifest is not None and p and p.exists()]
    else:
        existing = [out_path] if out_path.exists() else []
    if existing and not args.force:
        print(f"{', '.join(_rel(p) for p in existing)} already exist(s). Use --force to overwrite "
              f"(the labels file is backed up first).", file=sys.stderr)
        return 2
    keys = {k: env.get(k) for k in (cfg["news"]["key_env"], cfg["x"]["key_env"])}
    missing = [k for k, v in keys.items() if not v]
    if missing:
        print(f"Missing in .env: {', '.join(missing)}", file=sys.stderr)
        return 2

    log_path = root / cfg["outputs"]["log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = dt.datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    def log(rec: dict) -> None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"run": run_id, **rec}) + "\n")

    if v2:
        if labels_path and labels_path.exists() and archive_status(cfg, root)[1] is not None:
            backup = labels_path.with_name(f"{labels_path.name}.{run_id}.bak")
            shutil.copy2(labels_path, backup)
            print(f"Backed up the existing labels file to {_rel(backup)}")
        manifest = archive_v1(cfg, root)
        log({"event": "archive", "manifest": manifest})

    carry_stats: dict = {}
    with httpx.Client(timeout=30.0) as client:
        http = Http(client, root / cfg["outputs"]["raw_cache"])
        xs = XSource(cfg["x"], http, keys[cfg["x"]["key_env"]], len(plan.weeks), max_reads, mentions)
        sources = {"news": NewsSource(cfg["news"], http, keys[cfg["news"]["key_env"]], mentions), "x": xs}
        log({"event": "start", "version": cfg.get("version", 1), "seed_key": cfg.get("seed", "collect_sample"),
             "window": [plan.window_start.isoformat(), plan.window_end.isoformat()],
             "targets": plan.targets, "max_post_reads": max_reads, "seed": seed})
        print(f"Collecting {plan.window_start}..{plan.window_end}, {len(plan.weeks)} weeks")
        try:
            rows = collect(cfg, plan, companies, sources, seed, log)
        finally:
            cost = xs.reads_billed_this_run * cfg["x"]["price_per_post_read_usd"]
            log({"event": "end", "x_post_reads_total": xs.reads_total,
                 "x_post_reads_billed_this_run": xs.reads_billed_this_run,
                 "x_cost_this_run_usd_estimate": round(cost, 4), "network_calls": dict(http.calls)})
            print(f"X post reads: {xs.reads_billed_this_run:,} billed this run "
                  f"({xs.reads_total:,} including cached replays), budget {max_reads:,}")
            print(f"Estimated X cost this run: ${cost:,.2f} at ${cfg['x']['price_per_post_read_usd']}/read "
                  f"(upper bound; X counts a post once per UTC day)")

    if v2:
        old_labels = root / cfg["archive"]["dir"] / "labels.csv"
        labelled = [dict(r) for r in rows]
        if old_labels.exists():
            carry_stats = dict(carry_over(labelled, fresh.read_rows(old_labels), group_lookup(companies)))
        else:
            print("No v1 labels file in the archive: nothing carried over.")
            for r in labelled:
                r["carried_over"] = ""
        fresh.write_rows(labels_path, labelled, fresh.COLUMNS)
        log({"event": "carry_over", **carry_stats})
        print(f"Carried over {carry_stats.get('carried_over', 0)} labels from v1 "
              f"({', '.join(f'{k[8:]} {v}' for k, v in sorted(carry_stats.items()) if k.startswith('carried_') and k != 'carried_over') or 'none'}); "
              f"{carry_stats.get('text_match_other_company', 0)} same-text rows for another company not carried over.")
        print(f"Labelling file: {_rel(labels_path)} (python -m showdown.tools.label main resumes from it)")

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
