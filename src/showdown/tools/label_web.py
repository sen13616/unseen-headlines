"""Local web front end for the blind labeller (docs/DECISIONS.md D77).

    uv run python -m showdown.tools.label_web main --labeller AS

The same sessions as ``python -m showdown.tools.label``, in a browser. It uses label.py's
:class:`~showdown.tools.label.Labeller` unchanged: the same seeded order, the same modes
(main / second / relabel), the same files, a save after every answer, undo, and "add row"
for a multi-entity headline. The two tools can take turns on the same files, and both
refuse to save over changes the other made in the meantime (D79).

Local and private by construction:

* The server binds to 127.0.0.1 only, on a free port, and answers only requests that carry
  this run's random token and the exact ``Host`` header (so no other web page, and no
  DNS-rebinding trick, can read the rows).
* The page is one self-contained HTML document: no fonts, scripts, styles or images from
  anywhere else. Its Content-Security-Policy forbids every request except to this server.
* Only the company (name and ticker) and the text are ever sent to the page, never the
  date, published_at, source, source_type, URL, post ID, carried_over or row id.
* Nothing is logged: no request lines, and never any row text. The console shows counts,
  and errors (the server's own, or ones the page reports) with any row text removed.
* Each connection gets its own thread, and idle ones are dropped after a few seconds:
  browsers open spare connections in advance, and a one-at-a-time server would wait on
  such a connection while the page's real request hung (the blank-page bug, D80).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import html
import json
import re
import secrets
import sys
import threading
import webbrowser
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from showdown import fresh
from showdown.datasets import company_names
from showdown.tools import label as L

GUIDELINES_VERSION = "1.1"

# Exclusion reasons offered in the page (rule 11). Stored at the start of the notes column.
REASONS = {
    "not named": "The company isn't named (pure macro or sector news about no company).",
    "market-wide": "About the whole market or a sector, not this company.",
    "roundup": "A list or roundup of several stories or stocks.",
    "spam": "Promotional or spam post: group invites, alert services, giveaways, ticker lists with no content.",
    "duplicate": "Duplicates another headline.",
    "not english": "Not in English.",
    "unintelligible": "Makes no sense without the article.",
    "wrong company": "About a different company than the one shown.",
}

CORE_QUESTION = ("If you held the stock of the company this headline is about, and read only this headline, "
                 "would you expect it to push the price up, push it down, or do nothing much?")
CORE_POINTS = [
    "The holder's view: what it means for shareholders, not customers or society.",
    "The information, not the outcome: never check how the price moved.",
    "The headline alone: general finance knowledge yes, knowledge of this event no.",
]

# The 12 decision rules of docs/LABELLING_GUIDELINES.md, one line each. The titles are the
# Guidelines' own, and a test checks they still match.
RULES = [
    ("One company per label", "Label for the company shown. Two companies named: tag multi-entity; "
                              "if they'd get different labels, add a row (A) for the other."),
    ("Expectations beat raw numbers", "Judge against estimates or fears the headline mentions; never "
                                      "outside knowledge. Small routine changes stay Neutral. Tag expectations."),
    ("The outlook beats past results", "Guidance wins over past results: beats Q3, cuts outlook is Negative. Tag mixed."),
    ("Balanced mixed news is Neutral", "Good and bad that nothing above settles: Neutral, tag mixed."),
    ("Price-move headlines follow the move", "Shares jump is Positive; framing against expectations wins. Tag relative."),
    ("Analyst actions: the change is the news", "Upgrades and raised targets Positive, downgrades and cuts Negative; "
                                                "new Hold coverage and reiterations Neutral. Tag analyst."),
    ("Rumours are labelled as if true", "Being acquired is usually Positive; acquiring is Neutral unless a premium, "
                                        "debt or worry is signalled. Tag rumour."),
    ("Question headlines take their implied tone", "Label the lean; no clear lean is Neutral. Tag rumour."),
    ("Mean, not literal", "In posts, label what the writer means (sarcasm, slang, emoji). Tag sarcasm-slang."),
    ("Routine admin is Neutral", "Board changes, dates, filings, product news without numbers. An abrupt CEO exit "
                                 "is Negative; planned succession Neutral."),
    ("Exclude, don't force", "No company named, duplicate, not English, needs the article, or promotion/spam: "
                             "Excluded, with a reason."),
    ("Ten-second rule", "Still torn after ten seconds: pick what the core question favours and tag unsure."),
]

# Tag definitions, as in the Guidelines' tag table ("Use when"), in label.py's key order.
TAG_HELP = {
    "mixed": "Good and bad news in the same headline (rules 3, 4)",
    "relative": "A move framed against expectations (rule 5)",
    "sarcasm-slang": "Meaning differs from the literal words (rule 9)",
    "rumour": "Reports, talks, speculation or a question headline (rules 7, 8)",
    "multi-entity": "More than one company named (rule 1)",
    "unsure": "The ten-second rule was used (rule 12)",
    "expectations": "Judged against estimates or forecasts (rule 2)",
    "analyst": "Rating or price-target action (rule 6)",
}

MAX_TEXT = 500                          # characters per note or reason detail
IDLE_TIMEOUT = 15                       # seconds an idle connection may stay open
MAX_REPORTS = 50                        # page error reports printed per run
MAX_BODY = 64 * 1024                    # bytes per request
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,9}$")
LABEL_KEYS = {"p": "Positive", "g": "Neutral", "n": "Negative", "x": "Excluded"}


class Refused(Exception):
    """A request the app turns down, with an HTTP status and a message for the page."""

    def __init__(self, status: int, message: str, **extra):
        super().__init__(message)
        self.status, self.message, self.extra = status, message, extra


def clean_text(value, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise Refused(400, f"{field} must be text.")
    text = " ".join(value.split())        # one line in the CSV
    if len(text) > MAX_TEXT:
        raise Refused(400, f"{field} is longer than {MAX_TEXT} characters.")
    if L.ADDED_RE.search(text):
        raise Refused(400, "'added row: same text as id' is reserved for rows made with Add row.")
    return text


def compose_note(label: str, reason: str, detail: str, note: str) -> str:
    """notes column: '<reason>[: <detail>]' for Excluded, then '; <note>' if any."""
    parts = []
    if label == "Excluded":
        if reason not in REASONS:
            raise Refused(400, "An excluded row needs a reason from the list.")
        parts.append(f"{reason}: {detail}" if detail else reason)
    if note:
        parts.append(note)
    return "; ".join(parts)


class App:
    """The web session around one :class:`label.Labeller`. Every method returns a JSON-able
    dict or raises :class:`Refused`. Holds no row text of its own."""

    def __init__(self, lab: L.Labeller, token: str | None = None):
        self.lab = lab
        self.token = token or secrets.token_urlsafe(32)
        self.error: str | None = None   # set once a save is refused (D79); blocks further writes
        self.lock = threading.Lock()
        self.host = self.origin = ""    # set by serve() once the port is known
        self.stopped = threading.Event()
        self.reports = 0

    # ---------------------------------------------------------------- errors, without row text
    def scrub(self, message: str) -> str:
        """An error message fit for the terminal: one line, 300 characters at most, and any
        row text or note it happens to contain replaced by [row text]."""
        msg = " ".join(str(message).split())
        for r in list(self.lab.items) + list(self.lab.answers.values()):
            for field in ("headline", "notes"):
                v = " ".join((r.get(field) or "").split())
                if len(v) >= 4 and v in msg:
                    msg = msg.replace(v, "[row text]")
        return msg[:300]

    def report(self, where: str, message: str) -> None:
        print(f"label_web: {where}: {self.scrub(message)}", file=sys.stderr, flush=True)

    def server_error(self, where: str, exc: BaseException) -> str:
        """Print a server-side error (type, code location, scrubbed message) and return the
        text for the page."""
        frames = traceback.extract_tb(exc.__traceback__)
        at = f" at {Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else ""
        self.report(f"error in {where}{at}", f"{type(exc).__name__}: {exc}")
        return (f"The labelling server hit an error ({type(exc).__name__}) and nothing was saved for this "
                f"action. The details are in the terminal.")

    def page_report(self, body: dict) -> dict:
        """The page tells the terminal about a failure it saw (a load that timed out, a script error)."""
        self.reports += 1
        if self.reports <= MAX_REPORTS:
            where = body.get("where") if isinstance(body.get("where"), str) else "page"
            msg = body.get("message") if isinstance(body.get("message"), str) else ""
            self.report(f"the page reported an error ({where[:40]})", msg)
        return {"ok": True}

    # ---------------------------------------------------------------- helpers
    def ref(self, item_id: str) -> str:
        """Opaque reference to a row, so the page never sees row ids."""
        return hmac.new(self.token.encode(), str(item_id).encode(), hashlib.sha256).hexdigest()[:16]

    def state(self) -> dict:
        lab = self.lab
        total, item = len(lab.order), lab.current()
        shown = None
        if item is not None:
            # Whitelist: company and text only. Never date, published_at, source, source_type,
            # url, post_id, carried_over or the id.
            shown = {"ref": self.ref(item["id"]), "company": lab.company(item["ticker"]),
                     "text": item["headline"], "added": lab.mode == "main" and lab.is_added(item)}
        return {"mode": lab.mode, "labeller": lab.labeller, "total": total,
                "done": total - len(lab.todo()), "session": lab.session_count,
                "can_undo": bool(lab.history), "error": self.error, "item": shown}

    def _writable(self) -> None:
        if self.error:
            raise Refused(409, self.error, state=self.state())

    def _current(self, ref) -> dict:
        item = self.lab.current()
        if item is None:
            raise Refused(409, "Every row is labelled.", state=self.state())
        if not isinstance(ref, str) or not hmac.compare_digest(ref, self.ref(item["id"])):
            raise Refused(409, "This page was out of date. It now shows the current row; nothing was saved.",
                          state=self.state())
        return item

    def _saving(self, fn):
        try:
            return fn()
        except L.FileChanged as e:
            self.error = str(e)
            raise Refused(409, self.error, state=self.state()) from None

    # ---------------------------------------------------------------- actions
    def answer(self, body: dict) -> dict:
        self._writable()
        item = self._current(body.get("ref"))
        label = body.get("label")
        if label not in fresh.LABELS:
            raise Refused(400, "Pick a label: Positive, Neutral, Negative or Excluded.")
        tags = body.get("tags") or []
        if not isinstance(tags, list) or any(t not in L.TAGS for t in tags):
            raise Refused(400, "Unknown tag.")
        tags = [t for t in L.TAGS if t in tags]
        note = compose_note(label, body.get("reason") or "", clean_text(body.get("reason_text"), "The reason"),
                            clean_text(body.get("note"), "The note"))
        brk = self._saving(lambda: self.lab.answer(item, label, ";".join(tags), note))
        return {"state": self.state(), "break_due": brk}

    def undo(self) -> dict:
        self._writable()
        undone = self._saving(self.lab.undo_last)
        if undone is None:
            return {"state": self.state(), "message": "Nothing to undo in this session."}
        prefill = {"label": undone["label"], "tags": [t for t in undone["tags"].split(";") if t]}
        return {"state": self.state(), "prefill": prefill, "message": "Undone. That row is back."}

    def add_row(self, body: dict) -> dict:
        self._writable()
        if self.lab.mode != "main":
            raise Refused(400, "Adding rows is only for main mode.")
        item = self._current(body.get("ref"))
        ticker = body.get("ticker")
        ticker = ticker.strip().upper() if isinstance(ticker, str) else ""
        if not TICKER_RE.match(ticker):
            raise Refused(400, "Type a ticker, e.g. MSFT.")
        if ticker == item["ticker"].upper():
            raise Refused(400, "That's this row's ticker already.")
        if self.lab.universe is not None and ticker not in self.lab.universe and body.get("confirm") is not True:
            raise Refused(409, f"{ticker} is not in config/universe.csv. Add anyway?", needs_confirm=True)
        self._saving(lambda: self.lab.add_row_for(item, ticker))
        return {"state": self.state(),
                "message": f"Added a row for {self.lab.company(ticker)}. It comes up right after this one."}


# ===================================================================== HTTP

SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Resource-Policy": "same-origin",
}


def csp(nonce: str) -> str:
    return ("default-src 'none'; "
            f"script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
            "connect-src 'self'; img-src 'none'; font-src 'none'; media-src 'none'; object-src 'none'; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "label_web"
        sys_version = ""

        timeout = IDLE_TIMEOUT                    # drop idle connections (browsers open spare ones)

        def log_message(self, *args):            # no request logging at all
            pass

        # ------------------------------------------------------------ plumbing
        def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in {**SECURITY_HEADERS, **(extra or {})}.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, obj: dict) -> None:
            self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            return bool(app.host) and self.headers.get("Host") == app.host

        def _token_ok(self) -> bool:
            return hmac.compare_digest(self.headers.get("X-Label-Token") or "", app.token)

        # ------------------------------------------------------------ GET
        def do_GET(self):
            if not self._host_ok():
                return self._json(403, {"error": "Forbidden."})
            url = urlsplit(self.path)
            if url.path == "/":
                given = (parse_qs(url.query).get("t") or [""])[0]
                if not hmac.compare_digest(given, app.token):
                    return self._send(403, b"Forbidden: open the address printed in the terminal.",
                                      "text/plain; charset=utf-8")
                nonce = secrets.token_urlsafe(16)
                return self._send(200, render_page(app, nonce).encode("utf-8"), "text/html; charset=utf-8",
                                  {"Content-Security-Policy": csp(nonce)})
            if url.path == "/api/state":
                if not self._token_ok():
                    return self._json(403, {"error": "Forbidden."})
                with app.lock:
                    try:
                        return self._json(200, {"state": app.state()})
                    except Exception as e:
                        return self._json(500, {"error": app.server_error("loading the row", e)})
            if url.path == "/favicon.ico":
                return self._send(204, b"", "text/plain")
            return self._json(404, {"error": "Not found."})

        # ------------------------------------------------------------ POST
        def do_POST(self):
            if not (self._host_ok() and self._token_ok()):
                return self._json(403, {"error": "Forbidden."})
            origin = self.headers.get("Origin")
            if origin is not None and origin != app.origin:
                return self._json(403, {"error": "Forbidden."})
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                return self._json(415, {"error": "JSON only."})
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if not 0 <= n <= MAX_BODY:
                return self._json(413, {"error": "Request too large."})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, UnicodeDecodeError):
                return self._json(400, {"error": "Bad JSON."})
            if not isinstance(body, dict):
                return self._json(400, {"error": "Bad JSON."})
            path = urlsplit(self.path).path
            if path == "/api/stop":
                self._json(200, {"stopped": True})
                app.stopped.set()
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return None
            actions = {"/api/answer": app.answer, "/api/undo": lambda b: app.undo(),
                       "/api/add_row": app.add_row, "/api/client_error": app.page_report}
            if path not in actions:
                return self._json(404, {"error": "Not found."})
            with app.lock:
                try:
                    return self._json(200, actions[path](body))
                except Refused as r:
                    return self._json(r.status, {"error": r.message, **r.extra})
                except Exception as e:
                    return self._json(500, {"error": app.server_error(path, e)})

    return Handler


class QuietServer(ThreadingHTTPServer):
    """One thread per connection, so a spare connection a browser opens in advance can't
    block the page's requests (D80). The App's lock still serialises every read and write."""

    daemon_threads = True

    def handle_error(self, request, client_address):
        # The default prints a traceback, which can quote data; print the type only.
        exc = sys.exc_info()[0]
        if exc is not None and not issubclass(exc, (ConnectionError, TimeoutError)):
            print(f"label_web: a connection failed ({exc.__name__}); nothing was changed.", file=sys.stderr)


def serve(app: App, port: int = 0) -> QuietServer:
    """Bind to 127.0.0.1 (port 0 = any free port) and point the app at its own address."""
    server = QuietServer(("127.0.0.1", port), make_handler(app))
    app.host = f"127.0.0.1:{server.server_address[1]}"
    app.origin = f"http://{app.host}"
    return server


def page_url(app: App) -> str:
    return f"{app.origin}/?t={app.token}"


# ===================================================================== page

def _sidebar() -> str:
    e = html.escape
    rules = "".join(f"<li><b>{e(t)}.</b> {e(d)}</li>" for t, d in RULES)
    tags = "".join(f"<li><kbd>{k}</kbd> <b>{e(t)}</b> {e(TAG_HELP[t])}</li>" for k, t in L.TAG_KEYS.items())
    reasons = "".join(f"<li><b>{e(r)}</b> {e(d)}</li>" for r, d in REASONS.items())
    points = "".join(f"<li>{e(p)}</li>" for p in CORE_POINTS)
    return f"""
<h2 class="side-title">Labelling Guidelines <span class="ver">v{GUIDELINES_VERSION}</span></h2>
<section class="core"><h3>The core question</h3><p class="q">{e(CORE_QUESTION)}</p><ul class="plain">{points}</ul></section>
<details open><summary>Decision rules <span class="faint">(the first that fits decides)</span></summary><ol class="rules">{rules}</ol></details>
<details open><summary>Tags</summary><ul class="plain tags-help">{tags}</ul></details>
<details><summary>Exclusion reasons</summary><ul class="plain">{reasons}</ul></details>
"""


def render_page(app: App, nonce: str) -> str:
    consts = {"token": app.token, "tags": L.TAGS, "labelKeys": LABEL_KEYS, "reasons": list(REASONS),
              "breakEvery": L.BREAK_EVERY}
    js_consts = json.dumps(consts).replace("<", "\\u003c")
    reason_opts = "".join(f'<option value="{html.escape(r)}">{html.escape(r)}</option>' for r in REASONS)
    tag_buttons = "".join(f'<button type="button" class="tag" data-tag="{t}" aria-pressed="false">'
                          f'<kbd>{k}</kbd>{t}</button>' for k, t in L.TAG_KEYS.items())
    return (PAGE.replace("%NONCE%", nonce).replace("%CONSTS%", js_consts).replace("%SIDEBAR%", _sidebar())
                .replace("%REASON_OPTIONS%", reason_opts).replace("%TAG_BUTTONS%", tag_buttons))


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Labelling</title>
<style nonce="%NONCE%">
:root {
  --bg: #262624; --side: #1f1e1d; --surface: #30302e; --surface-2: #383835; --line: rgba(222,220,209,.14);
  --line-2: rgba(222,220,209,.28); --text: #f5f4ee; --muted: #b8b5a9; --faint: #8c8a80;
  --accent: #d97757; --accent-2: #e8957a; --pos: #7dba84; --neu: #c2bfb3; --neg: #e07b74; --exc: #9a978c;
  --danger: #e07b74; --radius: 14px;
  --sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --serif: ui-serif, "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, Cambria, "Times New Roman", serif;
  color-scheme: dark;
}
* { box-sizing: border-box; }
html, body { height: 100%; }
body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.5 var(--sans);
  display: grid; grid-template-columns: minmax(300px, 380px) 1fr; }
kbd { font: 600 11px/1 var(--sans); color: var(--muted); border: 1px solid var(--line-2); border-bottom-width: 2px;
  border-radius: 5px; padding: 2px 5px; margin-right: 6px; background: rgba(255,255,255,.03); }
button { font: inherit; color: inherit; cursor: pointer; }
button:focus-visible, select:focus-visible, input:focus-visible, summary:focus-visible {
  outline: 2px solid var(--accent); outline-offset: 2px; }

/* sidebar */
aside { background: var(--side); border-right: 1px solid var(--line); overflow-y: auto; padding: 22px 22px 40px;
  font-size: 13.5px; color: var(--muted); }
.side-title { font: 600 15px/1.3 var(--sans); color: var(--text); margin: 0 0 14px; }
.ver { color: var(--faint); font-weight: 500; margin-left: 4px; }
aside h3 { font: 600 12px/1.2 var(--sans); letter-spacing: .06em; text-transform: uppercase; color: var(--faint); margin: 0 0 8px; }
.core { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 14px 14px 10px; margin-bottom: 14px; }
.core .q { font: 15px/1.45 var(--serif); color: var(--text); margin: 0 0 8px; }
details { border-top: 1px solid var(--line); padding: 10px 0; }
summary { cursor: pointer; color: var(--text); font-weight: 600; list-style: none; }
summary::-webkit-details-marker { display: none; }
summary::before { content: "\25B8"; color: var(--faint); display: inline-block; width: 1em; transition: transform .15s; }
details[open] > summary::before { transform: rotate(90deg); }
.faint { color: var(--faint); font-weight: 400; }
ol.rules { padding-left: 1.5em; margin: 8px 0 0; }
ol.rules li, ul.plain li { margin: 0 0 7px; }
ol.rules b, ul.plain b { color: var(--text); font-weight: 600; }
ul.plain { list-style: none; padding: 0; margin: 8px 0 0; }
.tags-help kbd { margin-right: 4px; }

/* main */
main { overflow-y: auto; padding: 26px 32px 60px; }
.wrap { max-width: 800px; margin: 0 auto; }
.top { display: flex; align-items: center; gap: 12px; margin-bottom: 8px; color: var(--muted); font-size: 13.5px; }
.chip { border: 1px solid var(--line-2); border-radius: 999px; padding: 3px 10px; color: var(--text); }
.top .spacer { flex: 1; }
.ghost { background: transparent; border: 1px solid var(--line-2); border-radius: 9px; padding: 6px 12px; color: var(--muted); }
.ghost:hover:not(:disabled) { color: var(--text); border-color: var(--muted); }
.ghost:disabled { opacity: .4; cursor: default; }
.bar { height: 6px; background: var(--surface); border-radius: 999px; overflow: hidden; margin: 6px 0 22px; }
.bar > div { height: 100%; width: 0; background: var(--accent); border-radius: 999px; transition: width .25s; }
.banner { display: none; border: 1px solid var(--danger); color: var(--text); background: rgba(224,123,116,.12);
  border-radius: 12px; padding: 12px 16px; margin-bottom: 18px; }
.banner.show { display: flex; align-items: center; gap: 14px; }
.banner span { flex: 1; }
.retry { color: var(--text); white-space: nowrap; }

.card { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); padding: 24px 28px 26px; }
.company { display: flex; align-items: center; gap: 10px; font-weight: 600; color: var(--accent-2); font-size: 14.5px; margin-bottom: 12px; }
.badge { display: none; font: 500 12px/1 var(--sans); color: var(--muted); border: 1px solid var(--line-2); border-radius: 999px; padding: 4px 8px; }
.badge.show { display: inline-block; }
.text { font: 23px/1.45 var(--serif); color: var(--text); white-space: pre-wrap; overflow-wrap: anywhere; margin: 0; }

.labels { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0 16px; }
.lab { --c: var(--neu); display: flex; flex-direction: column; align-items: center; gap: 8px; padding: 20px 10px 16px;
  font-size: 17px; font-weight: 600; background: var(--surface); border: 1.5px solid var(--line-2);
  border-radius: var(--radius); transition: border-color .12s, background .12s, transform .06s; }
.lab:hover { border-color: var(--c); }
.lab:active { transform: translateY(1px); }
.lab[data-label="Positive"] { --c: var(--pos); } .lab[data-label="Negative"] { --c: var(--neg); }
.lab[data-label="Excluded"] { --c: var(--exc); }
.lab .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--c); }
.lab kbd { margin: 0; }
.lab[aria-pressed="true"] { border-color: var(--c); background: color-mix(in srgb, var(--c) 16%, var(--surface)); }

.section-label { font: 600 12px/1 var(--sans); letter-spacing: .06em; text-transform: uppercase; color: var(--faint); margin: 18px 0 9px; }
.tags { display: flex; flex-wrap: wrap; gap: 8px; }
.tag { background: transparent; border: 1px solid var(--line-2); border-radius: 999px; padding: 6px 12px 6px 8px; color: var(--muted); }
.tag:hover { color: var(--text); }
.tag[aria-pressed="true"] { color: var(--text); border-color: var(--accent); background: rgba(217,119,87,.14); }
.tag[aria-pressed="true"] kbd { color: var(--accent-2); border-color: rgba(217,119,87,.6); }

.excl { display: none; gap: 10px; grid-template-columns: 220px 1fr; }
.excl.show { display: grid; }
select, input[type=text] { width: 100%; font: inherit; color: var(--text); background: var(--side);
  border: 1px solid var(--line-2); border-radius: 10px; padding: 9px 12px; }
select:focus, input[type=text]:focus { border-color: var(--accent); outline: none; }
input::placeholder { color: var(--faint); }

.actions { display: flex; align-items: center; gap: 10px; margin-top: 22px; }
.primary { background: var(--accent); color: #1f1e1d; border: 0; border-radius: 11px; padding: 11px 20px; font-weight: 650; }
.primary:hover:not(:disabled) { background: var(--accent-2); }
.primary:disabled { opacity: .45; cursor: default; }
.primary .faint { color: rgba(31,30,29,.62); font-weight: 500; margin-left: 4px; }
.addbox { display: none; gap: 8px; align-items: center; margin-top: 12px; }
.addbox.show { display: flex; }
.addbox input { max-width: 160px; text-transform: uppercase; }
.toast { min-height: 1.5em; margin-top: 14px; color: var(--muted); font-size: 13.5px; }
.toast.err { color: var(--danger); }
.keys { margin-top: 26px; color: var(--faint); font-size: 12.5px; line-height: 2; }

.done { display: none; text-align: center; padding: 60px 20px; }
.done.show { display: block; }
.done h2 { font: 26px/1.3 var(--serif); margin: 0 0 8px; }
.hidden { display: none !important; }

.overlay { position: fixed; inset: 0; background: rgba(20,20,19,.72); display: none; align-items: center; justify-content: center; }
.overlay.show { display: flex; }
.modal { background: var(--surface); border: 1px solid var(--line-2); border-radius: 16px; padding: 28px 30px; max-width: 440px; }
.modal h2 { font: 22px/1.3 var(--serif); margin: 0 0 10px; }
.modal p { color: var(--muted); margin: 0 0 20px; }

@media (max-width: 980px) {
  body { grid-template-columns: 1fr; }
  aside { order: 2; border-right: 0; border-top: 1px solid var(--line); }
  .labels { grid-template-columns: repeat(2, 1fr); }
  .excl.show { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<aside aria-label="Labelling guidelines">%SIDEBAR%</aside>
<main>
  <div class="wrap">
    <div class="top">
      <span class="chip" id="modeChip">Loading…</span>
      <span id="progressText"></span>
      <span class="spacer"></span>
      <button type="button" class="ghost" id="undoBtn" title="Undo the last answer (Z)" disabled><kbd>Z</kbd>Undo</button>
      <button type="button" class="ghost" id="stopBtn" title="Everything is already saved">Stop</button>
    </div>
    <div class="bar" role="progressbar" aria-label="Progress" aria-valuemin="0" id="bar"><div id="barFill"></div></div>
    <div class="banner" id="banner" role="alert"><span id="bannerText"></span>
      <button type="button" class="ghost retry hidden" id="retryBtn">Try again</button></div>

    <div id="workArea">
      <article class="card" aria-live="polite">
        <div class="company"><span id="company">Loading the first row…</span><span class="badge" id="addedBadge">extra row for a multi-entity headline</span></div>
        <p class="text" id="text"></p>
      </article>

      <div class="labels" role="group" aria-label="Label">
        <button type="button" class="lab" data-label="Positive" aria-pressed="false"><span class="dot"></span>Positive<kbd>P</kbd></button>
        <button type="button" class="lab" data-label="Neutral" aria-pressed="false"><span class="dot"></span>Neutral<kbd>G</kbd></button>
        <button type="button" class="lab" data-label="Negative" aria-pressed="false"><span class="dot"></span>Negative<kbd>N</kbd></button>
        <button type="button" class="lab" data-label="Excluded" aria-pressed="false"><span class="dot"></span>Excluded<kbd>X</kbd></button>
      </div>

      <div class="excl" id="exclBox">
        <select id="reason" aria-label="Exclusion reason"><option value="">Exclusion reason…</option>%REASON_OPTIONS%</select>
        <input type="text" id="reasonText" maxlength="500" placeholder="Details (optional)" aria-label="Exclusion details" autocomplete="off">
      </div>

      <div class="section-label">Tags</div>
      <div class="tags" role="group" aria-label="Tags">%TAG_BUTTONS%</div>

      <div class="section-label">Note</div>
      <input type="text" id="note" maxlength="500" placeholder="Optional note" aria-label="Note" autocomplete="off">

      <div class="actions">
        <button type="button" class="primary" id="confirmBtn" disabled>Save <span class="faint">&#9166; Enter</span></button>
        <button type="button" class="ghost" id="addBtn" title="Same text, another company (A)"><kbd>A</kbd>Add row for another company</button>
      </div>
      <div class="addbox" id="addBox">
        <input type="text" id="addTicker" maxlength="10" placeholder="Ticker" aria-label="Ticker for the extra row" autocomplete="off">
        <button type="button" class="ghost" id="addGo">Add</button>
        <button type="button" class="ghost" id="addCancel">Cancel</button>
      </div>
      <div class="toast" id="toast" role="status" aria-live="polite"></div>
      <div class="keys"><kbd>P</kbd>Positive <kbd>G</kbd>Neutral <kbd>N</kbd>Negative <kbd>X</kbd>Excluded &nbsp;
        <kbd>1</kbd>–<kbd>8</kbd>tags &nbsp; <kbd>Enter</kbd>save &nbsp; <kbd>Z</kbd>undo &nbsp; <kbd>A</kbd>add row &nbsp; <kbd>Esc</kbd>leave a field</div>
    </div>

    <div class="done" id="doneBox"><h2 id="doneTitle">All rows labelled.</h2><p class="faint" id="doneText">Everything is saved.</p></div>
  </div>
</main>

<div class="overlay" id="breakOverlay" role="dialog" aria-modal="true" aria-labelledby="breakTitle">
  <div class="modal">
    <h2 id="breakTitle">Time for a break</h2>
    <p id="breakText"></p>
    <button type="button" class="primary" id="breakGo">Continue <span class="faint">&#9166;</span></button>
  </div>
</div>
<noscript><p>This page needs JavaScript.</p></noscript>

<script nonce="%NONCE%">
"use strict";
const C = %CONSTS%;
const $ = (id) => document.getElementById(id);
let S = null, busy = false, stopped = false, breakOpen = false;
const sel = { label: null, tags: new Set() };

const TIMEOUT_MS = 10000;
let loadError = "";

async function api(path, body) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS);
  const opts = { method: body === undefined ? "GET" : "POST", cache: "no-store", credentials: "omit",
                 headers: { "X-Label-Token": C.token }, signal: ctl.signal };
  if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  try {
    const r = await fetch(path, opts);
    let data = {};
    try { data = await r.json(); } catch (e) {}
    if (!r.ok && !data.error) data.error = "The labelling server answered " + r.status + ".";
    return { ok: r.ok, status: r.status, data };
  } catch (e) {
    const msg = e && e.name === "AbortError"
      ? "No reply from the labelling server within " + (TIMEOUT_MS / 1000) + " seconds."
      : "Can't reach the labelling server. Is it still running in the terminal?";
    return { ok: false, status: 0, data: { error: msg } };
  } finally {
    clearTimeout(timer);
  }
}

// Tell the terminal about a failure the page saw. Error text only: never row text.
function report(where, message) {
  try {
    fetch("/api/client_error", { method: "POST", cache: "no-store", credentials: "omit",
      headers: { "X-Label-Token": C.token, "Content-Type": "application/json" },
      body: JSON.stringify({ where: where, message: String(message).slice(0, 300) }) }).catch(() => {});
  } catch (e) {}
}

function showLoadError(msg, retry) {
  loadError = msg;
  $("bannerText").textContent = msg; $("banner").classList.add("show");
  $("retryBtn").classList.toggle("hidden", !retry);
  if (!S) { $("modeChip").textContent = "Not loaded"; $("company").textContent = "No row loaded."; }
}

async function load() {
  loadError = ""; $("retryBtn").classList.add("hidden");
  $("banner").classList.remove("show");
  const r = await api("/api/state");
  if (r.ok && r.data.state) { apply(r.data.state); return; }
  const msg = "Couldn't load the row. " + (r.data.error || "Unknown error.");
  showLoadError(msg, true);
  report("loading the row", r.data.error || ("HTTP " + r.status));
}

window.addEventListener("error", (e) => {
  showLoadError("Something went wrong on this page (" + (e.message || "script error") + "). Reload to try again.", false);
  report("script", (e.message || "script error") + " @" + (e.lineno || "?"));
});
window.addEventListener("unhandledrejection", (e) => {
  const m = e.reason && e.reason.message ? e.reason.message : String(e.reason);
  showLoadError("Something went wrong on this page (" + m + "). Reload to try again.", false);
  report("script", m);
});

function toast(msg, err) { const t = $("toast"); t.textContent = msg || ""; t.classList.toggle("err", !!err); }

function resetForm() {
  sel.label = null; sel.tags.clear();
  $("reason").value = ""; $("reasonText").value = ""; $("note").value = "";
  closeAdd(); renderForm();
  if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
}

function renderForm() {
  document.querySelectorAll(".lab").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.label === sel.label)));
  document.querySelectorAll(".tag").forEach(b => b.setAttribute("aria-pressed", String(sel.tags.has(b.dataset.tag))));
  $("exclBox").classList.toggle("show", sel.label === "Excluded");
}

function apply(state) {
  const changed = !S || !S.item || !state.item || S.item.ref !== state.item.ref;
  S = state;
  if (changed) resetForm();
  render();
}

function render() {
  if (!S) return;
  const modeName = { main: "Main labelling", second: "Second labeller", relabel: "Relabel" }[S.mode] || S.mode;
  $("modeChip").textContent = modeName + " · " + S.labeller;
  const pct = S.total ? Math.round(100 * S.done / S.total) : 100;
  $("progressText").textContent = S.item ? ("Row " + (S.done + 1) + " of " + S.total + " · " + S.done + " done")
                                         : (S.done + " of " + S.total + " done");
  $("barFill").style.width = pct + "%";
  $("bar").setAttribute("aria-valuemax", String(S.total)); $("bar").setAttribute("aria-valuenow", String(S.done));
  $("undoBtn").disabled = !S.can_undo || !!S.error || stopped;
  $("addBtn").classList.toggle("hidden", S.mode !== "main");
  if (S.error) { $("bannerText").textContent = S.error; $("retryBtn").classList.add("hidden"); }
  $("banner").classList.toggle("show", !!S.error);
  $("confirmBtn").disabled = !!S.error || stopped;
  const has = !!S.item;
  $("workArea").classList.toggle("hidden", !has || stopped);
  $("doneBox").classList.toggle("show", !has || stopped);
  if (stopped) {
    $("doneTitle").textContent = "Stopped.";
    $("doneText").textContent = "Everything is saved. You can close this tab; run the same command to carry on.";
  } else if (!has) {
    $("doneTitle").textContent = "All " + S.total + " rows labelled.";
    $("doneText").textContent = "Everything is saved.";
  }
  if (has) {
    $("company").textContent = S.item.company;
    $("text").textContent = S.item.text;
    $("addedBadge").classList.toggle("show", !!S.item.added);
  }
}

function pick(label) {
  sel.label = label; renderForm();
  if (label === "Excluded") $("reason").focus();
}
function toggleTag(tag) { if (sel.tags.has(tag)) sel.tags.delete(tag); else sel.tags.add(tag); renderForm(); }

async function save() {
  if (busy || stopped || !S || !S.item || S.error) return;
  if (!sel.label) { toast("Pick a label first: P, G, N or X.", true); return; }
  if (sel.label === "Excluded" && !$("reason").value) { toast("An excluded row needs a reason.", true); $("reason").focus(); return; }
  busy = true;
  const r = await api("/api/answer", { ref: S.item.ref, label: sel.label, tags: C.tags.filter(t => sel.tags.has(t)),
    reason: $("reason").value, reason_text: $("reasonText").value, note: $("note").value });
  busy = false;
  if (r.data.state) apply(r.data.state);
  if (!r.ok) { toast(r.data.error || "Not saved.", true); return; }
  toast("Saved.");
  if (r.data.break_due) openBreak();
}

async function undo() {
  if (busy || stopped || !S || S.error) return;
  if (!S.can_undo) { toast("Nothing to undo in this session."); return; }
  busy = true;
  const r = await api("/api/undo", {});
  busy = false;
  if (r.data.state) apply(r.data.state);
  if (!r.ok) { toast(r.data.error || "Not undone.", true); return; }
  if (r.data.prefill) {
    resetForm();
    (r.data.prefill.tags || []).forEach(t => sel.tags.add(t));
    sel.label = r.data.prefill.label || null; renderForm();
  }
  toast(r.data.message || "");
}

function openAdd() { if (!S || S.mode !== "main" || !S.item) return; $("addBox").classList.add("show"); $("addTicker").focus(); }
function closeAdd() { $("addBox").classList.remove("show"); $("addTicker").value = ""; }
async function addRow() {
  if (busy || !S || !S.item) return;
  const ticker = $("addTicker").value.trim().toUpperCase();
  if (!ticker) { closeAdd(); return; }
  busy = true;
  let r = await api("/api/add_row", { ref: S.item.ref, ticker });
  if (r.status === 409 && r.data.needs_confirm) {
    if (window.confirm(r.data.error)) r = await api("/api/add_row", { ref: S.item.ref, ticker, confirm: true });
    else { busy = false; return; }
  }
  busy = false;
  if (r.data.state) apply(r.data.state);
  if (!r.ok) { toast(r.data.error || "Not added.", true); return; }
  closeAdd(); toast(r.data.message || "Added.");
}

function openBreak() {
  breakOpen = true;
  $("breakText").textContent = S.session + " rows this session. Take a break, and re-read the decision rules before you go on.";
  $("breakOverlay").classList.add("show"); $("breakGo").focus();
}
function closeBreak() { breakOpen = false; $("breakOverlay").classList.remove("show"); }

async function stop() {
  if (stopped) return;
  if (!window.confirm("Stop the labelling server? Everything is already saved.")) return;
  await api("/api/stop", {});
  stopped = true; render();
}

document.querySelectorAll(".lab").forEach(b => b.addEventListener("click", () => pick(b.dataset.label)));
document.querySelectorAll(".tag").forEach(b => b.addEventListener("click", () => toggleTag(b.dataset.tag)));
$("confirmBtn").addEventListener("click", save);
$("undoBtn").addEventListener("click", undo);
$("addBtn").addEventListener("click", openAdd);
$("addGo").addEventListener("click", addRow);
$("addCancel").addEventListener("click", closeAdd);
$("breakGo").addEventListener("click", closeBreak);
$("stopBtn").addEventListener("click", stop);
$("retryBtn").addEventListener("click", load);

document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.isComposing || stopped) return;
  if (breakOpen) { if (e.key === "Enter" || e.key === "Escape") { e.preventDefault(); closeBreak(); } return; }
  const t = e.target, tag = t && t.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") {
    if (e.key === "Escape") { e.preventDefault(); if (t.id === "addTicker") closeAdd(); t.blur(); return; }
    if (e.key === "Enter") { e.preventDefault(); if (t.id === "addTicker") addRow(); else save(); }
    return;
  }
  const k = e.key.toLowerCase();
  if (k in C.labelKeys) { e.preventDefault(); pick(C.labelKeys[k]); }
  else if (/^[1-8]$/.test(k)) { e.preventDefault(); toggleTag(C.tags[Number(k) - 1]); }
  else if (k === "enter") { e.preventDefault(); save(); }
  else if (k === "z") { e.preventDefault(); undo(); }
  else if (k === "a") { e.preventDefault(); openAdd(); }
});

load();
</script>
</body>
</html>
"""


# ===================================================================== CLI

def _no_prompt(_text: str) -> str:
    raise RuntimeError("the web labeller never prompts on the console")


def _silent(*_args, **_kw) -> None:
    """Swallows the Labeller's console messages (some contain row details)."""


def build_app(mode: str, labeller: str, inp=None, out=None, seed: int | None = None,
              ids_path=None, names: dict[str, str] | None = None, token: str | None = None) -> App:
    names = company_names() if names is None else names
    seed = fresh.seeds()["label_shuffle"] if seed is None else seed
    lab = L.build(mode, labeller, inp, out, seed, set(names), ids_path=ids_path, names=names,
                  input_fn=_no_prompt, print_fn=_silent)
    return App(lab, token)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m showdown.tools.label_web",
                                 description="Blind labelling in a local browser page (same files as label.py).")
    ap.add_argument("mode", choices=["main", "second", "relabel"])
    ap.add_argument("--labeller", required=True, help="your initials, stored in the labeller column")
    ap.add_argument("--input", help="override the input file")
    ap.add_argument("--output", help="override the output file")
    ap.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: any free port)")
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser; open the printed address")
    args = ap.parse_args(argv)
    app = build_app(args.mode, args.labeller.strip().upper(), args.input, args.output)
    server = serve(app, args.port)
    url = page_url(app)
    st = app.state()
    print(f"Labelling ({args.mode} mode, labeller {app.lab.labeller}): {st['done']} of {st['total']} done.")
    print(f"Open {url}")
    print("Every answer is saved at once. Stop with the page's Stop button or Ctrl+C here.")
    if not args.no_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    with app.lock:
        st = app.state()
    left = st["total"] - st["done"]
    print(f"\nStopped. {st['done']} of {st['total']} done; {left} to go. Run the same command to resume.")
    if st["error"]:
        print(st["error"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
