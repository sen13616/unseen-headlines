"""label_web.py tests: a real server on 127.0.0.1, synthetic rows in tmp files only."""

from __future__ import annotations

import http.client
import json
import re
import threading

import pytest

from showdown import fresh
from showdown.tools import label as L
from showdown.tools import label_web as W
from test_label_sample import SEED, Script, synth_names, synth_rows

NAMES = synth_names()
# Distinctive values in every hidden column, so a leak would be easy to spot.
HIDDEN = ("2026-09-03", "12:00:00Z", "SECRETOUTLET", "hidden.example", "x.com/i/status", "\"social\"", "\"news\"")


class Client:
    def __init__(self, app: W.App, port: int):
        self.app, self.port = app, port

    def request(self, method, path, body=None, *, token=True, host=None, origin="default", ctype="application/json"):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Host": host or self.app.host}
        if token:
            headers["X-Label-Token"] = self.app.token
        if origin == "default":
            origin = self.app.origin
        if origin:
            headers["Origin"] = origin
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = ctype
        conn.request(method, path, body=data, headers=headers)
        r = conn.getresponse()
        raw = r.read().decode("utf-8")
        conn.close()
        return r.status, dict(r.getheaders()), raw

    def api(self, path, body=None, **kw):
        status, _, raw = self.request("GET" if body is None else "POST", path, body, **kw)
        return status, json.loads(raw)

    def state(self):
        return self.api("/api/state")[1]["state"]

    def answer(self, label, tags=(), reason="", reason_text="", note="", ref=None):
        ref = ref or self.state()["item"]["ref"]
        return self.api("/api/answer", {"ref": ref, "label": label, "tags": list(tags), "reason": reason,
                                        "reason_text": reason_text, "note": note})


def start(app: W.App):
    server = W.serve(app)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, Client(app, server.server_address[1])


@pytest.fixture
def files(tmp_path):
    def make(n=6):
        rows = synth_rows(n)
        inp, out = tmp_path / "collected.csv", tmp_path / "private_labels.csv"
        fresh.write_rows(inp, rows, fresh.COLUMNS)
        return rows, inp, out
    return make


@pytest.fixture
def web(files):
    servers = []

    def make(n=6, mode="main", **kw):
        rows, inp, out = files(n)
        inp, out = kw.pop("inp", inp), kw.pop("out", out)
        app = W.build_app(mode, "AS", inp, out, seed=SEED, names=NAMES, token="tok-" + "a" * 40, **kw)
        server, client = start(app)
        servers.append(server)
        return rows, out, client
    yield make
    for s in servers:
        s.shutdown()
        s.server_close()


def by_id(path):
    return {r["id"]: r for r in fresh.read_rows(path)}


# ---------------------------------------------------------------- access and isolation

def test_binds_to_localhost_only(web):
    _, _, c = web()
    assert c.app.host.startswith("127.0.0.1:") and c.app.origin == f"http://{c.app.host}"


def test_page_needs_token_and_host_and_loads_nothing_from_elsewhere(web):
    _, _, c = web()
    assert c.request("GET", "/", token=False)[0] == 403                       # no ?t=
    assert c.request("GET", "/?t=wrong", token=False)[0] == 403
    assert c.request("GET", f"/?t={c.app.token}", host="evil.example:80")[0] == 403   # DNS rebinding
    status, headers, page = c.request("GET", f"/?t={c.app.token}", token=False)
    assert status == 200
    policy = headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "connect-src 'self'" in policy and "font-src 'none'" in policy
    nonce = re.search(r"'nonce-([^']+)'", policy).group(1)
    # Self-contained: no external address, stylesheet link, import, url() or src attribute.
    assert not re.search(r"https?://|//[a-z0-9.-]+\.[a-z]{2,}/", page, re.I)
    assert not re.search(r"<link\b|@import|url\(|\bsrc\s*=", page, re.I)
    assert page.count("<script") == page.count(f'<script nonce="{nonce}"') == 1
    assert page.count("<style") == page.count(f'<style nonce="{nonce}"') == 1
    assert headers["Cache-Control"] == "no-store" and headers["X-Frame-Options"] == "DENY"
    # The page itself holds no row: the text arrives through the API.
    assert "Synthetic headline number" not in page


def test_api_needs_token_same_origin_and_json(web):
    _, out, c = web()
    before = out.read_bytes()
    ref = c.state()["item"]["ref"]
    body = {"ref": ref, "label": "Positive"}
    assert c.api("/api/state", token=False)[0] == 403
    assert c.api("/api/answer", body, token=False)[0] == 403
    assert c.api("/api/answer", body, origin="https://evil.example")[0] == 403
    assert c.api("/api/answer", body, host="localhost:1")[0] == 403
    assert c.request("POST", "/api/answer", body, ctype="text/plain")[0] == 415
    assert c.api("/api/nope", {})[0] == 404
    assert out.read_bytes() == before


def test_state_shows_only_company_and_text(web):
    rows, _, c = web()
    first = L.main_order(rows, SEED)[0]
    status, raw_headers, raw = c.request("GET", "/api/state")
    item = json.loads(raw)["state"]["item"]
    assert set(item) == {"ref", "company", "text", "added"}
    assert item["company"] == f"Synthetic Holdings {first} (SYN{first})"
    assert item["text"] == f"Synthetic headline number {first} about SYN{first}"
    assert item["ref"] != first and '"id"' not in raw
    for hidden in HIDDEN:
        assert hidden not in raw, hidden


# ---------------------------------------------------------------- same logic as label.py

def test_order_matches_label_py_and_every_answer_is_saved(web):
    rows, out, c = web(6)
    seen = []
    for k in range(6):
        st = c.state()
        assert (st["done"], st["total"]) == (k, 6)
        seen.append(st["item"]["text"])
        status, resp = c.answer(["Positive", "Neutral", "Negative"][k % 3])
        assert status == 200
        assert sum(1 for r in fresh.read_rows(out) if r["label"]) == k + 1     # saved at once
    order = L.main_order(rows, SEED)
    text = {r["id"]: r["headline"] for r in rows}
    assert seen == [text[i] for i in order]
    final = c.state()
    assert final["item"] is None and final["done"] == 6
    assert {r["labeller"] for r in fresh.read_rows(out)} == {"AS"}


def test_tags_reasons_and_notes(web):
    rows, out, c = web(4)
    order = L.main_order(rows, SEED)
    assert c.answer("Excluded")[0] == 400                                       # a reason is required
    assert c.answer("Excluded", reason="made up")[0] == 400
    assert c.answer("Maybe")[0] == 400
    assert c.answer("Positive", tags=["nonsense"])[0] == 400
    assert c.answer("Positive", note="added row: same text as id 3")[0] == 400   # reserved marker
    assert c.answer("Positive", note="x" * 501)[0] == 400
    assert not any(r["label"] for r in fresh.read_rows(out))
    assert c.answer("Excluded", tags=["unsure"], reason="spam", reason_text=" telegram\ngroup ",
                    note="seen twice")[0] == 200
    assert c.answer("Positive", tags=["analyst", "mixed"], reason="spam", note="")[0] == 200   # reason ignored
    assert c.answer("Negative", note="guidance cut")[0] == 200
    saved = by_id(out)
    a, b, d = (saved[i] for i in order[:3])
    assert (a["label"], a["tags"], a["notes"]) == ("Excluded", "unsure", "spam: telegram group; seen twice")
    assert (b["label"], b["tags"], b["notes"]) == ("Positive", "mixed;analyst", "")   # label.py's tag order
    assert (d["label"], d["notes"]) == ("Negative", "guidance cut")


def test_a_stale_page_cannot_label_the_wrong_row(web):
    _, out, c = web(3)
    old_ref = c.state()["item"]["ref"]
    assert c.answer("Positive")[0] == 200
    status, resp = c.answer("Negative", ref=old_ref)
    assert status == 409 and "out of date" in resp["error"]
    assert sorted(r["label"] for r in fresh.read_rows(out)) == ["", "", "Positive"]


def test_undo_brings_the_row_back_with_its_answer(web):
    rows, out, c = web(3)
    first = L.main_order(rows, SEED)[0]
    st0 = c.state()
    assert c.api("/api/undo", {})[1]["message"] == "Nothing to undo in this session."
    c.answer("Positive", tags=["mixed", "rumour"], note="n1")
    status, resp = c.api("/api/undo", {})
    assert status == 200 and resp["prefill"] == {"label": "Positive", "tags": ["mixed", "rumour"]}
    assert resp["state"]["item"]["ref"] == st0["item"]["ref"] and resp["state"]["can_undo"] is False
    assert by_id(out)[first]["label"] == "" and by_id(out)[first]["notes"] == ""


def test_add_row_is_linked_to_its_parent_and_comes_next(web):
    rows, out, c = web(4)
    parent = L.main_order(rows, SEED)[0]
    ref = c.state()["item"]["ref"]
    assert c.api("/api/add_row", {"ref": ref, "ticker": f"syn{parent}"})[0] == 400     # same ticker
    assert c.api("/api/add_row", {"ref": ref, "ticker": "<b>"})[0] == 400
    status, resp = c.api("/api/add_row", {"ref": ref, "ticker": "ZZZQ"})
    assert status == 409 and resp["needs_confirm"] and len(fresh.read_rows(out)) == 4   # not in the universe
    status, resp = c.api("/api/add_row", {"ref": ref, "ticker": "syn50"})
    assert status == 200 and "Synthetic Holdings 50 (SYN50)" in resp["message"]
    assert resp["state"]["item"]["ref"] == ref and resp["state"]["total"] == 5         # still on the parent
    child = by_id(out)["5"]
    assert (child["ticker"], child["notes"]) == ("SYN50", f"added row: same text as id {parent}")
    c.answer("Positive", tags=["multi-entity"])
    st = c.state()
    assert st["item"]["company"] == "Synthetic Holdings 50 (SYN50)" and st["item"]["added"] is True
    c.answer("Negative", tags=["multi-entity"], note="other side of the deal")
    assert by_id(out)["5"]["notes"] == f"added row: same text as id {parent}; other side of the deal"
    order = L.main_order(fresh.read_rows(out), SEED)                                    # survives a restart
    assert order[order.index(parent) + 1] == "5"


def test_break_reminder_every_50(web):
    _, _, c = web(55)
    due = [c.answer("Neutral")[1]["break_due"] for _ in range(51)]
    assert due[49] is True and sum(due) == 1


def test_second_and_relabel_modes(web, tmp_path):
    rows = synth_rows(3)
    packet = tmp_path / "packet.csv"
    fresh.write_rows(packet, rows, ["id", "ticker", "headline"])
    _, out2, c2 = web(mode="second", inp=packet, out=tmp_path / "labels_second.csv")
    ref = c2.state()["item"]["ref"]
    assert c2.api("/api/add_row", {"ref": ref, "ticker": "SYN9"})[0] == 400          # main mode only
    for _ in range(3):
        assert c2.answer("Neutral")[0] == 200
    saved = fresh.read_rows(out2)
    assert list(saved[0]) == L.ANSWER_COLUMNS and len(saved) == 3
    assert "Synthetic headline" not in out2.read_text(encoding="utf-8")

    labelled = synth_rows(6)
    for r in labelled:
        r.update(label="Positive", tags="rumour", notes="SECRETNOTE", labeller="AS")
    private = tmp_path / "private.csv"
    fresh.write_rows(private, labelled, fresh.COLUMNS)
    ids = tmp_path / "relabel_ids.txt"
    ids.write_text("2\n5\n", encoding="utf-8")
    _, out3, c3 = web(mode="relabel", inp=private, out=tmp_path / "labels_relabel.csv", ids_path=ids)
    _, _, raw = c3.request("GET", "/api/state")
    assert "SECRETNOTE" not in raw and "Positive" not in raw and "rumour" not in raw
    c3.answer("Negative")
    c3.answer("Neutral")
    assert {r["id"] for r in fresh.read_rows(out3)} == {"2", "5"}


# ---------------------------------------------------------------- label.py and label_web.py together

def test_label_py_resumes_where_the_web_page_stopped(web):
    rows, out, c = web(4)
    c.answer("Positive")
    c.answer("Negative")
    order = L.main_order(rows, SEED)
    s = Script(["g", "", ""])
    lab = L.build("main", "AS", out.parent / "collected.csv", out, SEED, names=NAMES,
                  input_fn=s.input, print_fn=s.print)
    lab.run()
    assert f"[3/4]  Synthetic Holdings {order[2]} (SYN{order[2]})" in s.transcript
    assert [by_id(out)[i]["label"] for i in order[:3]] == ["Positive", "Negative", "Neutral"]


def test_neither_tool_overwrites_the_other(web):
    """D79: label.py saves while the page is open; the page's next save is refused."""
    rows, out, c = web(4)
    order = L.main_order(rows, SEED)
    c.answer("Positive")
    s = Script(["n", "", ""])
    lab = L.build("main", "AS", out.parent / "collected.csv", out, SEED, input_fn=s.input, print_fn=s.print)
    lab.run()                                                     # label.py labels the second row
    status, resp = c.answer("Neutral")
    assert status == 409 and "changed by another labelling session" in resp["error"]
    assert resp["state"]["error"]
    assert c.api("/api/undo", {})[0] == 409                      # every later write is refused too
    saved = by_id(out)
    assert [saved[i]["label"] for i in order[:3]] == ["Positive", "Negative", ""]


# ---------------------------------------------------------------- no row text outside the labels file

def test_console_never_shows_row_text(files, monkeypatch, capsys):
    rows, inp, out = files(4)
    captured = {}
    real_serve = W.serve

    def spy(app, port=0):
        server = real_serve(app, port)
        captured["client"] = Client(app, server.server_address[1])
        captured["ready"].set()
        return server

    captured["ready"] = threading.Event()
    monkeypatch.setattr(W, "serve", spy)
    opened = []
    monkeypatch.setattr(W.webbrowser, "open", lambda url: opened.append(url))
    result = {}
    t = threading.Thread(target=lambda: result.update(rc=W.main(
        ["main", "--labeller", "as", "--input", str(inp), "--output", str(out), "--no-browser"])), daemon=True)
    t.start()
    assert captured["ready"].wait(10)
    c = captured["client"]
    c.answer("Excluded", reason="roundup", note="private note text")
    c.api("/api/undo", {})
    c.answer("Positive")
    c.api("/api/add_row", {"ref": c.state()["item"]["ref"], "ticker": "AAPL"})
    c.answer("Bogus")
    c.request("GET", "/nothing-here")
    c.api("/api/stop", {})
    t.join(10)
    assert result["rc"] == 0 and opened == []
    console = capsys.readouterr()
    text = console.out + console.err
    assert "of 4 done" in text and "127.0.0.1" in text
    for r in rows:
        assert r["headline"] not in text
    for leak in ("Synthetic headline", "private note text", "GET /", "POST /", *HIDDEN):
        assert leak not in text, leak


# ---------------------------------------------------------------- sidebar = Guidelines v1.1

def test_sidebar_matches_the_guidelines():
    doc = (fresh.ROOT / "docs/LABELLING_GUIDELINES.md").read_text(encoding="utf-8")
    assert f"Version {W.GUIDELINES_VERSION}" in doc
    assert W.CORE_QUESTION.lower() in doc.lower()
    rules_section = doc.split("## Decision rules", 1)[1].split("\n## ", 1)[0]
    titles = re.findall(r"^\d+\. \*\*(.+?)\.\*\*", rules_section, re.M)
    assert titles == [t for t, _ in W.RULES] and len(titles) == 12
    tag_rows = re.findall(r"^\| `([a-z-]+)` \| (.+?) \| (?:Yes|No) \|$", doc, re.M)
    assert dict(tag_rows) == W.TAG_HELP and [t for t, _ in tag_rows] == L.TAGS
    assert "Promotional or spam posts" in rules_section and "spam" in W.REASONS
    assert {k: v for k, v in W.LABEL_KEYS.items()} == L.KEYS
