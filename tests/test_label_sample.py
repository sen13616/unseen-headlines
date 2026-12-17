"""Labelling, sampling and redaction tests on synthetic rows only (tmp files)."""

from __future__ import annotations

import pytest

from showdown import fresh
from showdown.tools import label as L
from showdown.tools import redact as R
from showdown.tools import sample as S

SEED = 99


def synth_rows(n: int, x_every: int = 3) -> list[dict]:
    rows = []
    for i in range(1, n + 1):
        is_x = i % x_every == 0
        rows.append({
            "id": str(i), "date": "2026-09-03", "published_at": "2026-09-03T12:00:00Z",
            "source": "X" if is_x else "SECRETOUTLET", "source_type": "social" if is_x else "news",
            "ticker": f"SYN{i}", "headline": f"Synthetic headline number {i} about SYN{i}",
            "url": f"https://x.com/i/status/{1000 + i}" if is_x else f"https://hidden.example/{i}",
            "post_id": str(1000 + i) if is_x else "", "label": "", "tags": "", "notes": "", "labeller": ""})
    return rows


class Script:
    """Feeds answers to input(); EOF when exhausted (the tool then saves and quits)."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts: list[str] = []
        self.printed: list[str] = []

    def input(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def print(self, *args, **kw):
        self.printed.append(" ".join(str(a) for a in args))

    @property
    def transcript(self) -> str:
        return "\n".join(self.printed + self.prompts)


def synth_names(n: int = 100) -> dict[str, str]:
    return {f"SYN{i}": f"Synthetic Holdings {i}" for i in range(1, n + 1)}


def build_main(tmp_path, rows, script, universe=None, names=None):
    inp, out = tmp_path / "collected.csv", tmp_path / "private_labels.csv"
    if not inp.exists():
        fresh.write_rows(inp, rows, fresh.COLUMNS)
    return L.build("main", "AS", inp, out, SEED, universe, names=names,
                   input_fn=script.input, print_fn=script.print), out


# ---------------------------------------------------------------- label.py

def test_main_labels_tags_notes_and_hides_metadata(tmp_path):
    rows = synth_rows(4)
    s = Script(["p", "15", "", "n", "", "guidance cut", "x", "", "", "not about the company", "g", "9", "7", ""])
    lab, out = build_main(tmp_path, rows, s, names=synth_names())
    assert lab.run() == 0
    saved = {r["id"]: r for r in fresh.read_rows(out)}
    order = L.main_order(rows, SEED)
    first, second, third, fourth = (saved[i] for i in order)
    assert (first["label"], first["tags"], first["labeller"]) == ("Positive", "mixed;multi-entity", "AS")
    assert (second["label"], second["notes"]) == ("Negative", "guidance cut")
    assert (third["label"], third["notes"]) == ("Excluded", "not about the company")   # reason required
    assert (fourth["label"], fourth["tags"]) == ("Neutral", "expectations")            # bad digit re-asked
    assert "All 4 rows labelled." in s.transcript
    # blind: nothing about date, source, source type, URL or post id is ever shown
    for hidden in ("SECRETOUTLET", "2026-09-03", "hidden.example", "x.com", "social", "news", "1003"):
        assert hidden not in s.transcript, hidden
    assert "Synthetic headline number" in s.transcript
    first_id = order[0]
    assert f"[1/4]  Synthetic Holdings {first_id} (SYN{first_id})" in s.transcript   # name + ticker (D78)


def test_company_label():
    assert L.company_label("DRI", {"DRI": "Darden Restaurants"}) == "Darden Restaurants (DRI)"
    assert L.company_label("ZZZ", {"DRI": "Darden Restaurants"}) == "ZZZ"          # not in the universe
    assert L.company_label("DRI", None) == "DRI"


def test_cli_main_shows_real_universe_names(monkeypatch, tmp_path):
    """main() loads names from config/universe.csv (public config, no private data)."""
    seen = {}
    monkeypatch.setattr(L.Labeller, "run", lambda self: seen.update(names=self.names, universe=self.universe) or 0)
    fresh.write_rows(tmp_path / "in.csv", synth_rows(2), fresh.COLUMNS)
    assert L.main(["main", "--labeller", "as", "--input", str(tmp_path / "in.csv"),
                   "--output", str(tmp_path / "out.csv")]) == 0
    assert L.company_label("DRI", seen["names"]) == "Darden Restaurants (DRI)"
    assert "DRI" in seen["universe"]


def test_refuses_to_overwrite_another_sessions_changes(tmp_path):
    """D79: if the labels file changed on disk since this session last saved, nothing is written."""
    rows = synth_rows(3)
    s = Script(["p", "", ""])
    lab, out = build_main(tmp_path, rows, s)
    other = fresh.read_rows(out)
    other[0]["notes"] = "written by another session"
    fresh.write_rows(out, other, fresh.COLUMNS)
    assert lab.run() == 1
    assert "changed by another labelling session" in s.transcript
    saved = fresh.read_rows(out)
    assert saved[0]["notes"] == "written by another session" and not any(r["label"] for r in saved)


def test_order_is_seeded_shuffle_and_stable():
    rows = synth_rows(30)
    a, b = L.main_order(rows, SEED), L.main_order(rows, SEED)
    assert a == b and sorted(a, key=int) == [r["id"] for r in rows] and a != [r["id"] for r in rows]
    assert L.main_order(rows, SEED + 1) != a


def test_saves_after_every_row_and_resumes(tmp_path):
    rows = synth_rows(5)
    s1 = Script(["p", "", "", "n", "", ""])                     # two rows, then EOF = quit
    lab, out = build_main(tmp_path, rows, s1)
    lab.run()
    assert sum(1 for r in fresh.read_rows(out) if r["label"]) == 2
    assert "Saved. 2 of 5 done; 3 to go." in s1.transcript
    s2 = Script(["g", "", ""])
    lab2, _ = build_main(tmp_path, rows, s2)
    lab2.run()
    order = L.main_order(rows, SEED)
    saved = {r["id"]: r for r in fresh.read_rows(out)}
    assert [saved[i]["label"] for i in order[:3]] == ["Positive", "Negative", "Neutral"]
    assert "[3/5]" in s2.transcript


def test_add_row_for_multi_entity(tmp_path):
    rows = synth_rows(3)
    s = Script(["a", "zzz", "p", "5", "", "n", "5", ""])
    lab, out = build_main(tmp_path, rows, s)
    lab.run()
    saved = fresh.read_rows(out)
    assert len(saved) == 4
    parent_id = L.main_order(rows, SEED)[0]
    parent = next(r for r in saved if r["id"] == parent_id)
    child = next(r for r in saved if r["id"] == "4")
    assert child["ticker"] == "ZZZ" and child["headline"] == parent["headline"]
    assert child["notes"] == f"added row: same text as id {parent_id}"
    assert (parent["label"], child["label"]) == ("Positive", "Negative")       # child labelled right after
    assert child["date"] == parent["date"] and child["source"] == parent["source"]
    # the order survives a restart: child still right after parent
    order = L.main_order(saved, SEED)
    assert order[order.index(parent_id) + 1] == "4"
    assert child["carried_over"] == ""


def test_added_row_with_a_note_keeps_its_parent():
    """label.py stores "added row: same text as id N; <note>"; the id must not swallow the ';'."""
    rows = synth_rows(5)
    rows.append({**rows[2], "id": "6", "ticker": "ZZZ", "notes": "added row: same text as id 3; second company"})
    order = L.main_order(rows, SEED)
    assert order[order.index("3") + 1] == "6"


def test_add_row_checks_universe(tmp_path):
    rows = synth_rows(2)
    s = Script(["a", "NOPE", "n", "q"])
    lab, out = build_main(tmp_path, rows, s, universe={"SYN1", "SYN2"})
    lab.run()
    assert len(fresh.read_rows(out)) == 2
    assert "not in config/universe.csv" in s.transcript


def test_undo(tmp_path):
    rows = synth_rows(2)
    s = Script(["p", "", "", "z", "n", "", ""])
    lab, out = build_main(tmp_path, rows, s)
    lab.run()
    first = L.main_order(rows, SEED)[0]
    assert {r["id"]: r for r in fresh.read_rows(out)}[first]["label"] == "Negative"


def test_break_prompt_every_50(tmp_path):
    rows = synth_rows(55)
    s = Script(["g", "", ""] * 50 + ["", "p", "", ""])
    lab, out = build_main(tmp_path, rows, s)
    lab.run()
    assert sum("Time for a break" in p for p in s.prompts) == 1
    assert sum(1 for r in fresh.read_rows(out) if r["label"]) == 51


def test_second_mode_reads_packet_and_writes_no_text(tmp_path):
    packet = tmp_path / "packet.csv"
    rows = synth_rows(3)
    fresh.write_rows(packet, rows, ["id", "ticker", "headline"])
    out = tmp_path / "labels_second.csv"
    s = Script(["p", "", "", "a", "n", "", "", "g", "", ""])
    lab = L.build("second", "BB", packet, out, SEED, input_fn=s.input, print_fn=s.print)
    lab.run()
    saved = fresh.read_rows(out)
    assert list(saved[0]) == L.ANSWER_COLUMNS and len(saved) == 3
    assert {r["labeller"] for r in saved} == {"BB"}
    assert "only for main mode" in s.transcript
    assert "headline" not in out.read_text(encoding="utf-8").splitlines()[0]


def test_relabel_hides_earlier_labels(tmp_path):
    rows = synth_rows(6)
    for r in rows:
        r.update(label="Positive", tags="rumour", notes="SECRETNOTE", labeller="AS")
    private = tmp_path / "private.csv"
    fresh.write_rows(private, rows, fresh.COLUMNS)
    ids = tmp_path / "relabel_ids.txt"
    ids.write_text("2\n5\n", encoding="utf-8")
    out = tmp_path / "labels_relabel.csv"
    s = Script(["n", "", "", "g", "", ""])
    lab = L.build("relabel", "AS", private, out, SEED, ids_path=ids, input_fn=s.input, print_fn=s.print)
    lab.run()
    for hidden in ("SECRETNOTE", "Positive", "SECRETOUTLET"):
        assert hidden not in s.transcript
    assert "rumour" not in "\n".join(s.printed)       # earlier tags hidden (the prompt lists all tags)
    assert {r["id"] for r in fresh.read_rows(out)} == {"2", "5"}


# ---------------------------------------------------------------- sample.py

def labelled_rows(n=130):
    rows = synth_rows(n)
    for i, r in enumerate(rows):
        r["label"] = ["Positive", "Neutral", "Negative", "Excluded"][i % 4]
        if i % 13 == 0:
            r["notes"] = "Challenge set"
    return rows


SEEDS = {"second_labeller_sample": 11, "relabel_sample": 22}


def test_samples_drawn_from_scored_frame_only():
    rows = labelled_rows()
    s = S.make_samples(rows, 60, 0.10, SEEDS)
    frame = {r["id"] for r in rows if r["label"] != "Excluded" and "challenge" not in r["notes"].lower()}
    assert s["frame_size"] == len(frame)
    assert set(s["second"]) <= frame and len(s["second"]) == 60 == len(set(s["second"]))
    assert set(s["relabel"]) <= frame and len(s["relabel"]) == round(0.10 * len(frame))
    assert s == S.make_samples(list(reversed(rows)), 60, 0.10, SEEDS)    # seeded, order-independent


def test_sampling_refuses_unfinished_or_too_small():
    rows = labelled_rows()
    rows[5]["label"] = ""
    with pytest.raises(ValueError, match="not labelled"):
        S.make_samples(rows, 60, 0.10, SEEDS)
    with pytest.raises(ValueError, match="cannot draw"):
        S.make_samples(labelled_rows(20), 100, 0.10, SEEDS)


# ---------------------------------------------------------------- redaction

def test_redact_replaces_x_text_with_post_url():
    rows = labelled_rows(6)
    public = fresh.redact(rows)
    for before, after in zip(rows, public):
        if before["source"] == "X":
            assert after["headline"] == after["url"] == f"https://x.com/i/status/{before['post_id']}"
            assert (after["label"], after["tags"], after["post_id"]) == (before["label"], before["tags"], before["post_id"])
        else:
            assert after == before
    assert rows[2]["headline"].startswith("Synthetic")                    # input untouched
    bad = dict(rows[2], post_id="")
    with pytest.raises(ValueError):
        fresh.redact([bad])


def test_redact_cli(tmp_path, capsys):
    rows = labelled_rows(6)
    src, dst = tmp_path / "private.csv", tmp_path / "public.csv"
    fresh.write_rows(src, rows, fresh.COLUMNS)
    assert R.main(["--input", str(src), "--output", str(dst)]) == 0
    text = dst.read_text(encoding="utf-8")
    assert "Synthetic headline number 3 " not in text and "https://x.com/i/status/1003" in text
    assert "Synthetic headline number 1 " in text
    out = capsys.readouterr().out
    assert f"private sha256 {fresh.sha256_file(src)}" in out and f"public  sha256 {fresh.sha256_file(dst)}" in out
