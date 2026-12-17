"""Blind labelling helper (HARNESS_SPEC §9, Labelling Guidelines "Procedure").

Shows one headline at a time with its company, as the models see it: the name from
config/universe.csv and the ticker, e.g. "Darden Restaurants (DRI)" (docs/DECISIONS.md D78).
Date, source, source type, URL and post ID are never shown. Rows come in a seeded shuffled order, every answer is saved at once
(atomic write), and a later run resumes where the last one stopped. Every 50 rows it
suggests a break.

Modes:
  main     label the collected rows. Reads data/fresh/collected.csv, writes the private
           working file data/fresh/private/labels.csv (full rows). Supports "add row"
           for a multi-entity headline: same text, another ticker, labelled next.
  second   the second labeller. Reads only the packet made by tools/sample.py (id,
           ticker, headline of the 100 sampled rows); never sees the first labels.
           Writes data/fresh/labels_second.csv (no text).
  relabel  the 10% self-consistency relabel. Earlier labels are hidden.
           Writes data/fresh/labels_relabel.csv (no text).

Keys: p positive, n negative, g neutral, x excluded; then tag digits; then an optional
note (required for x). a = add row for another ticker (main only), z = undo the last
answer, ? = help, q = save and quit.

The same sessions run in a browser with ``python -m showdown.tools.label_web`` (D77), which
uses the :class:`Labeller` below unchanged. Both refuse to save over a file that another
session changed since they last read or wrote it (D79).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from showdown import fresh
from showdown.datasets import company_names

KEYS = {"p": "Positive", "n": "Negative", "g": "Neutral", "x": "Excluded"}
TAGS = ["mixed", "relative", "sarcasm-slang", "rumour", "multi-entity", "unsure", "expectations", "analyst"]
TAG_KEYS = {str(i + 1): t for i, t in enumerate(TAGS)}
MODE_CODE = {"main": 0, "second": 1, "relabel": 2}
ANSWER_COLUMNS = ["id", "ticker", "label", "tags", "notes", "labeller"]
BREAK_EVERY = 50
ADDED_RE = re.compile(r"added row: same text as id (\d+)")

HELP = """\
  p = Positive   n = Negative   g = Neutral   x = Excluded (asks for a reason)
  a = add a row for another ticker (multi-entity: same text, different company)
  z = undo the last answer        ? = this help        q = save and quit
  After the label: tag digits, e.g. 15 for mixed + multi-entity, Enter for none:
    """ + "   ".join(f"{k} {t}" for k, t in TAG_KEYS.items())


TAG_PROMPT = "Tags [" + " ".join(f"{k}={t}" for k, t in TAG_KEYS.items()) + "] digits, Enter for none: "


class Quit(Exception):
    pass


class FileChanged(RuntimeError):
    """The output file changed on disk since this session last read or wrote it."""


class GuardedFile:
    """Atomic writes that refuse to overwrite somebody else's changes.

    Remembers the SHA-256 of the file as this session last read or wrote it. If the file
    on disk differs at the next save (another label.py or label_web.py session wrote to
    it), nothing is written and :class:`FileChanged` is raised, so neither session
    silently undoes the other's answers."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.expected = self._digest()

    def _digest(self) -> str | None:
        return fresh.sha256_file(self.path) if self.path.exists() else None

    def write(self, rows: list[dict], columns: list[str]) -> None:
        if self._digest() != self.expected:
            raise FileChanged(f"{self.path.name} was changed by another labelling session since this one "
                              f"last saved. Nothing was written. Stop this session and start it again.")
        fresh.write_rows(self.path, rows, columns)
        self.expected = self._digest()


def company_label(ticker: str, names: dict[str, str] | None) -> str:
    """'Darden Restaurants (DRI)'; the bare ticker if config/universe.csv doesn't list it."""
    name = (names or {}).get(ticker)
    return f"{name} ({ticker})" if name else ticker


def _parent_of(row: dict) -> str | None:
    m = ADDED_RE.search(row.get("notes") or "")
    return m.group(1) if m else None


def shuffled_ids(ids: list[str], seed: int, mode: str) -> list[str]:
    ordered = sorted(ids, key=_id_key)
    rng = np.random.default_rng([seed, MODE_CODE[mode]])
    return [ordered[int(i)] for i in rng.permutation(len(ordered))]


def _id_key(i: str):
    return (0, int(i), "") if str(i).isdigit() else (1, 0, str(i))


def main_order(rows: list[dict], seed: int) -> list[str]:
    """Seeded shuffle of the collected rows; each added row sits right after its parent."""
    children: dict[str, list[str]] = {}
    base = []
    for r in rows:
        parent = _parent_of(r)
        if parent:
            children.setdefault(parent, []).append(r["id"])
        else:
            base.append(r["id"])
    order = []

    def visit(i: str):
        order.append(i)
        for c in sorted(children.get(i, []), key=_id_key):
            visit(c)

    for i in shuffled_ids(base, seed, "main"):
        visit(i)
    known = set(order)
    order += [r["id"] for r in rows if r["id"] not in known]   # orphans, if a parent id was edited away
    return order


class Labeller:
    def __init__(self, mode: str, items: list[dict], order: list[str], save: Callable[[], None],
                 answers: dict[str, dict], labeller: str, *, universe: set[str] | None = None,
                 names: dict[str, str] | None = None,
                 input_fn: Callable[[str], str] = input, print_fn: Callable[..., None] = print):
        self.mode, self.items, self.order, self.save = mode, items, order, save
        self.answers = answers                  # id -> answer row (label, tags, notes, ...)
        self.by_id = {r["id"]: r for r in items}
        self.labeller = labeller
        self.universe = universe
        self.names = names                      # ticker -> company name (config/universe.csv)
        self.ask, self.say = input_fn, print_fn
        self.history: list[tuple[str, dict | None]] = []   # (id, previous answer) for undo
        self.session_count = 0

    # ---------------------------------------------------------------- helpers
    def todo(self) -> list[str]:
        return [i for i in self.order if not (self.answers.get(i) or {}).get("label")]

    def current(self) -> dict | None:
        """The next row to label, or None when every row has a label."""
        todo = self.todo()
        return self.by_id[todo[0]] if todo else None

    def company(self, ticker: str) -> str:
        return company_label(ticker, self.names)

    def is_added(self, item: dict) -> bool:
        return _parent_of(item) is not None

    def prompt(self, text: str) -> str:
        try:
            return self.ask(text).strip()
        except EOFError:
            raise Quit from None

    def show(self, item: dict, done: int, total: int) -> None:
        # Only the ticker and the text. Never date, source, source_type, url or post_id.
        self.say("")
        self.say(f"[{done + 1}/{total}]  {self.company(item['ticker'])}")
        self.say(f"  {item['headline']}")

    # ---------------------------------------------------------------- actions
    def ask_tags(self) -> str:
        while True:
            raw = self.prompt(TAG_PROMPT).replace(" ", "").replace(",", "")
            if raw == "?":
                self.say("    " + "   ".join(f"{k} {t}" for k, t in TAG_KEYS.items()))
                continue
            if all(c in TAG_KEYS for c in raw):
                return ";".join(TAG_KEYS[c] for c in sorted(set(raw), key=raw.index))
            self.say("  Use digits 1-8 only.")

    def ask_note(self, required: bool) -> str:
        while True:
            note = self.prompt("Exclusion reason (required): " if required else "Note (Enter for none): ")
            if note or not required:
                return note
            self.say("  An excluded row needs a reason.")

    def add_row(self, parent: dict) -> None:
        ticker = self.prompt("Ticker for the extra row (Enter to cancel): ").upper()
        if not ticker:
            return
        if ticker == parent["ticker"].upper():
            self.say("  That's this row's ticker already.")
            return
        if self.universe is not None and ticker not in self.universe:
            if self.prompt(f"  {ticker} is not in config/universe.csv. Add anyway? [y/N] ").lower() != "y":
                return
        new_id = self.add_row_for(parent, ticker)
        self.say(f"  Added row {new_id} for {self.company(ticker)}. It comes up right after this one.")

    def add_row_for(self, parent: dict, ticker: str) -> str:
        """Multi-entity: a new row with the parent's text and another ticker, placed right
        after the parent (and its earlier added rows). Main mode only. Returns its id."""
        if self.mode != "main":
            raise ValueError("Adding rows is only for main mode.")
        ticker = ticker.strip().upper()
        if not ticker or ticker == parent["ticker"].upper():
            raise ValueError("The extra row needs a different ticker.")
        new_id = str(max(int(r["id"]) for r in self.items if str(r["id"]).isdigit()) + 1)
        row = {**parent, "id": new_id, "ticker": ticker, "label": "", "tags": "", "labeller": "",
               "carried_over": "", "notes": f"added row: same text as id {parent['id']}"}
        siblings = [k for k, r in enumerate(self.items)
                    if r["id"] == parent["id"] or _parent_of(r) == parent["id"]]
        self.items.insert(max(siblings) + 1, row)
        self.by_id[new_id] = row
        self.answers[new_id] = row
        k = self.order.index(parent["id"])
        while k + 1 < len(self.order) and _parent_of(self.by_id[self.order[k + 1]]) == parent["id"]:
            k += 1
        self.order.insert(k + 1, new_id)
        self.save()
        return new_id

    def undo(self) -> None:
        undone = self.undo_last()
        if undone is None:
            self.say("  Nothing to undo in this session.")
        else:
            self.say(f"  Undone. Row {self.order.index(undone['id']) + 1} comes back next.")

    def undo_last(self) -> dict | None:
        """Take back this session's last answer. Returns {id, label, tags, notes} as it was
        answered, or None if there is nothing to undo."""
        if not self.history:
            return None
        i, prev = self.history.pop()
        was = {k: (self.answers.get(i) or {}).get(k, "") for k in ("label", "tags", "notes")}
        if self.mode == "main":
            self.answers[i].update(prev)
        else:
            self.answers.pop(i, None)
        self.session_count -= 1
        self.save()
        return {"id": i, **was}

    def answer(self, item: dict, label: str, tags: str, note: str) -> bool:
        """Record and save one answer. True when a break is due (every BREAK_EVERY answers
        this session, unless nothing is left)."""
        self.record(item, label, tags, note)
        self.session_count += 1
        return self.session_count % BREAK_EVERY == 0 and bool(self.todo())

    def record(self, item: dict, label: str, tags: str, note: str) -> None:
        i = item["id"]
        if self.mode == "main":
            row = self.answers[i]
            self.history.append((i, {k: row.get(k, "") for k in ("label", "tags", "notes", "labeller")}))
            marker = row.get("notes") or ""
            row.update(label=label, tags=tags, labeller=self.labeller,
                       notes="; ".join(x for x in (marker, note) if x))
        else:
            self.history.append((i, None))
            self.answers[i] = {"id": i, "ticker": item["ticker"], "label": label, "tags": tags,
                               "notes": note, "labeller": self.labeller}
        self.save()

    # ---------------------------------------------------------------- loop
    def run(self) -> int:
        total = len(self.order)
        self.say(f"{self.mode} mode, labeller {self.labeller}. {total - len(self.todo())} of {total} done. "
                 f"Type ? for keys.")
        try:
            while True:
                todo = self.todo()
                if not todo:
                    self.say(f"\nAll {len(self.order)} rows labelled.")
                    return 0
                total = len(self.order)
                item = self.by_id[todo[0]]
                self.show(item, total - len(todo), total)
                key = self.prompt("Label [p/n/g/x]  a add row  z undo  ? help  q quit: ").lower()
                if key == "q":
                    raise Quit
                if key == "?":
                    self.say(HELP)
                    continue
                if key == "z":
                    self.undo()
                    continue
                if key == "a":
                    if self.mode != "main":
                        self.say("  Adding rows is only for main mode.")
                    else:
                        self.add_row(item)
                    continue
                if key not in KEYS:
                    self.say("  Unknown key. Type ? for help.")
                    continue
                label = KEYS[key]
                tags = self.ask_tags()
                note = self.ask_note(required=label == "Excluded")
                if self.answer(item, label, tags, note):
                    ans = self.prompt(f"\n{self.session_count} rows this session. Time for a break, and re-read "
                                      f"the decision rules. Enter to go on, q to quit: ").lower()
                    if ans == "q":
                        raise Quit
        except FileChanged as e:
            self.say(f"\n{e}")
            return 1
        except (Quit, KeyboardInterrupt):
            try:
                self.save()
            except FileChanged as e:
                self.say(f"\n{e}")
                return 1
            left = len(self.todo())
            self.say(f"\nSaved. {len(self.order) - left} of {len(self.order)} done; {left} to go. "
                     f"Run the same command to resume.")
            return 0


# ===================================================================== setup per mode

def read_ids(path: Path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def build(mode: str, labeller: str, inp: Path | None, out: Path | None, seed: int,
          universe: set[str] | None = None, ids_path: Path | None = None,
          names: dict[str, str] | None = None, **io) -> Labeller:
    p = fresh.paths()
    if mode == "main":
        inp, out = Path(inp or p["collected"]), Path(out or p["labels_private"])
        if out.exists():
            rows = fresh.read_rows(out)
        else:
            rows = [{c: r.get(c, "") for c in fresh.COLUMNS} for r in fresh.read_rows(inp)]
            fresh.write_rows(out, rows, fresh.COLUMNS)
        answers = {r["id"]: r for r in rows}
        lab = Labeller(mode, rows, main_order(rows, seed), lambda: None, answers, labeller,
                       universe=universe, names=names, **io)
        guard = GuardedFile(out)
        lab.save = lambda: guard.write(lab.items, fresh.COLUMNS)
        return lab

    if mode == "second":
        items = fresh.read_rows(Path(inp or p["second_packet"]))
        out = Path(out or p["labels_second"])
    elif mode == "relabel":
        ids = set(read_ids(Path(ids_path or p["relabel_ids"])))
        source = fresh.read_rows(Path(inp or p["labels_private"]))
        # Strip the earlier answers before they reach the session.
        items = [{"id": r["id"], "ticker": r["ticker"], "headline": r["headline"]} for r in source if r["id"] in ids]
        missing = ids - {r["id"] for r in items}
        if missing:
            raise SystemExit(f"{len(missing)} relabel ids not found in the labels file")
        out = Path(out or p["labels_relabel"])
    else:
        raise SystemExit(f"unknown mode {mode}")
    answers = {r["id"]: r for r in fresh.read_rows(out)} if out.exists() else {}
    order = shuffled_ids([r["id"] for r in items], seed, mode)
    lab = Labeller(mode, items, order, lambda: None, answers, labeller, names=names, **io)
    guard = GuardedFile(out)
    lab.save = lambda: guard.write([lab.answers[i] for i in sorted(lab.answers, key=_id_key)], ANSWER_COLUMNS)
    return lab


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m showdown.tools.label", description="Blind labelling helper.")
    ap.add_argument("mode", choices=["main", "second", "relabel"])
    ap.add_argument("--labeller", required=True, help="your initials, stored in the labeller column")
    ap.add_argument("--input", help="override the input file")
    ap.add_argument("--output", help="override the output file")
    args = ap.parse_args(argv)
    names = company_names()
    lab = build(args.mode, args.labeller.strip().upper(), args.input, args.output,
                fresh.seeds()["label_shuffle"], set(names), names=names)
    return lab.run()


if __name__ == "__main__":
    sys.exit(main())
