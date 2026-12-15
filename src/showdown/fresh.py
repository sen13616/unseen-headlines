"""Fresh-set schema, file I/O and the public redaction rule.

Two copies of the labelled fresh set exist:

* the **private** file (``data/fresh/private/labels.csv``, gitignored) holds every row
  with its full text, including the text of posts on X. It is the gold standard that
  ``analyse.py`` reads.
* the **public** file (``data/fresh/labels.csv``, committed) is made from it by
  :func:`redact`: an X row keeps its post ID, label and tags, but its text is replaced
  by the post URL. X's Developer Policy lets us share post IDs, not post text.

``freeze.py`` records the SHA-256 of both files in ``FREEZE.json``.
"""

from __future__ import annotations

import csv
import hashlib
import os
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

COLUMNS = [
    "id", "date", "published_at", "source", "source_type", "ticker", "headline",
    "url", "post_id", "label", "tags", "notes", "labeller", "carried_over",
]
# carried_over: "true" when the label was copied from an identical v1 row (docs/DECISIONS.md D70).
# Never shown while labelling: anything that reveals when or where a row came from.
HIDDEN_WHILE_LABELLING = ["date", "published_at", "source", "source_type", "url", "post_id", "carried_over"]
LABELS = ["Positive", "Neutral", "Negative", "Excluded"]
SCORED_LABELS = ["Positive", "Neutral", "Negative"]
SOURCE_TYPES = ["news", "social"]
X_SOURCE = "X"
X_URL_TEMPLATE = "https://x.com/i/status/{post_id}"   # no handle: post ID only
CHALLENGE_MARKER = "challenge"


def load_yaml(rel: str) -> dict:
    with open(ROOT / rel, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seeds() -> dict[str, int]:
    return load_yaml("config/seeds.yaml")["seeds"]


def paths() -> dict[str, Path]:
    fresh = load_yaml("config/datasets.yaml")["fresh"]
    keys = ["collected", "labels_private", "labels", "labels_second", "labels_relabel",
            "second_ids", "relabel_ids", "second_packet"]
    return {k: ROOT / fresh[k] for k in keys}


# ---------------------------------------------------------------- CSV I/O

def read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Atomic write (temp file + rename), so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in columns})
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- rules

def is_x_row(row: dict) -> bool:
    return row.get("source") == X_SOURCE or bool(row.get("post_id"))


def x_url(post_id: str) -> str:
    return X_URL_TEMPLATE.format(post_id=post_id)


def is_challenge(row: dict) -> bool:
    return CHALLENGE_MARKER in (row.get("notes") or "").lower()


def in_scored_frame(row: dict) -> bool:
    """Sampling frame for the second-labeller and relabel samples (and for scoring):
    labelled Positive/Neutral/Negative and not part of the separate challenge set."""
    return row.get("label") in SCORED_LABELS and not is_challenge(row)


def redact(rows: list[dict]) -> list[dict]:
    """Public copy of the labelled fresh set: X text replaced by the post URL."""
    out = []
    for r in rows:
        r = dict(r)
        if is_x_row(r):
            if not r.get("post_id"):
                raise ValueError(f"X row {r.get('id')} has no post_id; cannot redact")
            r["headline"] = x_url(r["post_id"])
            r["url"] = x_url(r["post_id"])
        out.append(r)
    return out
