"""Disk cache of every contestant call (HARNESS_SPEC §2, docs/DECISIONS.md D51).

The key is the SHA-256 of the canonical JSON of (contestant, model ID, settings,
prompt version and prompt SHA-256, ticker, company name, input text, run index). Re-running never
re-bills a cached call, and a fresh clone with the committed cache regenerates
every result without an API call (§14).

One JSON file per call: ``outputs/cache/<contestant>/<key>.json``. A record never
stores the input text, only its SHA-256 (D41(4)). Raw model output is stored when
it parsed (it is then just ``{"label", "confidence"}``) or when the input text is
public. Otherwise (a parse failure on an X post or a PhraseBank sentence, whose
output might quote the input) the raw output goes to the gitignored
``outputs/private/raw/`` and the record keeps only its SHA-256.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from showdown.common import ROOT, atomic_write_json, canonical_json, sha256_text

CACHE_DIR = ROOT / "outputs" / "cache"
PRIVATE_RAW_DIR = ROOT / "outputs" / "private" / "raw"


class PrivacyError(RuntimeError):
    pass


def make_key(*, contestant: str, model: str, settings: dict, prompt_version: str | None,
             prompt_sha256: str | None, ticker: str | None, company_name: str | None, text: str,
             run_index: int | str) -> str:
    fields = {
        "contestant": contestant,
        "model": model,
        "settings": settings,
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha256,
        "ticker": ticker,
        "company_name": company_name,
        "input_sha256": sha256_text(text),
        "run_index": run_index,
    }
    return sha256_text(canonical_json(fields))


class Cache:
    def __init__(self, root: Path = CACHE_DIR, private_root: Path = PRIVATE_RAW_DIR):
        self.root = Path(root)
        self.private_root = Path(private_root)

    def path(self, namespace: str, key: str) -> Path:
        return self.root / namespace / f"{key}.json"

    def get(self, namespace: str, key: str) -> dict | None:
        p = self.path(namespace, key)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def put(self, namespace: str, key: str, record: dict, *, guard_text: str | None) -> None:
        """Write a record. ``guard_text`` is the input text of a non-public item (X post,
        PhraseBank): the write is refused if it appears anywhere in the record."""
        if guard_text is not None:
            blob = canonical_json(record)
            probe = guard_text.strip()
            if len(probe) >= 8 and (probe in blob or json.dumps(probe, ensure_ascii=False)[1:-1] in blob):
                raise PrivacyError(f"cache record {namespace}/{key} would contain non-public input text")
        atomic_write_json(self.path(namespace, key), record)

    def put_private_raw(self, namespace: str, key: str, attempt: int, raw: str) -> str:
        p = self.private_root / namespace / f"{key}.{attempt}.json"
        atomic_write_json(p, {"key": key, "attempt": attempt, "raw": raw})
        return sha256_text(raw)


def store_raw(cache: Cache, namespace: str, key: str, attempt: int, raw: str | None,
              *, parsed: bool, public_text: bool) -> dict[str, Any]:
    """Decide where a raw response goes; returns the fields for the cache record."""
    if raw is None:
        return {"raw": None, "raw_sha256": None, "raw_private": False}
    if parsed or public_text:
        return {"raw": raw, "raw_sha256": sha256_text(raw), "raw_private": False}
    return {"raw": None, "raw_sha256": cache.put_private_raw(namespace, key, attempt, raw), "raw_private": True}
