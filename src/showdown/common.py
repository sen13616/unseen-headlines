"""Small shared helpers: config, .env, hashing, atomic writes, UTF-8 console.

Everything here must behave identically on macOS (development) and Windows 11
(the run PC, docs/DECISIONS.md D43): paths are ``pathlib``, files are read and
written as UTF-8 with ``\\n`` line endings, and replacing a file retries briefly
because Windows (antivirus, indexer) can hold a new file open for a moment.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from showdown.fresh import ROOT, load_yaml  # noqa: F401  (re-exported)

ENV_PATH = ROOT / ".env"


def utf8_stdio() -> None:
    """Make stdout/stderr UTF-8 so headlines and symbols print on any Windows console
    or redirect (the default there can be cp1252, which raises on e.g. '−')."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if (stream.encoding or "").lower().replace("-", "") != "utf8":
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):  # not a TextIOWrapper (e.g. pytest capture)
            pass


def load_env(path: Path | None = None) -> dict[str, str]:
    """Read keys from ``.env`` (never printed or logged). ``utf-8-sig`` drops the byte-order
    mark some Windows editors write, which would otherwise corrupt the first key's name.
    Process environment variables fill in anything the file doesn't set."""
    path = ENV_PATH if path is None else Path(path)
    values: dict[str, str] = {}
    if path.exists():
        values = {k: v for k, v in dotenv_values(path, encoding="utf-8-sig").items() if v}
    for k, v in os.environ.items():
        values.setdefault(k, v)
    return values


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _replace(src: str, dst: Path, tries: int = 10) -> None:
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:  # Windows: target briefly locked by another process
            if i == tries - 1:
                raise
            time.sleep(0.05 * (i + 1))


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file in the same folder, then rename, so a crash never leaves
    half a file. ``newline=""`` keeps ``\\n`` as ``\\n`` on Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        _replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def rel(path: Path) -> str:
    """Repo-relative POSIX path for messages and logs (absolute if outside the repo)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)
