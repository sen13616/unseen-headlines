"""Download run-time artefacts that are not committed. Run on the PC, not the Mac.

    uv run python -m showdown.tools.fetch lm_dict

``lm_dict``: the Loughran-McDonald Master Dictionary CSV (D25, D60), saved to the
gitignored ``data/external/lm_dict/``. Prints its SHA-256. If no SHA-256 is pinned
in ``config/contestants.yaml`` yet, report the printed value so it can be pinned
and committed before the freeze; if one is pinned, the download must match it.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import httpx

from showdown.common import ROOT, load_yaml, rel, sha256_bytes, utf8_stdio
from showdown.contestants.lm_dict import load_dictionary


def fetch_lm_dict(client: httpx.Client | None = None, dest: Path | None = None, cfg: dict | None = None) -> str:
    cfg = cfg or load_yaml("config/contestants.yaml")["contestants"]["lm_dict"]
    dest = Path(dest) if dest else ROOT / cfg["local_path"]
    own = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=120)
    try:
        r = client.get(cfg["direct_download"])
        r.raise_for_status()
        data = r.content
    finally:
        if own:
            client.close()
    if data[:200].lstrip().lower().startswith((b"<!doctype", b"<html")):
        raise SystemExit("Got an HTML page instead of the CSV (Google Drive warning page?). "
                         f"Download it in a browser from {cfg['download_url']} and save it as {dest}")
    with tempfile.TemporaryDirectory() as td:   # validate before keeping it
        tmp = Path(td) / "lm.csv"
        tmp.write_bytes(data)
        pos, neg = load_dictionary(tmp)
    if len(pos) < 100 or len(neg) < 500:
        raise SystemExit(f"Downloaded file parsed but looks wrong ({len(pos)} positive, {len(neg)} negative words)")
    sha = sha256_bytes(data)
    pinned = cfg.get("sha256")
    if pinned and pinned != sha:
        raise SystemExit(f"SHA-256 {sha} does not match the pinned {pinned}; not saved.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"Saved {rel(dest)} ({len(data):,} bytes; {len(pos)} positive, {len(neg)} negative words)")
    print(f"SHA-256: {sha}")
    print("Pinned in config: " + ("yes, matches" if pinned else "NO - send this SHA-256 to be pinned before the freeze"))
    return sha


def main(argv: list[str] | None = None) -> int:
    utf8_stdio()
    ap = argparse.ArgumentParser(prog="python -m showdown.tools.fetch")
    ap.add_argument("what", choices=["lm_dict"])
    ap.parse_args(argv)
    fetch_lm_dict()
    return 0


if __name__ == "__main__":
    sys.exit(main())
