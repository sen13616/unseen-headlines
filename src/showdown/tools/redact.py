"""Write the public, redacted copy of the labelled fresh set.

Reads the private labels file (full text) and writes data/fresh/labels.csv, where each
row from X keeps its post ID, label and tags but its text is replaced by the post URL
(https://x.com/i/status/<id>). News rows are unchanged. Prints the SHA-256 of both
files; freeze.py records them in FREEZE.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from showdown import fresh


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m showdown.tools.redact", description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", help="private labels file (default from config/datasets.yaml)")
    ap.add_argument("--output", help="public labels file (default from config/datasets.yaml)")
    args = ap.parse_args(argv)
    p = fresh.paths()
    src = Path(args.input) if args.input else p["labels_private"]
    dst = Path(args.output) if args.output else p["labels"]
    rows = fresh.read_rows(src)
    unlabelled = sum(1 for r in rows if not r.get("label"))
    if unlabelled:
        print(f"{unlabelled} rows are not labelled yet.", file=sys.stderr)
        return 2
    public = fresh.redact(rows)
    fresh.write_rows(dst, public, fresh.COLUMNS)
    n_x = sum(1 for r in rows if fresh.is_x_row(r))
    print(f"Wrote {len(public)} rows ({n_x} X rows redacted to post URLs).")
    print(f"private sha256 {fresh.sha256_file(src)}")
    print(f"public  sha256 {fresh.sha256_file(dst)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
