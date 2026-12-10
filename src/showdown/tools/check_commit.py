"""Refuse to commit anything private (docs/DECISIONS.md D49). Run before every commit:

    uv run python -m showdown.tools.check_commit

Fails (exit 1) if any staged, tracked, or untracked-but-not-ignored file is private:

* ``.env`` or any ``.env.*`` other than ``.env.example``;
* anything under ``data/fresh/`` except the public files (redacted ``labels.csv``,
  the second-labeller, relabel and corrections files, the sample id lists);
* backups and archives under ``data/`` (``.zip``, ``.tar``, ``.7z``, ``.bak``, ``~``,
  "copy", "(1)" …);
* ``data/external/`` (downloaded dictionaries and datasets) and ``outputs/private/``.

Untracked private files must be gitignored, not just left unstaged: one ``git add .``
would otherwise publish them. Prints paths only, never file contents.
"""

from __future__ import annotations

import fnmatch
import subprocess
import sys

from showdown.common import ROOT, utf8_stdio

PUBLIC_FRESH = {
    "data/fresh/.gitkeep",
    "data/fresh/labels.csv",
    "data/fresh/labels_second.csv",
    "data/fresh/labels_relabel.csv",
    "data/fresh/labels_corrections.csv",
    "data/fresh/samples/second_ids.txt",
    "data/fresh/samples/relabel_ids.txt",
    "data/fresh/samples/samples.json",
}
ARCHIVE_PATTERNS = ["*.zip", "*.tar", "*.tar.gz", "*.tgz", "*.gz", "*.7z", "*.rar", "*.bak", "*.backup",
                    "*.old", "*.orig", "*.tmp", "*~", "* copy*", "*(1)*"]


def private_reason(path: str) -> str | None:
    p = path.replace("\\", "/")
    name = p.rsplit("/", 1)[-1]
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return "environment file (keys)"
    if p.startswith("data/fresh/") and p not in PUBLIC_FRESH:
        return "private fresh-set file"
    if p.startswith("data/") and any(fnmatch.fnmatch(name, pat) for pat in ARCHIVE_PATTERNS):
        return "backup or archive under data/"
    if p.startswith("data/external/"):
        return "downloaded third-party data (not redistributed)"
    if p.startswith("outputs/private/"):
        return "private harness output"
    return None


def _git(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                         check=True)
    return [line for line in out.stdout.split("\0") if line]


def check() -> list[tuple[str, str, str]]:
    found = []
    groups = {
        "staged": _git("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR"),
        "tracked": _git("ls-files", "-z"),
        "untracked, not ignored": _git("ls-files", "--others", "--exclude-standard", "-z"),
    }
    for where, paths in groups.items():
        for p in paths:
            reason = private_reason(p)
            if reason:
                found.append((where, p, reason))
    return found


def main(argv: list[str] | None = None) -> int:
    utf8_stdio()
    found = check()
    if not found:
        print("check_commit: OK - nothing private is staged, tracked or un-ignored.")
        return 0
    print("check_commit: STOP - private files would be (or are) in git:")
    for where, p, reason in found:
        print(f"  [{where}] {p}  ({reason})")
    print("Unstage with `git restore --staged <path>`; make sure .gitignore covers it.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
