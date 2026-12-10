"""The frozen LLM prompt (HARNESS_SPEC §4).

``prompts/<version>/system.txt`` and ``user.txt`` are read as UTF-8 bytes and must
not contain a carriage return: a CRLF checkout on Windows would silently change
the text sent to the models (``.gitattributes`` prevents it; this check proves it).
Each file ends with one newline, which is removed. In ``user.txt`` the two
placeholders ``{ticker}`` and ``{headline}`` are filled in one pass, so a headline
that itself contains ``{ticker}`` is never re-expanded, and the JSON braces in the
template are left alone (no ``str.format``). docs/DECISIONS.md D58.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from showdown.common import ROOT, canonical_json, sha256_text

PROMPTS_DIR = ROOT / "prompts"
PLACEHOLDERS = ("{ticker}", "{headline}")
NO_TICKER = "N/A"   # PhraseBank items have no ticker (HARNESS_SPEC §4)
_PATTERN = re.compile(r"\{ticker\}|\{headline\}")


class PromptError(ValueError):
    pass


@dataclass(frozen=True)
class Prompt:
    version: str
    system: str
    user_template: str

    @property
    def sha256(self) -> str:
        return sha256_text(canonical_json({"system": self.system, "user": self.user_template}))

    def render(self, ticker: str | None, headline: str) -> str:
        values = {"{ticker}": ticker or NO_TICKER, "{headline}": headline}
        return _PATTERN.sub(lambda m: values[m.group(0)], self.user_template)


def _read(path: Path) -> str:
    raw = path.read_bytes()
    if b"\r" in raw:
        raise PromptError(f"{path.name} contains a carriage return (CRLF checkout?); refusing to use it")
    text = raw.decode("utf-8")
    if not text.endswith("\n") or text.endswith("\n\n"):
        raise PromptError(f"{path.name} must end with exactly one newline")
    return text[:-1]


def load_prompt(version: str = "v1", root: Path = PROMPTS_DIR) -> Prompt:
    d = Path(root) / version
    system, user = _read(d / "system.txt"), _read(d / "user.txt")
    for ph in PLACEHOLDERS:
        if system.count(ph):
            raise PromptError(f"system.txt must not contain {ph}")
        if user.count(ph) != 1:
            raise PromptError(f"user.txt must contain {ph} exactly once")
    return Prompt(version=version, system=system, user_template=user)
