"""The frozen LLM prompt (HARNESS_SPEC §4).

``prompts/<version>/system.txt`` and ``user.txt`` are read as UTF-8 bytes and must
not contain a carriage return: a CRLF checkout on Windows would silently change
the text sent to the models (``.gitattributes`` prevents it; this check proves it).
Each file ends with one newline, which is removed.

``user.txt`` names the company as ``{company_name} (ticker: {ticker})`` (the "company
span") and the item text as ``{headline}``. Both are filled in one pass, so a headline
that itself contains ``{ticker}`` is never re-expanded, and the JSON braces in the
template are left alone (no ``str.format``). An item with no ticker (PhraseBank) gets
``N/A`` in place of the whole span, i.e. ``Company: N/A``. An item with a ticker must
have a company name: there is no silent fallback to the ticker alone.
docs/DECISIONS.md D58, D63, D64.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from showdown.common import ROOT, canonical_json, sha256_text

PROMPTS_DIR = ROOT / "prompts"
PLACEHOLDERS = ("{ticker}", "{company_name}", "{headline}")
COMPANY_SPAN = "{company_name} (ticker: {ticker})"
NO_COMPANY = "N/A"  # PhraseBank items have no company: "Company: N/A"
_PATTERN = re.compile(re.escape(COMPANY_SPAN) + r"|\{headline\}")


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

    def render(self, *, ticker: str | None, company_name: str | None, headline: str) -> str:
        if ticker:
            if not (company_name or "").strip():
                raise PromptError(f"no company name for ticker {ticker}; refusing to send the ticker alone")
            company = f"{company_name} (ticker: {ticker})"
        elif company_name:
            raise PromptError(f"company name {company_name!r} given without a ticker")
        else:
            company = NO_COMPANY
        values = {COMPANY_SPAN: company, "{headline}": headline}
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
    if user.count(COMPANY_SPAN) != 1:
        raise PromptError(f"user.txt must contain {COMPANY_SPAN!r} exactly once")
    return Prompt(version=version, system=system, user_template=user)
