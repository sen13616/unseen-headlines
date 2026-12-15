"""Phase 0 scaffold checks: configs parse, contestants and seeds are as specified,
the smoke set is well formed, and no secret-looking strings are in the repo."""

from __future__ import annotations

import csv
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"

EXPECTED_CONTESTANTS = {
    "vader",
    "lm_dict",
    "finbert_argmax",
    "qwen35_9b",
    "claude_haiku_55",
    "claude_opus_55",
    "sentientmarkets_prod",
    "gemini_4_carbon",
}
LLMS = {"qwen35_9b", "claude_haiku_55", "claude_opus_55", "gemini_4_carbon"}
LABELS = {"Positive", "Neutral", "Negative"}


def load(name: str) -> dict:
    return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))


def test_all_configs_parse():
    for name in ["contestants.yaml", "pricing.yaml", "datasets.yaml", "seeds.yaml"]:
        assert isinstance(load(name), dict), name


def test_exactly_the_eight_contestants():
    assert set(load("contestants.yaml")["contestants"]) == EXPECTED_CONTESTANTS


def test_model_ids_match_spec():
    c = load("contestants.yaml")["contestants"]
    assert c["claude_haiku_55"]["model"] == "claude-haiku-5-5"
    assert c["claude_opus_55"]["model"] == "claude-opus-5-5"
    assert c["gemini_4_carbon"]["model"] == "gemini-4-carbon"
    assert c["qwen35_9b"]["model"] == "qwen3.5:9b-q4_K_M"
    assert c["finbert_argmax"]["hf_model"] == c["sentientmarkets_prod"]["hf_model"] == "ProsusAI/finbert"
    assert c["finbert_argmax"]["revision"] == c["sentientmarkets_prod"]["revision"]


def test_llm_settings_are_lowest_effort_and_no_fallbacks():
    c = load("contestants.yaml")["contestants"]
    assert c["claude_haiku_55"]["settings"]["thinking"] == {"type": "disabled"}
    assert c["claude_haiku_55"]["settings"]["output_config"]["effort"] == "low"
    assert c["claude_opus_55"]["settings"]["thinking"] == {"type": "adaptive"}
    assert c["claude_opus_55"]["settings"]["output_config"]["effort"] == "low"
    for k in ("claude_haiku_55", "claude_opus_55"):
        assert c[k]["settings"]["fallbacks"] == "none"
        assert "temperature" not in c[k]["settings"]
    assert c["gemini_4_carbon"]["settings"]["thinking_config"]["thinking_level"] == "LOW"
    assert c["qwen35_9b"]["settings"]["think"] is False
    assert c["qwen35_9b"]["settings"]["options"]["temperature"] == 0


def test_output_schema_is_shared_and_strict():
    cfg = load("contestants.yaml")
    schema = cfg["output_schema"]
    assert schema["properties"]["label"]["enum"] == ["positive", "neutral", "negative"]
    assert schema["required"] == ["label", "confidence"]
    assert schema["additionalProperties"] is False
    c = cfg["contestants"]
    assert c["claude_opus_55"]["settings"]["output_config"]["format"]["schema"] == schema
    assert c["gemini_4_carbon"]["settings"]["response_json_schema"] == schema
    assert c["qwen35_9b"]["settings"]["format"] == schema


def test_pricing_covers_every_api_model():
    p = load("pricing.yaml")["models"]
    c = load("contestants.yaml")["contestants"]
    for k in LLMS:
        model = c[k]["model"]
        assert model in p, model
        assert p[model]["input"] >= 0 and p[model]["output"] >= 0
    for model in ("claude-haiku-5-5", "claude-opus-5-5", "gemini-4-carbon"):
        assert p[model]["checked"] and p[model]["source"].startswith("https://")


def test_seeds_are_distinct_positive_int32():
    seeds = load("seeds.yaml")["seeds"]
    expected = {
        "label_shuffle",
        "second_labeller_sample",
        "relabel_sample",
        "latency_sample",
        "bootstrap",
        "ollama_seed",
        "collect_sample",
        "collect_sample_v2",
    }
    assert set(seeds) == expected
    assert all(isinstance(v, int) and 0 < v < 2**31 for v in seeds.values())
    assert len(set(seeds.values())) == len(seeds)
    qwen = load("contestants.yaml")["contestants"]["qwen35_9b"]
    assert qwen["settings"]["options"]["seed"] == seeds["ollama_seed"]


def test_datasets_config():
    d = load("datasets.yaml")
    from showdown import fresh

    assert d["fresh"]["columns"] == fresh.COLUMNS == [
        "id", "date", "published_at", "source", "source_type", "ticker", "headline", "url", "post_id",
        "label", "tags", "notes", "labeller", "carried_over",
    ]
    assert d["fresh"]["hidden_while_labelling"] == fresh.HIDDEN_WHILE_LABELLING
    assert d["fresh"]["x_url_template"] == fresh.X_URL_TEMPLATE
    assert set(d["fresh"]["hard_tags"]) < set(d["fresh"]["tags"])
    pb = d["phrasebank"]
    assert re.fullmatch(r"[0-9a-f]{40}", pb["revision"])
    assert re.fullmatch(r"[0-9a-f]{64}", pb["file_sha256"])
    assert pb["expected_n"] == 2264


def test_smoke_set():
    with open(ROOT / "data/smoke/smoke.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 14
    assert [r["id"] for r in rows] == [f"s{i}" for i in range(1, 15)]
    assert list(rows[0]) == load("datasets.yaml")["smoke"]["columns"]
    tags = set(load("datasets.yaml")["fresh"]["tags"])
    for r in rows:
        assert r["label"] in LABELS
        assert r["ticker"] and r["company_name"] and r["headline"]
        assert set(t for t in r["tags"].split(";") if t) <= tags


def _repo_files() -> list[Path]:
    """Tracked files if this is a git repo, else every file outside ignored dirs."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.split()
        if out:
            return [ROOT / p for p in out]
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    skip = {".venv", ".git", "__pycache__", ".pytest_cache"}
    return [p for p in ROOT.rglob("*") if p.is_file() and not skip & set(p.parts) and p.name != ".env"]


SECRET_PATTERNS = [
    re.compile("sk-" + r"ant-[A-Za-z0-9_\-]{10,}"),
    re.compile("AI" + r"za[0-9A-Za-z_\-]{30,}"),
    re.compile("hf" + r"_[A-Za-z0-9]{30,}"),
    re.compile("A" * 20 + r"[A-Za-z0-9%]{30,}"),      # X app bearer token
    re.compile("gh" + r"[pousr]_[A-Za-z0-9]{30,}"),   # GitHub token
]


def test_no_secrets_in_repo_files():
    hits = []
    for path in _repo_files():
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except (IsADirectoryError, FileNotFoundError):
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                hits.append(str(path.relative_to(ROOT)))
    assert not hits, f"secret-looking strings in: {hits}"


def test_private_fresh_files_are_gitignored():
    """Anything that can hold the text of posts on X must never be committed (D33)."""
    private = ["data/fresh/collected.csv", "data/fresh/private/labels.csv", "data/fresh/private/v1/labels.csv",
              "data/fresh/private/v1/MANIFEST.json", "data/fresh/private/labels.csv.20261215T120000Z.bak", "data/fresh/private/collect_v2_log.jsonl",
               "data/fresh/private/second_packet.csv", "data/fresh/private/collect_log.jsonl",
               "data/fresh/private/raw/x/abc.json", ".env"]
    public = ["data/fresh/labels.csv", "data/fresh/labels_second.csv", "data/fresh/labels_relabel.csv",
              "data/fresh/samples/second_ids.txt", ".env.example"]
    def ignored(path):
        return subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT).returncode == 0
    assert all(ignored(p) for p in private), [p for p in private if not ignored(p)]
    assert not any(ignored(p) for p in public), [p for p in public if ignored(p)]


def test_universe():
    with open(ROOT / "config/universe.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["ticker", "company_name", "gics_sector", "cik", "company_group", "aliases"]
    assert len(rows) == 503 and len({r["ticker"] for r in rows}) == 503
    groups = {}
    for r in rows:
        groups.setdefault(r["company_group"], []).append(r["ticker"])
    assert len(groups) == 500
    assert {g for g, t in groups.items() if len(t) > 1} == {"GOOG+GOOGL", "FOX+FOXA", "NWS+NWSA"}


def test_env_example_has_only_empty_values():
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            assert value == "", key
    keys = {l.partition("=")[0] for l in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
            if l and not l.startswith("#")}
    assert {"FINNHUB_API_KEY", "X_BEARER_TOKEN"} <= keys
