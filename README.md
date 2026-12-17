# Evaluating Financial Sentiment Models on Headlines Published After Their Training Cutoff

A pre-registered benchmark. It compares eight financial sentiment classifiers on the same hand-labelled US large-cap headlines, all published on or after 1 September 2026, after every contestant's training data ends. It also measures what each point of accuracy costs.

> **Status: harness under construction (Phase 2 of 6: contestant adapters, cache and logging).** No model has seen any test headline. There are no results yet.

## Pre-registration

The hypotheses, data, contestants, prompt, metrics and reporting rules are fixed in [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) before any model sees a test item. Labels follow [`docs/LABELLING_GUIDELINES.md`](docs/LABELLING_GUIDELINES.md) (v1.1). Design decisions are in [`docs/DECISIONS.md`](docs/DECISIONS.md). Every change after the freeze is in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

A freeze gate (`src/showdown/freeze.py`, `FREEZE.json`) stops the harness from running any contestant on a real test set until the pre-registration, labels and prompt are committed and hashed. Before that, only the synthetic headlines in `data/smoke/` may be sent to a model.

## Contestants

| ID | Model | Type | Runs |
|---|---|---|---|
| `vader` | VADER | General lexicon | Local |
| `lm_dict` | Loughran-McDonald Master Dictionary | Finance lexicon | Local |
| `finbert_argmax` | ProsusAI/finbert, argmax | Fine-tuned BERT | Local |
| `sentientmarkets_prod` | ProsusAI/finbert, production score band | Fine-tuned BERT | Local |
| `qwen35_9b` | Qwen3.5 9B (Q4_K_M) | Small open LLM | Ollama, RTX 5060 |
| `claude_haiku_55` | Claude Haiku 5.5 | Cheap frontier LLM | Anthropic API |
| `claude_opus_55` | Claude Opus 5.5 | Top frontier LLM | Anthropic API |
| `gemini_4_carbon` | Gemini 4 Carbon | Cross-provider frontier LLM | Gemini API |

The LLMs run at the lowest available reasoning setting. For Claude Haiku 5.5 thinking is disabled; Claude Opus 5.5 cannot disable thinking, so it runs adaptive thinking at `effort: low`. Exact settings and their doc sources are in [`config/contestants.yaml`](config/contestants.yaml).

## Data

- **Fresh set (primary):** about 400 items, hand-labelled: 70% news headlines (Finnhub company news) and 30% posts on X (X API full-archive search). All are about S&P 500 companies ([`config/universe.csv`](config/universe.csv), as of 2026-12-10) and were published from 1 September 2026 to the start of collection.
- **Financial PhraseBank (secondary):** the `sentences_allagree` subset (2,264 sentences), downloaded at run time at a pinned revision. Not redistributed (CC BY-NC-SA 3.0).

### Posts on X are published as post IDs only

X's Developer Policy lets us share post IDs, not post text. So:

- The full fresh set, including the text of posts on X, lives only in gitignored private files: `data/fresh/collected.csv` and everything under `data/fresh/private/`.
- The public file `data/fresh/labels.csv` is made by `python -m showdown.tools.redact`. In it, each row from X keeps its post ID, label and tags, but its text is replaced by the post URL (`https://x.com/i/status/<id>`). News rows are unchanged.
- `FREEZE.json` records the SHA-256 of the committed public file, the SHA-256 of the private file with its text column removed, and one SHA-256 per X row's text. If a post is deleted on X, its text is wiped from the private file within 24 hours. The freeze check still passes and reports that row as "text deleted at source". Before the real run, a compliance check looks up every post ID and wipes any that are gone. `analyse.py` reads the private file. Predictions never store text. (Built in Phase 4; see `docs/DECISIONS.md` D41.) Anyone with X API access can fetch the text again from the post IDs, apart from posts deleted since.
- The second-labeller and relabel files (`labels_second.csv`, `labels_relabel.csv`) and the sample id lists hold no text, so they are public.

## Building the fresh set

**1. Collect** (needs `FINNHUB_API_KEY` and `X_BEARER_TOKEN` in `.env`; see [`config/collect.yaml`](config/collect.yaml)):

```bash
uv run python -m showdown.tools.collect --dry-run   # plan, X reads and cost; no API calls
uv run python -m showdown.tools.collect             # writes data/fresh/collected.csv
```

The collector (re-collection v2) spreads 480 rows (336 news, 144 posts on X) evenly over the 15 ISO weeks from 2026-09-01 to 2026-12-09. In each week it draws companies in a seeded random order, with at most one row per company per source, and moves on to the next company when one has nothing usable. It applies only mechanical rules: the date window; a news headline must name the company (name without legal suffixes, an alias from `config/universe.csv`, or a ticker of 3+ characters that is not a common word, in capitals); a post on X must carry the company's cashtag or name and no link, and pass the spam filters; exact and near-duplicate text is removed. Everything else is left to the labeller. X reads have a hard budget (4,000 by default) and are counted the way X bills them. Raw responses are cached privately, so a repeated request never pays twice; `--dry-run` re-screens the cache to estimate X cost. The first real run archives the v1 private files in `data/fresh/private/v1/` and writes the labelling file `data/fresh/private/labels.csv`, carrying over labels for rows whose text is identical to an already-labelled v1 row. The per-week log goes to `data/fresh/private/collect_v2_log.jsonl`.

**2. Label** (blind: date, source, source type, URL and post ID are hidden):

```bash
uv run python -m showdown.tools.label main --labeller AS      # all rows; resumable
uv run python -m showdown.tools.label_web main --labeller AS  # the same, in a local browser page (offline)
uv run python -m showdown.tools.sample                         # draw the second-labeller and relabel samples
uv run python -m showdown.tools.label second --labeller XY     # second labeller, 100 rows, from the private packet
uv run python -m showdown.tools.label relabel --labeller AS    # 10% self-consistency relabel, about a week later
uv run python -m showdown.tools.redact                         # write the public data/fresh/labels.csv
```

Keys: `p` positive, `n` negative, `g` neutral, `x` excluded (asks for a reason), then tag digits, then an optional note. `a` adds a row with the same text for another ticker (multi-entity), `z` undoes the last answer, and `q` saves and quits. Every answer is saved at once.

## Layout

```
config/            contestants, pricing, datasets, seeds, collect settings, S&P 500 universe
prompts/v1/        the frozen LLM prompt (approved in Phase 2)
docs/              pre-registration, labelling guidelines, decisions, deviations
data/fresh/        public labelled fresh set (redacted) and samples; private/ is gitignored
data/smoke/        synthetic smoke-test headlines
src/showdown/      harness: contestants/, cache, run, freeze, metrics, stats, analyse, tools/
outputs/           cache/ (one JSON per call, no input text), predictions/ (per contestant x dataset x run),
                   logs/ (run logs: machine, versions, device, spend), results/; private/ is gitignored
tests/
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11. All dependencies are pinned in `pyproject.toml` and one `uv.lock` that resolves on macOS and Windows. On Windows, torch comes from PyTorch's CUDA 13.2 index (the PyPI wheel is CPU-only there); on macOS it is the PyPI wheel.

```bash
uv sync
cp .env.example .env   # fill in keys (never commit .env)
uv run pytest          # mocked: no API calls, no model downloads
```

The study runs on one machine, a Windows 11 PC with an RTX 5060 (`docs/DECISIONS.md` D43). Step-by-step PowerShell instructions, from installing Git to the main run, are in [`docs/RUNBOOK_PC.md`](docs/RUNBOOK_PC.md). `uv run python -m showdown.tools.doctor` checks a machine (GPU, CUDA, Ollama and the pinned Qwen digest, keys set, line endings).

## Running contestants

```bash
uv run python -m showdown.run --dataset smoke                 # all eight, LLMs run 0
uv run python -m showdown.run --dataset smoke --latency       # latency pass, concurrency 1
uv run python -m showdown.run --dataset smoke --contestants vader,claude_haiku_55 --dry-run
```

Every call is cached in `outputs/cache/`, so re-running never re-bills, and the cache lets a fresh clone regenerate every result without an API call. Each run prints tokens and spend (at list price, and actual spend after the Batches discount) and writes a run log to `outputs/logs/`. `fresh` and `phrasebank` are refused until the freeze gate passes.

Before every commit: `uv run python -m showdown.tools.check_commit` (fails if `.env`, private fresh-set data, a backup or an archive would enter git).

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Labels and annotations: CC BY 4.0. Quoted headline text is not covered. See [`data/LICENSE.md`](data/LICENSE.md).
