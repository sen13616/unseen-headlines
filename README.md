# unseen-headlines

**Evaluating Financial Sentiment Models on Headlines Published After Their Training Cutoff**

A pre-registered benchmark. It compares eight financial sentiment classifiers on the same hand-labelled US large-cap headlines, all published on or after 1 September 2026, after every contestant's training data ends. It also measures what each point of accuracy costs.

> **Status: harness under construction (Phase 0 of 6).** No model has seen any test headline. There are no results yet.

## Pre-registration

The hypotheses, data, contestants, prompt, metrics and reporting rules are fixed in [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) before any model sees a test item. Labels follow [`docs/LABELLING_GUIDELINES.md`](docs/LABELLING_GUIDELINES.md) (v1.0). Design decisions are in [`docs/DECISIONS.md`](docs/DECISIONS.md). Every change after the freeze is in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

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

- **Fresh set (primary):** about 400 headlines (70% news, 30% social), hand-labelled. Stored in `data/fresh/` once labelling is finished.
- **Financial PhraseBank (secondary):** the `sentences_allagree` subset (2,264 sentences), downloaded at run time at a pinned revision. Not redistributed (CC BY-NC-SA 3.0).

## Layout

```
config/            contestants, pricing, datasets, seeds
prompts/v1/        the frozen LLM prompt (approved in Phase 2)
docs/              pre-registration, labelling guidelines, decisions, deviations
data/fresh/        labelled fresh set (added after labelling)
data/smoke/        synthetic smoke-test headlines
src/showdown/      harness: contestants/, cache, run, freeze, metrics, stats, analyse, tools/
outputs/           predictions/ (raw, per contestant x dataset x run) and results/
tests/
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11. All dependencies are pinned in `pyproject.toml` and `uv.lock`.

```bash
uv sync
cp .env.example .env   # fill in API keys; OLLAMA_HOST points at the machine running Ollama
uv run pytest
```

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Labels and annotations: CC BY 4.0. Quoted headline text is not covered. See [`data/LICENSE.md`](data/LICENSE.md).
