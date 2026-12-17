# unseen-headlines — Harness Build Spec

**Study title:** *Evaluating Financial Sentiment Models on Headlines Published After Their Training Cutoff*
**Repository:** `github.com/sen13616/unseen-headlines` (public)

You are setting up a new, empty repository for a public benchmark that compares eight financial sentiment classifiers on the same labelled headlines. This file is the complete brief. Read all of it before writing any code, then start in plan mode and show me the plan for Phase 0 before implementing.

The repo will be public. Everything in it must be reproducible from the repo alone (plus API keys).

---

## 1. Context

- **Goal:** measure how accurately lexicon, fine-tuned and large-language-model sentiment classifiers label financial headlines they cannot have seen in training, and what each point of accuracy costs.
- **Two governing documents exist outside this repo** and are copied into `docs/` by me: `LABELLING_GUIDELINES.md` (v1.1) and `PREREGISTRATION.md`. If anything in this spec conflicts with the pre-registration, the pre-registration wins — stop and tell me.
- **Primary test set:** ~400 hand-labelled US large-cap headlines published 1 September 2026 or later ("fresh set"). I am collecting and labelling these while you build.
- **Secondary test set:** Financial PhraseBank, `sentences_allagree` subset (2,264 sentences), loaded from Hugging Face `takala/financial_phrasebank`. Licence CC BY-NC-SA 3.0.
- **Pre-registration discipline:** no contestant may see a single real test item (fresh set *or* PhraseBank) until the freeze gate in §7 passes. Before that, only the synthetic smoke-test headlines in §8 may be sent to any model.

## 2. Ground rules for this session

- One phase at a time. Each phase ends with: tests passing, a short summary of what was built, and a commit. Run the git commands yourself (add, commit, push) with clear messages.
- Diagnostic first: when something is unclear (an SDK parameter, a model ID, a dataset field), look it up in current docs or inspect it. Do not guess. If a doc and this spec disagree on an API detail, follow the doc and tell me.
- Never put API keys in code, logs, commits or outputs. Keys live in `.env` (gitignored); provide `.env.example` with empty values. `.gitignore` must also cover `.DS_Store`, virtual environments, model weights and Python caches.
- Every API call is cached on disk by a hash of (contestant, model ID, settings, prompt version, input text, run index). Re-running never re-bills a cached call.
- Do not tune the prompt, label mappings or thresholds on any real test item. Ever.
- Report spend as you go: after any step that calls a paid API, print total tokens and estimated cost.

## 3. Contestants

All eight take the same input — `{ticker, headline}` — and must return the same output: `{label: "positive" | "neutral" | "negative", confidence: float in [0, 1]}`.

| # | ID in code | What | How it runs | Label mapping |
|---|---|---|---|---|
| 1 | `vader` | VADER general lexicon | `vaderSentiment` package, local | compound ≥ 0.05 → positive; ≤ −0.05 → negative; else neutral. Confidence = abs(compound) |
| 2 | `lm_dict` | Loughran-McDonald Master Dictionary | Word counts on the tokenised headline, local. Use the current Master Dictionary CSV from the official Notre Dame SRAF source; record its version/date in the run log | pos count > neg → positive; neg > pos → negative; tie or zero → neutral. Confidence = abs(pos − neg) / (pos + neg + 1) |
| 3 | `finbert_argmax` | ProsusAI/finbert, standard use | Hugging Face `transformers`, local GPU if available, else CPU | Highest-probability class. Confidence = that probability |
| 4 | `qwen35_9b` | Qwen3.5 9B, small open LLM | Ollama, model tag `qwen3.5:9b` (Q4_K_M default), on the Windows PC with the RTX 5060 8 GB | LLM protocol (§4) |
| 5 | `claude_haiku_55` | Claude Haiku 5.5, cheap frontier | Anthropic API, model ID `claude-haiku-5-5` | LLM protocol (§4) |
| 6 | `claude_opus_55` | Claude Opus 5.5, top frontier | Anthropic API, model ID `claude-opus-5-5` | LLM protocol (§4) |
| 7 | `sentientmarkets_prod` | ProsusAI/finbert with SentientMarkets' production mapping | Same model as #3 (share the loaded model and its cached probabilities) | score = P(positive) − P(negative). score > +0.04 → positive; score < −0.04 → negative; else neutral. Confidence = abs(score). This mirrors the production "News sentiment" driver band (48/52 on the 0–100 scale) in `pipeline/scoring/drivers.py:226` of the sentientmarkets-api repo |
| 8 | `gemini_4_carbon` | Gemini 4 Carbon, cross-provider frontier | Gemini API (paid tier), model ID `gemini-4-carbon` | LLM protocol (§4) |

Notes:
- #3 and #7 must call FinBERT once per headline and derive both outputs from the same probabilities.
- FinBERT truncates at 512 tokens; headlines are far shorter, so no special handling is needed beyond normal tokenisation.
- Verify every model ID against the provider's current docs in Phase 0 and record what you confirmed.

## 4. LLM protocol (contestants 4, 5, 6, 8)

- **One frozen prompt** for all four, stored at `prompts/v1/system.txt` and `prompts/v1/user.txt`. The draft is below. I will approve the final wording in Phase 2; after that the files are never edited — a new version would be `prompts/v2/` and logged as a deviation.
- **Settings:** the lowest available reasoning/effort/thinking level for each model. Look up the correct parameter names in each provider's current docs; do not assume. No tools, no web search, no grounding. Temperature 0 where the API accepts it; otherwise leave the default and record it.
- **Output format:** JSON only. Use each provider's structured-output / JSON mode where available.
- **Parse failures:** retry once with the identical request. If it still fails, record `label = null`, which scores as wrong, and log the raw response.
- **Repeats:** 3 full runs per LLM per test set (`run_index` 0, 1, 2). Non-LLM contestants are deterministic and run once.
- **Logged per call:** contestant, model ID, settings, prompt version, run index, input tokens, output tokens (including reasoning tokens, reported separately where the API exposes them), cost at list price, latency in ms, raw response, parsed label, parsed confidence, timestamp (UTC).

### Draft prompt (v1 — for my approval in Phase 2)

`system.txt`:
```
You classify the sentiment of financial headlines for the stock of one named company.
```

`user.txt` (template; `{ticker}` and `{headline}` are filled in):
```
Answer one question: if you held the stock of the company below, and read only this headline, would you expect it to push the price up, push it down, or do nothing much?

Judge what the news means for shareholders, not for customers, workers or society. Use only the headline itself.

Labels:
- positive: a holder would expect the price to rise on this news
- neutral: no clear push either way, or the good and bad cancel out
- negative: a holder would expect the price to fall on this news

Company ticker: {ticker}
Headline: {headline}

Respond with JSON only, in exactly this form:
{"label": "positive" | "neutral" | "negative", "confidence": <number between 0 and 1>}
```

For PhraseBank items, which have no ticker, fill `{ticker}` with `N/A`.

### Pricing table

Keep list prices in `config/pricing.yaml`, with the date each was checked and the source URL. Starting values (USD per 1M tokens, input / output):
- Claude Haiku 5.5: 0.10 / 0.50 (prompts under 100K tokens)
- Claude Opus 5.5: 4.00 / 20.00
- Gemini 4 Carbon: 4.00 / 20.00 (output price includes thinking tokens)
- Local models: 0 / 0

Re-check each against the provider's official pricing page on the day of the real run and update the file in that commit.

## 5. Data formats

### Fresh set — `data/fresh/labels.csv`

Columns, in this order: `id, date, source, ticker, headline, label, tags, notes, labeller`

- `label` ∈ {`Positive`, `Neutral`, `Negative`, `Excluded`}. Excluded rows are dropped from scoring but kept in the file.
- `tags`: zero or more of `mixed, relative, sarcasm-slang, rumour, multi-entity, unsure, expectations, analyst`, separated by semicolons.
- **Hard subset:** any row with at least one of `mixed, relative, sarcasm-slang, rumour, multi-entity, unsure`. Easy subset: the rest.
- Rows with `notes` containing `challenge` are a separate challenge set: scored and reported on their own, never in the main numbers.

### Second labeller — `data/fresh/labels_second.csv`
Same columns, 100 rows, same `id`s as a seeded random sample of the main set's non-excluded rows.

### Self-consistency relabel — `data/fresh/labels_relabel.csv`
Same columns, a seeded random 10% of the main set, relabelled by me about a week later.

### PhraseBank
Loaded at run time from Hugging Face. Pin the dataset revision (commit hash) in `config/datasets.yaml`.

## 6. Repository layout

```
README.md
.env.example
.gitignore
pyproject.toml            # Python 3.11; pin dependency versions
config/
  contestants.yaml        # IDs, model IDs, settings per contestant
  pricing.yaml
  datasets.yaml
  seeds.yaml              # all random seeds, set once in Phase 0
prompts/v1/
docs/
  LABELLING_GUIDELINES.md # copied in by me
  PREREGISTRATION.md      # copied in by me
  DEVIATIONS.md           # dated log of any change after freeze
data/
  fresh/                  # labels.csv etc. (added by me)
  smoke/smoke.csv         # synthetic headlines from §8
src/showdown/
  contestants/            # one module per contestant, common interface
  cache.py
  run.py                  # CLI: run contestant(s) on a dataset
  freeze.py               # freeze gate (§7)
  metrics.py
  stats.py                # bootstrap, paired comparisons, kappa
  analyse.py              # builds RESULTS.md, charts, gallery
  tools/
    sample.py             # draws the second-labeller and relabel samples
    label.py              # simple labelling helper (§9)
outputs/
  predictions/            # one CSV per contestant × dataset × run
  results/                # RESULTS.md, charts, gallery.json
tests/
```

## 7. Freeze gate

`src/showdown/freeze.py` writes `FREEZE.json` containing: commit hashes of `docs/PREREGISTRATION.md`, `data/fresh/labels.csv` and `prompts/v1/`; SHA-256 of each file; the seeds; the timestamp.

`run.py` must **refuse** to run any contestant on `fresh` or `phrasebank` unless `FREEZE.json` exists **and** the current file hashes still match it. If they don't match, print which file changed and stop. The only dataset allowed without a freeze is `smoke`.

## 8. Smoke-test set — `data/smoke/smoke.csv`

These are synthetic headlines with made-up companies, taken from the worked examples in the Labelling Guidelines. Use them to test every adapter end to end, including paid APIs, with negligible spend.

| id | ticker | headline | label | tags |
|---|---|---|---|---|
| s1 | ACME | Acme Q3 EPS $1.12 vs $0.98 expected; raises full-year outlook | Positive | expectations |
| s2 | ACME | Acme beats on revenue but cuts full-year guidance | Negative | mixed;expectations |
| s3 | GLBX | Globex revenue rises 4% year on year | Positive | |
| s4 | GLBX | Globex revenue up 4%, short of analyst forecasts | Negative | expectations |
| s5 | INIT | Initech shares fall less than feared after earnings | Positive | relative |
| s6 | UMBR | Umbrella Corp cut to Neutral from Buy at a broker | Negative | analyst |
| s7 | HOOL | Broker trims Hooli target to $210, keeps Buy | Negative | analyst |
| s8 | STRK | Stark Industries reportedly exploring sale; shares halted | Positive | rumour |
| s9 | WAYN | Is the Wayne Enterprises rally running out of steam? | Negative | rumour |
| s10 | MSDY | Massive Dynamic to cut 8% of workforce to lift margins | Positive | |
| s11 | CYBD | Cyberdyne CEO resigns effective immediately, no successor named | Negative | |
| s12 | SOYL | Soylent Co to present at investor conference next week | Neutral | |
| s13 | VNDL | Oh great, Vandelay is diluting AGAIN, love that for us | Negative | sarcasm-slang |
| s14 | ACME | Acme wins $2B defence contract as Globex loses bid | Positive | multi-entity |

Smoke results are for checking the plumbing only. Never report them as findings and never change the prompt because of them.

## 9. Labelling helper (`tools/label.py`) — build this early

A small terminal tool so I can label quickly and blind:
- Reads a CSV of collected headlines, shuffles with a seed, and **hides `date` and `source`** while labelling.
- Shows one headline and ticker at a time (with the company name since docs/DECISIONS.md D78; a local web page, `tools/label_web.py`, offers the same sessions, D77). Keys: `p` / `n` / `g` (neutral) / `x` (excluded), then optional tag shortcuts, then optional note.
- Saves after every row and can resume. Adds a break prompt every 50 rows.
- Modes: `main`, `second` (for the friend: only the 100 sampled ids, no access to my labels), `relabel` (the 10% sample, my earlier labels hidden).
- `tools/sample.py` draws the `second` and `relabel` samples using seeds from `config/seeds.yaml` and writes the id lists.

## 10. Metrics and statistics

Primary metric: **macro-F1 on the fresh set** (mean of per-class F1 over positive, neutral and negative). For LLMs, the headline number is the mean macro-F1 over the 3 runs. Also report run-to-run agreement (fraction of items with the same label in all 3 runs).

Per contestant × dataset, compute: accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, macro-F1 on hard and easy subsets, cost per 1,000 headlines, median latency per headline, parse-failure count.

Uncertainty: 95% CI for every score from 10,000 bootstrap resamples of items (seeded). For LLMs, resample items and average across the 3 runs inside each resample.

Pre-specified comparisons (paired bootstrap of the macro-F1 difference on the same items):

| # | Comparison | Decision rule |
|---|---|---|
| C1 | `claude_opus_55` − `finbert_argmax` | Win if the 95% CI excludes 0 after Holm correction across C1 and C2 |
| C2 | `claude_haiku_55` − `sentientmarkets_prod` | Same as C1 |
| C3 | `claude_opus_55` − `claude_haiku_55` | Equivalence supported if the upper bound of the 90% CI is below 0.03 (3 macro-F1 points) |

Hypothesis checks:
- **H1:** result of C1.
- **H2:** difference-in-differences — (best-LLM-mean minus FinBERT argmax) on the hard subset minus the same on the easy subset; paired bootstrap 95% CI. "Best LLM" means `claude_opus_55`, fixed in advance, not chosen after seeing results.
- **H3:** result of C3.
- **H4:** for each LLM, PhraseBank macro-F1 minus fresh-set macro-F1, with bootstrap CI.
- **H5:** do both lexicons (`vader`, `lm_dict`) have the lowest two fresh-set macro-F1 scores, with CIs not overlapping any other contestant's? Report it as stated.

Human reference: raw agreement and Cohen's kappa between `labels.csv` and `labels_second.csv` on the shared ids, with bootstrap CIs; self-consistency rate from `labels_relabel.csv`.

PhraseBank caveat: `finbert_argmax` and `sentientmarkets_prod` were fine-tuned on PhraseBank. Report their PhraseBank scores marked "in-sample" and leave them out of any PhraseBank ranking.

## 11. Outputs (`outputs/results/`)

- `RESULTS.md` containing: the leaderboard table (fresh set) with CIs; hard/easy split; PhraseBank table with the in-sample flags; C1–C3 with decision outcomes; H1–H5, each marked supported / not supported / inconclusive; human agreement; cost and latency table; spend summary; full list of deviations from `docs/DEVIATIONS.md`; the git commit and `FREEZE.json` contents.
- `leaderboard.png`: fresh-set macro-F1 per contestant, point with 95% CI whiskers, sorted.
- `accuracy_vs_cost.png`: x = cost per 1,000 headlines (log scale; place free local models at a clearly labelled floor), y = fresh-set macro-F1 with CI whiskers, one labelled point per contestant.
- `gallery.json` and `gallery.md`: failure gallery chosen by the fixed rule below.
- Raw predictions: one CSV per contestant × dataset × run in `outputs/predictions/`.

**Failure gallery rule (do not hand-pick):**
1. Take every fresh-set item that at least half the contestants got wrong (for LLMs use the run-0 label).
2. Sort by number of contestants wrong, descending; break ties by `id`.
3. Take the top item for each hard tag (`mixed`, `relative`, `sarcasm-slang`, `rumour`, `multi-entity`) in that order, skipping duplicates, then fill to 6 items from the rest of the sorted list.
4. For each item output: headline, ticker, gold label, tags, and each contestant's label.

## 12. Exploratory runs (separate; never in the main tables)

Build these as separate CLI targets, written to `outputs/results/EXPLORATORY.md`:
- E1: `claude_opus_55` at high effort, hard subset only, 1 run.
- E2: all four LLMs with the full twelve decision rules from the Labelling Guidelines added to the prompt (`prompts/v1_rules/`), fresh set, 1 run each.

## 13. Phases

- **Phase 0 — Scaffold (no API calls).** Repo layout, `pyproject.toml`, `.env.example`, `.gitignore`, config files with seeds, README skeleton. Verify all model IDs, SDK parameter names for effort/thinking/temperature/JSON output, and the PhraseBank dataset revision against current docs; write what you found into `config/` and summarise for me. Commit.
- **Phase 1 — Labelling tools.** `tools/label.py` and `tools/sample.py`, with tests. Commit. I start using these right away.
- **Phase 2 — Contestant adapters + cache.** Common interface, all eight adapters, disk cache, per-call logging. Unit tests with mocked API responses. Show me the final prompt files for approval. Commit.
- **Phase 3 — Smoke run.** Run all eight contestants on `data/smoke/smoke.csv` (LLMs: 1 run). Check parsing, logging, cost reporting and cache hits on a second run. Report total spend (should be cents). Fix plumbing only. Commit.
- **Phase 4 — Freeze gate + metrics + analysis.** `freeze.py`, `metrics.py`, `stats.py`, `analyse.py`. Test the statistics on synthetic predictions with known answers (e.g. a perfect classifier, an always-neutral classifier, two identical classifiers giving a difference of exactly 0). Generate a dummy `RESULTS.md` from synthetic data. Commit. **Stop here** and wait for me.
- **Phase 5 — Real run (only after I say the freeze is done).** Run `freeze.py`, confirm `FREEZE.json`, re-check prices, then run all contestants on fresh and PhraseBank (LLMs ×3). Then `analyse.py`. Commit everything, including raw predictions.
- **Phase 6 — Exploratory runs** (E1, E2). Commit.

## 14. Definition of done

- `RESULTS.md`, both charts and the gallery are generated by one command from the committed data and cache.
- A fresh clone with the cache can regenerate all results without any API call.
- Total spend is reported and roughly matches the pre-registration estimate (under $1 Haiku, ~$15 Opus, ~$15 Gemini, for 3 runs over both sets at low effort). If the real-run estimate after Phase 3 is more than 2× that, stop and tell me before Phase 5.
- No key, token or secret appears anywhere in the git history.
