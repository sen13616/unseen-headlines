# Decisions

Design and interpretation decisions made while building the harness, with dates and reasons. Pre-freeze decisions are recorded here. Changes after the freeze are deviations and go in `docs/DEVIATIONS.md`.

Where `HARNESS_SPEC.md` and `docs/PREREGISTRATION.md` disagree, the pre-registration wins.

## 2026-12-09: Phase 0 planning

| # | Decision | Reason |
|---|---|---|
| D1 | **Qwen host.** The harness runs on the Mac and calls Ollama on the Windows PC (RTX 5060 8 GB) over Tailscale. `OLLAMA_HOST` in `.env` points at the PC. | One cache, one log, one place for predictions. |
| D2 | **Qwen latency includes the Tailscale network hop**, so it is not directly comparable to API latency, which crosses the public internet to a provider. Flagged in the latency table. | Honest reporting of a measurement difference. |
| D3 | **Claude Haiku 5.5 main runs use `thinking: {type: "disabled"}` with `effort: "low"`.** | The pre-registration says "the lowest available reasoning or effort level", and disabled is the literal lowest for Haiku. |
| D4 | **Claude Opus 5.5 uses adaptive thinking with `effort: "low"`.** | Opus 5.5 cannot disable thinking: `{type: "disabled"}` returns a 400 at every effort level. `low` is its lowest. As a result, C3 (Opus − Haiku) also differs in thinking mode; see D5. |
| D5 | **Exploratory run E3:** `claude_haiku_55` with adaptive thinking at `effort: "low"`, fresh set, 1 run. Reported only in `EXPLORATORY.md`. | Lets C3 also be read like-for-like (same thinking mode as Opus) without changing the pre-registered main run. |
| D6 | **The deviations log lives in `docs/DEVIATIONS.md`.** Before the freeze, the pre-registration's own log table is changed to point there. After the freeze, `docs/PREREGISTRATION.md` is never edited. | A document can't contain its own commit hash, and the freeze gate (spec §7) refuses to run if the pre-registration's hash changes. |
| D7 | **Licences:** code MIT (`LICENSE`); labels and annotations CC BY 4.0 (`data/LICENSE.md`). Headline text is quoted for research and is not covered by CC BY. | Public, reusable repository. |
| D8 | **PhraseBank text is never redistributed.** Predictions and cache refer to items by id and the sentence's SHA-256. | PhraseBank is CC BY-NC-SA 3.0. |
| D9 | **No model fallbacks.** Anthropic server-side `fallbacks` and the SDK refusal-fallback middleware are not used. A refusal (`stop_reason: "refusal"`) is treated as a parse failure: retry once, then `label = null`, which scores as wrong. | A fallback would silently answer with a different model and contaminate the contestant. |
| D10 | **H4 redefined in the pre-registration as a difference-in-differences.** For each LLM, the drop is (PhraseBank macro-F1 − fresh macro-F1); for each lexicon (`vader`, `lm_dict`) likewise. H4 is supported if the 95% bootstrap CI of (mean LLM drop − mean lexicon drop) is above 0. The fresh-set side uses **news rows only**. Each LLM's drop is also reported. | The lexicons can't have memorised PhraseBank, so their drop is the baseline for domain shift. Social posts have no PhraseBank counterpart. |
| D11 | **New fresh-set column `source_type`** (`news` or `social`), after `source`, hidden while labelling like `date` and `source`. | Needed for D10, and to report the 70/30 mix. |
| D12 | **Concurrency and latency.** Official latency is measured on a fixed seeded sample of 100 fresh-set items (`seeds.latency_sample`), run at concurrency 1 for every contestant. This pass is cached separately (`run_index: "latency"`) and not scored. All scored runs execute concurrently. | Concurrency would distort latency. Running everything at concurrency 1 would be needlessly slow. |
| D13 | **The Claude main runs use the Message Batches API**, provided it accepts the identical settings (thinking, effort, structured output). This is confirmed in Phase 2; if not, they run on the synchronous API, concurrently. **Cost is reported at standard list price**, as pre-registered. The batch-discounted actual spend is reported separately. | Batches halve the bill. List-price reporting keeps costs comparable with the other providers and with the pre-registration estimate. |
| D14 | **Relabel and second-labeller samples are drawn from the same frame:** scored rows only (not `Excluded`, not `challenge`). | Agreement should be measured on the items that are scored. |
| D15 | **`label.py` has an "add row for another ticker" action** for multi-entity headlines (Labelling Guidelines rule 1). | Rule 1 requires a separate row per company when the labels differ. |
| D16 | **C1/C2 Holm correction.** Two-sided paired-bootstrap p-values, Holm-adjusted across C1 and C2. The matching adjusted CIs are reported: 97.5% for the smaller p, 95% for the other. | The pre-registration specifies a Holm-corrected CI rule but not the mechanics. |
| D17 | **C3 is implemented as written:** equivalence is supported if the upper bound of the 90% CI of (Opus − Haiku) is below 0.03. The lower bound is also reported. | The pre-registration calls this a "standard equivalence test", but its rule is one-sided. Implementing it as written avoids reinterpreting a pre-registered rule. |

## 2026-12-09: Phase 0 implementation (provider docs and data verification)

| # | Decision | Reason |
|---|---|---|
| D18 | **Docs renamed** to `docs/PREREGISTRATION.md` and `docs/LABELLING_GUIDELINES.md`. The rename itself left the contents byte-identical; the author then re-exported `docs/PREREGISTRATION.md` (draft v0.1, 9 Dec 2026) with H4 as a difference-in-differences, `source_type`, E3, the latency sample, the relabel frame, the Qwen tag, the DeepMind cutoff source and the pointer to `docs/DEVIATIONS.md`. | The spec and freeze gate refer to these names. |
| D19 | **Qwen uses the explicit tag `qwen3.5:9b-q4_K_M`** (digest `56671c2ab938`), not `qwen3.5:9b`. | On ollama.com the bare tag is a different artifact (digest `fdf5fd4cd409`) from the Q4_K_M build the pre-registration names. |
| D20 | **PhraseBank is loaded from the pinned zip, not via `datasets`.** The harness downloads `data/FinancialPhraseBank-v1.0.zip` at revision `8d3fe0c3…`, checks its SHA-256, and parses `Sentences_AllAgree.txt` exactly as the official loader does (`iso-8859-1`, `rsplit("@", 1)`). | The repo's `main` branch has only a loading script and no Parquet, and `datasets` ≥ 4 won't run scripts. The script also downloads the zip from an unpinned `main` URL, so pinning the script wouldn't pin the data. |
| D21 | **Gemini uses `generateContent`** with `thinking_config.thinking_level = "LOW"`, `response_mime_type` + `response_schema`, and no sampling parameters. | Google documents that Gemini 4 Carbon ignores `temperature`, `top_p` and `top_k`. `low` is its lowest thinking level, and `minimal` and `thinking_budget` are rejected. |
| D22 | **No `temperature` is sent to any Claude model.** | Opus 5.5 rejects sampling parameters with a 400. Haiku 5.5 rejects non-default values. The pre-registration's "temperature 0 where the API allows it" therefore applies only to Qwen. |
| D23 | **The `confidence` range [0, 1] is validated client-side; out of range counts as a parse failure.** | Claude structured outputs don't support `minimum`/`maximum`. One shared schema is used for all providers. |
| D24 | **FinBERT is pinned to revision `0bc2ac10…`** and runs on the first available of CUDA, MPS, CPU, in fp32. The device is recorded. | The pre-registration says "local GPU". On this Mac that means MPS. |
| D25 | **The LM Master Dictionary is not committed.** It is downloaded at run time and checked against a SHA-256 pinned on first download (Phase 2). Version: `Loughran-McDonald_MasterDictionary_1993-2025.csv` (updated March 2026). | Free for academic research; redistribution terms aren't stated. |
