## Pre-registration

Dec 9, 2026 · @Aayudh Sen

Study: Evaluating Financial Sentiment Models on Headlines Published After Their Training Cutoff. Repository: github.com/sen13616/unseen-headlines. This note fixes the hypotheses, data, contestants, prompts, metrics and reporting rules for this study before any model sees a test headline. It is committed to the repo, and its commit hash is recorded, before the first run. After that, any change goes in the deviations log with a date and a reason. Labelling follows the separate *Unseen Headlines — Labelling Guidelines* (v1.1).

Status: draft v0.1. Becomes v1.0 when the open decisions at the end are settled.

## Research question and hypotheses

**Question:** how accurately do lexicon, fine-tuned and large-language-model sentiment classifiers label financial headlines they cannot have seen in training, and what does each point of accuracy cost?

These predictions are written before any run. All five are reported whether or not they hold.

| # | Prediction | Tested by |
| --- | --- | --- |
| H1 | The best frontier LLM beats FinBERT on macro-F1 on the fresh set | Pre-specified comparison C1 |
| H2 | The LLM advantage over FinBERT is larger on the hard subset than on the easy subset | Difference-in-differences of macro-F1, paired bootstrap |
| H3 | The cheap frontier model scores within 3 points of macro-F1 of the top frontier model | Pre-specified comparison C3 |
| H4 | The LLMs' drop in macro-F1 from PhraseBank to the fresh set is larger than the lexicons' drop: a memorisation gap beyond any difference in difficulty | Difference-in-differences on the news-only part of the fresh set: mean LLM drop minus mean lexicon drop (VADER, Loughran-McDonald), paired bootstrap. Supported if the 95% CI is above 0. Each LLM's drop is also reported individually |
| H5 | Both lexicon baselines score lowest of all contestants on the fresh set | Ranking with 95% confidence intervals |

## Data

Two test sets are used. The fresh set is the primary one; PhraseBank is secondary and is there only for comparison with published results and to measure memorisation.

|  | Fresh set (primary) | Financial PhraseBank (secondary) |
| --- | --- | --- |
| Size | 400 headlines after exclusions (480 collected, after mechanical pre-screens) | 2,264 sentences, the `sentences_allagree` subset ([dataset card](https://huggingface.co/datasets/takala/financial_phrasebank)) |
| Labels | Hand-labelled under the Labelling Guidelines v1.1 | Original labels, unanimous among the annotators |
| Dates | Published 1 September to 9 December 2026 (15 ISO weeks, spread evenly) | Financial news from before 2014 |
| Universe | US large caps only | Mostly Finnish companies, in English |
| Mix | 70% news headlines, 30% posts on X (formerly Twitter) collected through X's paid API, recorded per row in a source_type column (news or social) | News sentences only |
| Licence | Own labels; news headline text quoted for research; X posts published as post IDs only, per X's developer terms | CC BY-NC-SA 3.0, non-commercial use only |

**Collection pre-screens.** Collection applies only mechanical rules, and the labeller judges everything else. A news headline is kept only if it contains the company's name or ticker. Names are matched case-insensitively, with suffixes such as Inc., Corp. or Holdings removed, plus a fixed list of common short names (e.g. Google for Alphabet). A ticker counts only if it has three or more characters and is not on a fixed list of common words, and only in capitals, exactly as listed (AAPL, BRK.B); for tickers such as T, V, ON or NOW the name is required. For dual-class companies any of the tickers or names counts. A post on X is kept only if it contains the company's cashtag or name and no link. Posts with more than three cashtags or fewer than five words are dropped, and exact and near-duplicate text is removed across the whole set. When a sampled company has nothing that passes in its sampled week, another company is drawn. The rules and the name list are in the repository (`config/collect.yaml`, `config/universe.csv`).

**Freeze rule.** The labelled fresh set is committed to the repo before any model is run, and its commit hash goes in the deviations log. Labels change after the freeze only for clear errors, which are logged; results are then reported on both the original and the corrected labels.

**Second labeller.** 100 headlines are drawn at random from the 400 (with a fixed random seed, recorded here) and labelled independently. Agreement is reported as Cohen's kappa.

**Known contamination.** FinBERT was fine-tuned on Financial PhraseBank ([model card](https://huggingface.co/ProsusAI/finbert)), so its PhraseBank scores (contestants 3 and 7) are effectively in-sample. They are reported, but marked as such and left out of any PhraseBank ranking. The LLMs have very likely seen PhraseBank in their training data too, which is what H4 measures.

## Contestants

There are eight contestants, including Gemini 4 Carbon as a cross-provider check. Every model's training data ends before 1 September 2026, so none can have seen a fresh-set headline.

| # | Contestant | Type | How it runs | Training data ends | API price, $ per 1M tokens in / out |
| --- | --- | --- | --- | --- | --- |
| 1 | VADER | General lexicon | `vaderSentiment` Python package, local | Fixed word list (2014) | Free |
| 2 | Loughran-McDonald | Finance lexicon | Master Dictionary word counts, local | Fixed word list | Free |
| 3 | [FinBERT](https://huggingface.co/ProsusAI/finbert) (ProsusAI) | Fine-tuned BERT | Hugging Face `transformers`, local GPU | 2019; fine-tuned on PhraseBank | Free |
| 4 | Qwen3.5 9B | Small open LLM | Ollama, tag qwen3.5:9b-q4\_K\_M (digest 56671c2ab938), on the RTX 5060 (8 GB) | Released 2 March 2026 ([source](https://rits.shanghai.nyu.edu/ai/qwen-3-5-small-models-9b-parameters-that-beat-120b/)), so its data ends before then | Free (local) |
| 5 | Claude Haiku 5.5 | Cheap frontier LLM | Anthropic API | June 2026 ([source](https://support.claude.com/en/articles/8114494-how-up-to-date-is-claude-s-training-data)) | 0.10 / 0.50 |
| 6 | Claude Opus 5.5 | Top frontier LLM | Anthropic API | June 2026 ([source](https://support.claude.com/en/articles/8114494-how-up-to-date-is-claude-s-training-data)) | 4 / 20 |
| 7 | SentientMarkets narrative scorer | FinBERT, production label mapping | ProsusAI/finbert with the narrative layer's scoring: P(positive) minus P(negative), labelled using the production driver band (see Run protocol) | 2019; fine-tuned on PhraseBank | Free |
| 8 | Gemini 4 Carbon | Cross-provider frontier LLM | Gemini API (paid tier) | March 2026, per the [DeepMind card](https://deepmind.google/models/model-cards/gemini-4-carbon/) | 4 / 20 ([pricing](https://aistudio.google.com/docs/pricing)) |

Haiku 5.5 and Opus 5.5 come from the same model family, so the gap between them shows what the bigger model buys on its own. Gemini 4 Carbon is Google's top model at the same list price as Opus 5.5, so it tests whether the result holds across providers. Contestants 3 and 7 are the same model with different labelling. Contestant 3 picks FinBERT's most likely class, the standard way to use it. Contestant 7 uses SentientMarkets' continuous score and its narrow production neutral band, so the gap between them shows how much the production mapping itself costs or gains. Contestant 7 scores headlines only: the article-level relevance filter, weighting and shrinkage in the narrative pipeline are outside this test. Source for the production logic: \`pipeline/nlp/finbert.py\` and \`pipeline/scoring/drivers.py:226\` at origin/main 4a13f7c (8 December 2026); the live Railway deployment was not checked.

Estimated API cost for three runs over both test sets (about 8,000 calls per model) at low effort: under $1 for Haiku 5.5, roughly $15 for Opus 5.5, roughly $15 for Gemini 4 Carbon.

## Run protocol

Every contestant gets the same input (the headline or post, plus the name and ticker of the company it applies to) and returns the same output: one label and a confidence between 0 and 1. All main runs execute on one machine, a Windows 11 PC (Ryzen 7 7700, 32 GB RAM, RTX 5060 8 GB), so every local contestant runs on the same hardware.

**LLMs (contestants 4, 5, 6, 8)**

- **One frozen prompt for all of them**, zero-shot, committed to the repo before the first run. It contains the core question and the three label definitions from the Labelling Guidelines, not the twelve decision rules. It gives the company's name, from the study's S&P 500 list, as well as its ticker, because some tickers (e.g. VYLR, spun off in October 2026) postdate the models' training data; PhraseBank items get "Company: N/A". Wording is never tuned on test headlines.
- **Output:** JSON `{"label": "positive|neutral|negative", "confidence": 0.0-1.0}`. If the output won't parse, retry once. If it still fails, the answer is counted as wrong and the failure is logged.
- **Settings:** the lowest available reasoning or effort level, which is what a production pipeline scoring thousands of headlines would actually use. That is thinking disabled at effort low for Haiku 5.5; adaptive thinking at effort low for Opus 5.5, whose thinking cannot be turned off; thinking level LOW for Gemini 4 Carbon; and thinking off for Qwen. Haiku and Opus therefore differ in thinking mode as well as size, which exploratory run E3 addresses. No web search or tools. Temperature 0 where the API allows it; otherwise the default, recorded.
- **Repeats:** three full runs per model. The primary score is the mean macro-F1 across the three runs. Run-to-run agreement is reported too.
- **Logged per call:** model ID, settings, input and output tokens, cost at list price on the run date, latency, and the raw response. Main runs may run concurrently or through a provider's batch API; official latency is measured separately (see Metrics and tests).

**Non-LLM contestants: how scores map to labels (fixed now)**

- **VADER:** compound score of 0.05 or more is Positive, -0.05 or less is Negative, anything in between is Neutral (the package's standard cut-offs). Confidence = the absolute compound score.
- **Loughran-McDonald:** count positive and negative dictionary words. More positive words = Positive, more negative = Negative, a tie or no words = Neutral. Confidence = the difference divided by the total count plus 1.
- **FinBERT:** highest-probability class. Confidence = that probability.
- **SentientMarkets scorer:** score = P(positive) minus P(negative), from -1 to +1. Above +0.04 is Positive, below -0.04 is Negative, and anything in between is Neutral. This is the production "News sentiment" driver band (article signal above 52 or below 48 on the 0–100 scale), the only label cut-off production has. Confidence = the absolute score.

**Exploratory runs (reported separately, never in the main ranking)**

- **E1:** Opus 5.5 at high effort on the hard subset only: does more thinking help on tricky headlines?
- **E2:** all LLMs given the full twelve decision rules in the prompt: does the rulebook help?
- **E3:** Haiku 5.5 with adaptive thinking at effort low, fresh set, one run, so Haiku and Opus can also be compared in the same thinking mode.

## Metrics and tests

The primary metric is **macro-F1 on the fresh set**: the F1 score for each of the three labels, averaged with equal weight. It is used instead of accuracy because a model that answers "neutral" every time can score well on accuracy but not on macro-F1.

```latex
\text{macro-F1} = \frac{1}{3}\left(F1_{\text{pos}} + F1_{\text{neu}} + F1_{\text{neg}}\right), \qquad F1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
```

**Secondary metrics, reported for every contestant:** accuracy, per-label F1, the confusion matrix, macro-F1 on the hard and easy subsets, macro-F1 on PhraseBank, cost per 1,000 headlines, and median latency per headline. Official latency is measured on a fixed, seeded sample of 100 fresh-set headlines at a concurrency of 1. Local contestants (the lexicons, FinBERT and Qwen) run on the same PC as the harness, so their latency has no network time; API latency includes the round trip to the provider and is reported separately.

**Human reference:** raw agreement and Cohen's kappa between the two labellers on the 100 overlapping headlines, plus the self-consistency rate from the 10% relabel. Both samples are drawn from the scored set only (no Excluded or challenge rows). A model is described as "at human level" only if its agreement with the gold labels is within the human-agreement confidence interval.

**Uncertainty:** every score gets a 95% confidence interval from 10,000 bootstrap resamples of the headlines, with a fixed random seed recorded here.

**Three pre-specified comparisons.** These are the only head-to-head claims the post makes as findings. Each uses a paired bootstrap of the macro-F1 difference on the same headlines.

| # | Comparison | Hypothesis | Counts as a win when |
| --- | --- | --- | --- |
| C1 | Claude Opus 5.5 vs FinBERT | H1 | 95% CI of the difference excludes zero, after Holm correction across C1 and C2 |
| C2 | Claude Haiku 5.5 vs SentientMarkets scorer | Should production switch to a cheap LLM? | Same rule as C1 |
| C3 | Claude Opus 5.5 vs Claude Haiku 5.5 | H3 | Upper end of the 90% CI of (Opus minus Haiku) is below 3 points (one-sided non-inferiority test) |

Every other pair of contestants is shown with its intervals in the leaderboard. A difference whose intervals overlap is described as a tie, never as a win.

## Reporting rules

Everything below is published whatever the results show, including a result where SentientMarkets' own scorer loses.

- **All five hypotheses and all three comparisons**, each marked supported, not supported, or inconclusive.
- **The full leaderboard** with confidence intervals, plus the accuracy-versus-cost chart.
- **The public repo:** the frozen labels, the prompt, the harness code, every raw prediction, and this note with its commit hash.
- **Exploratory runs** labelled as exploratory, in their own section.

**How the failure gallery is chosen.** The gallery picks headlines by a fixed rule, not by hand, so it isn't a set of cherry-picked embarrassments:

1. Take every fresh-set headline that at least half the contestants got wrong.
2. Sort by how many contestants missed it, most first.
3. Take the top headline from each hard tag (`mixed`, `relative`, `sarcasm-slang`, `rumour`, `multi-entity`), then fill up to six cards from the rest of the sorted list.
4. If a gallery headline's gold label turns out to be wrong, it is logged as a correction and replaced by the next headline on the list.

## Deviations log

Every change after this note is frozen, and every recorded hash or seed, is logged in docs/DEVIATIONS.md in the repository, newest first. This note is not edited after the freeze.

The freeze commit hashes and random seeds are recorded there and in FREEZE.json.

## Open decisions

- [ ] **Freeze date:** when labelling finishes and this note becomes v1.0.

All confirmed training cutoffs end in June 2026 or earlier, so the 1 September 2026 window start in the Labelling Guidelines holds.
