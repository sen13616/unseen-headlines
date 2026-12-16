## Labelling Guidelines

Dec 9, 2026 · @Aayudh Sen

## Purpose and scope

Every headline in the fresh test set gets one of three labels (Positive, Neutral, Negative) using the rules below, applied the same way from the first headline to the last. Financial PhraseBank keeps its original labels and is not relabelled.

These rules are fixed before any labelling starts and before any model is run. Version 1.1 (see the Changelog at the end). Any later change gets a new version number and a changelog line, and headlines labelled under an older version are re-checked against the new rule.

## The core question

Every label answers one question: **if you held the stock of the company this headline is about, and read only this headline, would you expect it to push the price up, push it down, or do nothing much?**

Three things follow from that question:

- **The holder's view.** Judge what the news means for shareholders, not whether it is good for customers, workers or society. A layoff announcement can be good news for the stock.
- **The information, not the outcome.** Never check how the price actually moved. The label is about what the headline says, not what happened next.
- **The headline alone.** Don't open the article. General finance knowledge is allowed (a dividend cut is bad for holders). Specific knowledge of this event or its aftermath is not.

## The three labels

| Label | Meaning | Typical headlines |
| --- | --- | --- |
| Positive | A holder would expect the price to rise on this news | Beats estimates, raises guidance, analyst upgrade, buyback, wins a major contract, acquired at a premium |
| Neutral | No clear push either way, or the good and bad cancel out | Routine announcements, conference dates, board appointments, reiterated ratings, balanced mixed news |
| Negative | A holder would expect the price to fall on this news | Misses estimates, cuts guidance, downgrade, dividend cut, lawsuit or probe, sudden CEO exit, share dilution |

Neutral is a real answer, not a fallback for headlines you can't decide on. If a headline clearly leans one way, even mildly, label the lean and leave Neutral for when there really is no direction.

## Decision rules

When a headline isn't obvious, apply these in order. The first rule that fits decides.

1. **One company per label.** Label for the company in the ticker column, which is normally the headline's subject. If a headline names two companies ("Acme sues Globex"), label for the ticker you recorded and tag it `multi-entity`. If you would label the two companies differently, record a separate row for each.
2. **Expectations beat raw numbers.** If the headline mentions estimates, forecasts or what was feared or hoped, judge against those. "Revenue up 3%, misses estimates" is Negative. If no expectation is mentioned, judge the raw direction, but small routine changes stay Neutral. Never use outside knowledge of what analysts expected. Tag `expectations`.
3. **The outlook beats past results.** When a headline mixes past results with future guidance, the guidance wins. "Beats Q3, cuts full-year outlook" is Negative. Tag `mixed`.
4. **Balanced mixed news is Neutral.** If two pieces of news point opposite ways and neither rule above settles it, label Neutral and tag `mixed`.
5. **Price-move headlines follow the move.** "Acme shares jump 8%" is Positive. If the move is framed against expectations, the framing wins: "Shares fall less than feared" is Positive. Tag `relative`.
6. **Analyst actions: the change is the news.** Upgrades and raised price targets are Positive. Downgrades and cut targets are Negative, even if the rating stays at Buy. New coverage at Hold, and reiterated ratings, are Neutral. Tag `analyst`.
7. **Rumours are labelled as if true.** "Acme reportedly in talks to be acquired" is labelled as if the deal were real, for the company in the ticker column. Being acquired is usually Positive. Doing the acquiring is Neutral unless the headline signals a premium, debt or some other worry. Tag `rumour`.
8. **Question headlines take their implied tone.** "Is Acme's rally over?" leans Negative. If there is no clear lean, label Neutral. Tag `rumour`.
9. **Mean, not literal.** In social posts, label what the writer means: "Acme to the moon 🚀" is Positive, "Great, another dilution round" is Negative. Tag `sarcasm-slang`.
10. **Routine admin is Neutral.** Board changes, event dates, filings and product news with no numbers stay Neutral unless clearly material. An abrupt CEO resignation is Negative; a planned succession is Neutral.
11. **Exclude, don't force.** Remove a headline if it names no company (pure macro or sector news), duplicates another headline, isn't in English, or makes no sense without the article. Promotional or spam posts (group invites, alert services, giveaways, ticker lists with no content) are excluded. Record the reason in the notes column.
12. **Ten-second rule.** If you're still torn between two labels after ten seconds, pick the one the core question favours and tag `unsure`. Never skip a headline quietly.

## Tags and the hard subset

Tags record why a headline was tricky. A headline can carry several tags or none. Results are reported for the full set and for the hard subset separately.

| Tag | Use when | Counts as hard |
| --- | --- | --- |
| `mixed` | Good and bad news in the same headline (rules 3, 4) | Yes |
| `relative` | A move framed against expectations (rule 5) | Yes |
| `sarcasm-slang` | Meaning differs from the literal words (rule 9) | Yes |
| `rumour` | Reports, talks, speculation or a question headline (rules 7, 8) | Yes |
| `multi-entity` | More than one company named (rule 1) | Yes |
| `unsure` | The ten-second rule was used (rule 12) | Yes |
| `expectations` | Judged against estimates or forecasts (rule 2) | No |
| `analyst` | Rating or price-target action (rule 6) | No |

The **hard subset** is every headline carrying at least one tag marked "Yes". Headlines with no hard tag form the easy subset.

## Worked examples

These use made-up companies so the examples don't overlap with the real test set.

| Headline | Label | Tags | Why |
| --- | --- | --- | --- |
| Acme Q3 EPS $1.12 vs $0.98 expected; raises full-year outlook | Positive | `expectations` | Beat plus better outlook, all one direction |
| Acme beats on revenue but cuts full-year guidance | Negative | `mixed`, `expectations` | Rule 3: the outlook beats past results |
| Globex revenue rises 4% year on year | Positive |  | No expectation given; a clear rise for the holder |
| Globex revenue up 4%, short of analyst forecasts | Negative | `expectations` | Rule 2: the miss beats the raw rise |
| Initech shares fall less than feared after earnings | Positive | `relative` | Rule 5: the framing beats the raw move |
| Umbrella Corp cut to Neutral from Buy at a broker | Negative | `analyst` | Rule 6: a downgrade |
| Broker trims Hooli target to $210, keeps Buy | Negative | `analyst` | Rule 6: the change is the news |
| Stark Industries reportedly exploring sale; shares halted | Positive | `rumour` | Rule 7: labelled as if true; being acquired usually means a premium |
| Is the Wayne Enterprises rally running out of steam? | Negative | `rumour` | Rule 8: the implied lean |
| Massive Dynamic to cut 8% of workforce to lift margins | Positive |  | Core question: good for holders, whatever it means for staff |
| Cyberdyne CEO resigns effective immediately, no successor named | Negative |  | Rule 10: abrupt and material |
| Soylent Co to present at investor conference next week | Neutral |  | Rule 10: routine |
| "Oh great, Vandelay is diluting AGAIN, love that for us" | Negative | `sarcasm-slang` | Rule 9: the meaning, not the words |
| Acme wins $2B defence contract as Globex loses bid | Positive (ACME) | `multi-entity` | Rule 1: a second row labels GLOBEX as Negative |

## Procedure

The labels are frozen before any model sees a headline, and nothing about them changes in response to model output.

1. **Collect without cherry-picking.** Pull headlines from fixed sources within the date window using only mechanical pre-screens, and take everything that passes them. A news headline must contain the company's name (case-insensitive; legal suffixes such as Inc. or Holdings ignored; common short names such as Google for Alphabet allowed) or its ticker. A ticker counts only if it has three or more characters and is not a common word, and only written exactly as listed, in capitals (AAPL, BRK.B); for tickers such as T, V, ON or NOW the name is required. A post on X must contain the company's cashtag or name, must contain no link, and must pass the spam filters (at most three cashtags, at least five words, no near-duplicates). Rule 11 still applies to everything that passes. Don't hand-pick interesting ones. If the hard subset turns out too small, collect a separate challenge set on purpose, tag it `challenge` in the notes column, and report it on its own, never mixed into the main numbers.
2. **Shuffle and hide.** Shuffle the rows so headlines from the same day or source aren't bunched together. Hide the source and date columns while labelling.
3. **Label in batches of 50.** Take a break between batches. Re-read the decision rules before each session.
4. **Check yourself.** About a week after finishing, relabel a random 10% without looking at your first labels. The match rate is your self-consistency.
5. **Second labeller.** Give a friend this document and a random 100 headlines, and nothing else. Report their agreement with you as Cohen's kappa. Your labels stay the gold standard; the kappa is reported as the human ceiling.
6. **Freeze.** Commit the finished file to the repo and note the commit hash in the pre-registration note before running any model.
7. **Corrections after the freeze.** If you find a clear labelling error while building the failure gallery, log it in a changelog with the reason. Report results on both the original and corrected labels.

The spreadsheet has one row per headline and these columns:

| Column | Contents |
| --- | --- |
| `id` | Running number |
| `date` | Publication date, YYYY-MM-DD (hidden while labelling) |
| `source` | News outlet, or X for posts on X (hidden while labelling); a separate source_type column records news or social |
| `ticker` | Company the label applies to |
| `headline` | Exact text, not edited |
| `label` | Positive / Neutral / Negative / Excluded |
| `tags` | Zero or more tags from the tag table |
| `notes` | Exclusion reason, `challenge`, anything odd |
| `labeller` | Initials |

## Collection decisions

All five are settled. They then move into the pre-registration note.

- **Source mix:** 70% news headlines, 30% posts on X (formerly Twitter), so `sarcasm-slang` gets enough cases.
- **Universe:** US large caps only, matching the SentientMarkets universe.
- **Target size:** 400 headlines after exclusions. Collect 480 (336 news, 144 posts on X) to allow for them.
- **Second labeller:** labels 100 headlines picked at random from the same 400, without seeing the first labels. The set stays at 400 unique headlines; the 100 are an overlap used to measure agreement, not extra coverage.

* **Date window:** 1 September to 9 December 2026, the day before the first collection. Every contestant's training data ends in June 2026 or earlier, so this leaves at least a two-month buffer. Spread collection evenly by week so a single earnings season or news event doesn't dominate.

## Changelog

| Version | Date | Change |
| --- | --- | --- |
| 1.0 | 2026-12-09 | First version. Wording updates for the switch from Reddit to X (2026-12-10) are logged in `docs/DEVIATIONS.md`. |
| 1.1 | 2026-12-16 | Procedure step 1 describes the mechanical collection pre-screens, including when a ticker counts. Collection decisions: collect 480 (336 news, 144 posts on X), and the date window is fixed at 1 September to 9 December 2026. Rule 11: promotional or spam posts (group invites, alert services, giveaways, ticker lists with no content) are excluded. The other rules and the labels are unchanged. Rows labelled under 1.0 are re-checked against the new rule 11 sentence. |
