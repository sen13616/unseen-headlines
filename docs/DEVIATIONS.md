# Deviations and freeze log

Every recorded hash and seed, and every change after the pre-registration is frozen, goes here, newest first. Each entry has a date and a reason. Pre-freeze design decisions are in `docs/DECISIONS.md`.

| Date | Entry | Reason |
|---|---|---|
|  | Commit hash of `docs/PREREGISTRATION.md` at freeze | Freeze |
|  | Commit hash of `data/fresh/labels.csv` at freeze | Freeze |
| 2026-12-10 | `docs/PREREGISTRATION.md`, Run protocol: all main runs execute on one machine, a Windows 11 PC (Ryzen 7 7700, 32 GB RAM, RTX 5060 8 GB), so every local contestant runs on the same hardware | Author's decision to run the harness, FinBERT and Qwen on the PC instead of the Mac (pre-freeze; docs/DECISIONS.md D43) |
| 2026-12-10 | `docs/PREREGISTRATION.md`, Secondary metrics: the note that Qwen's latency includes a network hop is replaced by: local contestants run on the same PC as the harness, so their latency has no network time; API latency includes the round trip to the provider and is reported separately | Follows from moving the run to the PC (pre-freeze; D44) |
| 2026-12-10 | New seed `collect_sample` = 1703958960 in `config/seeds.yaml` (drawn 2026-12-10T01:20:26Z, `secrets.randbits(31)`) | Reproducibility: seeded company draws for the fresh-set collector (pre-freeze) |
| 2026-12-10 | `docs/PREREGISTRATION.md`, contestant 8: Gemini pricing link changed to https://aistudio.google.com/docs/pricing | The old `ai.google.dev` link redirects there (pre-freeze) |
| 2026-12-10 | `docs/PREREGISTRATION.md`, C3: "standard equivalence test" renamed "one-sided non-inferiority test". The decision rule is unchanged. | The rule (upper end of the 90% CI below 3 points) is one-sided; the name now matches it (pre-freeze) |
| 2026-12-10 | `docs/LABELLING_GUIDELINES.md`: the `source` column is "News outlet, or X for posts on X"; the source mix is "30% posts on X (formerly Twitter)" | Follows the switch from Reddit to X (pre-freeze) |
| 2026-12-10 | `docs/PREREGISTRATION.md`, Data table, Licence row: X posts are published as post IDs only, per X's developer terms. News headline text is still quoted for research. | X's Developer Policy allows sharing post IDs, not post text (pre-freeze) |
| 2026-12-10 | `docs/PREREGISTRATION.md`, Data table, Mix row: the 30% social share is now posts on X collected through X's paid API, not Reddit or other social posts | Reddit stopped accepting new Data API access on 31 Oct 2026 (pre-freeze) |
| 2026-12-09 | Random seeds set in `config/seeds.yaml`. Second-labeller sample 1220780028, relabel sample 120055826, latency sample 1295920802, bootstrap 380999647, label shuffle 1035135422, Ollama 2004278413 | Reproducibility |
