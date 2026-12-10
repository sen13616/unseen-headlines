# Data licensing

The code in this repository is MIT-licensed (see `/LICENSE`). Data is handled as follows.

## Fresh-set labels (`data/fresh/`)

The labels, tags, notes and all other annotations in `data/fresh/` were made by the study authors. They are released under the **Creative Commons Attribution 4.0 International licence (CC BY 4.0)**: https://creativecommons.org/licenses/by/4.0/

The `headline` text in those files belongs to the original publishers and posters. It is quoted unedited, for non-commercial research and the evaluation reported here. It is **not** covered by the CC BY 4.0 grant. Each row's `source` and `date` identify where it came from.

**Posts on X are not redistributed.** For rows whose `source` is `X`, the public files carry only the post ID and its URL (`https://x.com/i/status/<id>`) in place of the text, as X's developer terms require. The text can be fetched again from X by post ID, except for posts deleted since. See `docs/DECISIONS.md` D34.

## Synthetic smoke-test headlines (`data/smoke/`)

These are invented headlines about fictional companies, taken from the worked examples in `docs/LABELLING_GUIDELINES.md`. They are released under CC BY 4.0.

## Financial PhraseBank (not redistributed)

Financial PhraseBank (Malo et al., 2014) is licensed under CC BY-NC-SA 3.0. It is downloaded at run time from Hugging Face (`takala/financial_phrasebank`, pinned revision in `config/datasets.yaml`) and is **not** stored in this repository. Prediction and cache files refer to PhraseBank items only by id and by the SHA-256 of the sentence.

## Loughran-McDonald Master Dictionary (not redistributed)

The dictionary is downloaded at run time from the official Notre Dame SRAF source and checked against a pinned SHA-256. It is free for academic research; see https://sraf.nd.edu/loughranmcdonald-master-dictionary/
