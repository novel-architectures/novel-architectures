# WikiText-2 Second LM Probe — spec (probe, not a candidate)

> Status: RUNNABLE — fetch route verified end-to-end this session (Nov 17, 2026). This probe does NOT replace Tiny Shakespeare anywhere: all existing falsifiers stay calibrated to Tiny Shakespeare, and no verdict changes on WikiText-2 numbers. It answers one question only: does trm_ttt's LM crown hold beyond Tiny Shakespeare?

## Question
trm_ttt holds the run's LM crown on Tiny Shakespeare (2.04 ppl at 6000 steps d=128; 3.86 ppl at 1500 steps d=64 against the transformer's 9.96). Every LM number in the run is Tiny Shakespeare — one small, stylised, 65-character corpus. If trm_ttt's win is a Shakespeare artefact (short-range statistics, tiny vocab, archaic spelling), it will shrink or reverse on a second corpus. WikiText-2 is the second corpus: real Wikipedia text, ~10.9M characters of training text, 1,153-character union vocab, long-range article structure.

## Fetch route (verified this session — do not substitute another route without re-verifying)
- Canonical dataset: `Salesforce/wikitext`, config `wikitext-2-raw-v1` (raw text, NOT the tokenised `wikitext-2-v1`). Verified via the HF helper (`hf.py search-datasets wikitext` — id `Salesforce/wikitext`, 2,196,492 downloads) and the Hub API file listing.
- Files (public Hub parquet, no auth needed):
  - `https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet` — 6,357,543 bytes, 36,718 rows (verified: HTTP 200, byte count exact against the API listing)
  - `.../validation-00000-of-00001.parquet` — 657,209 bytes, 3,760 rows (verified: HTTP 200, exact)
  - `.../test-00000-of-00001.parquet` — 732,610 bytes, 4,358 rows (verified: HTTP 200, exact)
  - The resolve URL 302-redirects to a signed CDN URL — `curl -L` is required; a bare `curl` without `-L` returns the 302 body only.
- Convert: read the `text` column with pyarrow (`pip install pyarrow` in the project venv — verified: pyarrow 26.0.1 installs cleanly) and join rows with `'\n'` (each row is one line of the original file; blank rows are blank lines — 12,951 of 36,718 train rows are blank). Verified character counts after conversion: train 10,929,707, valid 1,145,909, test 1,289,979.
- Already converted locally: `data/wikitext2-raw-v1/{train,valid,test}.txt` (written Nov 17, 2026 from the verified parquet files). The runner may use these files directly, or re-fetch with the commands above and check the character counts match.
- Routes that do NOT work (verified this session — do not use):
  - The old zip path `https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1.zip` — 404.
  - The original S3 zip `https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip` — 301 PermanentRedirect to the `research.metamind.io.s3.amazonaws.com` endpoint, which is unreachable from this box (connection fails; path-style `s3.us-west-2.amazonaws.com/...` returns 403). The S3 route is dead here.
  - The datasets-server rows API (`datasets-server.huggingface.co/rows?...`) — 502 Bad Gateway at check time. Do not base the probe on it.
  - The HF helper (`hf.py`) reads metadata only — it cannot download files. It verified the dataset id and the file listing (via the API), not the bytes.

## Harness changes (required — stock CharLM cannot run this as-is)
`prototypes/torch_lab/tasks.py`, class `CharLM` (lines ~211–231): stock `CharLM(path)` builds its vocab from ONE file (`chars = sorted(set(text))`) and splits it 90/10 into train/val. Two changes, both mandatory:
1. **Separate train/val files.** Train on `train.txt`, evaluate on `valid.txt` (the official split — do NOT use the 90/10 split of train.txt; the official valid split is the eval set). Test (`test.txt`) is held out: report it only if the valid numbers are run first, as a confirmation, not as the primary number.
2. **Union vocab.** The vocab MUST be built from the union of train+valid (+test if test is evaluated) character sets. Verified this session: train-only vocab is 1,013 chars, valid contains 105 chars not in train (Burmese script, CJK, `¾`, `ě`, …), union train+valid is 1,118, union with test is 1,153. Stock single-file vocab would raise `KeyError` on the first unseen valid character. Build `stoi` from the union, train only on train, eval only on valid. (Encoding check verified this session: all three files encode cleanly under the 1,153-char union vocab.)
- Everything else stays exactly as the Tiny Shakespeare protocol: `seq_len=128`, `batch=64`, train batches seeded `1000+step`, eval 10 fresh val batches seeded `90000+i`, `masked_ce` / val perplexity = exp(val loss). Same `train.py --task charlm` entry point (add `--lm-train` / `--lm-val` path flags, or a `--lm-data wikitext2` switch — either way, the flag and the union-vocab rule must be in the code before the probe runs, not patched mid-run).
- Param counts will differ from the Tiny Shakespeare runs (embedding + head scale with vocab: 1,153 chars vs 65) — report them per model, and never compare a WikiText-2 param count against a Tiny Shakespeare one. All four models share the same WikiText-2 vocab, so within-corpus comparisons are clean.

## Models to re-evaluate (all at the same budget — no cherry-picking)
- `trm_ttt` — the crown holder.
- `transformer` — the baseline the crown is measured against.
- `trm_attn` — the combined-pole runner-up (TS charlm 7.73 ppl at 1500/d64, 5.86 at 1500/d128).
- `52a` (`load52`) — the recall specialist control (TS charlm 10.14 ppl at 1500/d64 — worse than the transformer on Shakespeare; the probe asks whether that shape repeats on Wikipedia).
- Budget (primary): **1500 steps, d=64, seed 0, lr 2e-3** — the standard-chain budget, where all four models already have Tiny Shakespeare numbers (see falsifier). Secondary (if time remains in the matrix): 1500 steps, d=128. Optional extension (not required): 6000 steps, d=128 for trm_ttt vs transformer only — the crown's own budget — reported as a raw head-to-head, no ratio bar (no transformer-6000-d128 Tiny Shakespeare baseline exists to calibrate a ratio against).
- Cost estimate: 4 models × 1500 steps charlm at d=64 ≈ 500–2,000 s each on local CPU (transformer TS charlm was 565 s; trm_ttt similar scale) — roughly 1–2 h total. One training at a time (box rule). Local CPU; Kaggle only if the box is busy with matrix-19 headlines.

## Falsifier — "the LM crown holds beyond Tiny Shakespeare"
Primary (1500 steps, d=64, valid perplexity):
- Tiny Shakespeare at this budget: trm_ttt 3.86 ppl vs transformer 9.96 ppl — ratio 0.388, i.e. trm_ttt is 61.2% lower.
- **Crown holds:** `ppl(trm_ttt) / ppl(transformer) ≤ 0.39` on WikiText-2 valid. Same relative margin, different corpus.
- **Crown narrows (WEAKENED):** trm_ttt still beats transformer (ratio < 1.0) but ratio > 0.39 — the win is real but Shakespeare-flattered; report the ratio, do not call it a hold.
- **Crown is Shakespeare-specific:** trm_ttt loses to transformer outright (ratio ≥ 1.0) on WikiText-2 valid. Report it plainly; the crown stays a Tiny Shakespeare result and every LM claim in the report carries that qualifier from then on.
- Absolute perplexities are NOT comparable across corpora (chance ppl = vocab size: 65 on Shakespeare vs 1,153 on WikiText-2; WikiText-2 ppl will be much higher for every model). Only the within-corpus ratio — and the within-corpus ranking of the four models — is interpretable. Do not write a sentence comparing a WikiText-2 ppl number against a Tiny Shakespeare ppl number.
- Secondary (1500 steps, d=128, if run): same rule with the d=128 Tiny Shakespeare ratio (trm_ttt 2.77 vs transformer 7.77 — ratio 0.357): crown holds at d=128 iff WikiText-2 ratio ≤ 0.36.
- Also report (no bar): the full four-model ranking on WikiText-2 valid, each model's valid ppl and next-char accuracy, and the test-split ppl for trm_ttt and transformer if test is evaluated (confirmation only).
- Result files: `torch-<model>-charlm-wt2.json` (same fields as the TS charlm JSONs plus `lm_corpus: wikitext2-raw-v1`, `lm_vocab: 1153`, `lm_train_chars: 10929707`, `lm_val_chars: 1145909`).

## What this probe is not
- Not a candidate: no mechanism, no falsifier that kills a model, no standard chain. A model that "fails" the probe loses a crown claim, not its verdict — 52a stays PASSED (its falsifier was MQAR), trm_ttt stays the best combined model on Tiny Shakespeare.
- Not a replacement corpus: Tiny Shakespeare stays the calibration corpus for every existing falsifier. If the probe and the TS numbers disagree, the disagreement is the finding — do not re-calibrate any bar to WikiText-2.
- Not a training-data change: no model is retrained on WikiText-2 for any other task. The probe trains charlm models on WikiText-2 text only, for the charlm comparison only.

## Sources
- Salesforce/wikitext dataset card, read via the HF helper this session (`hf.py search-datasets wikitext`): "The WikiText language modeling dataset is a collection of over 100 million tokens extracted from the set of verified Good and Featured articles on Wikipedia", CC BY-SA-3.0, WikiText-2 "over 2 times larger" than PTB. Dataset paper: Merity et al. 2016, arXiv:1609.07843 (Pointer Sentinel Mixture Models) — cited as the dataset's paper; its abstract was NOT re-read this session (arXiv returned HTTP 429 Too Many Requests after four successful reads — see research notes), so no claim is made from it here. All dataset facts above come from the HF card and the verified files, not from the paper.
- Tiny Shakespeare baselines (committed result JSONs, re-read this session): `torch-trm_ttt-charlm.json` 3.86 ppl (1500/d64), `torch-transformer-charlm.json` 9.96, `torch-trm_attn-charlm.json` 7.73, `torch-load52-charlm-lam0.0.json` 10.14; d=128: `torch-trm_ttt-charlm-d128.json` 2.77, `torch-transformer-charlm-d128.json` 7.77, `torch-trm_attn-charlm-d128.json` 5.86; crown run `torch-trm_ttt-charlm-d128-s6000.json` 2.04 ppl (acc 76.2%).

## Result (fill in only after running it)

PROBE DONE 2026-11-17 (matrix 19, local CPU, seed 0, AdamW lr 2e-3, 1500 steps, d=64). Harness: `tasks.py` CharLM union vocab (1,153 chars) + separate train/val files, `train.py --lm-data wikitext2`, test as confirmation only. Verified: train 10,929,707 chars, valid 1,145,909, 105 valid chars not in train, union 1,153.

Valid perplexity: trm_ttt **4.02** (test 4.09, acc 57.4%, 1617.9 s) < trm_attn **8.64** (test 8.73, acc 37.3%, 1712.8 s) < 52a **9.30** (test 9.36, acc 35.3%, 1218.2 s) < transformer **10.21** (test 10.28, acc 32.1%, 1063.5 s). Same ranking as Tiny Shakespeare except 52a and the transformer swap (TS: 52a 10.14 vs transformer 9.96; WT2: 52a 9.30 vs transformer 10.21).

Ratio trm_ttt / transformer = **0.394** valid (0.398 test) vs the bar ≤0.39 — the crown NARROWS (WEAKENED). It misses the bar by 0.004; the relative margin is essentially the same as on Tiny Shakespeare (TS ratio 0.388, 61.2% lower; WT2 0.394, 60.6% lower), so the win is real and the same size, but it does not clear the bar as written. Single seed; no second seed required by the spec. The d=128 secondary (bar ≤0.36) was not run. No verdict changes — this is a probe, not a candidate, and every falsifier stays calibrated to Tiny Shakespeare. (First trm_ttt attempt killed ~25 min in by a runtime restart; re-run from scratch.)
Results: torch-trm_ttt-charlm-wt2.json, torch-transformer-charlm-wt2.json, torch-trm_attn-charlm-wt2.json, torch-load52-charlm-lam0.0-hops1-wt2.json.
