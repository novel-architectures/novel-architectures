# Candidate 91 — WT-103 Pipeline + Transformer Baseline

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 90. This is the first leg of
> Matrix 29 (Nov 19-20, 2026): the WikiText-103 step-up Thomas picked
> from the 88 open question. It is infrastructure + baseline, not a
> model claim: no 85 number on WT-103 means anything until the
> baselines exist on the same corpus, steps, seed, and eval.

## Name
WT-103 pipeline + transformer baseline (d=128, 1500 steps, seed 0)

## Core mechanism (in plain words)
Nothing new in the model. The work is the corpus: WikiText-103 raw
(540M train chars, 50x WT2) loaded through the same CharLM path WT2
uses, with the union vocab recomputed (5008 chars — WT2's 1153 are a
strict subset). The transformer baseline runs first so 92 and 93 have
something to beat. One variable changes from the WT2 probes: the
corpus only (same d, steps, seed, eval shape, TF32 off, T4).

## Why it could beat the baselines
It is the baseline — it cannot beat itself. The question is whether
the pipeline is sound: a sane transformer number on WT-103 (same
order of magnitude as WT2's 8.85) proves the corpus, loader, vocab,
and eval all work, and then 92/93 are real tests. If the number is
wild, the pipeline is broken and running 85 on it would burn probes
on a corrupted corpus.

## What it would fail at
- The build, not the model: a WT-103 loader bug, a vocab mismatch,
  or a Kaggle dataset that drops the 543MB corpus would burn the
  probe before any number lands. Guards: the 5-step CPU dry runs
  (transformer / trm_ttt / comp85, all finite, vocab 5008, run at
  design time) + the 30-step in-kernel smoke before the headline.
- Memory: the stock CharLM encoding builds a 540M-int Python list
  (~15GB) — fixed at design time with chunked np.fromiter into
  int16 (tasks.py:_encode_text). WT2 batches are bit-identical to
  the old path (verified against the int64 reference).
- The corpus source: the S3 zip endpoint is dead (PermanentRedirect,
  then empty reply) and the HF zip 404s — the data came from the
  Salesforce/wikitext parquet shards, converted to raw text. If the
  conversion dropped or duplicated lines, the corpus is subtly wrong.
  Spot checks at design time: train head shows genuine WikiText raw
  text (article headings, non-ASCII chars), line counts 1,801,350 /
  3,760 / 4,358, char counts 540,095,683 / 1,145,910 / 1,289,980.

## What would falsify it (a test that could kill it)
- Pipeline kill (not a model kill): 30-step in-kernel smoke diverges
  (non-finite loss), vocab != 5008, or a WT-103 file missing from the
  Kaggle bundle — stop and fix the build, do not run the headline.
- Sanity bar (Kaggle T4, TF32 off, d=128, 1500 steps, seed 0): val
  ppl < 15 AND test ppl finite and < 2x val. The < 15 is a pipeline
  sanity ceiling, not a competitive bar: WT2's transformer was 8.85
  on the same kind of text, so >= 15 means the corpus/loader is
  suspect. Val >= 15 = KILLED as a pipeline (fix the corpus, do not
  report it as a model result).
- Verdict rule: all bars pass = PASS (the pipeline is sound and the
  transformer WT-103 baseline stands). Any bar misses = KILLED as a
  pipeline.

## Prototype plan
- Build (done at design time): data/wikitext103-raw-v1/{train,valid,
  test}.txt from the HF parquet shards; train.py:_make_lm wikitext103
  path + LM_VOCAB/LM_CORPUS/LM_SUFFIX maps; train_gpu.py + train_comp85_
  charlm.py take --lm-data wikitext103; tasks.py chunked encoder.
  Staged into kaggle/dataset/data/wikitext103-raw-v1/ (first Matrix 29
  kernel push versions the dataset, ~550MB upload, one-time).
- Kernel kaggle/kernel-transformer-wt103-d128: run_gpu("transformer",
  steps=1500, d=128, lm_data="wikitext103", device="cuda"), 30-step
  smoke first (finite loss, vocab 5008), TF32 off. Push via
  kaggle/push-kernel.sh (dataset re-sync + version + push).
- Params recorded BEFORE running: transformer d=128 vocab 5008 =
  1,683,856 (computed Nov 20 from the param count via the venv python
  — build_model("transformer", 5008, d=128)).
- Cost: one Kaggle probe (~30-60 s compute + queue + dataset copy).
  If the smoke fails, the headline does not run.

## Sources
- Candidate 88 spec (Nov 19, 2026): Option A needs the loader build +
  TWO baseline probes first (transformer + TRM+TTT on WT-103) before
  85's probe means anything — three Kaggle probes total.
- WT2 baselines (Nov 17, 2026, same eval): transformer val 8.847 /
  test 8.946; trm_ttt val 2.862 / test 2.935; 85 val 2.264 / test 2.337.
- WT-103 corpus: Salesforce/wikitext wikitext-103-raw-v1 parquet
  shards (train 2 shards, valid + test 1 each, ~315MB parquet ->
  543MB raw text). S3 zip endpoint dead, HF zip 404 — parquet only.

## Result (fill in only after running it)

**Verdict: NOT RUN — designed Nov 20, 2026, awaiting launch.**
