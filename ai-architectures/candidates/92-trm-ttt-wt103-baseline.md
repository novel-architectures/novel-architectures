# Candidate 92 — TRM+TTT WT-103 Baseline

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 90, 91 is the WT-103 pipeline +
> transformer baseline. This is the second leg of Matrix 29 (Nov 19-20,
> 2026): the second baseline 85's WT-103 probe is judged against. It
> runs only after 91 lands — if 91 is killed as a pipeline, 92 does
> not run.

## Name
TRM+TTT on WT-103 (d=128, 1500 steps, seed 0)

## Core mechanism (in plain words)
Nothing new. TRM+TTT is the run's former LM crown (WT2 val 2.862 vs
transformer 8.847 at the same budget) — the strongest baseline 85 has
to beat on the harder corpus. Same model, same budget as 91 (d=128,
1500 steps, seed 0, Kaggle T4, TF32 off); only the model changes.

## Why it could beat the baselines
On WT2 it beat the transformer by 3.1x (2.862 vs 8.847). If the TTT
fast-weight mechanism is doing real work and not memorizing WT2's
small quirks, the gap should hold on 50x more text — WT-103 punishes
memorization and rewards mechanisms that generalize. If the gap
collapses, the TTT edge was a small-data artifact, and that itself
is a result about what survives scale.

## What it would fail at
- It inherits 91's pipeline: if 91's number was sane but the corpus
  has a subtle defect (e.g. duplicated train lines leaking into
  valid), 92's number is equally suspect. Guard: 91's sanity bar
  (val < 15, test < 2x val) plus the same in-kernel smoke.
- Seed noise: a single seed at 1500 steps. A close call (within ~5%
  of the transformer) gets decided on CPU per the run's rule, or
  re-run on seed 1 — the spec does not call a 1-2% gap a win.

## What would falsify it (a test that could kill it)
- Kaggle T4, TF32 off, d=128, 1500 steps, seed 0, same eval as 91.
  Bars: val ppl < transformer's WT-103 val ppl (from 91) AND test
  ppl finite and < 2x val. No absolute ppl bar is set: the honest
  comparison on a new corpus is relative to the baseline run on the
  same corpus, not an invented constant.
- Val ppl >= transformer's WT-103 val = KILLED as a harder-data edge
  (the TTT win does not survive WT-103 at this scale). The 93
  headline still runs — 85 would then be judged against the
  transformer instead, and the spec records that change.
- Smoke: 30-step in-kernel smoke first (finite loss, vocab 5008).
  If it fails, stop and fix the build — do not burn the headline.
- Verdict rule: all bars pass = PASS (TRM+TTT holds the stronger
  baseline on WT-103). Val bar misses = KILLED as a harder-data edge.

## Prototype plan
- No new code: train_gpu.py run_gpu("trm_ttt", lm_data="wikitext103")
  already takes the corpus (built for 91).
- Kernel kaggle/kernel-trm-ttt-wt103-d128: run_gpu("trm_ttt",
  steps=1500, d=128, lm_data="wikitext103", device="cuda"), 30-step
  smoke first, TF32 off. Push via kaggle/push-kernel.sh.
- Params recorded BEFORE running: trm_ttt d=128 vocab 5008 =
  1,634,193 (computed Nov 20 from the param count via the venv python
  — build_model("trm_ttt", 5008, d=128)).
- Cost: one Kaggle probe (~60 s compute + queue + dataset copy).
  Runs only after 91 lands PASS.

## Sources
- WT2 baselines (Nov 17, 2026, same eval): transformer val 8.847 /
  test 8.946; trm_ttt val 2.862 / test 2.935 (ratio 0.32).
- Candidate 91 (Matrix 29): transformer WT-103 baseline, same budget
  — 92 is judged against its number.

## Result (fill in only after running it)

**Verdict: NOT RUN — designed Nov 20, 2026, awaiting 91 then launch.**
