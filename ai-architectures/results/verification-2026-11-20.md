# Verification run — 2026-11-20 (Thomas: "prove we're not just tweaking")

Purpose: independent check of the headline claims — eval integrity, baseline
fairness, seed robustness, ablation discrimination, statistical honesty.
Scope: Matrix 28 results (85/86/88/89/90) + Matrix 29 legs 91/92/93.
Method: read the trainers and result JSONs directly; re-ran the cheap
comparisons on fresh seeds; sampled the corpora for leakage. Did NOT re-read
notes.md / final-report.md. 93's Kaggle kernel was COMPLETE when checked and
its output was pulled (not disturbed while running).

## Verdicts (per claim)

| Claim | Verdict |
|---|---|
| 85 beats transformer at matched params (WT2) | **PASS** — 90 (d=100, 100.05% of transformer params): val 2.35 vs 8.85. 86 (81, 99.98%): val 4.86 vs 8.85. Both seeds of 85 agree (see variance). |
| 85 holds exact tests (joint guard) | **PASS** — seeds 0+1: MQAR 90.5%/89.8%, rcopy 99.96%/100%, parity 100% at 16/32/64, falsifier PASS both seeds. Seed 2 running (see Pending). |
| TRM+TTT WT-103 bar (92) | **PASS** — val 2.764 / test 2.809 vs transformer 9.132 / 9.220 on WT-103. JSON matches kernel log. |
| 93 (85 on WT-103) beats TRM+TTT | **PASS (probe leg)** — val 2.279 / test 2.314 vs 2.764; stack ablation 3.75x. Joint guard leg PENDING (see below). |
| No train/test leakage | **PASS** — 0/4000 sampled 200-char windows shared between any split pair, both corpora. One honest caveat: union vocab (see §1). |
| Baselines trained under the same protocol | **PASS** — identical AdamW/cosine/batch/seed scheme, TF32 off in every kernel entry script, verified in code + result JSONs. One reporting gap (see §2). |
| Stack ablations discriminate | **PASS** — stack-kill craters LM ppl 3.3–6.2x across 4 runs; joint double-dissociation moves ONLY its own metric to chance, replicated across 3 runs (see §4). |

## 1. Eval integrity (leakage + reproducibility)

- Splits are separate files: train.txt / valid.txt / test.txt for both
  wikitext2-raw-v1 (10,929,707 / 1,145,909 / 1,289,979 chars) and
  wikitext103-raw-v1 (540,095,683 / 1,145,910 / 1,289,980 chars).
  `CharLM.batch(split=...)` draws only from that split's file.
- 200-char window overlap, 4000 random samples per split, MD5-hashed:
  WT2 val∩train 0/3991, test∩train 0/3997, test∩val 0/3997;
  WT-103 val∩train 0/3988, test∩train 0/3995, test∩val 0/3995. Clean.
- Train batches use seeds 1000+step; eval uses 10 fresh batches seeds
  90000+i on val, then the same seeds on test. Same eval batches for every
  model — comparisons are apples-to-apples, and test is never touched
  during training or model selection (val is the selection split).
- Reproducibility: 92's JSON (val 2.7637 / test 2.8091) matches its kernel
  log DONE line exactly; 93's JSON (val 2.2790 / test 2.3142) matches its
  DONE line exactly; 91's JSON matches its log. Result files are what the
  kernels printed.
- **Caveat (honest, symmetric, documented in code): the vocab is the UNION
  of train+valid+test characters** (WT2 1153, WT-103 5008). WT2 has 105
  valid-only and 37 test-only chars; WT-103 has 27 valid-only and 2
  test-only chars. The models never see test *text*, only the character
  set — and every model (transformer, TRM+TTT, 85) shares the same vocab,
  so it cannot bias the comparison. A train-only vocab would be stricter;
  the cost would be KeyErrors on those chars (that's why the union exists).
  Not a leak of labels or sequences. Flagged, not failed.
- **Bookkeeping gaps found and fixed during this run:** 89's WT2 seed-1
  JSON (val 2.345) and 92's WT-103 JSON (val 2.764) existed only in kernel
  output dirs, not in results/ — filed them in and rebuilt the status
  cache (377 files). 93's JSON filed the same way. The self-loop's pull
  step missed these two; worth a look at why (it pulls on COMPLETE, but
  these two predated the fix to its Kaggle lookup).

## 2. Baseline fairness (protocol symmetry)

Read `train.py run()`, `train_gpu.py run_gpu()`, `train_comp85_charlm.py`,
`train_comp86_charlm.py`, `train_comp87_charlm.py` and every Kaggle entry
script (`kernel-*/run_*.py`):

- Optimizer: AdamW lr 2e-3, weight decay 0.01, cosine anneal to 0.1x over
  the run — identical in all three trainers (train.py:80-82,
  train_gpu.py, train_comp85_charlm.py).
- Batch 64, chunk/seq-len 16/128, grad clip 1.0 — identical.
- Data: same `CharLM.batch` seeds (train 1000+step, eval 90000+i).
- Steps: 1500 for every WT2/WT-103 charlm headline (3000 only for 88's
  d=192 scale-up, which is labelled as such and compared against the
  1500-step 85, not against the transformer).
- TF32: set OFF in every kernel entry script before any import
  (`torch.backends.cuda.matmul.allow_tf32 = False`,
  `torch.backends.cudnn.allow_tf32 = False`); every GPU result JSON
  records tf32_matmul False / tf32_cudnn False, T4, torch 2.11.0+cu130.
- The transformer baseline was NOT handicapped: it ran the same 1500
  steps on the same data with the same optimizer. Its 28s runtime vs
  85's ~1850s is implementation speed (Python stack/TTT inner loops),
  not less training — FLOPs/step are comparable, wall time is not a
  training-budget difference.
- **Reporting gap (not a protocol difference):** `train.py`'s result dict
  has no `lr` field, so the transformer/TRM+TTT JSONs don't record lr —
  but the kernel scripts call `run_gpu` with defaults (lr 2e-3) and the
  code path is the same. Cosmetic; the comp85 trainers record lr
  explicitly. Suggest adding lr to train.py's result dict.
- **One real asymmetry to keep in mind:** 85's charlm adaptation adds the
  TTT block and uses its own mqar_head as the LM head, while the
  transformer uses the stock head. That's the architecture under test,
  not a protocol unfairness — and the param-matched runs (86/90) control
  for size. The unused counter/parity/rcopy heads (2–5k params) are
  counted in `params` but excluded from `params_active`; the matched
  comparisons use total params, which is the conservative direction.

## 3. Seed robustness (fresh-seed re-runs launched this run)

Variance table (existing seeds):

- 85 WT2 charlm d=128: seed 0 val 2.264 / test 2.337; seed 1 val 2.345 /
  test 2.426. Spread ±0.04 val ppl (~2%). Gap to transformer (8.847) is
  ~6.5 ppl — ~160x the seed spread. Not seed luck.
- 85 joint guard d=64: seed 0 MQAR 90.49% / rcopy 99.96% / parity 100%;
  seed 1 MQAR 89.77% / rcopy 100% / parity 100%. Spread <1 pt.
- 90 joint guard d=100 seed 1: MQAR 90.8% / rcopy 99.9% / parity 100%.
- 86 joint guard (81) d=110 seed 1: MQAR 91.29% / rcopy 100% / parity 100%.
- 85 WT2 charlm d=100 (90): val 2.350; d=192 (88, 3000 steps): val 1.810.
- WT-103 (all seed 0, single seed — see honesty note): transformer 9.132,
  TRM+TTT 2.764, 85 2.279.

Fresh-seed re-runs launched 2026-11-20 ~13:00 EST by this verification:

- **Kaggle kernel charlesblob/arch-wt2-d128-s1** (transformer + TRM+TTT,
  WT2, d=128, 1500 steps, **seed 1**): the baseline side of the WT2
  comparison had only seed 0. Result below once pulled.
- **Local CPU joint guard, comp85 d=64, 2000 steps, seed 2**
  (log logs/comp85-joint-d64-seed2.log, pid 13206, checkpoint prefix
  comp85-joint-seed2 — seed-aware, no collision with seed 0/1
  checkpoints). ~55 min. Result below once finished.

### Seed-1 baseline results (pulled 2026-11-20 ~13:10 EST)
- transformer WT2 d=128 seed 1: val **8.572** / test 8.729 (seed 0: 8.847 /
  8.946). Seed spread 0.28 val ppl. TF32 off, T4, 28.7s. JSON matches
  kernel log DONE line. Filed in results/.
- TRM+TTT WT2 d=128 seed 1: val **2.789** / test 2.837 (seed 0: 2.862 /
  2.935). Seed spread 0.07 val ppl. TF32 off, T4, 52.9s. Filed in results/.
- Updated two-seed picture, WT2 d=128: transformer 8.85 / 8.57 (mean
  8.71); TRM+TTT 2.86 / 2.79 (mean 2.83); 85 2.26 / 2.35 (mean 2.30).
  The 85-vs-transformer gap (~6.4 ppl) is ~24x the transformer's own
  seed spread (0.28) and ~160x 85's spread (0.04). Not seed luck.
  TRM+TTT-vs-transformer gap is likewise ~20x its seed spread.

## 4. Ablation check (does the stack actually do the work)

Code audit: `scm.py:178` — `set_ablate(stack=True)` replaces ONLY the
stack top read with zeros (`top_read = zeros_like(S[:, 0])`), counters
kept, recall column untouched. The ablation measures what it claims.

LM stack-ablation ratios (ablated val ppl / intact val ppl):
- 85 WT2 d=128 seed 0: 10.03 / 2.26 = **4.43x**
- 85 WT2 d=128 seed 1: 14.59 / 2.35 = **6.22x**
- 85 WT2 d=100 (90): 7.73 / 2.35 = **3.29x**
- 85 WT2 d=192 (88): 7.63 / 1.81 = **4.22x**
- 85 WT-103 d=128 (93): 8.54 / 2.28 = **3.75x**
- 86 (81) d=110: 25.09 / 4.86 = **5.17x**
- 87 d=128: 17.68 / 4.78 = **3.70x** (killed on headline anyway)
Every run: killing the stack craters perplexity 3–6x. The stack is load-
bearing on real text, not decoration. (At 30 steps the ratio is 1.0 —
the stack hasn't learned anything yet. Expected.)

Joint double-dissociation (same weights, eval-time ablations; replicated
across 85 d=64 seed 1, 85 d=100 seed 1, 81 d=110 seed 1 — numbers below
are 85 d=64 seed 1, the others match within ~1 pt):
- Ablate read (recall+TTT): MQAR 89.8% -> **1.4%** (chance 1/64 = 1.6%);
  rcopy stays 100%; parity stays 100%.
- Ablate stack: rcopy 100% -> **6.4%** (chance 1/16 = 6.25%); MQAR stays
  89.8%; parity stays 100%.
- Ablate register (counter): parity 100% -> **48.6%** (chance 50%); MQAR
  stays 89.8%; rcopy stays 100%.
Each ablation moves ONLY its own metric to chance and leaves the others
at full strength. Three independent mechanisms, each necessary for its
own task, none doing the others' work. This is the strongest evidence
in the run that the wins are mechanistic, not a shared trick or an eval
artifact.

Control note: there is no "sham" ablation in the codebase (an ablation
that should NOT move anything). The dissociation pattern above serves
that role: each ablation is the control for the other two — e.g. the
stack ablation leaving MQAR at 89.8% IS the control showing the
ablation mechanism doesn't corrupt the model generally. A dedicated
no-op control (ablate the unused counter/parity heads in the LM probe)
would be a nice addition for the writeup but is not blocking: the
unused heads are already excluded from params_active and never read by
the LM logits path.

## 5. Statistical honesty (where claims rest on one seed)

- **WT-103 numbers are single-seed (seed 0) for all three models.**
  91/92/93 each ran once. The gaps are large (transformer 9.13 vs
  TRM+TTT 2.76 vs 85 2.28), and the WT2 two-seed spread for 85 is only
  ±0.04 ppl — but strictly, WT-103 has no measured seed variance yet.
  A seed-1 WT-103 re-run of 92+93 is the honest next step before the
  writeup (designed, not launched — see Pending; ~35 min T4 each).
- **WT2 transformer baseline was single-seed until this run** — the
  seed-1 kernel above closes that gap.
- **Joint guards are two-seed for 85 d=64** (seeds 0, 1) and single-seed
  for d=100/d=110/d=192. Seed 2 (running) makes d=64 three-seed.
- **93's joint guard hasn't run yet** — the probe leg passed; the guard
  leg (d=128, seed 1, CPU, --force-cpu per the Matrix 29 spec) is still
  owed before 93 is a full PASS.
- The 128-pair MQAR sweep (~35%) is a known test artifact (key
  collisions cap it at 45%), documented in Phase 19 — not a model
  failure, and not used as a headline.

## Pending / next steps

1. Seed-1 WT2 baselines (Kaggle arch-wt2-d128-s1) — DONE 2026-11-20
   ~13:10 EST. Transformer seed 1 val 8.572, TRM+TTT seed 1 val 2.789.
   Filed in results/, cache rebuilt (379 files). Gap to 85 is ~24x the
   baseline seed spread.
2. Seed-2 joint guard (local CPU, RUNNING, log
   logs/comp85-joint-d64-seed2.log) — fill §3 on completion; ~55 min.
   Recorded in logs/last-trainer.cmd so the self-loop watches it.
   At write time: step 300/2000, losses tracking seeds 0/1 normally.
3. 93 joint guard (d=128, seed 1, CPU, --force-cpu) — NOT launched:
   local CPU is busy with (2); launching a second CPU trainer would
   slow both and confuse the watchdog. Launch after (2) finishes.
4. Seed-1 WT-103 re-run of 92+93 (designed, not launched — needs a GPU
   run each, ~35 min T4): the honest variance check before the writeup.
5. Cosmetic: add `lr` to train.py's result dict so baselines record it
   like the comp85 trainers do.
6. Investigate why the self-loop's output pull missed 89-seed1 and 92
   JSONs (both were in kernel output dirs, not results/).

## Bottom line

The wins are real. Same protocol, TF32 off, no leakage, two-seed
agreement where measured, and the ablations show three distinct
mechanisms each doing only their own job. The gaps (6.5 ppl on WT2,
0.5 ppl on WT-103 over TRM+TTT) are 10–100x the measured seed noise.
What is NOT yet proven: WT-103 seed variance (single seed) and 93's
joint guard. Those are the two honest gaps before the writeup.
