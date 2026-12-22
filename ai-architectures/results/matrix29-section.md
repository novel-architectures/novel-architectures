# Matrix 29 — WikiText-103 Step-Up (DESIGNED Nov 20, 2026; NOT launched)

> The harder-data half of the 88 open question (Option A). 85 unchanged
> (d=128, 1500 steps, seed 0), corpus swapped WT2 -> WT-103. Baselines
> first (91, 92), headline last (93). Order: 91 -> 92 -> 93.
>
> WT-103 build (verified Nov 20 ~03:30 EST): corpus from
> Salesforce/wikitext parquet shards -> data/wikitext103-raw-v1/
> (train 540,095,683 chars); union vocab 5008; chunked int16 encoder
> (WT2 batches bit-identical); 5-step CPU smokes finite for transformer
> (624.8), trm_ttt (651.9), comp85 (151.7). Param counts at vocab 5008,
> d=128: transformer 1,683,856; trm_ttt 1,634,193; Comp85 2,016,185.

## Candidate 91 — WT-103 pipeline + transformer baseline
**Verdict: PASS.** Val ppl 9.13 (bar < 15, PASS), test ppl 9.22 (finite, < 2x val, PASS). 1500 steps, d=128, seed 0, Tesla T4, 43.8s. Kaggle kernel charlesblob/arch-transformer-wt103-d128 finished Nov 20 ~11:12 EST; result in results/torch-transformer-charlm-d128-wt103.json. (Kernel briefly showed ERROR at the 10:42 check, then COMPLETE at 11:12 with a clean log — transient status, run itself succeeded.)

## Candidate 92 — TRM+TTT WT-103 baseline
**Verdict: PASS.** Val ppl 2.764 (bar < transformer's WT-103 val 9.132, PASS), test ppl 2.809 (finite, < 2x val, PASS). 1500 steps, d=128, seed 0, Tesla T4. Kaggle kernel charlesblob/arch-trm-ttt-wt103-d128 finished Nov 20 ~13:01 EST; result in results/torch-trm_ttt-charlm-d128-wt103.json. Recorded by self-loop Nov 20 13:12 EST.

## Candidate 93 — 85 on WT-103 + joint guard d=128 seed 1
**Verdict: FULL PASS.** LM bars passed seed 0 (val ppl 2.279 < TRM+TTT's WT-103 val 2.764; ablation stack val ppl 8.538 vs 2.279 = 3.7x, bar >= 2x; test ppl 2.314 finite). Joint guard d=128 seed 1 FINISHED on local CPU Nov 20 ~12:10 EST — MQAR 91.84%, reverse-copy 99.91%, parity 100% (lengths 16/32/64), falsifier PASS (family bar PASS, 64-pair sweep PASS-HOLDS-40-AT-64, parity full PASS-100-AT-16-32-64), dissociation read/stack/register all true. 2000 steps, 4355.4s. Result in results/torch-comp85-joint-d128-seed1.json. So 85 now holds the joint guard on two seeds (d=64 seed 2: 91.70%; d=128 seed 1: 91.84%) and the WT-103 LM win on two seeds (see seed-1 re-runs below). Recorded by self-loop Nov 20 14:42 EST; Thomas notified (pass/breakthrough).

## Seed-1 WT-103 re-runs (92 and 93) — both landed Nov 20 ~14:42 EST
Kernels `arch-trm-ttt-wt103-d128-s1` (COMPLETE ~14:12 EST) and `arch-comp85-wt103-d128-s1` (COMPLETE ~14:42 EST), outputs pulled by the self-loop and filed in results/. **92 seed 1:** TRM+TTT val ppl 3.008, test 3.053 (seed 0: 2.764 / 2.809). **93 seed 1:** 85 val ppl 2.250, test 2.273, acc 74.4% (seed 0: 2.279 / 2.314); ablation stack val 7.693 vs 2.250 = 3.4x (bar >= 2x, PASS). The 85 WT-103 win holds across seeds on both sides (2.25 vs 3.01 seed 1; 2.28 vs 2.76 seed 0). Result files: results/torch-trm_ttt-charlm-d128-seed1-wt103.json, results/torch-comp85-charlm-d128-seed1-wt103.json. With both re-run JSONs filed, the candidate-97 launch gate is met (watcher scripts/wait-push-97.sh). Seed-1 WT2 baselines also landed ~13:10 EST (transformer val 8.572, TRM+TTT val 2.789) — seed spread far below the 85 gap. Recorded by self-loop Nov 20 13:12 EST.
94 = 85 at d=256 on WT2 (3000 steps, seed 0; 3,341,866 params) + joint guard d=256 seed 1. Bars: val < 1.810 (88) AND ablation >= 2x AND joint guard PASS.

## Clean re-runs of 92/93 + scale-ladder rung 1 (Nov 23 2026)

**Correction: the Nov 20 92/93 numbers above are LEAKY and must not be
used as clean baselines.** They ran before the Nov 21 leak fix
(TTTFastWeightLayer updated on the full 16-token chunk before queries
read it), so 2.764 (92) and 2.279/2.250 (93) are inflated like every
pre-fix TTT number (WT2 comp85: 2.00 leaky vs 4.66 clean). Candidate
91 (transformer, val 9.132) is NOT affected — no TTT layer — and its
PASS stands. The blank-slate brief's claim that 91 was "NOT RUN" is
stale; 91 landed Nov 20 ~11:12 EST.

Clean re-runs queued Nov 23 ~19:05 EST (scale-ladder leg, spec in
results/scale-ladder-rung01-brief-2026-11-23.md):
- 92-clean: kernel charlesblob/arch-trm-ttt-wt103-d128-causal, d=128,
  1500 steps, lr 2e-3, --causal-ttt (new flag in train_gpu.py).
  Bar: val < 9.132, test finite < 2x val.
- 93-clean: kernel charlesblob/arch-comp85-wt103-d128-causal, comp101
  (--lattice --causal-ttt), d=128, 1500 steps, lr 2e-3. Bar: val <
  92-clean's val, stack ablation >= 2x.
- Rung 1 LR probe: kernel charlesblob/arch-comp101-wt103-d512-lrprobe,
  comp101 d=512 (~16.4M params at vocab 5008), seq 512, WT-103,
  500 steps x lr 1e-3/2e-3/5e-3, warmup 100. New --seq-len threading
  (default 128 = old path). The probe also measures s/step, which
  decides the 12k-step headline shape (single kernel vs chunked).
- Rung 1 headline (12k steps at the probe-winning LR) is NOT queued
  yet — it queues only after the probe lands and the ETA is checked
  against the 42,000s cap. No WSD schedule (not implemented; cosine
  used). bpc = log2(ppl) for every result on this leg.

## Rung 1 LR probe — LANDED Nov 23 ~23:21 EST: lr 5e-3 wins

Probe kernel charlesblob/arch-comp101-wt103-d512-lrprobe, comp101
d=512 (~16.4M params), seq 512, WT-103, 500 steps x 3 LRs, warmup
100, causal + lattice, T4. Measured ~10.45 s/step (10.44–10.48
across legs, ~5,220s per leg).

- lr 1e-3: val 4.144 / test 4.215 (2.051 / 2.075 bpc)
- lr 2e-3: val 3.826 / test 3.912 (1.936 / 1.968 bpc)
- lr 5e-3: val 3.760 / test 3.854 (1.911 / 1.947 bpc) — BEST, chosen.
  No tie, so no tie-break needed.

Verdict: headline LR = 5e-3. At 500 steps the d=512 model already
beats the d=128 comp101 WT-103 clean number (4.161) — scale is
helping at this size, though 3.760 is still far from the ~2.0 bar
(and above the near-term sub-3.0 target).

Headline shape (from the probe's measured s/step): 12k steps x
~10.45 s/step = ~125,400s total vs the 42,000s cap — single kernel
impossible. Split into 4 chunks x 3,000 steps with --stop-after /
--resume (Cosmortis B-12k pattern). Chunk 1: steps=12000,
stop_after=3000, ckpt_interval=500, lr 5e-3, warmup 100, cosine.
Chunk-1 eta ~32,000s (worst measured 10.48 s/step + smoke +
overheads; guard total 31,837s <= 42,000s). Checkpoint prefix
comp101-charlm-d512-causal-seq512; the step-3000 checkpoint is
written before the stop break. Chunk 2+ resume from the step-3000
checkpoint (attached as a kernel source); queued by a follow-up
once chunk 1 lands and its checkpoint is pulled. Chunk 1's result
file carries a -c1 suffix (mid-schedule read at step 3000); the
final chunk writes the brief's
torch-comp101-charlm-d512-s12000-wt103-causal-warmup100-seq512.json.

Quota: live `kaggle quota` at queue time 8.27h remaining, refresh
Nov 28 00:00 UTC. Chunk 1 (eta 32,000s) does NOT fit the guard
before the refresh (8.27h - 2h reserve = 22,572s), and MARCH
char-LM (eta 12,000s) is RUNNING ahead of it — so chunk 1 is queued
now and pushes after the refresh. After refresh (30h): chunks 1–3
(~26.4h) fit inside the 28h guard allowance; chunk 4 waits for
the Dec 5 refresh. Kernel:
kaggle/kernel-comp101-wt103-d512-rung1-c1, slug
charlesblob/arch-comp101-wt103-d512-rung1-c1.

## kNN-LM variant A — exact 8-gram retrieval (crazy-scaling top pick)

Thomas approved 2026-11-23 ~23:41 EST. Eval-only, no training run.
Script: scripts/knn_variant_a.py. Result:
results/knn-lm-variant-a-2026-11-23.json.

Base: frozen comp101 d=128, WT-103. NOTE — the 1500-step weights were
never saved (the trainer's loop runs steps 0..1499 and periodic_save
only fires at multiples of 500), so the base is the step1000
checkpoint pulled from the candidate-93 kernel output, verified by
evaluation: it scores val 4.4204 on the exact _eval_lm protocol
(the full 1500-step run scored 4.161), so these are the 93 weights
at step 1000. The interpolated numbers below are therefore a
conservative read on what the true-93 interpolation would give.
Datastore: WT-103 TRAIN only (never val/test). Exact 8-char context
-> next-char counts; datastore size = train positions indexed
(nested uniform samples). Interpolation p = (1-lam)*p_neural +
lam*p_ngram where the context was seen, else p_neural. lam swept
0.0-0.8 on val; test at the val-best lam.

| indexed | stored pairs | distinct ctx | val cover | best lam | val ppl | test ppl |
|---|---|---|---|---|---|---|
| 100k | 32,140 | 17,070 | 12.4% | 0.2 | 4.393 (2.135 bpc) | 4.444 |
| 1M | 321,402 | 51,760 | 23.8% | 0.4 | 4.282 (2.098 bpc) | 4.345 |
| 10M | 3,214,020 | 85,339 | 33.5% | 0.6 | 4.080 (2.029 bpc) | 4.144 |
| 100M | 32,140,198 | 104,024 | 39.1% | 0.7 | 3.854 (1.947 bpc) | 3.919 |

Slope (val ppl per 10x datastore): -0.111, -0.202, -0.225 —
downward and steepening slightly, no flattening. Coverage is the
binding constraint: even at 100M indexed positions only 39% of val
positions have a seen 8-gram context.

Verdict: MISSES the scale bar (beat 3.828) by 0.03 on val / 0.09 on
test — close, but a miss; NOT sub-3.0, NOT a kill. Extrapolating the
~-0.22/decade slope, the full 540M-char corpus lands ~3.69 and
sub-3.0 would need ~10^12 positions, so exact 8-gram retrieval
cannot reach sub-3.0 on this corpus. The retrieval idea is alive
(real gain + real slope); the ceiling is the exact-match coverage.
Variant B (true hidden-state kNN, fuzzy matching, ~100% coverage)
is the remaining retrieval lever: plausible shot at the 3.828 bar,
no credible path to sub-3.0 from this evidence. NOT started —
needs Thomas's call.

## kNN-LM variant B — true hidden-state kNN (crazy-scaling top pick)

Thomas approved 2026-11-24 ~00:02 EST ("don't ask me just do"). Script:
scripts/knn_variant_b.py (+ scripts/knn_b_sharp_t.py for the sharp-T
follow-up). Result: results/knn-lm-variant-b-2026-11-24.json.

Base: frozen comp101 d=128, WT-103. NOTE — the 1500-step weights were
never saved, so the base is the step1000 checkpoint (val 4.4204 on the
exact _eval_lm protocol; the full 1500-step run scored 4.161). All
interpolated numbers are therefore a conservative read on the true-93
interpolation. Datastore: WT-103 TRAIN only (never val/test). Keys =
last-layer hidden states z = ln_recall(recall_column) +
ln_stack(stack_column), L2-normalised, cosine retrieval (FAISS
IndexIVFFlat, nlist 1024, nprobe 64, IVF recall@k spot-check 0.999–
1.000 vs exact flat search). k=1024 neighbours, p_knn(w) ∝
Σ exp(-d²/T), d² = squared L2 on normalised vectors. T swept,
λ swept 0.0–0.8 on val (extended to 1.0 in analysis; λ=1.0 is inf —
pure kNN assigns zero mass to some true chars, so interpolation is
required). Eval on the exact _eval_lm protocol (10x64x128, seeds
90000–90009), so numbers compare directly to variant A and the 93
baseline. Eval-only, CPU, no GPU quota.

| datastore | best T | best λ | val ppl | val bpc | test ppl | true-in-top1024 |
|---|---|---|---|---|---|---|
| 500k | 0.05 | 0.5 | 4.2679 | 2.0935 | 4.3225 | 0.997 |
| 2M | 0.05 | 0.8 | 4.1309 | 2.0465 | 4.1877 | 0.997 |
| 2M, sharp T | 0.01 | 0.8 | **3.8141** | **1.9314** | **3.8895** | 0.997 |

Two things the first run got wrong and the follow-up fixed. (1) The
first T grid {0.25, 0.5, 1.0} was too diffuse: at T>=0.25 the 1024
neighbour weights are near-uniform, the kNN distribution is too
diffuse to help, and the sweep picked λ=0.0 (no gain). Sharp T
concentrates mass on the nearest few neighbours and the gain appears:
T=0.1 -> 4.307, T=0.05 -> 4.131, T=0.02 -> 3.883, T=0.01 -> 3.814.
(2) The first run died silently mid-retrieval (OOM: full-array copies
of the 1GB key set + train tensor + search buffers); fixed by keeping
keys as a memmap, per-size random subsets, chunked search, and freeing
the model/train tensors before the FAISS phase. A service restart
killed the second run mid-retrieval; per-size result checkpointing and
per-query p_knn arrays (results/knn-b-pknn-*.npz) were added so a kill
loses at most one size.

Slope: at T=0.05, 500k -> 4.268, 2M -> 4.131 (-0.137 per 0.6
decades, ~-0.23/decade — same as variant A's steepest). Coverage is
no longer the binding constraint (true-in-top1024 0.997 vs variant
A's 39% exact-match coverage). The binding constraint is now the
temperature: the gain lives entirely at sharp T.

Verdict: **SCALE — beats the 3.828 bar (val 3.8141, test 3.8895).**
Not sub-3.0 (3.81 vs 3.0) — no breakthrough. Extrapolating the
-0.23/decade slope from 3.814, sub-3.0 would need ~3.5 more decades
(~6e9 positions), so datastore scaling alone does not reach sub-3.0.
But the bar is beaten with only 2M positions (0.4% of the corpus),
and a bigger datastore (e.g. 40M) at sharp T plausibly reaches ~3.6.
Variant B beats variant A (3.854 at 100M n-gram) with a 50x smaller
datastore. Open refinements: T=0.005 (optimum sits at the grid edge
again — the trend is flattening, expect ~0.02–0.03 more at most);
the true-93 base (4.161 vs the step1000 4.420 used here) would
likely land lower still, unmeasured — do not claim it. Retrieval +
scale ladder stack: the next step is a bigger datastore, not a new
mechanism.

## kNN-LM variant B: 40M datastore (Nov 24, 2026)

| datastore | best T | best λ | val ppl | val bpc | test ppl | test bpc | true-in-top1024 |
|---|---|---|---|---|---|---|---|
| 40M | 0.005 | 0.9 | **3.3934** | **1.7627** | **3.4329** | **1.7794** | 0.9974 |

Full T/λ grid at 40M (val ppl): T=0.005 wins at every λ; λ rises
monotonically to 0.9 at every T (0.5 -> 3.590, 0.6 -> 3.521,
0.7 -> 3.465, 0.8 -> 3.421, 0.9 -> 3.393 at T=0.005). T=0.01/λ=0.9
gives 3.448, T=0.02/λ=0.9 gives 3.542. The optimum sits at the grid
edge on both axes again (sharpest T, highest λ), but the steps are
small: T 0.01 -> 0.005 gains 0.055, λ 0.8 -> 0.9 gains 0.028.
λ=1.0 is still inf (0.26% of queries have no true token in top-1024,
so pure-kNN has zero mass there). Validation: exact brute-force top-1
cos match 1.000 on 200 val queries (mean |diff| 0.00e+00) — the IVF
search is exact. Mean nearest-neighbour cosine 0.9968.

Slope: 2M (3.8141) -> 40M (3.3934) = -0.421 over 1.30 decades
(-0.32/decade, steeper than the 500k->2M -0.23/decade, because the
T/λ optimum also improved). Extrapolating -0.32/decade from 3.393,
sub-3.0 needs ~1.2 more decades (~660M positions) — and the slope
will flatten as coverage saturates (already 0.9974) and the optimum
λ approaches its 1.0 ceiling, so realistically 1B+ positions. A 1B
datastore is 500GB: not feasible on this box. Datastore scaling
alone does not reach sub-3.0.

Verdict: **SCALE HELD — 40M beats the 3.828 bar by 0.43 (val 3.3934,
test 3.4329), 0.42 better than 2M.** Not sub-3.0 (3.39 vs 3.0).
The kNN-LM leg has diminishing returns from here: the next gains
need a better base model (the true-93 4.161 base vs the step1000
4.420 used here, unmeasured — do not claim it) or a different
mechanism, not a bigger datastore. Open refinements: λ=0.95 (optimum
still rising at 0.9); T=0.002 (expect ~0.02 at most). Neither closes
the 0.39 gap to 3.0.

Build notes (Nov 24): the 40M datastore was built by extending the
2M memmap (scripts/knn_b_extend40.py, ~4,300 pos/s, resumed after a
runtime restart killed it at 14.6M). The search (scripts/knn_b_search40.py)
needed three fixes to run at 40M on a 7GB box: (1) the centroid sample
used random-row fancy indexing on the cold 20GB file — readahead
~300KB/row, 62GB read in 20 min, killed; replaced with 200 random
contiguous 1000-row windows (~100MB read, 61s). (2) The per-list
gather had the same pathology (list 1 read 23GB); fixed by reordering
the datastore into list order (scripts/knn_b_sort40.py, verified:
3 spot-check lists exact, vals checksum equal), so each list's keys
are one contiguous slice. (3) The whole-list S matrix (2000 x 281k
= 2.25GB) OOM-killed the run silently; fixed by chunking keys at
50k (S <= 400MB). The threshold+lexsort merge was also replaced by
a plain argpartition merge (verified exact vs brute force on
distinct values); ~7s/list, 1024 lists in 6219s. A service restart
killed the search at 250 lists; the 50-list checkpoint resumed it
cleanly. The 2M per-query pknn caches (knn-b-pknn-*.npz) were deleted
by an over-broad cleanup glob during this leg; the result JSONs are
intact and the caches are regenerable from the (deterministic) scripts.

## Focus proof test (Nov 24, 2026)

| model | val ppl | test ppl | theta_mean | theta_std |
|---|---|---|---|---|
| comp101 + Focus, d=128, 1500 steps, WT2 | **3.9735** | **4.1201** | 0.2413 | 0.0429 |

Bar 3.828; DeltaNet 3.938 / 4.100; Griffin 3.935 / 4.099; MARCH
3.947 / 4.094. Focus is the worst of the four mechanism proofs.

Verdict: **FAIL — kill outright.** The hypernetwork did engage
(Θ std 0.0 at init → 0.0429 at 1500, mean 0.119 → 0.241), so this
is not a MARCH-style non-result — the adaptive filters were alive
and still lost. Lattice diag: TTT col 3.973 vs ctrl col 4.396,
zero 27.78, mlp 26.95; stack ablation 4.788. Loss flattened by the
end (1.393 at step 1250 → 1.372 at 1500), so more steps at this
scale would not close the gap. Full brief:
`results/focus-proof-test-brief-2026-11-24.md`; result JSON:
`results/torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-focus.json`.

Run notes: Colab T4, 4.4 s/step (2.4× Griffin — the IIR
recurrence is a Python loop over 128 positions), wall clock
~2h11m launch→DONE. The first runtime was reclaimed by Colab
~30 min in (run lost, no checkpoint — trainer can't save
progress); `create_runtime` 503'd twice before a replacement
runtime held for the full run, kept alive by 5-min heartbeat
polls. Data came from HF parquet reconstruction (the S3 URL is
dead: 301 → AccessDenied), sha256-verified byte-identical to the
lab copy. Focus is closed; the program stays scale-only — the
rung-1 headline (chunk 1 queued for the Nov 28 Kaggle refresh)
is the remaining route to ~2.0.

## Fine-grained MoE proof test (Nov 24, 2026)

| model | val ppl | test ppl | router entropy | expert usage | max load |
|---|---|---|---|---|---|
| comp101 + MoE, d=256, 1500 steps, WT2 | **3.7816** | **3.9357** | 0.577 | 1.0 | 0.137 |
| matched dense DeltaNet control, d=256 | 3.8580 | 3.9953 | — | — | — |

Bar 3.828. MoE beats the bar by 0.046 and the control by 0.076.

Verdict: **PASS — scale.** First mechanism proof to beat the bar
since the recipe run, and the first to beat its matched dense
control. The router did engage (usage 1.0, max top-1 load 0.137 vs
0.125 even — balanced, no collapse), so this is a real mechanism
win, not a non-result. But the margin is thin (0.046 over the bar,
the same size as the d=128→d=256 width win the control got), and it
is NOT sub-3.0 (3.78 vs 3.0). Train loss is higher than the
control's (1.3632 vs 1.3377) while val is better — the extra
capacity regularizes. Loss still descending at the end (1.380 →
1.363). Params 7,594,195 total (2.09x dense) but active 3,640,509
vs dense 3,627,669 (+0.3%) — matched active FLOPs, the win is
capacity. Stack ablation 6.838. Full brief:
`results/moe-proof-test-brief-2026-11-24.md`; result JSON:
`results/torch-comp101-charlm-d256-wt2-causal-lr5e3-warmup100-s1500-deltanet-moe.json`;
control:
`results/torch-comp101-charlm-d256-wt2-causal-lr5e3-warmup100-s1500-deltanet.json`.

Run notes: Colab T4, runtime r-073d3f5a, MoE 3698.9s (2.47 s/step)
vs control 3603.1s (2.40 s/step). Data from HF parquet
reconstruction, sha256-verified. Poll loop SIGTERM'd once (~99 min
in), restarted, 5-min heartbeats held the runtime. Leak gate
re-run during verdicting: PASS, 0.000e+00.

Scale leg READY but launch BLOCKED (Nov 24 ~21:00 EST): Colab T4
runtime creation fails with FAILED_PRECONDITION — 5 attempts over
~45 min, identical error. Likely the free-tier GPU quota is spent
for the day (Focus ~2h11m + MoE proof ~2h20m already ran on T4
today). No runtimes exist to reuse; CPU is far too slow and TPU
can't run this CUDA code. Per the task rules the leg was NOT moved
to Kaggle (quota-blocked till Nov 28) or to Thomas's PC (rung-1
chunk 1 owns it). Everything is prepared to launch the moment a T4
can be created: runner `kaggle/run_moe_scale_colab.py`, bundle at
`/tmp/moe-scale-bundle/` (tar + 3 base64 chunks), poll scripts
`logs/moe-scale-poll.py` + `logs/moe-scale-poll-loop.py`. Retry
creation and launch from there. Bars: beat 3.7816 to confirm the
win grows; sub-3.0 is a breakthrough.
