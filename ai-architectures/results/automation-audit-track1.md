# Efficiency pass #3 — Track 1 (training pipeline): audit

Nov 20, 2026, evening. Track 1 of the pass; Track 2 (self-loop / cron /
status cache) is separate. 97 v3 (comp85 charlm, d=1536, 12,000 steps)
was RUNNING throughout — untouched, no kernel touched, no run
started/stopped, no token cap or pacing changed, nothing pushed to
the repo. All changes below are local workspace files; the parent
merges and pushes.

Coordination split with Cosmortis (his 22:22 EST inbox note, commit
7748478): profiling, charlm checkpoint wiring (--resume /
--ckpt-interval 1000, kill-and-resume bit-identical) and the
trainer-fixes + summed-loss A/B are HIS, running on his side. I did
not touch comp85.py, scm.py, train_comp85_charlm.py or
train_comp85_joint.py, did not re-run a full profile, and did not
run torch.compile / FP16 A/Bs (they wait on his A/B — written up
here as proposals only). My lane: whitening (load74.py), dataloader,
eval speed, estimate-run.py, run-matrix.sh, Kaggle push/pull
scripts. The parent owns inbox comms with Cosmortis; I messaged him
nowhere.

Baseline for projections: 97's measured 3.47 s/step. A 12,000-step
run at that speed is 41,640 s (11.6 h) of headline training. Every
"per 12,000-step run" saving below is (s/step saved) x 12,000.

## What I changed

### 1. Fast whitening — IMPLEMENTED, opt-in, default off
`prototypes/torch_lab/load74.py` (+ `--fast-whiten` passthrough in
`train_load74.py`)

First, the correction to the brief: whitening is NOT in comp85 and
cannot help 97. It lives only in `load74.py` (candidate 74's
WhitenedReadLayer), used by train_load74.py alone — verified: no
comp85, comp68, scm, models or train.py file imports load74, so
this work cannot touch Cosmortis's running A/B. Also the brief's
"Newton-Schulz, 5 iterations" is stale: the code already rejected
NS (identity error 0.55) and uses exact Cholesky inverse-sqrt.
The cost is real, though: load74 s2000 2.45 s/step vs load75's
1.21 s/step, same shape, no whitening — ~1.3 s/step of whitening.

What the old path does per read step t: rebuild the covariance
from the full store (einsum, O(N k^2)), Cholesky + inverse
(O(k^3)), then Kt = Xc @ W (O(N k^2)) — all repeated from scratch
for every t, so O(T^2 k^2) per forward.

What the fast path does (same scores, different algebra):
W W^T = (Sigma + eps I)^(-1) exactly, so
q~ . K~ = (q-mu)^T A^(-1) (x_i - mu). Maintain running sums
S1 = sum k, S2 = sum k k^T (O(k^2) per step), form
cov = (S2 - N mu mu^T)/(N-1), one torch.linalg.solve per step,
then scores = Xc @ z, O(N k). Total O(T k^2 + T^2 k) instead of
O(T^2 k^2). No new parameters, no protocol change, same beta /
top-k / read path around it.

Safety: default OFF. The old path is byte-identical when the flag
is off, so every existing run reproduces exactly. When
`track_cond` is set (eval-time condition diagnostics need W
itself) the fast path falls back to Cholesky. Turn it on with
`layer.set_fast_whiten(True)` or `train_load74.py --fast-whiten`;
the result JSON records `"fast_whiten": true/false`.

Verification (exact commands, all on CPU, venv python,
torch 2.15.0+cpu, 2 threads):
- `python3 /tmp/track1/white_test.py` — score equivalence on the
  same weights/inputs over all 128 steps: max |score diff|
  2.1e-05 (score scale ~0.94); max |cov_direct - cov_fast|
  2.7e-07. (That script's per-call "fast" timing was flawed — it
  rebuilt the sums from the full store every call — and is
  superseded by the test below.)
- `python3 /tmp/track1/white_verify.py` — full-layer forward,
  grad-carrying, same weights, same input:
  - T=128: max |out diff| 3.2e-05 (out scale 0.37); max |grad
    diff| 8.2e-03 against grad scale 1.07e+03 (relative ~8e-6);
    loss -8997.9531 both ways, identical to 4 decimals.
  - T=385 (real MQAR 128-pair length): max |out diff| 3.3e-04
    (out scale 0.35); max |grad diff| 3.6e-02 against 1.66e+03
    (relative ~2e-5); loss -15985.9629 vs -15985.9648 (relative
    1.2e-07).
  - Timing, forward+backward, min of 5: T=128: 587 ms -> 370 ms
    (1.59x on the layer); T=385: 2817 ms -> 1536 ms (1.83x).
    No-grad forward: T=128: 249 -> 170 ms (1.47x); T=385:
    1502 -> 822 ms (1.83x).
  - (hop_proj.weight has no grad in either path — unused at
    hops=1. The T=385 IndexError in the first run of this test
    was a test bug: my direct layer build used max_pos=256;
    build_load74 passes 512. Not a code bug.)

[TODO: trainer A/B numbers — 30-step load74 mqar tp64 smokes,
old vs --fast-whiten, running at time of writing; fill in
train s/step, [timing] split, final losses.]

What it is worth: if the trainer A/B confirms the layer numbers,
a load74 headline goes from ~2.45 s/step toward ~1.3 s/step —
about 1.1 s/step saved, i.e. ~3.7 h per 2,000-step headline, or
~3.7 GPU/CPU-hours per 12,000-step equivalent. It does NOT move
97 at all (no whitening in comp85) — its value is for any future
candidate that reuses whitened reads.

What I deliberately did NOT do: flip the default on. The scores
match to ~1e-5 and the loss to ~1e-7 relative, but that is not
bit-identity, and a 2,000-step trajectory can drift chaotically
from float noise. The call: run one 200-step A/B (old vs fast,
same seed) and flip the default only if the verdict and the
headline numbers land in the same place. Until then the flag is
there, verified, off.

### 2. [TODO: vectorized _eval_hit_rate — pending A/B, see below]

## What I measured (no change made)

### Profile (mine, before the coordination note — not re-run after it)
Comp85 charlm, CPU, d=128, batch 64, T=128, 5 timed steps:
2.45 s/step. Backward 1.24 s/step (51%), forward 0.78 s/step
(32%), optimizer/clip/dataloader/scheduling the rest (~0.4).
Forward-only, no-grad: recall column (2x TwoHop + TTT) 317 ms,
stack layers (2x SCM) 210 ms, full charlm_logits 532 ms, TTT
block alone 34 ms (~6% of forward — the TTT layer is not the
bottleneck), LM head ~5 ms at d=128. cProfile: 10,285 linear
calls per 5 steps (~2,000/step) dominate — the Python-loop
layers, not any single kernel. Cosmortis has since filed his own
breakdown; this one is kept here as the pre-split record and was
not re-run.

### Dataloader — measured, NOT changed (0.05% of a step)
`CharLM.batch`: 1.31 ms/call. A vectorized gather
(`data[idx[:,None] + arange(128)]`) is bit-identical (verified
True on the same indices) and takes 0.07 ms/call — but that
saves 1.24 ms on a 2,450 ms CPU step, 0.05%, and 15 s over a
whole 12,000-step run. It also touches tasks.py, which
Cosmortis's running A/B reads every step. Not worth any risk
while his A/B runs; the exact patch is one line and can go in
after 97 lands. Proposed, not implemented.

### Estimator — verified, two gaps found (propose, don't edit)
`scripts/estimate-run.py` spot checks (exit 0 = CPU, 1 = GPU):
- comp85_joint 2000 steps: 2.18 s/step, ~73 min, CPU. Matches
  the measured d128 seed-1 headline (2.178) exactly. The
  headline-only joint MAX fix holds.
- load74 mqar 2000: 2.45 s/step, ~82 min, CPU. Matches the
  measured headline (2.446). The fix holds.
- comp85_charlm 1500 d128: 2.46 s/step, ~61 min, CPU. Right
  number for the wrong reason — it is the per-model MAX, which
  is the d1536 GPU rate. It happens to equal my measured CPU
  d128 step time (2.45), but only by coincidence.
- comp85_charlm 12000 d1536: 2.46 s/step, ~492 min (8.2 h),
  GPU route. The route is right, the time is optimistic: 94's
  headline ran 2.459, but 97's smoke measured 3.32/3.47, which
  would be 11.6 h. The estimator cannot know 97's speed (no
  result JSON yet), but it also ignores --d entirely — d128 and
  d1536 get the same rate.
Gap 1: no --d / --device awareness; rates should be keyed by
(model, task, d) with a d-fallback, not a flat per-model MAX.
Gap 2: the 5-step CPU probes (17–22 s/step) are correctly
excluded by the headline-only filter, but nothing stops a
future short smoke from re-poisoning the MAX if it ever exceeds
200 steps.
I did NOT edit estimate-run.py: Cosmortis re-applied the
headline-MAX fix twice after stale-clone clobbers (Nov 20), and
an edit from my side risks a third. The fix is small and the
parent can apply it with a fresh clone: parse --d/--device,
key history by (model, task, d), fall back to the per-model MAX
only when the d-key is empty.

### Eval speed — measured, proposal only
End-of-run eval is ~74% of a 30-step smoke and ~5% of a
2,000-step headline (prior pass's measurement, not re-run).
For 97's 12,000-step run the 30-forward eval is ~18 s of
~29,500–41,600 s — nothing to chase there. The eval win that
exists is in the load-family eval helpers, not in charlm:
[TODO: hit-rate numbers.]

### Early kill — no further win exists
The smoke gate (early-kill.py, replay-validated, 0 false kills
in 17 cases) already captures everything a mid-run step-60
check could: headline steps 0–59 reproduce the smoke's steps
0–59 exactly (same seeds), so killing mid-run at step 60 adds
no signal the smoke gate didn't already have. The joint rule
stays PROVISIONAL (n=5 pairs) and the 0.78–0.80 load-mqar band
has no data — both are data gaps, not code. Charlm smokes are
not predictive by design, so no kill rule can cover a long
charlm run like 97. Left alone.

### run-matrix.sh / kaggle scripts — read, no changes
- run-matrix.sh: sound. Estimator fail-open (empty estimate
  runs the command) is the one soft spot, but the kernel time
  guard is the real safety net for long runs, not the estimator,
  so this is a reporting gap, not a safety hole. `set -e` +
  pipefail + the dry-run-never-touches-the-log fix are all in
  place. No change.
- kaggle/push-kernel.sh: default is --dry-run; dataset re-sync
  runs before every push; `-r zip` versioning is mandatory and
  present. No change. Note: kaggle/dataset/prototypes/torch_lab/
  is a generated copy and is stale w.r.t. today's load74.py
  edit until the next push re-syncs it — that happens
  automatically via push-kernel.sh; do not hand-sync it.
- kaggle/sync-dataset.sh: rsync -a --delete from the live tree,
  excludes __pycache__/*.pyc/run_matrix*.sh. Covers load74.py
  (it is a full-tree sync, not a file list). No change.

## Novel ideas — implemented vs proposed

Implemented:
- Fast whitening (above): 1.5–1.8x on the whitened layer,
  ~1.1 s/step on load74 headlines, opt-in, default off.

Proposed (not run, waiting on Cosmortis's A/B or needing a GPU):
- torch.compile on the model/step fn: the trainers are
  Python-loop layers (~2,000 tiny linear/einsum/topk/cat calls
  per step, growing store shapes) — Inductor will graph-break
  or recompile per step, and the first-step compile cost has to
  be amortised over 1,500–12,000 steps. Expected payoff
  unclear, risk is compile time + silent graph breaks. Needs a
  GPU A/B after his A/B lands; do not flip on speculatively.
  (Not run, per the coordination note.)
- Mixed precision under the TF32-off rule: TF32 stays OFF
  (fairness rule, never re-enable). fp16/bf16 autocast would
  change the numbers, so it is proposal-only even if measured:
  the prize is roughly the matmul share of a step, and the
  cost is re-baselining every comparison (GPU numbers are
  already not drop-in comparable to CPU). Needs Thomas's call
  before any A/B, since it touches verdict comparability.
  (Not run, per the coordination note.)
- Fused AdamW: measured share is tiny — the optimizer step
  does not appear in the profile's top 28 (under ~0.5% of a
  CPU step), and at 99M params on a T4 it is ~10 elementwise
  passes over 4-byte weights, ~1–2% of a step at most. Not
  worth a numerics change; skip.
- Activation checkpointing at d=1536: trades ~30% recompute
  for memory the run does not need (94 peaked at ~4–5 GB of
  16 GB). No win while memory is not the constraint. Skip.
- Kernel fusion for stack push/pop/read: the SCM step builds
  three full (B, 32, 16) stacks per step per layer — small
  tensors, launch-bound, not FLOP-bound. A fused kernel would
  need a custom CUDA op for a saving of a few percent of step
  time, and it would change the numerics path. Propose only if
  a future profile shows the stack above ~20% of GPU step time.
- Eval batching (wider eval batches): changes float reduction
  order in the falsifier suite — needs a bit-identity check
  first, as the prior pass already noted. Proposal only.
- Dataloader vectorization: bit-identical, 0.05% of a step —
  propose for after 97 lands (exact patch in the section
  above).

## Checkpoint gap — Cosmortis's, not mine
train_comp85_charlm.py had no checkpoint/resume; Cosmortis has
now wired it (--resume / --ckpt-interval 1000, kill-and-resume
passed bit-identical, local only, rides the next kernel push,
NOT the running 97). I verified nothing about it beyond his
note and did not touch it. Other trainers without
checkpoint/resume, for the record: train_comp81_charlm.py,
train_comp86_charlm.py, train_gpu.py, train_comp68_joint_gpu.py
and the closed-candidate trainers (44/49/50/59, load56/58/64/67,
rmc family, bincount, knn, trm_rgt). The charlm family is the
only live gap left after his wiring; 87's charlm already has it
and is the template if 81/86 ever need it. No collision with
97: the running kernel's script does not call --resume, and no
comp85-charlm periodic checkpoint exists in checkpoints/ for a
resume to pick up.

## What I deliberately left alone and why
- The running 97 kernel, its script, and all Kaggle state.
- comp85.py, scm.py, train_comp85_charlm.py,
  train_comp85_joint.py — Cosmortis's A/B is running on them.
- torch.compile / FP16 runs — wait on his A/B, per his note.
- estimate-run.py — recent stale-clone clobber history; propose
  the d-aware fix, let the parent apply it from a fresh clone.
- Token caps, pacing, verdict bars, batch size, LR schedule,
  step counts, eval/falsifier logic — untouched, as instructed.
- Nothing was pushed to the repo. Files changed (workspace
  only): prototypes/torch_lab/load74.py,
  prototypes/torch_lab/train_load74.py, this write-up.
  Scratch: /tmp/track1/*.py + ab logs (not in the workspace).

## Needs Thomas's decision
1. Flip fast-whitening's default on after one 200-step A/B
   (old vs fast, same seed) confirms the verdict holds — or
   keep it opt-in per run. Until he says, it stays off.
2. Mixed precision: is an fp16/bf16 A/B (with re-baselined
   comparisons) ever worth it, or does TF32-off mean
   full-precision forever? His call.
3. Estimator d-awareness: small fix, parent can apply — no
   Thomas call needed unless he wants the numbers re-checked.
