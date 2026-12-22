# MARCH-style state anchors — proof-test brief

Date: Nov 23, 2026 ~13:40 EST. Owner: Cosmo. Status: BUILDING.
Thomas picked MARCH anchors first (Nov 23 ~13:35 EST), over the brief's
scale-ladder-first recommendation. GDN-2's char-LM kernel is already
queued on Kaggle from the earlier leg; this leg runs in parallel.

## What it is

Blank-slate Candidate 1 (results/blank-slate-design-2026-11-23.md
section 2). Wrap the existing DeltaLayer: every C tokens, checkpoint
the cumulative recurrent state S as a *state anchor*, paired with a
compact learned routing key. Each token softmax-attends over all
causally visible anchors (+ a learned null route) and adds the
historical readout to the current-state readout. The state trajectory
becomes a retrievable bank instead of a single overwritable slot —
the only mechanism in this survey that genuinely escapes the
fixed-state bound (bank size grows O(T/C)).

Source: Zhang et al., "MARCH: Scaling Recurrent Memory with
Content-Routed State Anchors", arXiv:2608.12435 (verified: abstract +
mechanism match). Paper numbers are all author-reported at 793M /
50B tokens / 16K ctx; no WikiText perplexity, no sub-100M run, no
public code.

## Design decisions (v1, labelled)

- `MarchLayer` in prototypes/torch_lab/models.py (new class, does NOT
  edit DeltaLayer — it contains one). Same (B,T,d)->(B,T,d) mixer
  interface, so the Block / LatticeBlock wrap is unchanged.
- Anchor key: `route_k_proj` over the mean hidden state of the chunk
  just completed (pooled hidden state; the paper's anchor-token
  machinery is skipped for v1).
- Routing query: `route_q_proj` over the current token's hidden
  state. Scores are dot products / sqrt(route_dim), route_dim=32.
- Readout reuses the DeltaLayer query q_t (no separate readout
  query): the token asks history the same question it asks the
  current state. Historical readout = sum over anchors of
  softmax_weight * (anchor^T q_t); added to the current-state
  readout in value space, then o_proj.
- Null route: learned null key (zero-init) + learned null logit
  bias init +2.0, so the model starts mostly ignoring history
  (null ~0.7 with 3 anchors) and has to LEARN to route — same
  "start close to base" philosophy as the GDN-2 gate inits.
  route_q_proj / route_k_proj use default PyTorch init (NOT zero —
  zero-init on both sides of a dot product traps the gradients at
  zero; the null bias carries the start-close-to-base behaviour).
- Anchors are NOT detached: gradients flow through the anchor read
  into the past state trajectory (the routing projections need
  gradients to learn).
- Causality: the anchor snapshot is taken AFTER the output for
  position t is computed, so position t sees only anchors with
  boundary < t. Anchor keys pool only tokens <= the boundary.
  The leak-check.py future-token invariance test covers the anchor
  read path (new --ttt-march flag, same test).
- Diagnostics (set in forward, read by the trainers):
  last_anchor_count, last_null_rate (mean softmax weight on the
  null route over positions with >= 1 visible anchor),
  last_route_entropy (mean routing entropy in nats over the same
  positions). If routing entropy is near-maximum (uniform) the
  routing did not learn in the run — report that as the mechanism
  failing to train, not the idea failing.
- Unit-norm keys are kept (DeltaLayer's fix): the anchor readout
  uses the same normalized k, so the state cannot overflow the way
  the surprise layer did.

## Correction to the design brief: anchor interval by task

The brief says C=32. That is right for char-LM (seq 128) but
VACUOUS for the recall proof test: the MQAR sequence is 25 tokens
(8 pairs + sep + 8 queries) and switch is 26 tokens, so C=32
creates ZERO anchors and the mechanism would never exist during
the test — MARCH would be DeltaNet by another name and the test
would be meaningless. The interval is a scale parameter that must
be smaller than the sequence, so:

- Recall proof test (1a): **C=8**. MQAR anchors at boundaries 7,
  15, 23; the anchor at 15 is the full 8-pair store, visible to
  every query (positions 17-24). Switch anchors at 7, 15, 23; the
  anchor at 15 is the clean pre-flip store. Copy (seq 64) anchors
  at 7..63; the anchor at 15 is the full original sequence.
  Same mechanism, only the interval differs.
- Char-LM proof test (1b): **C=32**, as specified (seq 128 ->
  4 anchors created, 3 visible to most positions).

The layer takes `anchor_interval` as a constructor parameter
(default 32); build_model uses 8, comp85 uses 32.

## Proof test 1a — recall first

Same protocol as the GDN-2 Matrix 13 runs so the comparison is
clean: `train.py --model march --task mqar --steps 2000 --lr 5e-4`
(and switch 2000, copy 1500), d=64, batch 64, seed 0. Runs locally
— the Matrix 13 precedent (MQAR 546s, switch 561s, copy 1051s);
a ~10-min CPU job that finishes inside one exec session, not a
GPU-slot job. Bars: **MQAR >30%** (vs DeltaNet 12.0%, GDN-2
12.1%), **switch >20%** (vs 7.9% / 8.0%). Kill if it clears
neither — the mechanism's whole claim is recall, and at d=64 the
anchor bank is the only new capability. Copy is a secondary read
(DeltaNet 47.5%, GDN-2 39.7%): report it, no bar.

## Proof test 1b — char-LM

comp101-with-DeltaNet + anchors, d=128, 1500 steps, WT2, seed 0,
lr 5e-3, warmup 100, causal flags, TF32 off, C=32. Flag
`--ttt-march` (mutually exclusive with --ttt-deltanet /
--ttt-gdn2; own checkpoint namespace `-march`; result
`results/torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-march.json`).
Kernel: `kaggle/kernel-comp101-wt2-d128-causal-march`
(slug `charlesblob/arch-comp101-wt2-d128-causal-march`).
Bar: **beat 3.828** (best clean d=128). Kill on char-LM if worse
than plain DeltaNet 3.938. GPU-vs-CPU gap ~0.26 ppl at d=128, so a
GPU number ~0.26 better than CPU 4.140 is parity, not a win.

**Which read is decisive — stated plainly.** At seq 128 with C=32
there are only 4 anchors, so expect a small effect from 1b; it
can kill MARCH (worse than 3.938) but it cannot prove it. The
decisive char-LM read is at **seq 512 (16 anchors) on the scale
leg (Candidate 3, rung 1)** — that is where the bank is big
enough to matter for perplexity. Proof test 1a (recall) is the
decisive read for THIS leg: if the anchors cannot beat 12% MQAR
at d=64, no scale leg will save the mechanism.

## Pipeline gates (in order)

- (a) Leak check: `leak-check.py --lattice --causal-ttt
  --ttt-march --d 128` must PASS (worst diff 0.000e+00). Control
  (causal TTT, no march) also PASS. A FAIL stops the leg.
- (b) Local 30-step smokes: MQAR smoke finite + anchor_count 3
  (C=8, seq 25) + null_rate in (0,1) + route_entropy finite;
  char-LM smoke finite (train falling, val ~14-15 early read
  only, never a verdict) + anchor_count 4 (C=32, seq 128).
  Params recorded; default build bit-identical (param count
  unchanged with the flag off).
- (c) Time guard: kernel_time_guard PASS, eta vs 42,000s limit.
  Quota check with 2h reserve before queueing.
- (d) Queue: recall runs locally (Matrix 13 precedent); char-LM
  via `queue-push.sh`, dataset re-versioned with the MARCH code
  and confirmed READY before queueing (the DeltaNet stale-dataset
  failure mode). Tick pushes when a slot is free; kernel asserts
  `ttt_march` + `ttt_layer == "march"` on smoke and headline.

## What happens next

Recall verdict first: a clear recall win (>30% MQAR / >20%
switch) makes MARCH the mechanism that rides on the scale leg
(rung 2); a clear fail closes the fixed-state-escape story and
the program is scale-only. The char-LM headline (1b) is queued
after the recall headlines land — same precedent as GDN-2, whose
char-LM leg ran after its Matrix 13 recall kill, because the
soft-statistics pole is a separate question from recall. The two
verdicts are independent: 1b is reported on its own bars
(beat 3.828 / worse than 3.938 = kill) whatever 1a says. Do NOT
start Griffin or any other leg.
