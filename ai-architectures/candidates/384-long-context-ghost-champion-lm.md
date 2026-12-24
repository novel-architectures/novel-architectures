# 384 LONG-CONTEXT GHOST (train at seq512, eval at seq256) — RESERVE
RESERVE, design-only. DESIGNED Dec 23, 2026 ~19:20 EST.
No runner built; build only if driver promotes it from reserve.
Slot if promoted: PC free only, spend $150.4/$200.
Champion longghost384 tail64 3.1650 (373 PASS, 6000-step ghost
recipe, compute-unmatched disclosed).

Claim: the champion trains and evals at seq256, so its delta
state is never asked to hold associations longer than 256
tokens, and every sequence starts from a cold state whose first
tokens are predicted nearly blind. ctx384 trains at seq512
with batch16 (8192 tokens/step, identical to champion
batch32x256) for the same 6000 steps and the same total tokens,
then evals on the unchanged seq256 tail64 protocol. Longer
training sequences halve the fraction of cold-start tokens,
force the state to retain and selectively forget over twice the
span, and give the teacher's soft targets longer context to
distill from. If state quality is the bottleneck the horizon
results suggest, context length is the other axis that trains
the state harder without touching stored bytes. Stacks with
horizon: seq512 x 12000 steps is the natural compound if 379
passes. Distinct from killed families: 374 timescale heads
changed decay-rate init at seq256, 375 shared state across
layers, 352 byte dynamic chunking changed tokenization, 362
episodic tape added an external memory; none changed training
sequence length at fixed tokens/step on the ghost champion.
Novelty honest: long-context training is published; ours is the
exact token/step-matched seq512-vs-seq256 isolation inside the
ternary delta ghost champion vs in-leg control.

Zero new parameters, zero stored-byte change, ledger identity:
params 12,486,000, est-coded 3,443,486B, cap 3,442,470B with
coded saving >=8% gated and entropy noise disclosed (373
precedent). RoPE/state shapes unchanged; positions 256..511 are
new at training time only, eval positions identical to champion.

Causal / no-leak: standard causal scan at seq512; leak probe
<1e-5 mandatory at BOTH seq512 (training geometry) and seq256
(eval geometry). State size/shape identity gate (dk32 dv64 H6
unchanged).

Arms (if promoted): ctx384 exact champion shape/ledger, batch16
seq512 6000 steps, ghost recipe 0.5*CE + 0.5*T^2*KL T=2, shared
teach512 in-leg discarded (teacher forward at seq512 on
candidate batches, seq256 on control batches; teacher compute
disclosed, not equal-compute), AdamW WSD warmup200 wd0.01
tail-avg64 (snaps 4800..6000); longghost384 in-leg exact
champion batch32 seq256 6000 steps lr1.25e-3, identical init
stream, same shared teacher. Batch starts: candidate uses the
same batch seeds, first 16 rows, extended to 512 tokens, so
start positions overlap the control's; distinct sequence starts
per step halve (16 vs 32), disclosed as part of the treatment.
lr probe ctx384 only {0.625,1.25,2.5}e-3 x400 batch16 seq512
(token-matched to x400 batch32 seq256), fail-fast state-norm
guard (state load doubles; blow-up risk is the main failure
mode). Gates: leak0 both geometries, packed match, coder
round-trip, coded saving >=8%, eval determinism, checkpoints.
Seed1 only on PROMOTE. Diagnostics recorded not gated: train CE
by position bucket (0-127/128-255/256-383/384-511), state norm
per layer vs control, receptive-field lag 300 probe, eval
bucket CE vs control.
Engagement diagnostic (gated anti-noop): counters must show
6000 candidate calls at batch16 seq512 (49,152,000 tokens) and
position-bucket CE recorded for positions >=256, proving the
long-context half of training actually ran.

Implementation notes (when promoted): clone the then-current
runner; per-arm batch/seq, batch() takes (batch,seq) per arm,
teacher forward follows student geometry, leak/RF probes
parameterized by seq. Est. PC seed0 ~35min, two-seed ~65min
(seq512 scan less parallel per sequence).

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (longghost384 - ctx384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.1885 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No seq384/768,
  batch, or eval-geometry rescue.

Predicted gap +0.015 (range -0.020..+0.045), P(PASS) ~20%.
Honest base rate: ghost-recipe add-ons ~0.000+-0.006
(374/375/376 killed-by-band); this is a training-geometry axis
like 382 rather than an add-on, discounted for real risks:
RoPE positions 256..511 are untrained at init and may waste
early steps, state saturation at double span may teach
over-forgetting that hurts seq256 eval, and halved distinct
starts reduce data diversity per step. Scaling-potential:
context length matters more at vessel scale / longer eval
context than seq256 tail64 can show; flag on kill, bands
honored here. Champion longghost384 3.1650 stands until a
PASS replaces it.
