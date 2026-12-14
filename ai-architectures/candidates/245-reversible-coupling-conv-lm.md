# Candidate 245 — Reversible coupling bounded gated conv LM

> Design batch 244–245, Dec 14, 2026, during 240 screen.
> Design only — nothing launched. 241/242/243/244 ahead.
> Evidence: residual algebra is load-bearing (234
> interpolation lost by 0.52, 238 damping lost), but
> every test kept the single-stream additive form.
> Reversible coupling (RevNet-style) splits channels
> into two halves that update each other in turn —
> additive, stream-preserving, exactly invertible —
> and its cheaper per-block cost funds d168->~224.
> Never tested in 205–243.

## Hypothesis (one line)

A 6-block reversible-coupling bounded gated conv trunk
widened to d~224 beats the single-stream dense d168
trunk by >0.2 at seq256 at matched params, because
alternating half-channel updates preserve stream
information exactly while the savings buy trunk width.

## Why this is different

- Not 234 interpolation / 238 LayerScale: updates are
  purely additive with coefficient 1, no carry cap,
  no damping; stream growth profile matches 214.
- Not 224 shared iteration: blocks unshared, depth
  unchanged; only the residual topology changes.
- Not 215 grouped multi-scale: halves are coupled
  sequentially within each block (second update reads
  the first's output), not parallel dilation groups.
- Closed axes avoided: no state, retrieval, attention,
  candidate/gate shape, table, head, kernel change.

## Architecture sketch

Params near (e) 875,120, exact asserted, recorded at
impl: d~224 split x=(x1,x2) halves 112/112; per block
x1 += gate_F * tanh(v_F) where (v_F,g_F) from causal
k2 conv on LN(x2) (112->224), then x2 += gate_G *
tanh(v_G) from causal k2 conv on LN(x1_new)
(112->224); gate sigmoid bias +1, tied head over
concat(x1,x2), no pos emb. Sketch: emb 1153x224 +
6*2*(224*112*2 + biases/LN) ~865k (record exact d
with b <= (c) pre-leg). Screen lr 5e-3, warmup 10,
batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) reversible-coupling primary d~224.
- (c) single-stream DECISIVE: exact 214 d168 875,448
  (expect 5.9895/6.5991); gap (c)-(b) > 0.2 seq256
  isolates coupling-width vs dense allocation.
- (d) parallel-halves control: identical params/init
  to (b), but G reads LN(x1_old) instead of x1_new
  (no sequential coupling, not reversible); (d)
  tying (b) means width alone, not coupling order,
  is the lever. Record init fwd diff > 0.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: half stream RMS ratio per block, gate/
cand sat F vs G, branch ratio, invertibility check
in probe (inverse reconstructs input exactly),
buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (single-stream allocation stands).
Leak gate: causal padding (1,0) both convs asserted,
future-swap diff 0.0 b/c/d both seq, future-tap
leaky must FAIL. Grad probe: F+G value/gate grad
nonzero every block, init b=d bit-identical, fwd
diff >0, inverse reconstruction diff exactly ~0
(float tolerance recorded), RF lag12 live / lag13
exactly 0 for (b) (two k2 convs per block x6),
lag6/lag7 for (c).
Proof only on PASS/near-miss, lr probe first, second
seed if within ~0.15, queued behind Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; risks are half-stream RMS imbalance
compounding across blocks (ratio logged, asserted
finite at init) and effective depth doubling (12
sequential conv updates — 218 depth warning noted;
bounded cand/gate + additive coefficient 1 is the
mitigation, branch ratio logged); pre-LN per half,
clip 1.0, fail-fast non-finite. Screen lr standing;
proof/16k lr probes as standing.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, coupling topology
  does not fund width better than single-stream.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
