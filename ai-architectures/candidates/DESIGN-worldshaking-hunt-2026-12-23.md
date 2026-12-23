# DESIGN (unnumbered, driver assigns) — WORLDSHAKING HUNT, Dec 23 2026
Thomas order: "Keep working on ocean but we need worldshaking."
Ocean Ghost (data scaling) continues separately. This hunt is
mechanism only: things that change the scaling curve itself,
not recipe, not data, not another allocation slice.
Design only. No launch/number/STATE/QUEUE edits. PC untouched
(379 HORIZON-4X running).

Champion: longghost384 3.1650, d384 H6 dk32 dv64 10blk,
ternary STE, entropy-coded cap 3,442,470B, state 122,880
floats (245,760B bf16), ghost KD 6000 steps. 379 at 12000
running, predicted +0.045 P~70%. Bands standard: PROMOTE
seed0 >+0.01, PASS 2-seed mean >+0.0235 + abs gate
(champ+0.0235), KILL seed0 <-0.01. Noise SD 0.01177.
Mechanism base rate is brutal: 374-377 washed/killed, ~0/20
add-ons outside recipe/allocation. Every odds number below
is priced against that. Worldshaking means: if true, a new
scaling variable exists (tokens seen, stream lifetime, phase
capacity, combinatorial codes) and the gain GROWS along it.
A pass at champion scale is only the first evidence; the
scaling diagnostic in each design is what separates a brick
from the big thing. No overselling before that diagnostic.

Fairness frame, all candidates: stored bytes <= cap actual
coded, runtime state bits <= champion 122,880 floats,
FLOPs/token disclosed (>10% over = compute-matched control
or compute-unmatched label), in-leg retrained champion
control (same teacher/data/seeds/horizon H = then-champion,
12000 if 379 passes else 6000), mechanism-alive ablation
mandatory — a val win whose ablation does not hurt is recipe
noise, not the mechanism, and does not count as a pass for
the claim even if the band is cleared.

## TOP PICK — FAST-WEIGHT GHOST (inner-gradient MLP state)
### The state is a program, learned during the sequence

Plain words: DeltaNet state is a linear map, rank <=32 per
head, ~32 clean associations before interference. Replace
state in top 4 blocks with a small nonlinear MLP (64->64->64)
whose WEIGHTS are the state. Every chunk of 16-32 tokens,
one analytic gradient step on fast weights minimizes inner
loss ||f_W(k_t)-v_t||^2 over that chunk. Outer training
meta-learns init, k/v projections, bounded per-block inner
lr. At test time the model learns a small nonlinear function
from the document it is reading — topic, style, entity
bindings, local rules — zero extra stored bytes.

Why worldshaking if true: linear state stores associations;
nonlinear fast state stores FUNCTIONS/RULES. Effective
capacity at inference grows with tokens seen at fixed stored
bytes — a new scaling variable. Oracle domain-adapted bound
0.1-0.3 nats on shifted/repetitive text; realistic ceiling
at this horizon +0.03..+0.08, growing with sequence length.
Vessel shape exactly: cheap stored model + what it learns
from its owner, on device, no lab. Published cousins stated
up front: fast weights / test-time training / Titans-style
memory are published lineages. Ours: inner-gradient nonlinear
state inside exact ternary entropy-coded champion, byte/state
matched, ghost recipe, freeze-ablation verdict. Not an
invention claim; a matched-budget mechanism verdict claim.

Budgets: fast weights 4blk x 8,192 = 32,768 floats replacing
4 x 12,288 = 49,152 DeltaNet state floats — state bits DOWN.
Stored init+projections ~1% cap paid by MLP width trim,
actual coded <= cap verified. Inner-gradient FLOPs analytic,
disclosed; if >10% token FLOPs, compute-matched control arm
(champion + dummy extra MLP compute) or unmatched label.

Arms (seed0; seed1 only on PROMOTE):
- fast384: full mechanism, horizon H, ghost KD shared teach.
- control384: in-leg then-champion, identical everything else.
- frozen384: candidate architecture, inner lr = 0 in training
  AND eval. Isolates nonlinear-state vs LEARNING-state. If
  frozen ties fast, test-time learning contributed nothing.
Eval ablations on fast384 checkpoint, no extra training:
freeze-at-init, shuffled k-v inner pairings. Both must hurt.

Bands/gates: PROMOTE gap0 >+0.01 vs control; PASS 2-seed
mean >+0.0235, abs <= champ+0.0235; KILL gap0 <-0.01.
Gates leak0 (inner loss uses only past/current chunk tokens,
future-leak probe mandatory), packed-match, coder roundtrip,
coded <= cap, state-bits identity-or-less, VERIFY_ONLY first
(inner-step gradient check vs autograd on smoke batch).
Engagement, all three required to claim mechanism: (a) inner
loss falls first-chunk to last-chunk within sequence;
(b) freeze-at-init eval hurts >=0.005; (c) shuffled-pairing
eval destroys >=half the gap. Fast-weight delta norm grows
with position and saturates, never explodes.
Scaling diagnostic (recorded, not gated): gap bucketed by
position in sequence and at 2x eval length. Worldshaking
evidence = gap grows with position/length. Flat gap = brick
at best, say so.
No rescue: no inner-lr/chunk-size/block-count sweep after
kill. Meta-learning instability is the priced risk: 6000
steps may be too few to learn how to learn; horizon H=12000
(if 379 passes) directly de-risks the main failure mode,
which is why this queues after 379/Ocean verdicts, not now.
Predicted gap median +0.012, range -0.03..+0.06,
P(PROMOTE) ~45%, P(PASS) ~22%. Cost: seed0 ~1.3-1.6x standard
leg (unrolled inner steps), full 2-seed ~2-2.5h PC at H=12000,
half at 6000. $0 PC/Kaggle Dec26.
Collisions: not 362 tape (no exact store, bit-capped learned
function), not 354 product-key (memory written at test time,
nothing stored to address), not 353 looped (compute buys
adaptation, freeze ablation proves it), PAQ Ghost is external
predictor mixing; this rewrites internal computation,
meta-trained. PAQ eval result is a headroom probe: PAQ ~0
lowers this to ~15%, PAQ gains raise it.

## RANKED TOP 5

### 2. SOVEREIGN SLOW TIER / NEVER-RESET LIFETIME MEMORY
dk32 partitioned 24 common + 8 slow dims. Slow tier does not
reset at sequence boundaries, writes small-gain local delta
rule (stop-grad across chunks, no BPTT through stream),
homeostatic norm clamp. Optional rank-2-4 anchored LoRA
updated after scoring each token (delayed label, no leak).
Ceiling +0.03..+0.06 now, uniquely GROWS with stream
lifetime — scaling in a new variable, the vessel property:
mind with continuous life, owned, persistent. Predicted
paired gap +0.012, P(PASS) ~25% under stream protocol,
<5% official reset protocol — it cannot pass a test that
resets the thing tested. Fair test is paired legs, identical
stream order/tokens: naive-carry control vs slow-tier
treatment, slope-by-stream-position is the diagnostic (flat
slope = dead regardless of mean). Cost 2 legs. Ranked #2
only because protocol change means win is new axis, not
champion-beater; by pure worldshaking criterion this is #1.
Gate cheap first: eval-only adaptation probe on existing
champion checkpoint + PAQ result; probe <=+0.003 kills it
before a training slot. Collisions: 374 decay-within-reset
is different organ; never-reset trip idea #51 is this.

### 3. FABRIC HOLONOMY AT HORIZON (existing design)
Phase capacity: token mass rotates associative state,
Kuramoto tension binds heads. Full spec in
DESIGN-fabric-holonomy-champion-lm.md, re-baselined to H.
Predicted +0.02..+0.04, P(PASS) ~30% at horizon (4x steps to
learn reading through rotation, its stated main risk).
Ceiling: interference grows with state load, phase capacity
should matter MORE at scale; seq1024/state-starved scaling
test is the decider if v1 passes. Cheapest worldshaking
candidate to build, zero params/bytes. Clock ablation
separates curvature from decoration.

### 4. ATOM-PROGRAM MLP (memory generated by sparse program)
MLP matrices not stored: shared dictionary 256 ternary atoms
(~19.5KB counted) + per-row code k=3 atoms with signs
(~22x row compression) generates rows; hidden width ~2.5x
at same cap, MACs capped <=1.5x disclosed. Distinct rows
C(256,3)x8 ~ 2x10^7 from 19.5KB: memory capacity
combinatorial in code length, not linear in bytes — different
curve if MLP memory is motif-compositional. Ceiling
+0.05..+0.08, median negative (discrete-code optimization in
H steps is hard), P(PASS) ~12%, fat right tail. Engagement:
atom-usage perplexity >64, dead units <30%, code-shuffle
ablation hurts. Collision 348 factorization cost warning is
why MLP-only + 2.5x reinvest, not surrogate everywhere.

### 5. CONSERVED WRITE AUCTION / PROTECTED STATE TIER
dk32 split 24 common + 8 protected; homeostatic previous-
chunk threshold admits ~15% tokens to protected tier at full
strength. Same function every token (not 377 depth routing),
allocated resource is state interference. Relative budget is
the new function class beta cannot express. Ceiling
+0.04..+0.06, median +0.016, P(PASS) ~30%, exact byte/state/
FLOP fairness (router paid by MLP trim). Engagement: mean g
in [0.10,0.20], corr(g,token CE)>0.15, shuffle-g ablation
hurts >=0.008 or mechanism dead even if score passes.
Scaling: gain grows with L/dk oversubscription, eval 2x/4x
length diagnostic. Safest brick of the five; worldshaking
only if oversubscription scaling is steep.

## Reserve / cheap probes first
- CONTEXT-MDL CODER: stage-0 $0 audit on frozen longghost384
  weights, conditional entropy vs marginal H=1.584. Saving
  >=8% = lossless reserve predicted +0.018..+0.025, run
  before co-trained arm. Ceiling +0.04..+0.10 if weights
  become program-like. Allocation-adjacent, hence reserve
  under worldshaking criterion, but audit is free: do it.
- PAQ GHOST eval-only: headroom probe for whole online-
  adaptation family (#1, #2). Zero stored bytes.
- HOLOGRAPHIC RANDOM-FEATURE STATE: 8-16x state dimension
  at equal state bits via seed-generated sparse projection +
  ternary state. P~15%, recall-probe diagnostic binary.
- EXECUTABLE STATE quadratic readout: zero-byte branching
  retrieval, P~15%, cheapest decisive slot-filler.

## Recommended sequence
1. $0 probes now, no GPU: context-MDL audit, PAQ eval,
   lifetime adaptation probe. Each reprices the top 5.
2. 379 verdict -> Ocean Ghost (already approved) sets H and
   training data for everything after.
3. FAST-WEIGHT GHOST at horizon H on then-current recipe.
4. FABRIC at H (cheap, orthogonal, stacks if both live).
5. Sovereign paired legs only if probes show headroom.
Atom-program when a slot can absorb a likely kill for a
scaling-curve claim. Write auction as reliable-brick filler.

## Bottom line for Thomas
Worldshaking is not a bigger gap at same shape; it is a new
axis the gap grows along. Fast-Weight Ghost is the best
combination: official-protocol passable, ceiling +0.03..+0.08,
capacity grows with tokens seen, vessel-shaped, P(PASS) ~22%
honest against a 0/20 mechanism base rate. Sovereign memory
is the purest bet and needs a protocol change to even be
measured. FABRIC is cheapest. None is likely; that is what
worldshaking costs. Ocean remains the reliable big gain
while these hunt the curve itself.
