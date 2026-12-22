# Candidate 312 — Delta+MLP trunk allocation (the missing channel mixer)

Dec 19, 2026. Design+launch after 311 MEGA-5 hybrid anchor KILLED
(hybrid64 3.5072 vs plain 263 FLA 3.5083, +0.0011; exact local attention
buys nothing) and MEGA-1..5 all resolved (308 +0.0204, 309 -0.0271,
310 stability, 311 tie; 27 straight kills). 307/285/288 parked, do not
launch. Scrap Q25: S-358 killed (gauge symmetry), CCQ conditional
d512 long-context reserve only — neither folded into this batch.

## Novelty, honest up front
MLPs are published and universal; there is no novelty in the component.
The untested thing is the allocation: plain 263's trunk is 6 delta-mixer
blocks with NO feed-forward network at all — its only per-token
nonlinearity is the sigmoid output gate. Every candidate 279-311 bolted
mechanisms onto that trunk; none questioned whether half the parameter
budget should be per-token channel mixing (what transformers spend ~2/3
of block params on) instead of sequence mixing. Ours: the param/FLOP/
state-matched allocation measurement for a pure DeltaNet trunk, with a
linear-MLP control that isolates nonlinearity from parameter placement.

## Mechanism / hypothesis
Reallocate: 3 delta blocks at d260, each followed by a GELU MLP
260->491->260 (pre-LN residual), instead of 6 delta blocks at d255 with
no MLP. Hypothesis grounded in run evidence: memory capacity (308/309/
310), exact local recall (311), latent compute (299-301) and aux
objectives (298/303) are all dead axes at proof scale, while the one
located positive (vector-beta, +0.013) refined existing computation.
Per-token nonlinear channel mixing is the largest computation class the
trunk simply does not have; char-level LM is heavily local-pattern
driven, which is MLP-shaped work. If allocation is the bottleneck, this
should clear +0.05; if depth of sequence mixing is what matters, halving
it kills the candidate cleanly and closes the allocation axis.

## Arms (seq256 batch32, 3000 steps, 2 seeds/arm)
- (a) plain: d255, 6 delta blocks, no MLP, FLA bf16. Decisive control
  vs 3.5083 exact replication.
- (b) mlp3: d260, 3 delta blocks + GELU MLP h491 per block.
  Params 1,876,641 EXACT (= plain). FLOPs/token ~matched (mixer+MLP
  MACs/block 521k x3 vs plain 261k x6). State: 3 layers x 2048
  floats/head = HALF plain's total state (declared; a win is at less
  state, a loss cannot be blamed on state theft).
- (c) linmlp3: identical shapes/params/init to (b), MLP activation =
  identity. Isolates nonlinearity: same params, same depth, same FLOPs,
  no nonlinear channel mixing (collapses to low-rank linear map).
- (d) mlp6narrow: d193, 6 delta blocks + GELU MLP h195, params
  1,876,647 (+6, declared). Diagnostic allocation point: depth kept,
  width cut. Not part of PASS band.

Per-arm 600-step lr probes on exact 3000-step schedule, grid
{1.25, 2.5, 5}e-3, best val; cross-arm divergence fallback (310 lesson:
all-diverged arm records diverged JSON stubs, other arms continue,
summary always written). NO early-kill@1500 as kill; mid eval only.
Expected JSON 21 (12 probes + 8 headline + 1 summary, stubs included).

## PASS pre-registered (standard bands)
mlp3 val <= 3.4583 (>0.05 over plain FLA 3.5083) AND >0.02 over
linmlp3. KILL otherwise. 2 seeds/arm satisfy the close-call rule
(within ~0.15). No depth/width/hidden sweep or rescue on a kill;
mlp6narrow is diagnostic only and cannot re-baseline anything alone.

## Fair-testing gates (VERIFY_ONLY on-instance before headline)
Leak future-swap 0.0 all arms (<1e-5) + leaky mlp3 (reversed delta scan)
must FAIL; FLA equiv out_rel<0.02; init params identical mlp3 vs
linmlp3 exact (same shapes, activation only differs); plain init =
311 plain exact (no extra RNG consumed); grad probe all arms (fc1/fc2
grads >0 where present, dead delta/gamma holders exact); params
asserted per arm; RF lag7/100 >0. Timing guard: abort/redesign if
projected (7800 steps/arm) >14400s or cost >$2.5 at $0.526/hr.

## Stability review
lr vs horizon: probes on exact schedule, grid capped 5e-3 as 308-311;
plain arm stable at 2.5e-3 repeatedly. MLP GELU bounded-ish, pre-LN
residual both branches, no state blow-up path beyond plain (fewer delta
layers). Grad clip 1.0, non-finite skip + >2% fail-fast per run,
divergence fallback across arms (no assert-crash). fp: delta FLA bf16
as 309-311, MLP fp32, no fp16 autocast (T4).

## Verdict
(pending)
