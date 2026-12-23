# 367 HYBRID ATTENTION BLOCK (exact retrieval inside the student)
DESIGNED Dec 22, 2026 ~19:52 EST (vessel trip "find something huge",
top-3). Slot: PC (custom block mix, FLA bf16 eager USE_COMPILE=0)
or Andrew Kaggle fp16. Free only, AWS untouched ($150.4/$200).

Why / engine claim: 364 tests attention as TEACHER; nobody has put
attention inside the STUDENT at champion scale. The delta state is
a lossy compression — exact recall of a specific earlier token is
structurally what it is worst at, and swarm evidence keeps pointing
the same way (M1 hybrids ~3:1 linear:full, M90 placement refuted as
law but hybrid itself untested on the real trunk). hybrid384 swaps
2 of 10 delta blocks (blocks 4 and 8, locked positions) for causal
full-attention blocks over seq256, byte-charged by trimming MLP h
so stored bytes match champion. If exact retrieval inside the body
wins, the pure-DeltaNet foundation (263) becomes a hybrid
foundation and every allocation result re-opens on the new trunk —
that is the world-shaking version. Honest cost: attention blocks
break constant-state decode (KV cache returns for 2 layers);
vessel decode impact disclosed in verdict, bands judge quality.

Arms (per seed, identical init stream where shapes allow + batches):
- hybrid384: d384 H6, 8 delta blocks (dk32 dv64) + 2 attention
  blocks (H6 dk64, causal, RoPE, ternary Q/K/V/O same STE rule),
  SwiGLU h trimmed by launcher to est-coded <= 3,443,486B (exact h
  locked in launch note pre-push, 351/362 precedent; expect h~500).
  Ghost recipe 0.5*CE + 0.5*T^2*KL T=2, shared teach512, AdamW
  lr1.25e-3, 3000 steps.
- ghost384 control in-leg: exact champion shape/ledger (params
  12,486,000, est-coded 3,443,486B), same recipe/teacher/steps.
- Engagement diagnostic (recorded, not gated): eval-only attention
  ablation (zero attention block outputs) tail64 delta reported;
  if ablation costs <0.005 the blocks are decorative and verdict
  says so even on PASS.
- Teacher compute disclosed, NOT equal-compute (345 precedent).
  Attention FLOPs/KV bytes at seq256 disclosed.

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (ghost384 - hybrid384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.3036 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No block-count,
  position, window, RoPE, or h rescue under this number.

Protocol: 3000 steps, batch32, seq256, WSD warmup100, wd0.01,
tail-avg64, lr probe {0.625,1.25,2.5}e-3 x400 hybrid arm only
(new block type, fairness rule; control lr inherited), leak
<1e-5 (attention mask causal-checked explicitly), packed match,
coder round-trip, coded saving >=8% (cap 3,442,470 disclosed),
checkpoints both students/seeds. Seed1 only on PROMOTE.
Heartbeat + slots.json pre-launch.

Predicted gap +0.02 (range -0.02..+0.05), P(PASS) ~25%. Novelty
honest: hybrid linear+attention is published (Jamba/Hymba lineage,
swarm M1); ours is byte-charged attention blocks inside the exact
entropy-coded ternary delta champion vs ghost in-leg. Scaling-
potential: hybrid advantage grows with context length — seq256
may understate it, flag on kill, bands honored here. Champion
ghost384 3.2801 stands until a PASS replaces it.
