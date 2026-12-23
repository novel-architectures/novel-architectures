# 362 EPISODIC TAPE (chunk-causal external working memory on the champion)
DESIGNED Dec 22, 2026 ~19:45 EST (design worker, queue depth 0;
360 void). Slot: PC preferred (custom chunk loop; FLA bf16 eager
USE_COMPILE=0), Andrew Kaggle fp16 fallback. Free only, AWS
untouched ($150.4/$200). Next candidate 365.

Why / engine claim: the champion's only memory is the DeltaNet
state matrix — a fixed-size lossy compression of everything seen.
A vessel that lives with one person needs episodic memory: exact
records it can re-read, not just a smeared state. tape384 adds a
small external tape on top of the exact champion trunk. The
sequence is split into 8 chunks of 32; after each chunk, its
mean-pooled top hidden state is written as one tape slot; tokens
in later chunks cross-attend (low-rank Q/K/V/O, rank 64, gated
residual, gate init 0) over slots from strictly earlier chunks
only. Tape content is activation, not weights: reset every
sequence, nothing stored, no cross-sequence carry. This is not
354 PKM (static learned memory, killed -0.040) and not 302 state
carry: the tape holds verbatim episodic summaries written during
this sequence. If it wins, memory stops being only a state matrix
— that is the engine-level change, and it scales toward a real
episodic store for the vessel.

Arms (per seed, identical student init + batch stream):
- tape384: champion trunk d384 H6 dk32 dv64 10blk ternary SwiGLU,
  h trimmed from 528 by the exact amount that byte-charges the
  tape module (4x 384x64 ternary projections = 98,304 params;
  launcher computes exact h to est-coded <= 3,443,486B and locks
  it in the launch note pre-push, 351 precedent; expect h~519),
  ghost recipe 0.5*CE + 0.5*T^2*KL T=2 from shared teach512.
- ghost384 control in-leg: exact champion shape/ledger
  (params 12,486,000, est-coded 3,443,486B, cap 3,442,470B),
  same recipe, same shared teach512 per seed, discarded.
- Identical stored bytes (tape charged), identical student steps;
  teacher compute disclosed (345 precedent). Extra tape FLOPs
  disclosed in summary (small: 8 slots, rank 64).

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (ghost384 - tape384, tail64) > +0.01 AND gates
  AND engagement: eval-only slot-shuffle diagnostic (permute tape
  slots at eval) worsens tape384 tail64 by > +0.005, proving the
  tape is actually read; a win without engagement is not a tape
  win and does not promote.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.3036 AND gates +
  engagement both seeds.
- KILL gap0 < -0.01. Between = killed-by-band. No slot-count,
  chunk-size, rank, gate-init, or insertion-point rescue.

Protocol: 3000 steps, batch32, seq256, WSD warmup100, wd0.01,
tail-avg64, AdamW lr1.25e-3 inherited both arms, no probes
(gate-init-0 module on inherited recipe). Leak <1e-5 (chunk
causality is the leak surface: verify() must show chunk k output
bitwise-invariant to tokens in chunks >k, tape reset between
sequences, slot k written only from chunk k), packed match, coder
round-trip, coded saving >=8% (actual vs cap disclosed),
checkpoints both arms/seeds. Seed1 only on PROMOTE, same leg.
Heartbeat + slots.json before launch.

Predicted gap +0.005 (range -0.04..+0.05), P(PASS) ~10%. Honest
read: episodic/recurrent memory (RMT, Titans-style) is published;
ours is chunk-causal tape readout byte-charged on the exact
entropy-coded ternary DeltaNet champion vs its ghost twin. Most
likely failure: seq256 is short enough that the state matrix
already holds what the tape would, and the h-trim costs more than
the tape returns. Scaling-potential noted: tape value should grow
with sequence length and stored-episode count, bands honored here.
Champion ghost384 3.2801 stands until a PASS replaces it.
