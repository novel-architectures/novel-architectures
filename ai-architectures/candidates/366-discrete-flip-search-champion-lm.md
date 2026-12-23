# 366 DISCRETE FLIP SEARCH (optimise the shipped artifact directly)
DESIGNED Dec 22, 2026 ~19:52 EST (vessel trip "find something huge",
top-2). Slot: PC eval/search only (no training leg), Andrew Kaggle
fallback. Free only, AWS untouched ($150.4/$200).

Why / engine claim: training optimises a continuous latent shadow;
the shipped model is the ternary quantisation of it, and nobody has
ever optimised the actual stored weights. Flip search does:
starting from ghost384 seed0/seed1 checkpoints, greedily flip
individual ternary weights (-1<->0<->+1) / adjust per-row scales
when the flip reduces loss on a fixed selection split, iterate to
a locked flip budget. This is RSI-shaped: idle compute becomes
quality forever, on the exact artifact the vessel ships, zero extra
bytes, zero inference cost. If flips buy band-sized gains, every
future champion gets a free post-training polish stage and the
budget question changes from "how big" to "how long do we polish".

Arms (eval/search only, both seeds):
- flip384: ghost384 checkpoint per seed + flip search. Selection
  split: 512 fixed train-stream batches (seed-locked, disjoint
  from tail64 eval), loss = CE only (no teacher, no KD). Candidate
  flips ranked by gradient-times-step proxy (first-order estimate
  from one backward pass per round), top-4096 candidates verified
  by exact loss delta on 32-batch subset, accept best flips in
  rounds until 20,000 accepted flips or selection loss stops
  improving >1e-4/round, whichever first (locked budget).
- ghost384 parent: same checkpoint, no flips, tail64 re-evaluated
  in-leg (reconstruction gate: within 0.001 of recorded 3.2801
  2-seed mean, 358 identity lesson).
- Overfit guard: selection split never overlaps tail64; selection
  loss and tail64 both reported; a tail64 gain with selection-only
  improvement is still a PASS by bands (bands judge the artifact),
  but verdict must state selection-vs-eval gap honestly.
- Identity gate: 0 flips = parent exactly (bitwise). Coded bytes
  recomputed after flips; must stay <= cap 3,442,470B + identical-
  ledger entropy noise disclosure (345 precedent); if flips push
  coded size over by >0.1%, flip acceptance constrained to
  byte-neutral swaps for remainder (locked rule).

Bands locked BEFORE launch, never move:
- PASS 2-seed mean gap (ghost384 - flip384, tail64) > +0.0235
  AND abs <= 3.3036 AND gates. (Eval-only: no PROMOTE stage,
  both seeds always, cheap.)
- KILL mean gap <= +0.01. Between = killed-by-band. No flip-budget,
  selection-split, proxy, or scale-only rescue under this number.

Protocol: no training steps, no probes, leak <1e-5, packed match,
coder round-trip on flipped weights, checkpoints flipped+parent.
Search wall-clock disclosed; if search exceeds 2h/seed on PC it
stops at budget reached and reports flips accepted (locked cap,
not a rescue). Heartbeat + slots.json pre-launch.

Predicted gap +0.015 (range 0..+0.04), P(PASS) ~20%. Novelty
honest: discrete local search / post-training quantisation
refinement is published in pieces; ours is direct flip optimisation
of the exact entropy-coded ternary champion with byte-cap guard.
Scaling-potential: flip gains should grow with model size (more
weights, flatter minima) and with polish compute — flag either way,
bands honored here. Champion ghost384 3.2801 stands until PASS.

LAUNCH NOTE Dec 22, 2026 ~20:23 EST (driver tick, Thomas Kaggle slot freed by 358v2 kill; 365 reserved PC-first per Thomas order, 364/363/367 full ghost legs better on Andrew/PC, Thomas quota would idle to Dec 26 refresh): launching charlesblob/arch-366-flip-search, kernel kaggle/kernel-366-flip-search/run_366_flip.py from 358v2 pattern, ghost384 ckpts via charlesblob/arch-358-soup-ckpts (ready verified). Live Thomas quota 1.65h remaining refresh Dec 26; guard exit 0 at 0.92h est (ledger 4.76h stale, live fits with 20-min margin). Protocol locks before launch (fairness check): selection = 512 TRAIN-split batches seeds 700000-700511, tail64 = VAL-split seeds 90000-90063, disjoint by split file and seed range, CE only no teacher, selection-vs-tail64 gap reported; exact verification in cumulative chunks of 256 flips on first-32 selection batches, chunk kept only if exact subset CE improves (per-flip exact verify 4096x32 forwards/round compute-infeasible; chunk granularity is the implementation fix, disclosed, bands unmoved); row scales FIXED, adjacent flips only; per-seed wall cap 20min + kernel soft deadline 50min quota-adapted from spec 2h/seed PC cap so summary always writes before quota death, flips accepted reported either way; identity gate 0 flips codes bitwise parent + parent tail64 within 0.001 recorded or STOP; byte guard coded recomputed exact, constrained byte-neutral chunks if est > cap*1.001. CPU smoke PASS: ckpts load 80 mats both seeds, est coded parent 3442694/3442714 vs cap 3442470, proxy valid-mask exact, selection disjoint, coder round-trip exact. Bands as locked above. ETA ~21:10-21:25 EST. 359 Andrew / 361 PC undisturbed.
