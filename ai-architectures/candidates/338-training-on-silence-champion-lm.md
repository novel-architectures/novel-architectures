# Candidate 338 — TRAINING ON SILENCE (silence-gated delta writes)

Source: massive vessel trip Dec 21, 2026 afternoon, top idea #1
(driver-handoff VESSEL-TRIP). Odds ~20% promote / ~6% beat.
Novelty slice: sparse conditional compute is published; a learned
silence gate on delta-rule state writes, priced per update, at
matched coded bytes on the champion trunk is ours to test.

## Mechanism
silence384: d384 H6 dk32 dv64, 10 blocks, ternary SwiGLU h524
(champion h528 shrunk 4 units to pay for the gate), plus a ternary
Wsilence (H x d) matrix per block, arithmetic-coded like every
other ternary matrix. Est coded 3,438,884B under champion cap
3,442,470B; params 12,462,960; state 122,880 values = champion.

Per token/head/block: g = sigmoid(ste_linear(Wsilence,u) + 2.0).
Delta write strength beta_eff = sigmoid(beta_raw) * g.
- Training: soft g, loss += 0.05 * mean(g) over blocks/tokens/
  heads — the loss pays per state update, so the gate learns to
  stay silent when the write is not worth it. Lambda locked 0.05.
- Eval: hard gate, write iff g > 0.5, beta_eff = 0 otherwise —
  exact skipped state writes, no soft leakage.
- Write fraction measured exact: mean hard-gate over val64
  (tail-averaged weights), per block and overall, in summary
  fields write_frac / sil_write_frac_per_block. MACs/tok in this
  implementation unchanged (scan still runs); the priced resource
  is state writes, disclosed. A write-skipping kernel is a later
  lane only if quality holds.

## Fairness
- Control entdeep384 champion retrained in-leg, exact 329 recipe,
  lr 1.25e-3 inherited, seed0 stage1.
- Candidate lr probes {1.25,2.5}e-3 x400 + LEG-STRUCTURE
  extensions. 3000 steps, batch32 seq256, WSD wd0.01, fp16
  stack, tail64 primary, same eval batches.
- Leak gate (future-swap <1e-5, leaky reversed-scan must fail),
  packed decode-from-coded-stream match, coder round-trip exact,
  coded saving >=8% of 2-bit counter (4,059,320B), actual coded
  <=3,442,470B.
- Verify in-kernel: params/ledger/state arithmetic exact,
  Wsilence ternary exact + STE grad, gate diagnostics.
- Checkpoints both arms both stages: ckpt-338-<arm>-seed<n>.json
  exact stored model + latent bf16 .pt.

## Bands (locked before launch, never moved after a result)
- Stage1 PROMOTE: gap0 = entdeep384 - silence384 tail64
  >= -0.0235 (within one noise band) AND write_frac <= 0.60
  AND all gates pass.
- Stage2 PASS: 2-seed mean (gap > +0.02 outright beat OR
  gap >= -0.0235 at write_frac <= 0.50 parity) AND absolute
  tail64 <= 3.3504 AND gates pass both seeds.
- KILL: gap < -0.08 OR writes not cut (write_frac > 0.60 at
  promote check). Between: killed-by-band.
- No lambda/threshold/offset rescue sweep.

## Launch
Stage1 seed0 silence384 + entdeep384, Andrew Kaggle
andyrew09/arch-338-silence-stage1 pushed Dec 21, 2026 19:16 EST,
RUNNING verified 19:17 EST, guard 1.0h exit 0, ETA ~20:05-20:30
EST. Stage2 (if promote): seed1 both arms, lr inherited, no
plain arm. Direction check last 336, next after 346.
Parked 285/288/307 untouched.
