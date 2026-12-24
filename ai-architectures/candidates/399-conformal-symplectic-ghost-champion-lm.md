# UNIT / QUEUE CORRECTION Dec 24, 2026 — 399 FOURTH (holy slot), REPRICED

All gaps/bands are **perplexity (ppl)**: champion 3.0272 ppl
= 1.1076 nats/char (not 3.0272 nats). Bands: PROMOTE gap0
> +0.01 ppl, PASS mean gap > +0.0235 ppl (=0.0078 nats) AND abs
<= 3.0507 ppl, KILL gap0 < -0.01 ppl.

**Repriced:** original predicted gap +0.06 was calibrated against
the fictitious 1.44-nat local-statistics deficit (refuted,
`verify-ngram.md`), so predicted gap is cut to **+0.04 ppl
(range 0.00..+0.10 ppl, ~0.013 nats)**. Odds note: the PASS bar is
really 0.0078 nats, smaller than the +0.0235 "nat" bar lanes priced
against, which makes band-clearing easier and offsets the smaller
gap — P(PASS) stays **~15%**, EV ~0.006 ppl, below the 0.010
floor, kept as the one priced holy/information slot. Falsifiers
unchanged and first: stability probe + D2 diagnostic bundle before
any training slot. Queue behind 394: 397 > 396 > 398 > **399**,
395 diagnostic only. Spec below otherwise stands; its +0.06 /
EV 0.009 lines are superseded by this header.

---
# 399 CONFORMAL-SYMPLECTIC GHOST (Hamiltonian state; the holy slot, priced as information)
DESIGNED Dec 24, 2026, holy-swarm wave-2 synthesis, queue behind 398.
Spec only: NOT launched, runner NOT built, STATE/QUEUE untouched.
Sources: math-bounds.md S9 (holy candidate), clusterA #1/#8,
clusterC #54. Champion xxlongghost384 tail64 3.0272 (24000
steps, cap 3,442,470B). Mechanism add-ons 0-for-8 ghost-era,
~0-for-20 all-era (adversarial-audit.md A). This spec does not
pretend otherwise: it is the one holy mechanism bet, admitted
under the EV floor as a priced information purchase.

## Plain verdict / prediction
Math lane S2: state capacity exceeds seq-256 context content
by ~350-1700x; what can bind is dynamics — contractive update
timescale and gradient-through-time decay rho^T (rho=0.99:
3.4e-5 at T=1024). Symplectic (volume-preserving) state removes
gradient decay by construction; per-head conformal damping
gamma makes memory timescale tau=1/gamma an exact dial instead
of a gate accident. Predicted gap +0.06 (range +0.00..+0.15)
at proof horizon IF dynamics bind, P(PASS) ~15%, EV 0.009 —
just under the 0.010 floor, admitted explicitly as the holy/
information slot (it partitions the dynamics hypothesis that
0-for-20 add-ons have been guessing at). If the D2 diagnostic
below convicts STE/lr/KD instead, expected gap ~0 and this
dies before training. Novelty honest: Hamiltonian/symplectic
RNNs published; local contribution is the delta-rule potential
V_t and conformal per-head timescale inside the ternary
byte-capped ghost shape. Not an invention claim.

## Mechanism
Per head, conjugate state pair (Q,P), total state floats
identical to champion (122,880): Q,P each 32x32 per head
(dk32, dv halved per pair, disclosed capacity trade), readout
o_t = concat(Q^T q_t, P^T q_t) = 64 dims as champion.
Potential V_t(Q) = 0.5*beta_t*||k_t^T Q - v_t||^2 (delta-rule
residual; v_t split halves for Q/P writes — exact split fixed
in VERIFY_ONLY, no variants after). One leapfrog step, step
size eta inside stability bound eta^2*beta_t*||k_t||^2 < 4
(k normalized, beta clamped, both asserted), conformal damping
e^(-gamma_h/2) per half-step. Gamma frozen (not learned) in
arm 1, log-spaced across heads {0,1e-3,3e-3,1e-2,3e-2} ->
tau {inf,1000,333,100,33}. Stability: leapfrog Jacobian
symplectic, det=1 undamped, eigenvalues on unit circle inside
bound; damping moves radius to e^(-gamma/2), exact contraction
rate; Verlet energy error O(eta^2) bounded, no secular drift
(math-bounds.md S9 proof sketch).

## Cheap falsification FIRST (all before any training slot)
1. Stability probe: 100k synthetic steps, state norm/energy
   drift bounded, no blow-up; drift blow-up = KILL pre-training
   (grid-attraction catastrophe is the warning).
2. D2 optimization diagnostic bundle (unnumbered information,
   3k-step screens, existing harness): (a) bf16 trunk
   bytes-unmatched disclosed, (b) ternary 4x lr + longer
   warmup, (c) ternary no-KD. If any arm gains >=+0.10 at 3k,
   STE/lr/KD is convicted, dynamics is not binding, 399 is
   paused and the queue re-prices around the D2 winner. If all
   land ~champion-at-3k, shape/dynamics is convicted and 399
   proceeds with a stronger prior.
3. Single-block swap screen is NOT used (attribution muddy);
   full-shape 6000-step screen below is the falsifier.

## Arms (6000-step mechanism screen, horizon-matched)
- Control: longghost384 recipe at 6000 steps (champion shape,
  teach512 shared/discarded, KD/WSD/batches/init matched).
- Treatment: symplecticghost384, identical except state update
  above; gamma frozen, eta from stability bound, lr probe
  {0.625,1.25,2.5}e-3 x400 candidate-only (new dynamics, lr
  does not transfer by assumption).
- Conformal-only diagnostic (eval/screen arm): plain delta
  rule + same per-head gamma decay, no leapfrog. Isolates
  symplectic dynamics from mere per-head decay (the gated-
  decay ancestor, 294/374). If conformal-only matches
  treatment, symplectic claim dead even if band passes.
PROMOTE at screen earns a NEW numbered 24000-step proof leg.

## Byte ledger
Stored <= 3,442,470B cap, asserted: d384, 10blk, params
12,486,000 champion ledger (gamma/eta are frozen scalars,
counted, negligible; any readout-projection change byte-
matched by MLP trim measured in VERIFY_ONLY, trunk params
never silently grow). State 122,880 floats identical. Actual
coded measured, coder roundtrip exact, packed/materialized
match 0.005, leak 0.

## Bands (pre-registered, do not move)
- PROMOTE seed0 screen gap0 (control - treatment, tail64)
  > +0.01 + engagement gate -> seed1 screen / proof design.
- PASS (proof leg, new number) two-seed mean gap > +0.0235
  AND abs <= 3.0507. Crown only abs < 3.0272. Screen alone
  never crowns.
- KILL screen gap0 < -0.01, or stability probe blow-up, or
  D2 conviction pause (recorded as information verdict, not
  a band kill; revival needs a new number citing D2).
- No rescue: no gamma-learned, eta-grid, dv-restore, or
  Hamiltonian-variant children under this number after a kill.

## Engagement gate
Energy drift over training sequences bounded (reported);
gradient-through-time norm at lag 256 vs control (symplectic
should be ~1 vs rho^T decay — if it decays like control, the
mechanism did not engage); per-head state norm by gamma
(timescale occupancy: tau=inf head must not saturate/blow);
beta clamp hit-rate reported.

## Anti-re-pitch gate (5 lines, mandatory)
1. Ancestor: 374 timescale heads -0.0014, 282 two-timescale
   -0.0072 (shuffled beat both), 313 multi-rate hierarchy
   -0.221 headline, 294 GDN2 decoupled gates early-kill ~0,
   391 fixed-point queued (looped family, decisive x2 prior).
2. Difference: volume-preserving dynamics with exact
   contraction rate vs learned/fixed decay rates on a
   contractive rule; sign flips only if gradient decay/write
   interference is the binding pathology (math S2), which the
   engagement gate measures directly instead of assuming.
3. Engagement: energy drift, lag-256 gradient norm, gamma
   occupancy above, before verdict.
4. Shuffled/identity: conformal-only arm (decay without
   symplectic) + shuffled-gamma-across-heads eval diagnostic;
   identity eta->0 limit checked in VERIFY_ONLY (state frozen,
   loss finite, no NaN path).
5. EV: +0.06 x 15% = 0.009, below 0.010 floor, admitted as
   priced holy/information purchase; family base rate ~0/20;
   crosses under-3.0 alone only in upper range, stacks with
   396/397; falsifiers CPU + 3x3k D2 screens, screen ~0.7
   PC-h. One holy slot per queue, this is it.

## Cost / runner-build notes (owed, not built)
Clone kaggle/kernel-385-pc to kernel-399-pc only after
falsifiers 1-2 pass. VERIFY_ONLY asserts state-float count,
eta stability bound per step, gamma table, ledger, finite KD
step at probe lrs. Heartbeat wired. Driver owns queue/slots;
nothing launched by this spec.
