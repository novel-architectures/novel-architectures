# 394 MUON HORIZON GHOST (the near-pass optimizer, at full horizon)
DESIGNED Dec 24, 2026 ~14:12 EST, queue refill behind 390 > 391.
Spec only: NOT launched, runner NOT built, slots.json untouched.
Source: DESIGN-big-hunt-2026-12-23.md #4 (Muon near-pass never
retested at horizon), narrowed to Muon alone so the axis is
isolated (no EMA confound). Champion xxlongghost384 tail64
3.0272 (385 PASS, 24000 steps, cap 3,442,470B, ~0.027 from
under 3.0). 349 Muon-STE was +0.02171 at 3000 steps, closest
zero-byte near-pass in its era, killed by band, never retested
at 6000/12000/24000. Horizon only lane paying; mechanism
add-ons 0-for-8; storage 0-for-2. Kaggle parked to Dec 26,
AWS $150.4/$200 reserve untouched.

## Plain verdict / prediction
Optimizer is a recipe axis, and recipe is the lane that pays.
Exact champion shape/bytes/steps, Muon (orthogonalized updates
on 2D trunk matrices, AdamW on embeddings/norms/scalars per
349's split) vs AdamW control, both 24000 steps ghost KD.
Question: does the +0.022-at-3000 Muon edge grow, hold, or
wash out at 8x horizon? If it holds, it stacks with 392
(48000 steps) and 393 (dynasty) toward under 3.0 and below,
at zero stored bytes forever. Predicted gap +0.025
(range -0.01..+0.05), P(PASS) ~35%, P(abs < 3.0) ~30%.
Named risk: optimizer edges often wash out with horizon;
349's edge was sub-band and single-era. Priced in.
Novelty honest: Muon is published (Keller Jordan lineage);
ours is the horizon-scaling readout inside the pure DeltaNet
ternary-STE ghost shape. Not an invention claim.

## Arms (per seed, identical batches across arms)
- teach512 teacher: exact 345/373/379/385 recipe, 3000 steps
  in-leg per seed, shared, discarded. Teacher compute
  disclosed, never stored.
- Control: xxlongghost384 exact 385 recipe, AdamW, 24000
  steps, WSD warmup800, lr1.25e-3, KD 0.5CE + 0.5*T^2*KL T=2,
  abs reference 3.0272.
- Treatment: muonghost384, exact champion shape/ledger,
  24000 steps, identical WSD/batch/KD as control, Muon on 2D
  trunk latent matrices (Newton-Schulz orthogonalization,
  momentum/nesterov per 349), AdamW elsewhere. STE ternary
  forward unchanged both arms.
- Candidate-only lr probe {0.625, 1.25, 2.5}e-3 x400 for Muon
  arm (Muon lr scale differs from AdamW; probe picks peak,
  WSD shape identical); control lr inherited, no probe.
  Stability review pre-launch: orthogonalized update norm
  logged, latent-weight RMS vs ternary thresholds logged
  (Muon can drift latents off-grid; grid-deviation recorded,
  cf. 383 lesson: no penalty term, observation only), grad
  clip + NaN fail-fast as 385.

## Shape / byte ledger (audited, asserted in runner)
Exact champion both arms: d384, 10blk, params 12,486,000,
state S 122,880, est-coded 3,443,486B vs cap 3,442,470B,
entropy-noise disclosure as 379/385, coded saving >=8% gated.
Optimizer state is training-only, never stored. Actual coded
bytes measured; leak 0, packed/materialized match (0.005),
coder roundtrip exact.

## Bands (pre-registered, do not move)
- PROMOTE seed0 gap0 (control - treatment, tail64) > +0.01
  + gates -> seed1 immediately same leg.
- PASS two-seed mean gap > +0.0235 AND abs <= 3.0507
  (3.0272 + 0.0235) AND gates both seeds. Crown only abs
  < 3.0272; under-3.0 headline readout either way.
- KILL seed0 gap0 < -0.01. Mean +0.01..+0.0235 =
  killed-by-band: Muon edge real but sub-band at horizon,
  AdamW stays recipe, no stack candidate.
- PASS earns a NEW numbered stack candidate (Muon x 48000
  and/or Muon x dynasty); no stacking under this number.
- No rescue: no Muon variant/momentum/NS-steps/lr-grid/
  EMA-add variants under this number.

## Gates
Leak 0 both arms; packed/materialized match; stored <= cap +
disclosure; batch/init identity per seed; VERIFY_ONLY first;
heartbeat wired. Engagement: Muon update orthogonality spot
check (singular values of update ~1) logged at step 100/1000,
grid-deviation of latents recorded-not-gated; orthogonality
absent = ENGAGEMENT-FAIL alongside band verdict.

## Compute disclosure
Steps/tokens matched exactly (24000 both arms). Muon adds
Newton-Schulz overhead per step (measured, disclosed in
summary as wall-clock ratio); teacher shared/discarded.
Inference identical to champion. Stored bytes identical.

## Cost / ETA
PC slot only, $0. Seed0 units ~ teach3000 + 24000 + 24000
x~1.1 Muon overhead ~ 53,000 step-units, ETA ~1.9-2.3h seed0,
full two-seed ~3.8-4.6h.

## Runner-build notes (owed, not built)
Clone kaggle/kernel-385-pc into kaggle/kernel-394-pc/, port
349 Muon split/NS implementation. VERIFY_ONLY asserts ledger,
optimizer param-group split counts, orthogonality smoke,
finite KD step at probe lrs before training launch.

## Driver action owed
Build runner while 390/391 train, queue 390 > 391 > 392 > 393
> 394. Nothing launched by this spec; slots.json is the
driver's alone.
