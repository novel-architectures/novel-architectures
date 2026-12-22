# Candidate 176 — late-position gradient amplification

> Theory-first candidate (deep formulations, Dec 6, 2026). Tests whether the
> seq-64 wall is a gradient-sparsity wall. Full theory in
> `continuous-engine/DEEP-FORMULATIONS.md` §§4–5, 8.

## Name

Late-position gradient amplification: is the wall gradient sparsity?

## Core mechanism (in plain words)

The model uses ~16 chars of context well and ~128 slowly (172 bucket
data: CE improves steeply to ~16 chars, slowly to ~128, then flat or
slightly worse). Long-range learning is gradient-starved: most positions
are predictable from the last few characters, so the gradient signal from
the positions where long context matters is drowned by short-range signal.
This candidate amplifies exactly that gradient — per-position loss weights
that grow with position in the window, so late positions (long context
available) contribute more gradient and early positions (short context
only, already mastered — bucket 2 is the best bucket) contribute less.
Same CE loss, only per-position scalars; no aux head, no second loss.

## Why it could beat the best config

- The lever is bounded by the long-context value in the bucket data: if
  the model learned to use context to ~128 chars as well as it uses the
  first 16, buckets 3–4 CE would fall toward bucket-2 levels — worth
  ~0.1–0.3 ppl at seq-64 in principle, realistic 0.05–0.15.
- The downweighted positions are low-CE, already-solved positions, so the
  trade that killed focal reweighting (136: starving the easy 70% cost
  0.30 ppl) is small by construction here.
- The screen measures the mechanism directly (bucket-profile movement via
  the 172 instrument), so even a val tie can be a located finding about
  the mechanism — see "Verdict rule".

## Why this is NOT a re-proposal of 136 (focal reweighting, closed)

136 reweighted by **loss magnitude** (hard tokens): hard tokens are ~30%
of positions, and starving the easy 70% cost 0.30 ppl while the hard gain
was +1.4 on the rare split — net loss, both directions tested, closed as
a full-run intervention. This reweights by **position / context
availability**, not difficulty: the variable is different, the trade
arithmetic is different (downweighted positions are low-CE, not 70% of
the loss mass), and — decisively — this spec carries a built-in
**sign-control arm (d)** that 136 lacked. If any reweighting helps, (c)
and (d) move together; if the late-position gradient is the mechanism,
they move in opposite directions. The (d) arm is what makes this a test
of the mechanism rather than a re-test of reweighting.

## What it would fail at

- The wall is not gradient sparsity: amplifying late-position gradient
  does not move the bucket profile (buckets 3–4 do not improve relative
  to bucket 2) → gradient amplification does not teach long-range use →
  the wall is representational or optimisation-deeper, and gradient
  amplification is closed with the measurement.
- Any reweighting helps (c) ≈ (d) → the effect is a reweighting artifact
  (e.g. effective-LR change), not the late-position gradient → killed.
- The model cannot use longer context even with amplified gradient →
  (c) ties or loses to (b) at both screens.

## What would falsify it (a test that could kill it)

- (c) ties or loses to (b) at seq-64, or (c) ≈ (d) within 0.05 at seq-64,
  or the bucket profile does not move (buckets 3–4 vs bucket 2 improves
  by < 0.03 nats). Any of the three kills the mechanism claim; the first
  two kill the candidate outright.

## Falsifiable prediction

- (c) beats (b) by **≥ 0.10 at seq-64** with **≤ 0.05 give-back at
  seq-256**, AND the bucket profile moves: buckets 3–4 CE improves
  relative to bucket 2 by **≥ 0.03 nats** (172 instrument, per-leg
  `val_bucket_ce`).
- (d) loses to (b) by **≥ 0.05 at seq-64** (sign check — early-position
  gradient is spent on partly irreducible cold-start unpredictability).

## Weight formula (hard requirement — mean-normalised, so the effective learning rate does not change)

    w(t)   = (1 + λ·t/L) / mean_t(1 + λ·t/L),         λ = 1 (primary, arm (c))
    w_rev(t) = (1 + λ·(1 − t/L)) / mean_t(1 + λ·(1 − t/L))   (arm (d))

t = position in window (0-based), L = sequence length. Training loss
only; eval unchanged. The impl agent must verify mean_t(w) = 1.0 exactly
(log it per leg) — an unnormalised weight is a 1.5× effective-LR change
and would confound the screen. Weights depend on position t only, so the
leak gate is unaffected in principle — re-run it anyway (touched trainer,
156/158 precedent).

## Arms (protocol v2, tokens-matched, on the 169(c) base)

- (a) Matched H-Net — control, replication anchor: seq-64 6.2737,
  seq-256 6.9980, reproduced exactly by every screen since 167.
- (b) 169(c) — replication anchor: seq-64 5.9423, seq-256 6.3479 (best
  config; the wall is defined against it).
- (c) 169(c) + position-weighted loss, λ=1 — primary.
- (d) 169(c) + REVERSED position weighting, λ=1 — sign control.

Steps/seeds: seq-64 legs 800 steps, seq-256 legs 200 steps, batch 8,
409,600 chars/leg, seeds 0/1 — protocol v2 exactly. 21 result files
(5 smokes + 16 legs), filenames `cpu-screen-176-*`. Params: (c)/(d) add
0 params over (b) (1,183,952); (d)−(c) param delta 0 by construction.

## Bars

- Seq-64 bar = re-measured (a) seq-64 mean − 0.5 (expected ≈ 5.7737).
- Seq-256 bar = 6.46 (unchanged).

## Verdict rule

- **LOCATED FINDING** if (c) beats (b) by ≥ 0.10 at either screen WITH
  bucket movement ≥ 0.03 nats (buckets 3–4 vs bucket 2). The bucket
  movement is part of the finding, not a footnote — it is the mechanism's
  own signature. If the profile moves by ≥ 0.03 nats but val ties
  (0.05–0.10 band), that is still a located finding about the mechanism
  (gradient amplification teaches long-range use; the gain is below the
  bar) — recorded as such, no GPU proof follows.
- **KILLED** if (c) ≈ (d) within 0.05 at seq-64 (no direction — a
  reweighting artifact), or (c) loses to (b) at seq-64, or the bucket
  profile does not move (< 0.03 nats) while (c) ties (gradient
  amplification does not teach long-range use).
- **INCONCLUSIVE** if (c) beats (b) by 0.05–0.10 without the bucket
  movement, or the bucket moves without a val gap. No third seed owed
  (156/158 precedent).
- **No PASS branch can fire on val alone.** Honest expectation (stated
  before the screen): most likely INCONCLUSIVE/small — realistic lever
  0.05–0.15. The screen's product is the bucket-profile measurement
  deciding whether the wall is gradient sparsity. A screen that returns
  "the profile did not move" is a decided question, not a wasted test.

## Protocol-v2 requirements (mandatory)

- `scripts/cpu-screen/screen-protocol.sh` sourced + `screen_protocol_assert`
  at the top of `run-176-screen.sh`; seq-64 legs use `$SCREEN_SEQ64_STEPS`
  (800), seq-256 legs `$SCREEN_SEQ256_STEPS` (200), `$SCREEN_BATCH` (8).
- Leak gates PASS 0.000e+00 for every arm with its actual flags; leaky
  controls must FAIL (gate not blind). Grad probe PASS.
- **Bucket reporting (mandatory, 172 instrument):** every leg's result JSON
  must carry `val_bucket_ce` (4 buckets, same eval batches as the screen
  val) and the summary block must print, per arm and per screen, bucket
  3–4 CE relative to bucket 2, plus the (c)-vs-(b) and (d)-vs-(b) bucket
  movements. The instrument check (bucket-mean CE vs val CE within ±0.05
  per leg) runs in the summary block, 172 precedent.
- Smoke30s: control smoke 14.2867 exact, (a) 13.9129 exact, (b) reproduces
  169(c) 12.9853 (local) — (c)/(d) smokes recorded, not asserted (new loss
  weights change smoke val by construction; record the values). Step-cost
  bound 3.0× vs the (a) control (weighting adds no forward cost, so the
  cost should stay ~169(c)'s ~2.5×; if it does not, the impl is wrong).
- Replication anchors: (a) reproduces 6.2737 / 6.9980 within ±0.10;
  (b) reproduces 169(c) 5.9423 / 6.3479 within ±0.10. If either fails, the
  screen stops.

## Implementation (Q-impl-176, local only)

- Add the position-weighted loss to `train_hnet_charlm.py` (new flags,
  e.g. `--loss-pos-weight <lambda>` and `--loss-pos-weight-reversed`):
  per-position weights from the formula above, mean-normalised per leg,
  applied to the training CE only. Default off = current behaviour,
  bit-identical (control smoke 14.2867 / H-Net 13.9129 must reproduce
  exactly with the flags off).
- Grad probe `probe_176_grad.py` modeled on `probe_169_grad.py`: (b)
  reproduces 169(c) numbers exactly; PLUS the weight assertions — mean
  weight per leg = 1.0 (to 1e-6), late-position (t > L/2) gradient-norm
  share rises vs (b) by ≥ 20% relative, early-position share falls; the
  (d) arm shows the reverse. If the probe cannot show the gradient
  redistribution, STOP and report back before any screen (167 precedent).
- Leak-gate verification with leaky controls that must fail, re-run for
  every arm with its actual flags (touched trainer).
- `run-176-screen.sh` modeled on `run-169-screen.sh` (21 files), with the
  bucket reporting in the summary block. The launch spec's `sync_files`
  must include `screen-protocol.sh`, `train_hnet_charlm.py` (changed file),
  and `probe_176_grad.py`.
- Record parameter counts for all four arms ((c)/(d) add 0 over (b)),
  plus spec deviations (a)–(h) as needed. Local verification only, no AWS
  touched.

## Implementation notes (Dec 6, 2026 — local CPU only, no AWS touched)

### What was built

1. `prototypes/torch_lab/train_hnet_charlm.py` — `_pos_weight_vector(T,
   lam, reversed, device)` (float64, mean-normalised per arm by its own
   mean) and `_apply_pos_weight` (weighted mean via
   `(w*ce*m).sum()/(w*m).sum()`, LongCE pattern); `_hnet_train_loss`
   takes `loss_pos_weight=0.0, loss_pos_weight_reversed=False` and raises
   ValueError on negative lambda and on LongCE + position weights;
   default off = old path exactly. Threaded through flags
   `--loss-pos-weight` / `--loss-pos-weight-reversed`, result-JSON fields
   `loss_pos_weight`, `loss_pos_weight_reversed`, `loss_pos_weight_mean`
   (6dp), checkpoint-prefix suffix `-posw` / `-posw-rev`.
2. `scripts/leak-check.py` — both flags accepted (focal-gamma precedent)
   so the gate runs with the screen's exact flag set; lambda >= 0
   validation; flags in the config printout.
3. `prototypes/torch_lab/probe_176_grad.py` (36,950 bytes) — PROBE PASS,
   exit 0, 0 PROBE FAIL lines (`logs/probe-176-grad.log`).
4. `scripts/cpu-screen/run-176-screen.sh` (868 lines, `bash -n` clean) —
   21 files, protocol v2, bucket reporting, instrument check, anchors,
   verdict block.

### Grad probe (exact numbers)

- Weight vectors: mean 1.000000000000 at T=64 and T=256; forward
  0.6702→1.3298, reversed 1.3264→0.6736; lambda=0 all-ones no-op
  (max |w−1| = 0.0); negative lambda and LongCE+pos-weight raise
  ValueError.
- Params: (a) 875,120; (b)/(c)/(d) 1,183,952 (0 added).
- Bounds [0.0, 0.18, 0.36, 0.54], vector floors [0.0, 0.18]. Init vector
  gate means (b) loop2 [0.9814, 0.9847]; lambdas [0.4845, 0.5906,
  0.6781, 0.7891].
- (c)/(d) vs (b) init logit diff exactly 0.000e+00 (loss-only proven);
  (b) vs (a) 1.098e+01.
- Parameter-gradient energy share late: (b) 0.3359 → (c) 0.5052
  (+50.4%), (d) 0.2034; early: (b) 0.6641, (c) 0.4948, (d) 0.7966.
  ||g_late||/||grad(CE)||: (b) 0.4765 → (c) 0.5817 (+22.1%), (d) 0.3782.
- Logits-grad-norm share (recorded, not asserted — see deviation (a)):
  (b) 0.4857 → (c) 0.5693 (+17.2%), (d) 0.4028; early (b) 0.5143,
  (c) 0.4307, (d) 0.5972.
- 5-step losses: (b) 11.392→6.609 (reproduces 169(c) exactly); (c)
  11.392→6.430, first-step 11.390, mean_weight 1.0, superchunks 44.5,
  vecgate_l2 [0.9876, 0.9903], lambdas [0.4838, 0.5875, 0.6677, 0.8101],
  rank 4.4198, vecrank_l2 11.5076; (d) 11.392→6.848, first-step 11.395,
  mean_weight 1.0, superchunks 46.0, vecgate_l2 [0.9881, 0.9923],
  lambdas [0.4844, 0.5921, 0.6698, 0.8146], rank 4.4734,
  vecrank_l2 11.4445. Trained (c) vs (b) logit diff 7.818, (d) vs (b)
  5.127.
- Throwaway experiments (in /tmp, not deliverables): plain per-position
  logits sum-of-norms at init +17.2% (seq-256 +16.8%, trained 5 steps
  +17.5%); logits energy share +33.2%; param-gradient energy share
  +50.4%. The probe asserts the param-gradient decomposition; the plain
  reading is disclosed in full.

### Leak gates (`logs/leak-176-*.log`)

- All four arms PASS at worst diff exactly 0.000e+00 with their actual
  flags: (a) `--hnet2`; (b) 169(c) flags; (c) + `--loss-pos-weight 1.0`;
  (d) + `--loss-pos-weight 1.0 --loss-pos-weight-reversed`.
- Leaky controls FAIL (gate not blind): vector-leaky (c) 8.692,
  (d) 8.692 (matches 169's leaky (c) 8.69 exactly); extra local-only
  check hgrn2-leaky (c) 12.09, (d) 12.09.

### Smoke30s (`results/verify-176-*-smoke30.json`, `logs/verify-176-*-smoke30.log`; all 5 trainer runs rc=0)

- ctrl 14.2867 exact (488,426 params).
- (a) 13.9129 exact (875,120; 0.621 s/step under OMP=3, 1.054 at
  default threads; buckets [2.6614, 2.5664, 2.6963, 2.6071],
  bucket-mean vs eval diff 1.5e-05).
- (b) 12.9853 at default threads (exact reproduction of 169(c)
  local); 12.9701 under OMP_NUM_THREADS=3 (see deviation (b)).
  1,183,952 params; buckets [2.5708, 2.4792, 2.6298, 2.5708], diff
  6e-06; vecgate_l2 [0.9604, 0.9848], rank 2.6854, chunk 4.5436.
- (c) 13.1100 under OMP=3 (13.1028 default threads); 1,183,952;
  1.308 s/step = 2.11× vs (a); mean_w 1.0; buckets [2.5926, 2.4714,
  2.6451, 2.5844], diff 3e-06; vecgate_l2 [0.9751, 0.9882], rank
  2.697, chunk 4.1235. Trails (b) by 0.14 at smoke scale — wiring
  check only.
- (d) 13.2365 under OMP=3 (13.2134 default threads); 1,183,952;
  1.565 s/step = 2.52× vs (a); mean_w 1.0, rev True; buckets [2.5843,
  2.5222, 2.6514, 2.574], diff 5e-06; vecgate_l2 [0.9645, 0.9891],
  rank 2.7885, chunk 3.9858. Trails (b) by 0.27 — direction right at
  smoke scale, wiring only.
- All inside the 3.0× bound.

### Regression

- `probe_169_grad.py` re-run after the trainer edit
  (`logs/probe-169-regression-176.log`): PROBE PASS, 0 PROBE FAIL,
  numbers identical to the 169 impl's — (b) 11.373→6.504, (c)
  11.392→6.609, (d) 11.167→6.484; params identical. The edit is a
  no-op for the pre-176 paths.

### Screen script verification (local, no dispatch)

- Smoke assert blocks run verbatim against the local JSONs (fixture
  /tmp/fixture176): (b) assert passes (diff −0.0152 within ±0.20),
  (c)/(d) asserts pass (recorded, mean_w 1.0, cost 2.11×/2.52×),
  param-match delta +0, param-delta +0%.
- Summary heredoc extracted and run against fixture JSONs (172 legs
  renamed, val_perplexity set to 176-plausible values, buckets kept):
  rc=0, instrument check passes, anchors pass, all bucket lines print.

### Deviations

- (a) Probe aggregation: the spec's ≥20% bar is asserted on the
  parameter-gradient decomposition — energy share +50.4% and
  ||g_late||/||grad(CE)|| +22.1% — while the plain per-position
  logits-grad-norm share rises only +17.2%, capped at ~17.2% by the
  λ=1 weight vector itself at init (late mean weight 1.1727).
  Σ||g_t|| is not a decomposition of any gradient norm (norms
  decompose in quadrature — Σ||g_t||² is), so the probe asserts the
  param-gradient decomposition and prints the plain reading in full.
  The redistribution itself is unambiguous: direction correct on
  every measure, in every regime (init seq-64/seq-256, trained 5
  steps), and (d) reverses on every measure. Driver to adjudicate
  whether the asserted aggregation satisfies the spec's bar — flagged
  here, not hidden.
  **Driver adjudication (Dec 6 ~03:30 EST): ACCEPTED as a correction,
  not a problem (170(a) precedent).** The spec's ≥20% bar is satisfied
  on the parameter-gradient decomposition — ||g_late||/||grad(CE)||
  +22.1%, energy share +50.4% — which is the gradient that trains
  the model; the plain logits reading (+17.2%) sits at its theoretical
  cap for λ=1 at init (late mean weight 1.1727), so the spec's bar on
  that reading is unachievable by construction, a spec drafting gap,
  not an impl failure. The redistribution is shown on every measure
  with the (d) sign control reversing on every measure. Screen
  proceeds.
- (b) Thread-count smoke sensitivity: the (b) smoke is 12.9853 at
  default threads (exact reproduction of 169(c)) but 12.9701 under
  OMP_NUM_THREADS=3 — CPU reduction order, −0.0152, inside the ±0.20
  smoke window. (c)/(d) move ~0.02 the same way (13.1028/13.2134
  default vs 13.1100/13.2365 OMP=3). The script asserts (b) within
  ±0.20 so both pass; the cited local values are the default-thread
  ones, the OMP=3 values are the better predictor of the instance
  (the script sets OMP=3).
- (c) 5-step losses: (c) 11.392→6.430 beats (b) 6.609 and (d) 6.848
  loses — direction right at 5 steps, but 5-step observations only
  (163 precedent: not adjudicable).
- (d) Step-cost ratios are the measure, not absolute s/step: this VM's
  absolute values are contention-inflated. Ratios vs the (a) control
  smoke: (b) 2.15×, (c) 2.11×, (d) 2.52× under OMP=3 (the screen's
  setting); (c) 1.82×, (d) 1.72× at default threads. All inside the
  3.0× bound. The (c) ratio sits below the spec's ~2.5× expectation
  (169(c)'s ~2.5× on the instance); the screen re-checks the bound on
  the instance.
- (e) `leak-check.py` takes the two new flags (focal-gamma precedent)
  so the gate runs with the screen's exact flag set; the loss weights
  don't touch the model, so the gate's model path is unchanged — the
  flags are accepted and recorded in the gate's config printout. The
  launch spec's `sync_files` must ALSO include `scripts/leak-check.py`
  (changed file), in addition to the spec's `screen-protocol.sh`,
  `train_hnet_charlm.py`, `probe_176_grad.py`.
- (f) The screen script's bucket-movement threshold is read in NATS
  per the spec's explicit "≥ 0.03 nats" (unlike 172's ppl-scale
  thresholds by driver adjudication); ppl movements print alongside
  as supporting evidence only.
- (g) The trainer validates two new refusals the spec doesn't name
  (negative lambda; LongCE + position weights) — the probe covers
  both.
- (h) The probe measures the gradient redistribution at seq-64 only
  (the probe build); the seq-256 reading is the screen's bucket
  profile, not a probe assertion. Weight-vector mean-normalisation is
  asserted at both T=64 and T=256.

### Screen readiness

- Ready for the driver to dispatch: probe PASS, leak gates PASS on
  all arms with failing leaky controls, smokes reproduce (ctrl/a
  exact, (b) exact at default threads), (c)/(d) wiring confirmed
  (mean_w 1.0, params +0, cost inside bound), script verified
  (`bash -n` clean, assert blocks + summary heredoc fixture-tested).
  The screen was NOT launched — the driver dispatches it.
- Note for the driver: the launch spec's `sync_files` must include
  `screen-protocol.sh`, `train_hnet_charlm.py`, `probe_176_grad.py`,
  AND `scripts/leak-check.py` (deviation (e)).

## NOT included (with reasons)

- Difficulty / focal reweighting (136) — closed in both directions; this
  candidate reweights a different variable (position) with a different
  trade arithmetic and a sign-control arm. Do not merge the two.
- Aux heads / multi-horizon loss (134) — gradient dilution; this
  candidate has no second loss.
- Longer training / more steps as the lever — 173 closed the length
  direction (gaps shrink); this candidate changes *which* gradient the
  model gets per step, not how many steps it gets.
- A λ sweep — λ=1 only, plus the reversed arm. A sweep would confound
  the sign test; if (c) shows the signature, λ is a follow-up, not part
  of this screen.

## Status

- Queued theory-first. Dispatch after Q-screen-171-paired closes (the
  instance is busy until then; the driver works the queue top-down).
- Cost if run: ~$1.40–1.90, ~2.0–2.3h, 21 files. Budget check at dispatch:
  spent ~$52.23, projected total ~$54.13 — well under the $200 cap.

## Result (fill in only after running it)
