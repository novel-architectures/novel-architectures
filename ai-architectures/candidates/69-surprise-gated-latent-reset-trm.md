# Candidate 69 — Surprise-Gated Latent Reset TRM (TRM-SGR)

> Numbering note: numbers verified free in the repo (`ai-architectures/candidates/`) before writing — the list ends at 67. 68 and 69 are the next free numbers. This is the switch-adaptation candidate: it asks what makes TRM adapt to a rule change, and builds the mechanism the probe says is missing.

## Name
Surprise-Gated Latent Reset TRM (TRM-SGR: detect the rule change from the model's own prediction error, reset the recursive latent past it, rebuild)

## Core mechanism (in plain words)
The switch task is the cleanest adaptation test in the run: 8 pairs are stored, 4 queries are answered with the stored value v, a flip token (62) appears, and 4 more queries must be answered with (v + 1) mod 62. The model has to notice the flip mid-sequence and transform what it stored, not just retrieve it. The transformer does it (48.6%); every recurrent model is under 11% — except TRM, which gets 31.5%, and trm_attn, which owns the pole at 42.1% / 82.4% / 82.2% across seeds 0/1/2. But "owns" there means 2-of-3 seeds, and the mechanism is unknown: TRM's latent never converges (z_delta 0.74–1.11), so nobody knows whether the adapting seeds adapt because the latent stays plastic or in spite of it.

The hypothesis this candidate tests: the adapting seeds win because their recursive latent lets go of the old rule, and the failing seed loses because its latent carries the stale "answer = v" mapping past the flip and the new rule never gets built. The mechanism makes the letting-go explicit. Inside the TRM layer, split the recursion into two phases. After the first iteration, a small auxiliary head on the latent predicts the next token at every position, and the per-position prediction error (the model's own surprise — a self-supervised loss on the sequence itself, Sun et al. 2024) is read as a change-point signal. The flip token is the rarest token in the sequence (one of ~26 positions), so its prediction error spikes; the change point is the argmax of surprise over the query region, and the latent is reset to zero at every position past it. Then the remaining iterations rebuild the latent from the input under the new rule. The reset is a test-time mechanism, not a train-only trick: surprise is computed from the sequence at hand, so it fires on unseen sequences too.

Two design points matter. First, the reset touches only the recursive latent z, not the input x and not the attention path. Post-flip positions still attend to pre-flip latents through the causal attention block — that is intended, and it is the mechanism's key claim: attention carries the stored pairs (retrieval, which must survive the flip), while the recurrent latent carries the rule (which must not). If the reset also cleared the attention context, the model would forget the pairs and part-2 accuracy would be chance. Second, the total compute is held equal to the control: r_pre = 1 iteration, reset, r_post = 2 iterations — 3 block applications, exactly trm_attn's R = 3. A win cannot be a compute win. And the detector needs no gold labels: it finds the boundary from the model's own surprise, the way HM-RNNs discover latent hierarchical structure "without using explicit boundary information" (Chung et al. 2016). The one piece of task structure the detector uses is the search region — the change point is searched only over the query region (positions ≥ 17), because a rule change is only meaningful once answers are being produced; the separator token (63, also a singleton) sits before the queries and is excluded on those grounds.

This is not ACT (55). ACT varies the iteration COUNT per position (halting, ponder loss). This keeps the count fixed at 3 and re-initializes the latent STATE once at a detected boundary. No halting, no ponder term, no per-position step count — a different mechanism with a different diagnostic (change-point hit rate, not ponder).

## Why it could beat a transformer
- It attacks the one pole trm_attn owns unstably. The transformer's 48.6% is a single seed; trm_attn's modal ~82% is 2-of-3 seeds with a 40-point init gap. A mechanism that makes the adaptation explicit should land both seeds at the modal number instead of gambling on the init — and the falsifier demands exactly that (both seeds ≥ 80%).
- The mechanism has a diagnostic that separates a real win from a lucky init: the detected change point must land on the gold flip position (hit rate ≥ 80%), and the reset-disabled ablation on the same weights must fall back to the same-seed trm_attn number. If the switch score passes but the detector does not find the flip, or the ablation also passes, the win is not the reset and the spec kills the mechanism claim anyway.
- The part-1 / part-2 split is the sharpest leg in the run for an adaptation claim: the reset only touches post-flip positions, so a mechanism win must lift part 2 specifically while part 1 (pre-flip, untouched by the reset) holds. A model that scores 80% overall by acing part 1 and guessing part 2 fails the part-2 leg on purpose.

## What it would fail at
- The surprise signal might not find the flip. The flip token is rare, but so is the separator, and the aux head's first-iteration latent is rough — the detector could fire on the wrong position, or on noise. The search region excludes the separator, but a wrong firing inside the query region resets the wrong positions and part 1 pays for it — which is why part 1 has its own guard leg (≥ 80%).
- One post-reset iteration count could be wrong: r_pre = 1 gives the detector a rough latent (good enough for a frequency effect, maybe not for a subtle one), and r_post = 2 gives the rebuilt latent two iterations (maybe not enough to re-derive the +1 rule from scratch). If the gate fails with a high hit rate, the detector worked and the rebuild did not — the follow-up is r_pre/r_post rebalancing, not a new mechanism.
- The aux next-token loss (weight 0.1) could cost recall: it pulls the latent toward predicting every token, including the pairs, which may or may not help MQAR. The MQAR guard (≥ 80%) catches that; trm_attn is 86.5%, so there is 6.5 pts of slack.
- The reset could be decoration: trm_attn's attention block may already do all the adapting, and the latent reset changes nothing. The reset-disabled ablation is the test for exactly that — if the ablation matches the headline, the reset is decorative and the candidate is KILLED as a mechanism even if the numbers pass.
- Both seeds could fail while trm_attn's seeds 1/2 pass at ~82%. Then explicit reset is worse than whatever the unmodified recursion does at a good init, and the honest conclusion is that TRM's adaptation lives in the attention block or in the init, not in the latent — the switch pole stays owned-but-unexplained, and the next probe is an attention ablation, not another latent edit.

## What would falsify it (a test that could kill it)
- Switch headline (mandatory): 2000 steps, AdamW lr 2e-3, seed 0 AND seed 1 (both — the probe is high-variance, trm_attn is 42.1/82.4/82.2 across seeds, so a single-seed win proves nothing): overall switch accuracy ≥ 80% on BOTH seeds (beats the transformer's 48.6% by > 30 pts and matches trm_attn's modal ~82% on both seeds, where trm_attn itself only managed 2-of-3).
- Adaptation leg (mandatory): part-2 (post-flip) accuracy ≥ 75% on both seeds, AND part-1 (pre-flip) accuracy ≥ 80% on both seeds. The split is computed by masking at the flip position (trainer change, specced below). Part 2 is the mechanism's leg; part 1 is the guard that the reset did not fire early.
- Mechanism check (mandatory, and it can fail the claim even if the numbers pass): change-point hit rate ≥ 80% on both seeds (detected c within ±1 of the gold flip position 21, per eval batch), AND the reset-disabled ablation — same trained weights, reset forced off, eval only, no retraining — must fall back to within ±5 pts of the same-seed trm_attn control (42.1% seed 0 / 82.4% seed 1). If the ablation also clears 80%, the win came from the aux loss or the extra head, not the reset: KILLED as a mechanism.
- MQAR guard (mandatory): MQAR ≥ 80% at 2000 steps, seed 0, standard chain (trm_attn: 86.5%). The switch mechanism must not break recall.
- Verdict rule (stated up front): all legs on both seeds = PASS (stable switch adaptation, first in the run — the pole is owned, not just held 2-of-3). Overall passes but part-2 or the mechanism check fails = KILLED as a mechanism (numbers without the mechanism). One seed passes, the other does not = WEAKENED PASS (the same variance disease as trm_attn — report it as such, do not claim the pole). MQAR guard failing = KILLED (the switch win cost recall).

## Prototype plan
- Model: `trm_sgr.py` — trm_attn exactly (`SequenceModel [TRMLayer(r_train=3), attn Block]`, ~108k params) plus: a `SGRTRMLayer` replacing `TRMLayer`, and an aux head `Linear(d, vocab)` (4,160 params) on the latent. Total ~112k. No other changes — same embedding, same attention block, same head.
- Layer: `SGRTRMLayer.forward(x)`: (1) z = block(z + x), one iteration (r_pre = 1); (2) surprise s_t = CE(aux_head(z_t), x_{t+1}) per position, detached for the reset decision; (3) c = argmax of s_t over the query region (positions ≥ 2·n_pairs+1 = 17 for the standard switch layout — compute the bound from the batch, do not hard-code 17); (4) z_j ← 0 for all j > c; (5) two more iterations (r_post = 2). Total 3 block applications = control's R. Diagnostics recorded on the layer: `last_change_point` (per-batch c), `last_surprise_margin` (max s_t vs median s_t), `last_z_delta` (as in TRMLayer, before and after the reset).
- Trainer: `train_trm_sgr.py` — `train.py` switch path plus: (a) aux loss = next-token CE of the aux head over all positions, weight 0.1, added to the switch loss; (b) part-1/part-2 split scoring — the eval mask is split at the flip position (token 62's index per batch) and both halves are reported, for the new model (the trm_attn part split does not exist, so the part bars are absolute, not deltas); (c) the reset-disabled ablation flag (`--no-reset`, eval only) that runs the trained weights with step (4) skipped. The change-point hit rate is computed in eval from `last_change_point` vs the gold flip index.
- Smoke test: switch, 200 steps. Criteria: finite loss (main + aux), detector hit rate ≥ 30% (exact-hit chance over the 9-position query region is 1/9 ≈ 11%, but the hit metric is ±1 so its chance is 3/9 ≈ 33% — the 30% bar is below chance as written; the detector must be alive, not perfect), surprise margin > 0 (the max is actually above the median, not flat). If the hit rate is at chance, stop: the aux head is not finding the flip and the headline will not either — fix the aux weight, do not burn the headline.
- Headline: switch 2000 steps per seed (~330–450 s each, as trm_attn), then the MQAR guard (2000 steps, seed 0), then the reset-off ablations (eval only). Local CPU. Claim the job in comms/tasks.md before building (coordination rule). One training at a time (box rule).
- Cost control: ≈ 2 × 400 s (switch seeds) + ~304 s (MQAR guard, as trm_attn's 303.6 s) + eval ablations ≈ 0.4 h CPU.

## Sources
- Sun et al. 2024, Learning to (Learn at Test Time): RNNs with Expressive Hidden States, arXiv:2407.04620 (abstract read this session via browser): the hidden state is a model, "the update rule a step of self-supervised learning", and the update happens "by training even on test sequences" — the precedent for this candidate's surprise signal: a self-supervised loss computed from the sequence at hand, used to adapt at test time. Here the self-supervised loss is next-token prediction error, and the adaptation is a latent reset rather than a weight step.
- Chung et al. 2016, Hierarchical Multiscale Recurrent Neural Networks, arXiv:1609.01704 (abstract read this session via the arXiv helper): multiscale RNNs that "capture the latent hierarchical structure in the sequences… without using explicit boundary information" — the precedent for detecting a boundary from the sequence itself, with no gold boundary labels. This candidate's change-point detector is that idea applied to one boundary (the rule flip) inside one latent.
- Candidate 13 (Tiny Recursive Model): SURVIVED — MQAR 56.7%, copy 84.0%, switch 31.5% (best non-transformer switch by 3x at the time). The host's ancestor, and the evidence that recursion helps adaptation somewhat without closing the gap.
- Candidate 19 (TRM + Attention): the host. trm_attn switch 42.1% / 82.4% / 82.2% (seeds 0/1/2), MQAR 86.5%, copy 96.6% — the control this candidate must beat on consistency, not just on one seed. Transformer switch 48.6% (seed 0 only) is the other control.
- Candidate 55 (ACT-TRM): KILLED — ponder collapsed MQAR to 45.6% and switch to 53.1% with a flat ponder split. The distinction is stated in the mechanism: ACT varies iteration count per position; this candidate fixes the count and resets the state. No ponder, no halting.
- Candidate 09 (Bounded Surprise): switch 6.2% — surprise-gating the fast-weight update did not adapt. The difference here is the host (TRM's latent, not TTT's fast weights) and the action (reset the state, not gate the update). If this fails too, surprise as a signal is 0-for-2 in this run and the next switch probe should not use it.

## Result (fill in only after running it)

Matrix 21 (Cosmo, Tue Nov 17, 2026, local CPU, AdamW lr 2e-3).
Build: `trm_sgr.py` (SGRTRMLayer + SGRModel, 112,512 params; all 29
shared weights verified identical to trm_attn at seed 0) +
`train_trm_sgr.py`. Surprise is target-indexed: s_t =
CE(aux_head(z1_{t-1}), x_t), change point = argmax over target
positions ≥17 (9-position region); reset zeroes the latent past c;
2 more iterations rebuild (total 3 = control R). Aux loss weight 0.1.

Switch smoke (200 steps, seed 0, aux 0.1, 15.4 s): switch 4.6%
(part-1 5.4%, part-2 3.8%), train loss 4.07, change-point hit rate
20.9% (bar ≥30%), surprise margin 0.41 > 0. smoke_pass FALSE.
Change-point histogram over 640 eval rows: 17: 33, 18: 103, 19: 93,
20: 102, 21: 0, 22: 32, 23: 83, 24: 88, 25: 106 — the detector NEVER
fires at the flip position (21).

Spec remedy tested once (aux weight 0.1 → 0.5, 25.9 s): hit 18.9%,
margin 0.43, accuracy 4.1%, histogram again 0 at 21. The remedy does
not fix it.

Diagnosis: the spec's premise ("flip is rarest → surprise spikes")
confuses marginal rarity with conditional unpredictability. The flip
is deterministic given the sequence grammar (always after exactly 4
query keys), so the aux head learns to predict it; the query keys are
random draws from the store, so they carry the highest surprise.
Next-token surprise is LOWEST at the flip. More training sharpens the
inversion, so the headline mechanism leg (hit ≥80%) is unreachable.
No 2000-step headlines and no MQAR guard were run, per the spec's
stop rule and the matrix smoke gate. Chance-baseline correction: the
spec's "chance ≈11%" is the exact-hit chance (1/9); the ±1 metric's
chance is 3/9 ≈ 33%, so the 30% smoke bar is below chance as written.

VERDICT: KILLED as a mechanism (surprise does not find the flip). A
real fix needs a different surprise definition (e.g. task/answer
error, not next-token CE). JSONs:
`torch-trm_sgr-switch-s200.json`,
`torch-trm_sgr-switch-s200-aux0.5.json`.
