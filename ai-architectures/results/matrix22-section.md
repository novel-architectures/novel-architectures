# Matrix 22 — the last training matrix (67 headline re-run, 70, 71)

Owner: Cosmo. Claimed 2026-11-17 ~16:20 EST (commit 6713c7e). All local CPU, seed 0 (+ seed 1 where the falsifier demands it), AdamW lr 2e-3, one training at a time, smokes first. Order 67 headline → 70 → 71, per survey/landscape-phase16.md. The Kaggle GPU track (WikiText-2 d=128 LM probe, 68-joint d=128 scale-up) and phase-17 research (72+ candidates for matrix 23) ran in parallel and were not touched; the coordinator merges everything.

## Run table

| Run | Steps | Seed | Time | Headline numbers |
|---|---|---|---|---|
| 67 headline (residual on, tp64, lam 0.0) | 2000 | 0 | 4891.2 s | MQAR 88.85%, sweep 92.4/88.9/83.6/73.3/63.9/36.1% at 4/8/16/32/64/128, hit 96.0/72.4/64.8% at 8/64/128, gap128 28.7, margin128 +0.224 |
| 70 forced-trigger check (θ=0.0) | 200 | 0 | 71.2 s | episode fired at step 0, probe act 1.061 → 0.499; forced_trigger_check True |
| 70 gate smoke | 200 | 0 | 68.9 s | rcopy 75.26%, pop 19.78%, depth 5.5, entropy 1.038 → 0.318 |
| 70 gate | 2000 | 0 | 655.5 s | rcopy 99.99%, pop 3.86%, depth 26.92; probe 0.164 → 0.736; 2 episodes |
| 70 gate | 2000 | 1 | 642.0 s | rcopy 99.41%, pop 21.9%, depth 3.86; probe@2000 0.282; 0 episodes |
| 70 joint | 2000 | 1 | 3040.6 s | rcopy 93.18%, MQAR 89.04%, parity 100% at 16/32/64, sweep 61.5% at 64; 1 episode |
| 71 detector probe (probe-only) | 2000 | 1 | 161.3 s | switch 82.42% reset-off; changepoint hit rate 51.88% |

## 67 — Residual Value-Refinement Read: KILLED

Headline (2000 steps, tp64, lam 0.0, seed 0, residual on; `torch-load67-mqar-lam0.0-tp64.json`): MQAR **88.85%** (bar ≥90.27% — FAIL), sweep **63.89%** at 64 (bar ≥61.4% — PASS), 8-pair guard **88.85%** (bar ≥90% — FAIL), accuracy128 **36.13%** (bar ≥39.6% — FAIL), gap128 **28.69 pts** (bar ≤24.1 — FAIL), hit128 **64.82%** vs the control's 63.7% (within ±2 — PASS). Both gradient-flow checks pass: stem hit8 96.37%, refine_mag_ratio 0.67 (BRANCH-ACTIVE, not ignored). Final train loss 0.820, eval loss 0.266.

Four of six headline halves fail, so the verdict is KILLED on the falsifier as written. The refinement is live and does buy conversion — refine-minus-hop1 is +5.26 pts at 64 pairs and +3.05 at 128 — but the headline still lands *below* the control on MQAR (88.85% vs 90.27%) and the guard sags to 88.85%: the residual helps the read at high load and dilutes the stem slightly at low load. The +5-at-128 bar needed 39.6%; it got 36.13%, and the gap narrowed only 0.4 pts (28.69 vs the control's 29.1). The branch converts, just not enough, and it costs the guard.

Run history: the first attempt on Cosmo's box ran ~59 min and died in a runtime restart (no JSON, log empty) — the torch-import freeze Cosmortis saw twice did NOT reproduce; the process computed normally until the restart killed it. The relaunch ran clean to completion in 4891.2 s. Port artifact, recorded not hidden: `train_load67.py --prefix` defaults to `load64` (copied from the 64 trainer), so the headline file was first written as `torch-load64-mqar-lam0.0-tp64.json` and renamed to the load67 name; the JSON's `"model"` field still reads `load64`. It collided with nothing (the matrix-19 control is the `-refoff` file).

## 70 — Drift-Triggered Re-Supervision Stack: WEAKENED PASS

Forced-trigger build check (200 steps, θ=0.0, probe-start 0; `torch-comp70-gate-rcopy-s200-forced.json`): **PASS** — an episode fired by construction at step 0 (probe act 1.061) and probe act loss dropped to 0.499 after it. Reproduced exactly on a re-run at write-up. Gate smoke (200 steps; `torch-comp70-gate-rcopy-s200.json`): reproduces 68's smoke **exactly** — rcopy 75.26%, pop 19.78%, depth 5.5, entropy 1.0375 → 0.3179, loss 0.158 — and `smoke_pass` is False on the same entropy leg as 68's own smoke (ent200 0.318 < 0.5). Same call as matrix 21: the spec's stop condition is an entropy collapse to ~0.01, and 0.318 is not a collapse, so the gate ran.

Gate seed 0 (`torch-comp70-gate-rcopy.json`, 655.5 s): **FAIL**. rcopy 99.99% (the task is solved), pop **3.86%** (bar ≥10%), depth 26.92. Entropy@600 0.875 passes, but the gold split fails on the discriminating leg: input push 91.2% / mid noop 95.9% / **output pop 7.8%** (bar ≥40%). Drift diagnostic fails: probe act loss at 2000 is **0.736** (bar ≤0.30). The probe trajectory is the verdict in miniature — 0.164 → 0.163 → 0.182 → 0.234 → 0.319 → 0.367 → 0.470 → 0.660 → 0.736 — and the two episodes (fired at 1600 on 0.319 and at 1800 on 0.470) did not reverse it: the probe *rose* through both of them. Layer 0 is the failing layer (pop 3.9%, depth 26.92); layer 1 pops fine (23.4%, depth 1.08). Same shape as 68's seed-0 failure, trigger or no trigger.

Gate seed 1 (`torch-comp70-gate-rcopy-seed1.json`, 642.0 s): **clean PASS**. rcopy 99.41%, pop 21.9%, depth 3.86; entropy@600 0.843; gold split 68.3 / 91.2 / 62.6; drift diagnostic passes (probe@2000 0.282 ≤ 0.30); **0 episodes fired** — the healthy seed's probe hovered 0.21–0.28 and never crossed θ. Every number is identical to 68's seed-1 gate, as it should be: with the trigger never firing, training is 68's training. Checkpoint saved locally (`checkpoints/comp70-gate-seed1.pt`, not synced).

Joint seed 1 (`torch-comp70-joint-seed1.json`, 3040.6 s): **passes every leg of 59's falsifier**. rcopy 93.18%, MQAR 89.04%, parity 100% at 16/32/64, MQAR sweep 61.5% at 64, all three double dissociations clean (read-zero → MQAR 2.0% only; stack-zero → rcopy 6.3% only; register-frozen → parity 48.6% only), and the gold split survived joint training at 93.0 / 98.4 / 92.2 — a stronger output pop than 68's joint (81.9%). One episode fired, at step 1900 on a probe of 0.325, covering the last 100 steps; the final probe fell to **0.134**. (68's joint for comparison: rcopy 99.3%, MQAR 89.2%, parity 100%, sweep 61.5% at 64 — 70's joint is a touch lower on rcopy, same everywhere else, better on the gold split.)

Verdict: **WEAKENED PASS** — one seed passes the gate and the joint passes from it; init-dependence persists, same as 68. The mechanism claim splits cleanly down the middle: the trigger fixes *shallow* drift (the joint's 0.325 → 0.134 after one episode) but not a *settled wrong basin* (seed 0's probe rose through two full-supervision episodes while the controller sat at depth 26.9, popping 3.9%). Drift at this scale is structural once the controller has committed, and a schedule — even a closed-loop one — does not un-commit it. Named follow-ups stand: the constant small anchor, then Professor Forcing.

## 71 — Answer-Disagreement-Gated Latent Reset TRM: KILLED at the probe

Detector probe (2000 steps, switch, seed 1, probe-only; `torch-trm_adr-switch-seed1-probe.json`, 161.3 s): changepoint hit rate **51.88%** (bar ≥80% — FAIL). `probe_pass` False. Per the spec, no reset variant was built and no switch headline was run.

The probe's own numbers say exactly why. The disagreement signal *exists* as a region detector but not as a point detector: mean D is 0.124–0.140 at the four pre-flip query positions and 0.543–0.554 at the four post-flip ones — a clean 4× step at the flip — but it is flat across the post-flip positions (0.543 / 0.554 / 0.547 / 0.548 at 22/23/24/25), so the argmax is a coin flip among them. Histogram over 640 eval rows: 22:159, 23:173, 24:156, 25:146, with 6 rows pre-flip. Mean D at the gold position 0.543 vs 0.312 elsewhere, margin 0.394. Answer entropy tells the same story: ~0.61–0.68 pre-flip, ~2.04–2.07 at every post-flip position — the model is uncertain about *all* post-flip answers, not just the first. The shallow pass disagrees with the deep pass everywhere after the flip, because the flip changes the answer rule for the whole post-flip block, not for one position. 51.88% is exactly the plateau arithmetic: ~99% of detections land on the four post-flip positions, two of which (22, 23) are within ±1 of the gold 22.

Two corroborating numbers. First, the probe-only training is exactly trm_attn, as designed: the reset-off ablation scores **82.42%**, matching trm_attn seed 1's 82.4% (shared weights verified equal at the same seed; probe-only logits verified equal to the control's). Second, applying the detected reset to those same weights *hurts*: the reset-on eval scores 75.92% (part 1 83.12%, part 2 68.71%) against 82.42% reset-off — the reset as detected costs 6.5 pts. A detector that fires at a random post-flip position does not rebuild the rule; it scrambles the latent mid-block.

## Notes for the merge

- 67's headline JSON is `torch-load67-mqar-lam0.0-tp64.json` (renamed from the trainer's `load64` default prefix; content untouched, `"model"` field still reads `load64`).
- 70's files: `torch-comp70-gate-rcopy-s200.json` (smoke), `torch-comp70-gate-rcopy-s200-forced.json` (forced-trigger check), `torch-comp70-gate-rcopy.json` (seed 0), `torch-comp70-gate-rcopy-seed1.json` (seed 1), `torch-comp70-joint-seed1.json`.
- 71's file: `torch-trm_adr-switch-seed1-probe.json`. No switch headlines, no MQAR guard — the probe killed it first, per the spec.
- New code: `comp70.py`, `train_comp70.py`, `train_comp70_joint.py`, `trm_adr.py`, `train_trm_adr.py`. `load67.py` / `train_load67.py` were already in the repo (Cosmortis); Cosmo's box was missing them and they were copied in verbatim from the repo before the headline.
- Verdicts: 67 KILLED, 70 WEAKENED PASS, 71 KILLED at the probe.
