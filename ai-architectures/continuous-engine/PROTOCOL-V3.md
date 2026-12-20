# Protocol v3 — longer screens (Thomas approved Dec 14, 2026 ~21:46 EST)

## Why
Protocol v2 (seq64 800 steps / seq256 200 steps, batch 8, ~409,600 chars/leg)
rewards early-training speed. Four/five Dec 14 proofs collapsed:
219 screen gap +0.7508 -> proof +0.058; 226 +0.6514 -> +0.018;
230 +0.3059 -> +0.064; 243 +1.0778 -> +0.041; 248 +0.5249 -> +0.035.
Proof gains are real but small (~0.03-0.06), shuffled controls tie.
v2 PASS no longer predicts proof PASS. Do not queue GPU proofs off v2 alone.

## v3 screen shape
- seq256 ONLY for the decisive leg (seq64 dropped: it was the early-speed
  leg and half the compute; keep seq64 only as a 30-step smoke).
- 600 steps seq256 batch 8 (3x v2 seq256 tokens: 1,228,800 chars/leg),
  2 seeds, arms b/c/d (+a/e anchors once, see efficiencies).
- LR schedule stretched to the full 600-step horizon (cosine to ~10% peak),
  warmup 20. Peak lr = candidate spec lr unless stability review says lower.
  This is the point: judge the gap AFTER the fast-start phase, near where
  proof (1500 steps d256) lives, not at step 200.
- Checkpoint evals at steps 200 / 400 / 600 recorded per arm (val ppl).
  Decisive gap = (c)-(b) at step 600. Also record gap trajectory:
  a gap that shrinks 200->600 is an early-speed trick even if still >0.2.
- PASS (proof-eligible): step-600 gap > 0.2 AND gap at 600 >= 0.7 x gap
  at 200 (not collapsing) AND (b) beats in-screen (e) anchor mean - 0.5
  recomputed at 600 steps (bars must be re-measured under v3, v2 bars
  5.7737/6.4980 do NOT carry over).
- Near-miss: gap > 0.2 but collapsing, or gap 0.1-0.2 stable: located
  finding, no proof, design follow-up only.
- KILLED: gap <= 0.1 at 600, or (d) shuffled/control ties (b) within 0.02.
- Leak gate, grad probe, identical params/init, pre-leg record, stability
  review (Dec 11 rule) unchanged from v2. Fairness rules unchanged.

## Calibration (cheap, do first overnight)
Re-run known proof outcomes under v3 shape on CPU to check v3 would have
rejected them: 243 sine vs tanh and 248 sinetable vs alloc, seq256 600
steps, 1 seed each arm is enough for calibration. Expected: gaps shrink
toward proof values (+0.04/+0.035). If v3 gaps stay >0.2, v3 is still too
short — escalate to 1200 steps before trusting any PASS. Calibration runs
reuse existing impls; no new candidate numbers.

## Efficiencies
- Anchors (a) flat and (e) H-Net: run ONCE under v3 (600 steps, 2 seeds),
  cache in results/v3-anchors.json, reuse for every candidate until trunk
  or data changes. v2 reran anchors every candidate (~40% of legs).
- Arms b/c/d in parallel processes on the 16-vCPU CPU instance
  (OMP threads split, e.g. 5 threads/arm), seeds sequential per arm.
  Target wall time ~45-60 min/candidate at ~$0.68/hr (~$0.50-0.70).
- Result naming: cpu-screen-<n>-v3-<arm>-seq256-seed<s>.json plus
  checkpoint gaps in each JSON; collision check before collect.
- Instance: start once, run queue back-to-back overnight, ps-check for
  other jobs before start and before stop, stop after queue drains or
  budget guard trips. Never leave idle. EIP [redacted-ip] only.
- Budget: cumulative ~$119.9/$200 Dec 14 21:46 EST. Overnight v3 queue
  cap $10 unless Thomas raises it; hard cap $200 total never exceeded.
  Log cumulative after every candidate in STATE/DRIVER-LOG/METRICS.

## Queue order overnight Dec 14-15
1. v3 anchors (a/e) + calibration 243/248 (validates protocol itself).
2. 250 sine+separable under v3 (first real v3 candidate; v2 dispatch
   claim at 21:43 had no agent running it — superseded by v3).
3. 251 large-kernel depthwise, 252 deformable lag, under v3.
4. Q-proof-244: HOLD. 244 was a v2 near-miss; re-screen 244 under v3
   before any GPU proof spend.
Designs 253+ must state expected step-600 behaviour, not just screen gap.

## 1200-step calibration FAILED too (Dec 14, 2026 ~22:40 EST)
Thomas authorized escalation ~22:20 EST. Pre-leg:
logs/v3-1200-calib-preleg.md. Anchors 1200 steps: (a) flat mean
11.6409, (e) H-Net mean 4.5412, bar1200 4.0412
(results/v3-anchors-1200.json). Calibration gaps (c)-(b):
243 @200 +0.3952 @400 +0.2407 @600 +0.2386 @900 +0.2346
@1200 +0.2255 (proof +0.041); 248 @200 +0.2146 @400 +0.1655
@600 +0.2017 @900 +0.1952 @1200 +0.1867 (proof +0.035).
Pre-registered PASS needed both <0.2 or both <0.5x gap@600 and
falling: FAILED (243 >0.2; neither halved). Queue stopped per
rule: 250/251/252 v3-1200 NOT run — their gaps would be
uninterpretable against dead-calibration gaps of 0.19-0.23.
Q-proof-244 HOLD stands. Cost ~$0.25, cumulative ~$120.6/$200.

## Why more CPU steps won't fix it / next shape (recommendation)
- Gap decay has plateaued: doubling 600->1200 steps moved gaps
  only -0.013 (243) / -0.015 (248). Batch16x1200 (4.9M chars)
  extrapolates to ~0.21/0.17 — still 4-5x proof gaps. CPU
  step escalation is a dead end; do not run 2400-step screens.
- Slope judging does not discriminate: gap1200/gap200 = 0.57
  (243) vs 0.87 (248), yet proof gaps are +0.041 vs +0.035.
  Slope would rank the deader candidate better.
- The collapse happens between 2.46M and 12.3M chars and/or
  d168->d256 width + batch32; not isolable cheaply on CPU.
- NEXT SHAPE (needs Thomas/driver go): proof-scale screen.
  Keep v2 CPU screen only as a negative filter (kill gap<=0.1
  or shuffled-tie). Survivors go straight to the decisive leg
  at proof token budget on free Kaggle GPU (d256 batch32 1500
  seq256, lr probe first, arms b/c/d). Recalibrated PASS:
  decisive gap >0.1 at proof scale (~2x best dead proof gap,
  230's +0.064) AND d does not tie b; the plain-0.5 H-Net bar
  becomes a separate scale-up criterion, not screen PASS.
  One proof per design family: sine family is proof-dead
  (243/248), so 250 sine+separable proof is deprioritized;
  251 large-kernel and 252 deformable are new families and
  are the proof-eligible queue, in that order.
