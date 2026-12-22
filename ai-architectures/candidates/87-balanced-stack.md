# Candidate 87 — Balanced Stack (depth budget + push cost, teach the stack to pop on text)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 84. This is the direct follow-up
> to the second 81 WikiText-2 finding (Nov 19, 2026): on text the
> stack barely pops (push ~53%/45%, pop ~0.1%, mean depth 68/57) —
> it behaves like a growing memory, not a balanced stack.

## Name
Balanced Stack (a depth budget above rcopy's needs plus a small
per-push cost, so the controller must earn its pushes and learn to
pop on text)

## Core mechanism (in plain words)
On rcopy the stack is balanced by construction: the gold schedule
pushes 16, holds, pops 15, and the anchor pins the controller to
it. On text there is no gold schedule and no anchor — the LM loss
alone rewards pushing (more memory never hurts next-token
prediction in the short run) and never rewards popping (freeing
depth has no immediate payoff). So the controller pushes forever:
mean depth 68 after 1500 steps, pop ~0.1%. An unbounded memory
that only grows is not a stack; it is a pile, and it will
eventually saturate (max_depth 32 per layer is a soft cap in the
SCM — depth past it is clipped, so the controller is already
writing into a saturated store on long contexts).

Two small pressures, both cheap and both zero on rcopy:
(a) a depth budget: a loss term λ_depth · mean(max(0, depth − 16)
  / 16) that is exactly zero while depth ≤ 16 — rcopy's max needed
  depth — and grows linearly above it. Text at depth 68 pays for
  every step past 16; rcopy pays nothing.
(b) a push cost: a loss term λ_push · mean(push rate) with λ_push
  small (0.01) — every push costs a little, popping is free. The
  controller only pushes content worth remembering, and must pop to
  make room under the budget.
λ_depth = 0.1, λ_push = 0.01 (defaults, not sacred — one halving
each as the named remedy if the LM degrades, not repeated tuning).
Both terms apply on charlm steps only; the joint legs train
exactly as 81 (anchor on, no new terms), so the exact tasks are
untouched by construction.

## Why it could beat a transformer
- It attacks the exact defect the WT2 probe located, at the exact
  place the probe located it. The stack is load-bearing on text
  (ablation 27.05 vs 4.69) but used badly (pop 0.1%). If the
  controller learns to pop — to forget stale content and reuse
  depth — the same stack should model text better, not just
  longer: a bounded, recycled memory is the difference between
  a stack and a pile, and the LM loss can exploit a stack that
  actually returns values.
- The failure is informative in a way a bigger stack's is not. If
  depth falls and pop rises but ppl does not improve, the growing
  memory was never the bottleneck — the LM loss simply does not
  need a balanced stack, and the stack's text value is as a
  write-only memory. If depth does not fall under the budget, the
  controller cannot learn to pop from the LM loss alone even when
  popping is free and depth is priced — and the next attempt must
  change the SUPERVISION on text (an anchor with a text-side
  signal), not the pressures.

## What it would fail at
- The pressures could fight the LM. A push cost taxes exactly the
  action the LM loss rewards, and a depth budget taxes the state
  the LM loss exploits. If ppl degrades past 81's 4.69, the
  pressures cost more than the balance buys. The remedy is one
  halving of each λ (0.05 / 0.005) and one re-run of the probe —
  not repeated tuning, and the halved run is reported as such.
- The controller could game the budget. The cheapest way to keep
  depth under 16 is to never push at all (pop rate and depth both
  collapse, ppl degrades to the no-stack number). The diagnostics
  catch this: push rate must stay ≥ 10% (the stack is still used)
  AND pop rate ≥ 5% (it is balanced, not abandoned). Push < 10%
  = the stack was switched off, not balanced — KILLED as a
  balance fix.
- The budget could be unreachable on text. If real text genuinely
  needs depth > 16 to model (long-range dependencies pile up),
  the budget taxes necessary memory and the controller pays it
  while staying deep. The diagnostic is the depth trajectory: if
  depth falls to ~16 and holds, the budget binds; if it stays
  near 68 under the penalty, the LM loss outbids the budget and
  the budget is too weak to matter.

## What would falsify it (a test that could kill it)
- WT2 probe (mandatory, headline): d=128, 1500 steps, seed 0,
  same eval as the 81 probe. Bars: val ppl ≤ 4.69 (no worse than
  81 — the regularizer must not hurt the LM) AND mean depth ≤
  32 (half of 81's 68) AND pop rate ≥ 5% (vs 81's 0.1%) AND
  push rate ≥ 10% (the stack is still used, not switched off)
  AND stack-ablated val ppl ≥ 2× intact val ppl (the stack is
  still load-bearing once balanced). Val ppl > 4.69 = KILLED as
  an LM improvement (balance costs more than it buys). Depth >
  32 or pop < 5% = KILLED as a balance fix (the pressures do not
  move the policy). Push < 10% = KILLED as a balance fix (the
  stack was abandoned, not balanced).
- Joint legs (inherited, not re-run): the pressures are charlm-only
  by construction, so a joint run of the balanced model would be
  81's joint trainer verbatim — already passed on both seeds at
  d=64 and d=128. The joint legs are inherited from 81, not
  re-proven; re-running them would duplicate 81's result. If a
  later build ever applies the pressures to joint steps, the joint
  falsifier must be re-run then.
- Depth-trajectory diagnostic (mandatory, report it): mean depth
  per 200 steps on the WT2 probe, vs 81's 68. It must fall and
  hold ≤ 32 by step 1000. A curve that stays near 68 = the
  budget does not bind.
- Smoke: 200-step joint smoke (finite loss, rcopy > 6.25%) + a
  5-step WT2 dry run (finite loss, depth diagnostics print). If
  either fails, stop and fix the build — do not burn the probe.
- Verdict rule (stated up front): WT2 val ppl ≤ 4.69 AND depth ≤
  32 AND pop ≥ 5% AND push ≥ 10% AND ablation ≥ 2× = PASS (the
  stack is balanced on text without losing the exact tasks, which
  are inherited from 81's joint pass). WT2 improves (ppl < 4.69)
  but depth/pop miss = WEAKENED PASS (better LM, unbalanced stack
  — the balance claim fails).

## Prototype plan
- Model: Comp68Model unchanged; the two pressures are loss terms
  in the trainer only (no new parameters). New file:
  `train_comp87_charlm.py` (81 charlm probe trainer + depth
  budget + push cost) + reuse of `train_comp81_joint.py` for the
  joint headline (the pressures are charlm-only, so the joint
  trainer is 81 verbatim). Wire checkpoint.py from the first
  build (`--resume` + `--ckpt-interval`, `resumed_from` in the
  result JSON).
- Smoke: joint smoke 200 steps seed 0 + WT2 dry run 5 steps.
  Criteria: finite loss, rcopy > 6.25%, depth diagnostics print.
- Headline: WT2 probe 1500 steps seed 0 on Kaggle T4 (TF32 off),
  same eval as the 81 probe. No joint re-run (inherited from 81,
  see falsifier). Claim the job in comms/tasks.md before building
  (coordination rule). One training at a time (box rule).
- Cost control: the headline is one WT2 probe (~40 min Kaggle
  wall, 81's number). The joint smoke is the only local run.

## Sources
- Candidate 81 WT2 probe (Nov 19, 2026): val ppl 4.690 / test
  4.886; stack diagnostics layer0 push 53.47% / pop 0.12% /
  mean depth 68.29, layer1 push 45.03% / pop 0.17% / mean depth
  57.42; stack-ablated val ppl 27.05.
- Candidate 81 (Constant Small Anchor): the joint half — full
  59 falsifier PASS on both seeds at d=64 and d=128.

## Result (fill in only after running it)

**Verdict: KILLED as an LM improvement — Thu Nov 19, 2026.**
The balance fix WORKED and the LM still lost: the stack is
balanced on text now (depth 68 → ~10, pop 0.1% → ~17-23%), but
val ppl is slightly worse than 81 in BOTH runs, so per the spec's
verdict rule (val ppl > 4.69 = KILLED as an LM improvement) 87
is killed. It is NOT a weakened pass — that needs ppl < 4.69
with depth/pop missing, the opposite of what happened.

- Full-λ probe (λ_depth=0.1, λ_push=0.01): WT2 val ppl **4.779** /
  test **4.949** (81: 4.690 / 4.886, +1.9% worse). Stack diag on
  val: mean depth 16.96 / 2.46, push 29.8% / 21.4%, pop 16.8% /
  23.0%. Depth trajectory (mean, layers averaged): 7.5 @200,
  8.9 @600, 9.11 @1000, 9.61 @1500 — falls fast and holds ≤ 32
  from step 200 on. Stack-ablated val ppl 17.68, **3.70×** intact.
  1500 steps seed 0 d=128, Kaggle T4 TF32 off, 2030.7 s,
  resumed_from null. Kernel charlesblob/arch-comp87-wt2-d128 v1.
  Result: `results/torch-comp87-charlm-d128-wt2.json`.
- Halved remedy (ONE re-run per spec, λ=0.05 / 0.005): WT2 val
  ppl **4.770** / test **4.939** — barely moves (+0.01 vs
  full-λ, still +1.7% vs 81), so halving the pressures does not
  recover the LM. Stack diag: depth 19.57 / 13.38, push 30.8% /
  27.1%, pop 15.7% / 17.3%. Trajectory: 8.97 @200, 11.52 @600,
  14.2 @1000, 16.26 @1500 — deeper than full-λ (as expected, the
  budget binds less) but still ≤ 32 throughout. Ablation 17.78,
  **3.73×**. 2089.8 s, resumed_from null. Kernel v2. Result:
  `results/torch-comp87-charlm-d128-wt2-halved.json`.
- Joint: inherited from 81, NOT re-run (pressures are
  charlm-only). Joint smoke 200 steps seed 0 d=128 (81 trainer
  verbatim) passed first: smoke_pass TRUE, rcopy 81.5%, MQAR
  78.5%, parity 100%, 389.8 s local CPU. Result:
  `results/torch-comp81-joint-d128-s200.json`. WT2 dry run 5
  steps d=128 CPU passed first (finite loss 5.68, params
  876,841 — the exact 81 count, model unchanged).
- Build: `prototypes/torch_lab/train_comp87_charlm.py` (81 charlm
  + depth budget + push cost, rebuilt differentiably from the
  controller logits each step; checkpoint.py wired from the
  first build, prefix comp87-charlm) + kernel
  `kaggle/kernel-comp87-wt2-d128` (v1 full-λ, v2 halved remedy).

Reading: the growing memory was never the bottleneck — the LM
loss simply does not need a balanced stack. The controller
learns to pop the moment popping is priced (pop 0.1% → ~20%
under either λ), and the balanced stack stays load-bearing
(3.7× ablation), but the LM pays a small tax for the balance
either way and halving the tax does not buy the ppl back. The
next attempt at a better text stack must change the SUPERVISION
on text, not the pressures — 85 (2.26) keeps the LM crown by a
wide margin, and 87's balanced stack is a mechanism result, not
an LM win.
