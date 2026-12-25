# 410 PHASE/CTRNN HORIZON CELL (Living Archive, substrate-math joint bet)

DESIGNED Dec 25, 2026. Design only: NOT launched, no runner built,
queue/STATE/slots untouched (parent/driver registers; GPU training
priority means this queues behind champion legs, never beside them).
Source: `logs/non-llm-direction-2026-12-24/SYNTHESIS.md` leg 4.
Champion xxlongghost384 tail64 3.0272 ppl, cap 3,442,470B.
407 pure counting KILLED cold (3.7297); this leg is the opposite end
of the queue: keep the trained trunk, replace the recurrence itself
with continuous-time + phase dynamics, and price analog robustness.

## Plain verdict / prediction
This is a hybrid, not pure non-LLM: gradient-trained, teacher-ghost
recipe, champion chassis. The bet is that the horizon lane keeps
rediscovering a decay spectrum, and a cell whose state is literally
a multi-timescale continuous-time system plus a unitary phase
recurrence has that spectrum as its native geometry instead of as a
learned approximation — plus it is the only cell in the queue with a
physical analog implementation story (capacitor voltages, oscillator
phase), so a win buys a vessel substrate, not just ppl. Honest prior
is low: mechanism add-ons are 0-for-8 ghost-era, and phase bolted
onto DeltaNet already died twice (287, 332). Predicted screen gap vs
in-leg control: -0.03..+0.03, centered ~0. P(PROMOTE >+0.01) ~15%,
P(PASS >+0.0235) ~6%. The impairment readout is a second, separate
verdict: even a ppl tie with <=0.05 loss at 2% weight noise is a
substrate finding no DeltaNet leg has produced.

## Mechanism (plain words)
- Champion trunk unchanged (embedding, MLP, head, ghost KD recipe,
  ternary coded storage) except every DeltaNet mixer is replaced by
  a Phase/CTRNN cell. One variable changes: the recurrence.
- CTRNN half: state h evolves dh/dt = (-h + tanh(W h + U x + b))/tau,
  per-unit learned tau (log-parameterized, initialized log-spread
  over ~1..256 tokens), integrated with one exponential-Euler step
  per token (exact for the linear decay term, no solver stack).
  Slow units are the horizon; fast units are local syntax. Tau
  spectrum is reported per layer at export — if taus collapse to one
  timescale, the mechanism story is dead whatever ppl says.
- Phase half: complex state z, z <- exp(i*theta) * z + input drive,
  per-channel learned theta, magnitude softly bounded. Phase
  rotation is norm-preserving by construction, so long-horizon
  information neither decays nor explodes; readout uses Re/Im.
  Complex state counted at 2x bits everywhere (state budget below).
- Gate mixes CTRNN and phase readouts per layer (learned scalar per
  layer, reported). No attention, no short conv, no DeltaNet organ
  left in the trunk — a residual DeltaNet would make attribution
  impossible.
- Impairment injection is eval-only, never trained with: exported
  coded weights perturbed with 1%/2%/3% multiplicative noise, tau
  drift +-5%, phase theta jitter, state quantization to 8-bit.
  This prices the analog transfer story before any hardware claim.

## Arms / controls (attribution)
1. `phase_ctrnn384` — candidate above.
2. `longghost384` control — exact champion shape/recipe at matched
   screen steps, in-leg, same batches/init stream. THE bar.
3. `ctrnn_only` ablation — phase half removed, bytes returned to
   CTRNN width. Prices phase.
4. `phase_only` ablation — CTRNN half removed. Prices continuous
   time. (Ablations run only if arm 1 PROMOTEs; pre-registered so
   they cannot be used to rescue a KILL.)
5. `fixed_tau` control — taus frozen at init spread, everything else
   trained. If it ties arm 1, learned timescales add nothing and
   the horizon-spectrum story is falsified even on a PROMOTE.
Engagement readouts: tau spectrum per layer, gate values, phase
state norm over 256 steps, impairment curves for arms 1 and 2
(control impairment curve is mandatory — robustness is a gap, not
an absolute).

## Eval protocol
House screen: 6000 steps, tail64 val, ghost recipe identical to
control (teach512, KD 0.5CE + 0.5*T^2*KL T=2, WSD, lr probe
{0.625,1.25,2.5}e-3 x400 candidate-only, new dynamics). PROMOTE
earns seed1 + horizon extension toward champion steps in a follow-up
leg; PASS is never claimed off the screen alone. Cold seq-256 only;
no streaming claim. Leak check exact 0.0, packed-match from coded
stream, coder roundtrip exact, batch/init identity vs control.

## Byte ledger (all bytes count, actual coded, asserted in-leg)
- Param-neutral swap by construction: cell parameters (W, U, b, tau,
  theta, gates; complex weights count 2 reals each) <= replaced
  DeltaNet mixer parameters, total params <= champion 12,486,000.
- Coded total asserted <= cap 3,442,470B and <= in-leg control
  actual, coded saving >=8% gated, same coder as champion. Any
  byte the cell saves is NOT respent elsewhere in this leg.
- State budget: champion state S = 122,880 elements. Phase state is
  complex, charged 2x bits: total recurrent state bits (CTRNN real
  + 2x phase complex) <= champion state bits at equal precision.
  A wider complex state bought with uncounted bits voids the leg.
- Runner code charged if it deviates from house runner; platform
  (torch/FLA) uncounted, same convention as champion legs.

## Pre-registered bands (unmoved after result)
Screen gap = control tail64 - candidate tail64, 6000 steps:
- PROMOTE: gap > +0.01 AND gates (leak/packed/coded/state-bits).
  Earns ablations 3-5 + seed1/horizon follow-up design.
- PASS (follow-up leg only, locked here): 2-seed mean gap vs
  champion-recipe control > +0.0235 AND abs <= 3.0507 AND gates
  both seeds.
- KILL: gap < -0.01. Else KILLED-BY-BAND. No tau-init, theta-init,
  gate, lr, or step-count rescue under this number.
Substrate verdict, separate, never overrides ppl:
- ROBUST: ppl loss at 2% weight noise <= 0.05 AND strictly less
  than control's loss at 2%. Else NOT-ROBUST.
- Kill criterion (synthesis): no clean gain AND NOT-ROBUST closes
  the analog-cell line; a ROBUST tie keeps only the substrate
  claim, priced as a front-end organ, not a trunk replacement.

## Odds
P(PROMOTE) ~15%, P(PASS) ~6%, P(ROBUST) ~35% (norm-preserving
phase + decay-to-attractor CTRNN should degrade gracefully; ternary
STE training may already have bought the control most of this).
Upside if PASS: new cell geometry + analog vessel path, the only
queue leg that can move cold ppl and substrate at once.

## Anti-re-pitch (5 lines)
1. Not 287 phase-rotated DeltaNet (KILLED) or 332 phase champion
   (KILLED -0.0049): those bolted phase onto the DeltaNet update;
   here DeltaNet is gone and phase+CTRNN is the whole recurrence.
2. Not 399 conformal/symplectic: that keeps champion dynamics and
   constrains them; this replaces the dynamics and prices analog
   impairment, which 399 does not test.
3. Not a decay-spectrum tweak (allocation lane): tau is per-unit
   learned continuous time with a reported spectrum and a frozen-tau
   control that can falsify the story on a win.
4. Not 411 neural CA / reservoir: fully trained recurrence, matched
   bytes and steps vs champion, judged on the house ppl gate.
5. Not an analog-hardware claim: impairment is simulated injection
   on exported weights; ROBUST earns a substrate design, not a
   fabrication story.

## Honest novelty
CTRNNs (Beer), unitary/phase recurrence (uRNN, JANET-style gating),
and oscillator networks (Kuramoto/Hopf) are all published; none is
claimed as invented. Ours is only the matched-byte, matched-recipe
cell swap against the champion control with a frozen-tau falsifier
and a pre-registered impairment verdict at the champion's cap.

## Runner
Not built (design only, per tasking). When driver schedules: house
pattern kernel-392-pc, VERIFY_ONLY fail-closed (params/bytes exact,
state-bits assert, leak, impairment harness on dummy weights),
heartbeat, summary `proof-410-summary.json`. GPU leg; queues behind
champion training, does not preempt it.
