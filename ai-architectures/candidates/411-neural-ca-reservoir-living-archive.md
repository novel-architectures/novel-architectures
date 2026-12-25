# 411 NEURAL CA TINY-BYTES + RESERVOIR CONTROL (Living Archive)

DESIGNED Dec 25, 2026. Design only: NOT launched, no runner built,
queue/STATE/slots untouched (parent/driver registers). CPU/small-GPU
leg; must not displace champion training.
Source: `logs/non-llm-direction-2026-12-24/SYNTHESIS.md` leg 5.
Champion xxlongghost384 tail64 3.0272 ppl, cap 3,442,470B.
Cheapest exotic in the queue: the question is not "beat 3.0272" but
"how much language lives in <100KB of local rule" — a byte-efficiency
measurement the champion legs cannot make.

## Plain verdict / prediction
A shared local update rule on a grid is the most byte-frugal
recurrence that exists: one small MLP, applied everywhere, is the
whole model. If it reaches ~3.3 ppl under 100KB charged, that is a
real finding about where the information lives and earns a scale-up
design; if it lands ~4+, the exotic-substrate romance is priced and
closed for the cost of a screen. Predicted: 3.5-4.2 ppl at tiny
bytes, P(FINDING band below) ~20%, P(ever PASS vs champion at cap)
<3%. Reservoir arm is a control, not a candidate: frozen random
dynamics priced <3% externally and already killed here twice.

## Mechanism (plain words)
- Grid of cells, 24x24, 16 channels each. Input char embedding is
  written into a fixed input row; the grid then runs K synchronous
  update steps per token (K=4 locked); logits read from a pooled
  readout row. Context lives as a spatial pattern, not a vector.
- Update rule: one shared MLP, 3x3 neighborhood (144 inputs) ->
  64 hidden -> 16 out, residual update, same rule every cell every
  step. Rule params 10,320. Trained end-to-end by BPTT through the
  unrolled K steps on the char LM loss. No attention, no recurrence
  matrix, no per-position parameters.
- Two byte tiers, both pre-registered, neither rescues the other:
  TINY (embed+rule+head, tied head, target <=100KB charged) and
  SPEND (wider channels/rule, target <=500KB charged). Neither tier
  spends anywhere near cap; unspent bytes are the point and are
  reported, not hidden.
- Compute honesty: MACs/token = cells x rule MACs x K, measured
  in-leg, reported as multiple of champion MACs/token (~12.5M).
  TINY as specced: 576 cells x ~10.3k MACs x 4 ≈ 23.7M ≈ 1.9x
  champion. Bytes saved by paying compute is the trade being priced.

## Arms / controls (attribution)
1. `nca_tiny` — candidate, <=100KB charged.
2. `nca_spend` — candidate scaled, <=500KB charged.
3. `reservoir_control` — frozen echo-state reservoir (sparse random
   recurrent, spectral radius locked pre-run) + trained readout,
   charged readout+projection bytes at SPEND tier. Control only:
   if reservoir ties NCA, learned local rule adds nothing over
   random dynamics and the CA story dies even on a FINDING.
4. `rule_shuffled` control — trained NCA with rule-MLP weights
   permuted at eval. Must collapse (>+0.5 ppl) or eval is leaking
   and the leg is VOID.
5. `k1_ablation` — K=1 step/token, same bytes. Prices unrolled
   compute: if K=1 ties K=4, the grid is a conv, not a CA.
Engagement readouts: grid state entropy over position, effective
receptive field (perturb input row, measure readout change vs
distance), MACs/token and wall-clock/token vs champion.

## Eval protocol
Cold seq-256 val64, exact champion protocol (64x32 rows, seeds
90000+i, 524,288 scored chars), same 1153-char vocab. Training:
WT2 train only, house batch shape, steps locked at design-freeze
(screen-scale, ~6000 steps; lr probe {0.625,1.25,2.5}e-3 x400).
Grid resets per row exactly like champion state. No streaming
claim. Leak check exact 0.0 (future-swap), shuffled gate above.
Deterministic eval; training seed variance handled by house rule:
FINDING on seed0 earns seed1 before any scale-up claim.

## Byte ledger (all bytes count, actual serialized, asserted)
| item | TINY est. | SPEND cap |
|---|---|---|
| embedding 1153x16 (tied head) | 18,448 params | scaled, counted |
| rule MLP | 10,320 params | scaled, counted |
| readout/biases/gates | counted | counted |
| runner code | counted | counted |
| **total charged** | **<=100,000B** | **<=500,000B** |
Params charged at actual coded bytes with the house coder (ternary
codes + scales); if coding a 10k-param rule is degenerate, fp16
bytes charged instead — whichever is larger, no coder shopping.
Reservoir control: seed-regenerated connectivity charged as seed
ONLY if the locked seed is used untuned; any seed/spectral-radius
search charges the search. Readout charged in full. Peak RAM and
grid state bits reported separately; state is 576x16 floats,
disclosed against champion state S=122,880 elements — NCA state is
smaller, that is part of the finding if it lands.

## Pre-registered bands (unmoved after result)
Gap vs champion recorded always; PASS/PROMOTE house bands apply if
miraculously reached (gap >+0.0235 / >+0.01, abs <=3.0507).
The leg's own verdicts, locked:
- FINDING: TINY ppl <= 3.35 at <=100KB charged AND compute
  <=10x champion/token AND shuffled gate passes. Earns a scale-up
  design (spend toward cap, wider grid/rule) as a new candidate.
- PROMOTE: SPEND ppl <= 3.20 at <=500KB, or FINDING with compute
  <=3x champion. Earns seed1 + scale-up design immediately.
- KILL: TINY ppl > 3.60, OR compute >10x champion/token for ppl
  worse than champion (synthesis kill), OR reservoir control ties
  best NCA tier within 0.0235 (learned rule = random dynamics).
  Else KILLED-BY-BAND. No grid-size, K, channel, or lr rescue
  under this number; scale-up is a new candidate or nothing.

## Odds
P(FINDING) ~20%, P(PROMOTE) ~8%, P(KILL) ~65%. Upside is
information, not the crown: a FINDING reprices every substrate
argument in the queue (bytes vs compute frontier) and gives the
vessel a logic-implementable organ; a KILL closes CA/reservoir as
predictors here for screen cost.

## Anti-re-pitch (5 lines)
1. Not 122 wave-CA (KILLED at Gate 0): no wave/bit channel, no
   chained residual shift; learned rule MLP trained directly on
   the LM loss, judged on ppl, no primitive gate.
2. Not 225 echo-state or 344 reservoir-trunk (both KILLED):
   reservoir appears only as an equal-byte control that can kill
   the CA claim, never as the candidate.
3. Not a conv LM in disguise: K=1 ablation prices exactly that;
   if unrolling adds nothing, the summary says so.
4. Not 410 Phase/CTRNN: no champion trunk, no matched-byte ppl
   fight; tiny-bytes frontier measurement, different question.
5. Not TextNCA/NCA-pretraining replication: published NCA-LM work
   is acknowledged below; ours is the charged-byte/compute frontier
   at house protocol with a reservoir control.

## Honest novelty
Neural cellular automata (Mordvintsev et al.), CA reservoirs, and
echo-state networks (Jaeger) are published; recent TextNCA work
shows NCA language modeling is live externally. None claimed as
invented. Ours is only the tiny-byte frontier test at exact house
protocol with compute/token charged against the champion and a
frozen-reservoir control at equal bytes.

## Runner
Not built (design only, per tasking). When driver schedules: house
pattern, VERIFY_ONLY fail-closed (byte ledger both tiers, MAC
count, leak, shuffled harness), heartbeat, summary
`proof-411-summary.json`. Runs beside GPU queue only if it does not
contend with champion training; otherwise queues behind it.
