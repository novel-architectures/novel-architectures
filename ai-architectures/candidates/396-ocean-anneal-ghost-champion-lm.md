# UNIT / QUEUE CORRECTION Dec 24, 2026 — 396 SECOND behind 394

All numbers in this spec are **perplexity (ppl)**, not nats:
champion 3.0272 ppl = 1.1076 nats/char. Bands: PROMOTE gap0
> +0.01 ppl, PASS mean gap > +0.0235 ppl (=0.0078 nats) AND abs
<= 3.0507 ppl, KILL gap0 < -0.01 ppl. Predicted gap +0.055 ppl,
P(PASS) ~50%, EV 0.0275 ppl — unchanged by the unit correction
(it was always a ppl gap). Corrected queue order behind 394:
**397 > 396 > 398 > 399**, 395 offline diagnostic only; 397 first
because its falsifier piggybacks on 392 and its shipped-weights
rule applies to this leg too. See SYNTHESIS.md correction +
QUEUE-PROPOSAL.md. Spec below otherwise stands.

---
# 396 OCEAN-ANNEAL GHOST (fixed ocean rerun: mixture anneal, format-matched, gated runner)
DESIGNED Dec 24, 2026, holy-swarm wave-2 synthesis, queue behind 395.
Spec only: NOT launched, runner NOT built, STATE/QUEUE untouched.
Source: data-recipe.md rank 2 + 386 diagnosis. Champion
xxlongghost384 tail64 3.0272 (24000 steps, cap 3,442,470B).
386 Ocean Ghost DIED, NO VERDICT (both arms ~+0.23 off champion,
recipe anomaly/CUDA errors); its seed0 gap +0.0258 is NOT
evidence and is not quoted as a promote anywhere in this spec.

## Plain verdict / prediction
The data-cage exit. Champion at 24000 steps = 18 epochs of WT2
train (10.93M chars, 8192 chars/step); Muennighoff repetition
law says fresh data at equal steps is worth ~1.6x effective
data at 24k, 2.4x at 48k. No mechanism on the board offers
1.6x of anything. Predicted gap +0.055 (range +0.02..+0.10),
P(PASS) ~50%, EV 0.0275. Stacks with 397 anneal-avg and 392
horizon; stacked 396+397 prediction ~2.95, same bytes.
Novelty honest: data mixing/annealing and WSD cooldown data
placement are published (MiniCPM WSD lineage); ours is the
format-matched ocean corpus, the mixture-anneal shape, and the
matched comparison inside the ghost recipe. Not an invention.

## Mechanism
Mixture anneal, not phase switch: ocean (SimpleWiki) fraction
decays linearly 0.85 -> 0.0 across the stable phase, WT2-only
during WSD cooldown. CE on ocean batches, KD only on WT2
batches from the single WT2 teach512 teacher (identical to
control; no ocean teacher, no teacher swap, teacher compute
exactly matched). Ocean corpus v2 format-matched to WT2 surface
(space before punctuation, " @-@ " hyphens, " = Title = "
headings, blank-line paragraphs; space/punct fractions within
~0.01 of WT2 train), paragraph dedup, decontamination re-run
(13-word grams vs WT2 valid+test, 0 hits required), frozen +
hashed before the leg. Mixture integral at 24k: ~65% ocean
chars (~128M, 0.85 epoch, still fresh), ~35% WT2 (~69M).

## Cheap falsification FIRST
6k paired mini-leg (mixture anneal vs WT2, same teacher):
at 6k WT2 epochs are only 4.5 so the ocean edge should be
small; require gap0 > 0.000 AND ocean-only diagnostic arm
within 0.15 of control on WT2 val, else domain shift is eating
it and the 24k leg is not spent. The runner gates below are
themselves the falsifier for the 386 anomaly.

## Arms (24000 steps, horizon-matched, per seed)
- Teacher: teach512 exact 345/373/379/385 recipe, 3000 steps
  in-leg, shared both arms, discarded.
- Control: xxlongghost384 exact 385 recipe, WT2 only, 24000
  steps, WSD warmup800 lr1.25e-3, KD 0.5CE + 0.5*T^2*KL T=2.
- Treatment: oceanannealghost384, identical shape/steps/WSD/
  teacher; only the batch mixture differs (data is treatment).
- Diagnostics (seed0, recorded-not-gated): ocean-only CE arm
  eval on WT2, phase-boundary val curve, per-phase CE/KD.

## Runner gates (non-negotiable, from 386 diagnosis)
Hash-gate PC runner == local runner in VERIFY_ONLY, print both
hashes. Teacher identity gate: teacher tail_val_ppl in
[3.14, 3.26] before any student trains, else VOID. Control-
reproduction gate: in-leg control seed0 within 0.03 of 3.0272
at 24000 steps, else leg is VOID (runner fault), never a kill.
Batches CPU int16 / on-the-fly, never 3GB GPU int64; one
teacher alive at a time; subprocess per seed; empty_cache +
synchronize between arms. Leak 0, decontamination manifest.

## Byte ledger
Exact champion both arms: d384, 10blk, params 12,486,000,
state 122,880 floats, stored <= 3,442,470B cap with 379/385
entropy disclosure (actual coded measured, saving >=8% gated,
coder roundtrip exact, packed/materialized match 0.005).
Corpus is training data, never stored in the model.

## Bands (pre-registered, do not move)
- PROMOTE seed0 gap0 (control - treatment, tail64) > +0.01
  + gates -> seed1 immediately same leg.
- PASS two-seed mean gap > +0.0235 AND abs <= 3.0507 AND gates
  both seeds. Crown only abs < 3.0272.
- KILL seed0 gap0 < -0.01. Mean +0.01..+0.0235 = killed-by-band.
- VOID (not kill, not pass) if any runner gate fails; rerun
  needs a new number + identity gate, no rescue under 396.
- No rescue: no mixture-ratio, corpus, or format variants
  under this number after a kill.

## Engagement gate
Ocean fraction integral logged per phase (target ~65% chars);
space/punct fractions of corpus v2 vs WT2 within ~0.01;
KD-final on WT2 batches in champion range (~0.13, not 386's
0.36-0.39); phase-boundary val curve shows no switch cliff.

## Anti-re-pitch gate (5 lines, mandatory)
1. Ancestor: 386 ocean ghost died no-verdict (+0.0258 through
   ~0.23 damage, not evidence); curriculum/data-order class
   188-198 decisive as shaping, 340 dream replay killed.
2. Difference: fresh in-distribution data volume (1.6x
   effective data) with mixture anneal + format matching + CE-
   only ocean, vs 386's hard phase switch at peak LR with dual
   teachers and unmatched surface format; the mechanism is
   data quantity, not data ordering.
3. Engagement: mixture integral, format fractions, KD-final
   above, measured before verdict is read.
4. Shuffled/identity: mixture fraction 0 identity reproduces
   control recipe exactly; shuffled-char ocean mini-arm in the
   6k falsifier must not gain (gain from shuffled ocean =
   format/regularization artifact, verdict downgraded).
5. EV: +0.055 x 50% = 0.0275, family base rate data-shaping
   ~0% at proof but fresh-data volume is a different axis with
   a published repetition law behind it; crosses under-3.0
   alone at prediction; cost seed0 ~2.2 PC-h + ~1h CPU corpus
   prep, $0.

## Cost / runner-build notes (owed, not built)
Seed0 ~ teach3000 + 24000 + 24000 step-units, ETA ~2.2 PC-h;
6k falsifier first (~0.6 PC-h). Clone kaggle/kernel-385-pc to
kernel-396-pc with mixture sampler, CPU batches, gates above;
corpus v2 prep script frozen/hashed before VERIFY_ONLY.
Driver owns queue/slots; nothing launched by this spec.
