# SOVEREIGN SELECTION v2 — refined evolution system (Thomas, Dec 25 23:02 EST)
"Make sure to refine the evolution thing and what not."
Audit of running 418 + macro design; v2 engine implemented CPU-verified
scripts/hyper_evolution/engine_v2.py, test_engine_v2.py ALL PASS.
418 RUNNING LEG UNTOUCHED: bands, arms, runner exactly as launched.
No candidate number claimed; driver numbers/queues the v2 falsifier.
Champion dynastyghost384 2.9455 tail / 2.9081 raw (414).

## Audit findings on 418 as launched (honest, bands still honored)
1. SLOPE FRAUD RISK: fitness shards rotate per generation, so slope
   compares different val text; shard difficulty shift masquerades as
   improvement (CPU demo: flat organism, easier shard -> v1 slope
   +0.308 ppl/1k fake). Slope discount uncapped (0.5 x slope).
2. Selection shards are random val batches: they overlap the val64
   final-readout distribution/text. Adaptive overfitting channel,
   small (3 reads, pop8) but real. Final claim already scoped
   (fresh-seed + valH confirmation owed on PROMOTE) — keep that.
3. Niche protection can shield up to 5 of 8; same tournament parent
   can sire both children (no family cap in runner despite design).
4. No credit assignment: mutation loci blind, sigma drifts randomly,
   child history reset (inherited weights, unknown fitness).
5. Founder 0 genome stale: lr 1.25e-3; 414 dynasty winner used
   2.5e-3 both arms. Teacher teach512, not dynasty champion.
6. Identical init + identical batches all organisms: variance down,
   but lineage diversity is recipe-only; one batch stream.
7. Verdict best-of-8 primary (top3 secondary): noise-prone; single
   race, no CI. Archive JSON allows post-hoc paired analysis.
None of these invalidate 418 as a falsifier (equal both arms, bands
locked); they cap what a PROMOTE would prove. Confirmation leg must
use v2 measurement.

## v2 refinements (implemented, CPU-verified)
- Fitness: fixed ANCHOR shard (slope, same text) + rotating FRESH
  shard (generalization), mean-CE space, SE uncertainty penalty,
  slope discount shrunk by reads and capped 0.02 CE. Selection
  shards drawn from a held-out selection split disjoint from val64
  and valH in the runner (spec requirement, runner owed).
- Selection: max 2 protected (best + one slow-starter), family cap
  (parent <=1 child/gen, lineage share <=37.5%), clone penalty
  (fitness sharing), random immigrant every 2nd generation, aging
  retained from v1 design.
- Credit: every child paired vs parent-clone control read at birth
  generation; per-gene posterior over paired CE delta steers locus
  proposal (floor kept); sigma by 1/5 success rule. Sparse mutation
  stays (credit readable), 1-locus children preferred early.
- Diversity: genotype + behavior descriptor; gate on both.
- Founder 0 = dynasty champion genome (lr 2.5e-3), teacher =
  frozen dynasty champion checkpoint (distillation crossover native),
  founders get 2 init seeds x 4 recipes to restore lineage diversity
  while keeping paired arms identical.
- Statistics primary: top-3 mean + population mean + fitness AUC +
  paired bootstrap CI; best-of-pop reported, never primary.

## v2 falsifier (driver numbers it; only if 418 promotes OR as the
## confirmation leg itself — driver call, no rescue-variant laundering)
Three arms equal compute, pop8 x 6000, identical founders/batches/
teacher: (A) v2 evolution, (B) static population, (C) DE-archive
random search (fresh children from archive DE crossover, no Lamarckian
copy) — separates "selection+inheritance" from "guided sampling".
PROMOTE: A beats B AND C on top-3 mean CE gap >0.0078 (~0.0235 ppl)
with CI90 lower bound >0; KILL: A-B top3 gap <=0.0033. Winner genome
still only earns fresh-seed + valH crown attempt vs 2.9455.
Cost ~1.5x 418 (~15h Kaggle sequential pop; paired-interleave +
shared teacher per Kaggle efficiency template cuts it; measure first).
Odds honest: P(A beats both) ~20%; value is pricing the system right.

## Macro-mutation v2 (diagnosis-aimed transplants)
- Parent probes first: correction failure, exact-recall failure,
  decay bluntness, composition failure, surface-stat failure,
  allocation imbalance, conditional-compute waste, local-pattern,
  oscillation. Operator posterior = prior odds x exp(2*severity)
  (implemented rank_macro_operators; transformer stays quarantined
  <0.19 even at max probe). One macro per child stays.
- Child credit: beat parent-clone control by >0.0078 CE AND gate
  ablation hurts AND shuffled organ hurts (macro_child_verdict),
  else decorative/killed-by-band. Zero-gated birth, viability ledger
  (actual coded bytes/state/wall-clock asserted in VERIFY_ONLY),
  probation 3k + slope-reserve extension to 6k for top-slope child
  only (slow-starter rescue budget pre-registered, not ad hoc).
- Stage-1 screen unchanged in spirit: 8 children one per family +
  control, but families chosen by diagnosis ranking, paired batches/
  teacher, PROMOTE best >+0.0235 ppl AND second-best >0.
Odds unchanged: P(any promote) ~15-20%, crown lane ~5%.

## CPU verification (Dec 25 ~23:10 EST)
test_engine_v2.py ALL PASS: shard-shift fraud fixed, slope cap,
family cap + immigrant, gene credit learns (lr weight 1.36 vs wd
0.37 after 30 paired records), sigma rule, race stats CI, macro
diagnosis ranking + quarantine, macro credit gates. Synthetic
slow-starter race v2 vs v1: 200/200 ties — both protect slow
starters; v2's edge is measurement correctness + credit, not magic.
test_engine.py + test_macro.py still ALL PASS (v1 untouched).
