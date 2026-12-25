# 418 SOVEREIGN SELECTION (hyper-evolution falsifier race)
DESIGNED Dec 25, 2026 ~16:40 EST at Thomas's direction ("natural
selection system... hyper evolution... allow the model to change in
anyway possible"). Design: logs/hyper-evolution-2026-12-25/DESIGN.md.
Engine implemented + CPU-verified: scripts/hyper_evolution/engine.py,
test_engine.py ALL PASS. GPU runner NOT built, nothing launched,
414 undisturbed. Driver assigns queue position behind 414/399/415-417.
Next candidate after this one is 419.
Champion xxxlongghost384 tail64 2.9901 (392). This leg does not try
to beat the champion directly; it prices whether evolution itself
beats equal-compute random search. If it cannot, the whole direction
dies for ~2 GPU-hours instead of a season.

## Plain verdict / prediction
Population of 8 recipe genomes (organism 0 = champion genome, 7
random) trains inside one run on identical batches with one shared
teach512 teacher (logits computed once per step, reused by all
students). Evolution arm: generations at 1500/3000/4500, bottom 25%
replaced by mutated copies of tournament winners' weights+optimizer
(Lamarckian), slope+niche protection for slow starters, sparse
mutation (70% one locus), self-adaptive mutation strength.
Random arm: identical founders/batches/teacher/steps, no selection,
no inheritance. Predicted evolution best-vs-random best gap +0.02,
P(PROMOTE) ~25% (adversarial prior: true evo-vs-static advantage likely 0.005-0.015, below band; falsifier prices a LARGE advantage). Named risks: 6k recipe landscape too flat/noisy
(noise SD 0.01177, best-of-8 selection bias equal both arms but
variance high); PBT copy confounds genome with inherited weights
(claim scoped to system, schedule replay owed before genome claim);
early selection false-kills slow starters (mitigated slope/niche,
not eliminated). Novelty honest: PBT/DEHB/MAP-Elites published;
ours is shared-teacher population + dynasty distillation crossover +
byte-solver shape island + equal-compute random control composition.

## Arms (equal compute, identical founders)
- Both: pop 8, 6000 steps each organism, batch32 seq256, identical
  batch stream, shared teach512 (3000 steps in-leg, discarded),
  KD per-organism genome (kd_w schedule, kd_T), exact champion shape
  d384/10blk/mlp_h528 both arms, ship-raw final val64 readout.
- Evolution: fitness reads at 1500/3000/4500 on rotating val shards
  (never val64), score = shard-mean ppl discounted by slope,
  niche elites protected, bottom 2 replaced per generation
  (6 replacements total), copy weights+optimizer from tournament
  parent, mutate genome sparse, sigma self-adapts.
- Random: same founders (same seed), genomes fixed, no reads used
  for any decision, final val64 only.
- Genome loci/ranges/mutation: engine.py RECIPE_GENES (lr, wd, beta2,
  clip, kd_w, kd_w_end_frac, kd_T, warmup_frac, cooldown_frac,
  head_lr_mult, label_smooth) + sigma gene.

## Bands (pre-registered, do not move)
Gap_best = random best raw val64 - evolution best raw val64.
Gap_top3 = random top3 mean - evolution top3 mean.
- PROMOTE: Gap_best > +0.0235 AND Gap_top3 > +0.01 AND engagement
  (replacements >= 6, final diversity >= 0.03, leak 0).
  Earns ONLY 12k/24k fresh-seed confirmation + held-out valH as a
  new candidate; no crown, no champion claim from this leg.
- FALSIFIER-KILL: Gap_best <= +0.01. Direction closed; no pop-size/
  generation/genome rescue variants under this number.
- Otherwise KILLED-BY-BAND. No rescue.
- ENGAGEMENT-FAIL recorded alongside if replacements/diversity miss.

## Gates
Leak 0; founder identity hash equal both arms (asserted); batch/
teacher identity; coded saving >=8% champion shape; diversity and
replacement counts logged; every genome/fitness/parentage logged to
archive JSON (the archive is the product even on a kill).

## Cost / ETA
96,000 student-steps + shared teacher, ~3.1 GPU-h PC sequential measured (1.95h only if batched-pop step timing verifies) estimated
(student 0.0675 s/step measured, teacher 0.046 shared). $0 PC slot.
Runner build owed: clone 414 runner, population loop with per-
organism optimizer/schedule from genome, shared teacher logits,
checkpoint copy on replacement, shard fitness reads. VERIFY_ONLY
must assert founder identity, ledger, smoke generation cycle
(copy+mutate+train 10 steps finite) before any leg.

## If PROMOTE (the full system, new candidate numbers)
Islands 60% recipe/dynasty, 25% allocation/shape (byte-solver
mlp_h, distillation crossover, never soup), 15% mechanism/wild cap;
virtual archive 24-36 genomes, 3 physical slots async; delayed
selection (1.5k catastrophe only, soft 6k, main 12k, eta=2);
MAP-Elites niches; aging removal; dormant resurrection; migration
recipe-genes only; finalists fresh seed + valH, crown two-seed
mean >+0.0235 byte/compute matched; PBT schedule replay from
scratch before genome claim.
