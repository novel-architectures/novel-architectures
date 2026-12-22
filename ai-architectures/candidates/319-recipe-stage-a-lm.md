# Candidate 319 Recipe Stage A — plain 263 wd x schedule factorial + tail-avg

Dec 19, 2026. Source: logs/probability-ranking-2026-12-19.md Q-proof-319.
P(help >0.02)=50%, P(clear)=15%, E[gain]+0.018. Purpose: find the
baseline ceiling before 320 Critic; every later margin is meaningless
until plain 263's recipe headroom is measured. 318 hint: WSD alone
3.3667 vs ternbase 3.3806 (+0.0139, sub-band), ternbase at half lr beat
314's 3.3976 — recipe headroom is real.

## Arms (all plain 263 shape d255 H4 dk32 dv64 6blk, params 1,876,641,
seq256 batch32, 3000 steps, 2 seeds, lr probes {1.25,2.5,5}e-3 per arm,
600-step compressed schedule)
- plain: wd0.01 cosine (in-leg re-baseline, reference 3.5083 @10-batch)
- wd01wsd: wd0.01 WSD (warmup 100, stable to 2700, linear cooldown to 0)
- wd10cos: wd0.1 cosine
- stack: wd0.1 WSD
Weight decay applies to trunk + tied-embedding head; gamma/gate nodecay
as in 318. Identical init per seed across arms (asserted).

## Tail-avg (pre-registered primary metric, ALL arms)
Checkpoint-average of snapshots at steps 2400,2500,...,3000 (7 snaps,
uniform). Applied to every arm so stack vs single-lever is fair; raw
final-checkpoint val/test also reported. Primary verdict uses tail-avg.

## Eval
64 fixed batches (seeds 90000..90063) val+test, adopted WITH in-leg
plain re-baseline. First-10-batch subset reported for continuity with
3.5083. Leak future-swap at init AND post-train (tail-avg weights),
leaky reversed-scan control must fail. No early-kill (WSD).

## Bands (pre-registered, never moved)
PASS: stack tail-avg beats plain tail-avg by >0.05 AND beats best
single lever (wd01wsd, wd10cos tail-avg) by >0.02.
PARTIAL: stack beats plain >0.02 but misses either PASS band — recipe
adopted for 320 only if a single lever/stack gain >0.02, else 320 uses
plain recipe. KILL: stack gain vs plain <=0.02; lever <0.02 dead,
no sweep/rescue. Close call within 0.15 already has 2 seeds/arm.

Novelty honest: wd/WSD/tail-avg all published; factorial on 263 ours.
Compute: Kaggle Thomas free first; projected ~1.2h; AWS spend guard
committed $0, cumulative ~$150.4/$200.
