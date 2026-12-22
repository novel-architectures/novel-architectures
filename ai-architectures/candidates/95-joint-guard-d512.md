# Candidate 95 — joint guard at d=512 (the scale guard)

> Numbering note: numbers verified free in the local list (`candidates/`)
> — the list ends at 94. This is the exact-test guard for Matrix 30's
> scale-up (94). It runs at d=512, NOT at the probe's d=1536 — see the
> sizing note below. That mismatch is recorded here on purpose, not
> hidden: the "exact tests at full scale" claim stays open.

## Name
Joint guard at d=512 (85's exact legs at 12M params)

## Core mechanism (in plain words)
The same 59 falsifier as every joint guard (MQAR + reverse-copy +
parity at 16/32/64, sweep at 64 pairs, read/stack/register
ablations), run on the same Comp85Model as 94, at the largest d the
local CPU can finish in a day.

## Why d=512, not d=1536 (worked out before running)
- The joint trainer (train_comp85_joint.py) is CPU-only — it takes
  no --device flag and builds the model without .to(device).
- CPU per-step cost fits s/step ≈ 1.5 + 4e-5·d² from the recorded
  guards (d=64: 1.58 s/step, 3166.7s; d=100: 1.92 s/step, 3830s;
  d=110: 1.86 s/step, 3713.9s; d=128: ~2.0 s/step, ~3800-4500s).
  Projected 2000-step totals: d=256 ≈ 2.3h, **d=512 ≈ 6-7h**,
  d=1024 ≈ 24h, d=1536 ≈ 38h. d=512 is the largest guard that
  finishes inside a day on this box, with checkpoint resume
  (--resume --ckpt-interval 500) and the self-loop watching it.
- A GPU joint guard at d=1536 would need a new
  train_comp85_joint_gpu.py (the comp68 GPU joint trainer is the
  template). That is a real code build with its own smoke + debug
  cycle; it is logged here as the follow-up if 94 passes, not
  committed in this matrix. The guard bars are far from chance
  (MQAR chance 1.6%, rcopy chance 6.25%, parity chance 50%), so a
  GPU pass would be decisive — but the code does not exist yet.

## What would falsify it (a test that could kill it)
- Local CPU, --force-cpu, d=512, 2000 steps, seed 1, 59 falsifier
  verbatim: rcopy >= 90% AND MQAR > flat transformer 46.7% AND
  parity 100% at 16/32/64; sweep >= 40% at 64 pairs; ablations
  clean (read kills only MQAR, stack kills only rcopy, register
  kills only parity).
- Any leg fails = the architecture does NOT hold its exact tests at
  12M params, and 94's LM number is a WEAKENED PASS at best.
- Smoke: 200-step joint smoke first (finite loss, rcopy > 6.25%,
  projected total < 10h). If the smoke projects > 10h, drop to
  d=256 (the originally specced 94 guard, ~2.3h) and record the
  drop here — do not grind a 38h run.
- Launch order: AFTER 93's joint guard (d=128 seed 1, Matrix 29's
  last leg) finishes — one trainer at a time on the box, never two.

## Prototype plan
- No new model code: train_comp85_joint.py --d 512 --steps 2000
  --seed 1 --resume --ckpt-interval 500, 200-step smoke first.
- Params recorded BEFORE running: Comp85 d=512 vocab 64 (joint
  vocab) — compute from the trainer's result JSON at run time; the
  WT2-vocab figure is 11,906,858 for reference (the joint model is
  smaller: vocab 64, not 1153).
- Cost: ~6-7h local CPU, background, checkpoint-resumed.

## Sources
- Candidate 85 joint (Nov 19-20, 2026): seed 1 MQAR 89.77%,
  seed 2 MQAR 91.70%, rcopy 100%, parity 100% both seeds.
- Candidate 88 joint guard (Matrix 28): d=192 MQAR 90.7%, rcopy
  100%, parity 100%.
- Candidate 90 joint guard (Matrix 28): d=100 MQAR 90.8%, rcopy
  99.9%, parity 100%.

## Result (fill in only after running it)

**Verdict: NOT RUN — designed Nov 20, 2026, launches after 93's joint guard finishes.**
