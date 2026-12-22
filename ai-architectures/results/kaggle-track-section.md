# Kaggle GPU track — section (WT2 d=128 LM probe + 68-joint d=128)

> Status at writing (Tue Nov 17, ~17:55 EST): BOTH JOBS DONE. Job 1:
> crown holds at width (ratio 0.323, both bars). Job 2: 59's
> falsifier passes at d=128; the width clause is provisional
> (MQAR +2.7 pts, inside the close-call band, cross-device). Both
> jobs ran on Kaggle Tesla T4 GPUs (charlesblob account) — nothing
> ran on the local CPU, which belongs to matrix 22. GPU numbers are
> NOT drop-in comparable to the CPU table: a close call (within ~5
> pts of a bar) gets decided on CPU.

## Setup (both jobs)

- Account charlesblob, dataset charlesblob/arch-lab v7 (v4 silently
  dropped the `data/` and `prototypes/` subdirectories — the Kaggle
  CLI's dir-mode defaults to `skip`; v5 re-uploaded with `-r zip`,
  v6 fixed the device assert, v7 removed a stray top-level
  train_gpu.py that mis-rooted the WT2 lab copy). TF32 OFF (matmul +
  cudnn) in every kernel; the model and first-batch devices are
  printed and asserted in the run, and device + TF32 state are
  recorded in every result JSON (the LoL lesson: a bundle that prints
  cuda=True but never calls `.to(DEVICE)` runs on CPU).
- Three failures cost three kernel versions before anything ran:
  v1 died on the v4 dataset missing the new files; v2 died in ~15 s
  on a `torch.device("cuda") != torch.device("cuda:0")` assert (the
  comparison is False; the fixed check compares type + index, with a
  None index matching any index); WT2 v3 died on the lab copy
  rooting at /kaggle/input instead of /kaggle/input/arch-lab (the
  file glob hit the stray top-level train_gpu.py first). Full log in
  results/kaggle-track-notes.md.
- Kernel slugs: `arch-wt2-d128-lm-probe`, `arch-comp68-joint-d128`.
  Bundles: `kaggle/kernel-wt2-d128/run_wt2.py`,
  `kaggle/kernel-comp68-d128/run_comp68.py`; GPU trainers
  `prototypes/torch_lab/train_gpu.py` (job 1, mirrors `train.py`
  charlm path + device moves) and
  `prototypes/torch_lab/train_comp68_joint_gpu.py` (job 2,
  mechanically generated from `train_comp68_joint.py` by
  `kaggle/build_comp68_gpu.py`, every replacement asserted).
  Local dry runs (5 steps each, CPU, bundle validation only):
  both modules ran the full eval path without error.

## Job 1 — WikiText-2 d=128 LM probe: CROWN HOLDS AT WIDTH

Falsifier (brief): the LM crown holds at width iff the ppl ratio
trm_ttt/transformer ≤ 0.39 (the Tiny Shakespeare d=64 ratio; on WT2
d=64 it was 0.394 — a weakened hold). The probe spec
(`survey/wikitext2-probe.md`) sets the d=128 bar stricter, ≤ 0.36
(TS d=128 ratio 2.77/7.77 = 0.357). Verdict is given against both:
the brief's bar governs this job, the spec's bar is reported
alongside because it is the stricter written standard.

| model | steps | d | valid ppl | test ppl | valid acc | train loss | time |
|---|---|---|---|---|---|---|---|
| transformer | 1500 | 128 | 8.847 | 8.946 | 36.2% | 2.196 | 28.0 s |
| trm_ttt | 1500 | 128 | 2.862 | 2.935 | 66.2% | 1.066 | 50.7 s |

- Ratio trm_ttt/transformer: **0.323 valid** (0.328 test) —
  **HOLD against both bars** (≤ 0.39 brief, ≤ 0.36 spec).
- Device: Tesla T4, cuda:0, TF32 off (matmul + cudnn), torch
  2.11.0+cu130, union vocab 1,153, seed 0, AdamW lr 2e-3.
  JSONs: `torch-transformer-charlm-d128-wt2.json`,
  `torch-trm_ttt-charlm-d128-wt2.json`. Kernel v4, wall ~7 min
  including 30-step smokes (smoke losses 3.54/3.56, finite, on cuda).
- Reading: the crown does not just hold at width, it strengthens.
  At d=64 the WT2 ratio was 0.394 (missed 0.39 by 0.004, weakened
  hold); at d=128 it is 0.323, comfortably inside both bars, and
  the relative margin (67.7% lower) is now wider than on Tiny
  Shakespeare at d=128 (2.77 vs 7.77, 64.3% lower). The d=64
  "Shakespeare-flattered" worry does not survive width: trm_ttt's
  LM advantage over the transformer is, if anything, larger on
  WikiText-2 at d=128 than on Tiny Shakespeare. Absolute
  perplexities are not comparable across corpora (chance ppl =
  vocab size: 65 on Shakespeare vs 1,153 on WikiText-2) — only the
  within-corpus ratio is interpretable, and it is the ratio that
  holds. Single seed; the spec requires no second seed for the
  probe. This probe does NOT replace Tiny Shakespeare — all
  existing falsifiers stay calibrated to it.

## Job 2 — 68-joint at d=128: PASSES 59's FALSIFIER, WIDTH CLAUSE PROVISIONAL

Falsifier: rcopy ≥ 90% AND MQAR > 46.7% AND parity len 32 > 80% in
one model (59's joint falsifier), PLUS the d=128 numbers must beat
the d=64 joint numbers (rcopy 99.3%, MQAR 89.2%, parity 100%, sweep
61.5% at 64) on at least the MQAR leg.

| | rcopy | MQAR | parity 16/32/64 | sweep 64 | sweep 128 | time |
|---|---|---|---|---|---|---|
| 68 joint d=64 (CPU, matrix 21) | 99.3% | 89.2% | 100% | 61.5% | 34.6% | 3026.0 s |
| 68 joint d=128 (GPU, this track) | 99.98% | 91.9% | 100% | 62.3% | 35.1% | 2315.7 s |

- Family bar: **PASS** — rcopy 99.98% (≥90%), MQAR 91.9%
  (>46.7%), parity len 32 100% (>80%). Sweep bar PASS (62.3% at 64
  ≥40%), parity bar PASS-100-AT-16-32-64. Double dissociation all
  clean: read-zero → MQAR 1.8% (rcopy 99.98%, parity 100%
  untouched); stack-zero → rcopy 6.3%; register-frozen → parity
  len 32 48.6%. Smoke (200 steps) passed first: rcopy 86.3%, MQAR
  82.4%, parity 100%, sweep 46.1% at 64, smoke_pass TRUE.
- Device: Tesla T4, cuda:0, TF32 off (matmul + cudnn), torch
  2.11.0+cu130, 596,968 params, seed 1, 2000 joint steps. JSONs:
  `torch-comp68-joint-d128-seed1.json` (+ `-s200` smoke). Kernel
  v3, wall ~54 min (smoke + headline + evals).
- Width clause: MQAR 91.9% vs d=64's 89.2% is **+2.7 pts —
  nominally beats d=64 on the MQAR leg, but PROVISIONAL**. The gap
  sits inside the 5-pt close-call band AND crosses devices (GPU
  vs CPU), so per the track rule the "width helps recall" claim is
  not established — a CPU d=128 run would decide it. Same caveat
  for rcopy (+0.7) and sweep-64 (+0.8): all three legs move up a
  little, none by a decisive margin. What the run does establish
  is the negative: no cliff. Unlike ttt_delta_hybrid at d=128
  (MQAR 1.8%, NaN), the 68 joint scales cleanly — every leg holds
  or improves, the gold circuit survives (input push 92.7%, mid
  noop 56.5%, output pop 87.9%), entropy at step 600 is 0.885,
  floor active 76.0% of eligible steps, mean depth 15.41.
- Mechanism note: the gold split changed shape at width. Input
  push rose 50.4% → 92.7% and mid noop fell 88.8% → 56.5% — the
  d=128 controller pushes through much of the filler window —
  while output pop held (81.9% → 87.9%) and rcopy stayed at
  99.98%. The stack is doing more work in the middle at d=128
  without hurting the task; whether that is a genuinely different
  circuit or the same circuit with a lower noop threshold is not
  decided by this run.
- Verdict: **PASS on 59's falsifier at d=128** (the composition
  holds at width from seed 1's passing init, same weakened-pass
  status as d=64 — the stack is still init-dependent, seed 0
  failed the gate). The width-beats-d=64 clause is met nominally
  on MQAR but within the close-call band, so it is recorded as
  provisional pending a CPU deciding run.

## Run table

| job | steps | headline numbers | device | time |
|---|---|---|---|---|
| WT2 transformer | 1500 | valid ppl 8.847, test 8.946 | Tesla T4, TF32 off | 28.0 s |
| WT2 trm_ttt | 1500 | valid ppl 2.862, test 2.935, ratio 0.323 | Tesla T4, TF32 off | 50.7 s |
| 68-joint d=128 smoke | 200 | rcopy 86.3%, MQAR 82.4%, parity 100%, sweep 46.1% at 64 | Tesla T4, TF32 off | 238.9 s |
| 68-joint d=128 | 2000 | rcopy 99.98%, MQAR 91.9%, parity 100%, sweep 62.3% at 64 | Tesla T4, TF32 off | 2315.7 s |

## Job 2b — 68-joint at d=128: CPU DECIDING RUN LANDS (Kaggle CPU, seed 1)

Kernel `andyrew09/comp68-d128-cpu` (145692665) COMPLETE ~21:37 EST, after three local launches died on the same run. Single-file `main.py` bundle, 200-step smoke first inside the kernel, then the 2000-step headline. Device: Kaggle CPU, torch 2.11.0+cpu, TF32 off, 596,968 params, seed 1, 2000 joint steps. Wall ~77 min (smoke 356.1 s + headline 3578.4 s + evals). JSONs: `torch-comp68-joint-d128-seed1-cpu.json` (+ `-s200` smoke).

| | rcopy | MQAR | parity 16/32/64 | sweep 64 | sweep 128 | time |
|---|---|---|---|---|---|---|
| 68 joint d=64 (local CPU, matrix 21) | 99.3% | 89.2% | 100% | 61.5% | 34.6% | 3026.0 s |
| 68 joint d=128 (Kaggle GPU) | 99.98% | 91.9% | 100% | 62.3% | — | 2315.7 s |
| 68 joint d=128 (Kaggle CPU, deciding) | 99.94% | 91.89% | 100% | 61.86% | 34.86% | 3578.4 s |

- Smoke (200 steps) passed first: rcopy 75.41%, MQAR 82.81%, parity 100%, sweep 46.08% at 64 — matches the local CPU dry-run smoke (MQAR 82.6%), so CPU-on-CPU comparability holds across the torch 2.11/2.15 minor-version drift.
- Headline: rcopy 99.94%, MQAR 91.89%, parity 100% at 16/32/64, sweep 61.86% at 64 (34.86% at 128). All three dissociations clean (read-zero → MQAR 1.9%; stack-zero → rcopy 6.3%; register-frozen → parity 48.6%). Gold split survived (input push 94.1% / mid noop 63.5% / output pop 78.9%). Entropy at step 600 is 0.879, floor active 75.7% of eligible steps, mean depth 17.17. Family, sweep and parity bars all PASS.
- **Verdict: PASS on 59's falsifier at d=128 on CPU** — same weakened-pass status as d=64 (init-dependent, seed 0 failed the gate). **Width clause: FAILS as a decisive claim.** CPU-on-CPU, MQAR beats d=64 by +2.7 pts (91.89% vs 89.2%), rcopy +0.6, sweep-64 +0.4, sweep-128 +0.3 — every leg moves up a little, none by the >5 pts the clause demands, all inside the close-call band. The cross-device caveat is gone and the gap did not widen: "width helps recall" is NOT established. What the run does establish is the negative: no cliff — the composition holds at width, every leg holds or improves slightly.
