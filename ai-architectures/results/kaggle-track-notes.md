# Kaggle GPU track — notes (WT2 d=128 LM probe + 68-joint d=128)

Running log. Section: results/kaggle-track-section.md (coordinator merges).

## Claims

- 2026-11-17 ~16:45 EST: claimed both jobs in comms/tasks.md (commit
  d0ca433, merged 8b2c790). Verified unclaimed at spawn; did not touch
  53, 60, 61, 62, 65, 67, 70, 71.

## Build

- `prototypes/torch_lab/train_gpu.py`: device-aware charlm runner
  (mirrors `train.py` run() charlm path). Local 5-step CPU dry run:
  transformer d=128 WT2, vocab 1153, val/test paths OK, 54.1 s.
- `prototypes/torch_lab/train_comp68_joint_gpu.py`: generated from
  `train_comp68_joint.py` by `kaggle/build_comp68_gpu.py` (every
  replacement asserted; diff reviewed — only intended changes).
  Local 5-step CPU dry run (d=64, seed 1): full eval path incl.
  ablations + stack diag + sweep, 27.8 s. (Dry runs are bundle
  validation only, 5 steps each — no local training; the local CPU
  belongs to matrix 22.)
- Kernels: `kaggle/kernel-wt2-d128/run_wt2.py`,
  `kaggle/kernel-comp68-d128/run_comp68.py` (pattern from
  matrix-18 run_58b.py: TF32 off, assert cuda, copy dataset root to
  /kaggle/working/lab, smoke then headline, print DONE JSONs).
- Dataset charlesblob/arch-lab: v4 -> v5 -> v6 -> v7 (see failures).

## Failures (all fixed, in order)

1. v1 kernels: dataset v4 mounted but contained only 3 top-level
   files — the Kaggle CLI's dir-mode defaults to `skip`, so `data/`
   and `prototypes/` were silently dropped. Fix: re-upload with
   `-r zip` (v5); Kaggle extracts the zips server-side (verified in
   the files listing).
2. v2 kernels: `torch.device("cuda") != torch.device("cuda:0")` —
   my own device assert was too strict (both kernels died in ~15 s
   on it, model correctly on cuda:0, 596,968 params for comp68
   d=128). Fix: compare type + index, None index = any (v6).
3. WT2 v3: the lab copy rooted at /kaggle/input instead of
   /kaggle/input/arch-lab — the glob `/kaggle/input/**/train_gpu.py`
   hit the stray top-level copy of train_gpu.py I had added to
   kaggle/dataset/ first, so ROOT_SRC went two levels too high.
   (The downloaded output tree proved it: data/ WAS in the bundle,
   at lab/charlesblob/arch-lab/data/.) Fix: removed the stray
   top-level file, glob now pins
   `**/prototypes/torch_lab/train_gpu.py` + asserts exactly one hit
   (v7). Comp68 was unaffected (its file exists only under
   prototypes/torch_lab/).

## Runs

- WT2: v4 pushed after v7 ready, COMPLETE 2026-11-17 ~22:12Z (wall
  ~7 min incl. smokes). transformer val ppl 8.847 / test 8.946
  (28.0 s); trm_ttt val ppl 2.862 / test 2.935 (50.7 s); ratio
  0.323 valid / 0.328 test — HOLD vs both bars (brief <=0.39,
  spec <=0.36). Tesla T4 cuda:0, TF32 off, torch 2.11.0+cu130,
  vocab 1153. JSONs in results/: torch-transformer-charlm-d128-wt2.json
  + torch-trm_ttt-charlm-d128-wt2.json.
- Comp68 d=128: v3 pushed after v6 ready, COMPLETE 2026-11-17
  ~22:52Z (wall ~54 min incl. 200-step smoke). Headline (2000
  steps, seed 1, d=128): rcopy 99.98%, MQAR 91.93%, parity 100%
  at 16/32/64, sweep 62.33% at 64 / 35.12% at 128 — family bar
  PASS, sweep PASS, parity PASS, all three dissociations clean.
  vs d=64 joint (rcopy 99.3%, MQAR 89.2%, sweep 61.5%): MQAR
  +2.7 pts nominally beats d=64, but inside the 5-pt close-call
  band and cross-device, so the width clause is PROVISIONAL —
  needs a CPU d=128 run to decide. No cliff (contrast
  ttt_delta_hybrid d=128: MQAR 1.8%, NaN). Gold split survives
  with a new shape (push 92.7% / noop 56.5% / pop 87.9% vs d=64
  50.4% / 88.8% / 81.9%). Tesla T4 cuda:0, TF32 off, 596,968
  params, 2315.7 s train. JSONs in results/:
  torch-comp68-joint-d128-seed1.json (+ -s200 smoke).
- Both kernels print MODEL DEVICE + BATCH DEVICE and assert them;
  result JSONs carry device/device_name/tf32 fields.
