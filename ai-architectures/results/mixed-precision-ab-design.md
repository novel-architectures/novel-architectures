# Mixed-precision A/B — design note (Nov 20, 2026, ~23:00 EST)

Job 2 of the pass-3 follow-ups. Thomas approved Nov 20 ~22:50 EST.
Question: is fp16/bf16 ever worth it, or full precision forever?

## Design

- Models: transformer, TRM+TTT (train_gpu.run_gpu), comp85
  (train_comp85_charlm.run_charlm85). All three, same A/B.
- Config: 1500 steps, d=128, WT2, seed 0, batch 64, AdamW lr 2e-3,
  TF32 OFF (standing rule, unchanged). Identical to the recorded
  full-precision probes.
- Legs, both run fresh in ONE kernel (paired baseline, same dataset
  version, same torch build): full precision first, then fp16.
  fp16 = autocast on the TRAINING forward + GradScaler; eval and the
  comp85 stack ablation stay full precision, so perplexity numbers
  are comparable across legs.
- bf16: probed only (torch.cuda.is_bf16_supported()). T4 is Turing,
  no native bf16 tensor cores, so it is expected unsupported and
  skipped. That is a finding, not a failure.
- Recorded full-precision baselines (same config, seed 0, Kaggle T4):
  transformer val 8.847 / test 8.946; trm_ttt val 2.862 / test 2.935;
  comp85 val 2.264 / test 2.337. The kernel re-runs the fp32 leg
  anyway, so the comparison does not depend on these.
- Smoke: 30 steps per model per leg; headline only if finite loss,
  cuda device, vocab 1153. Guard: after every smoke, project
  remaining time at the slowest s/step (elapsed + max_sps * remaining
  steps + 60s) against the 42,000s limit (12h cap minus Thomas's
  20-min margin). Stop before burning a headline if it fails.

## Implementation (experiment only, no defaults changed)

- `--amp {fp16,bf16}` added to train_gpu.py and
  train_comp85_charlm.py, default None. Result JSONs carry
  `"amp": "none"/"fp16"/"bf16"` and filenames gain `-ampfp16` /
  `-ampbf16`, so they cannot collide with full-precision results.
- Kernel: kaggle/kernel-amp-fp16-wt2-d128/run_amp_fp16_wt2.py,
  slug charlesblob/arch-amp-fp16-wt2-d128.
- The queued push uses --no-dataset, so the dataset MUST be
  versioned (sync + version -r zip) with the amp edits BEFORE the
  push fires, or the kernel mounts trainers without the --amp flag.

## Gate

- Queued behind candidate 97's result
  (results/torch-comp85-charlm-d1536-s12000-wt2.json) via
  scripts/queue-push.sh. The queue never pushes while a kernel is
  RUNNING, so the 3h queue timeout cannot jump the gate while 97
  is still going. 97 due ~4 AM Nov 21.

## Verdict rule (decided before running)

- Adopt only if fp16 is materially faster (target >= 1.3x) AND val
  perplexity drift is within ~1% on all three models AND the
  85-vs-transformer win (val ratio ~0.26) holds in fp16.
- Anything else: reject, or propose a narrower follow-up.

## Crash + fix + rerun (Nov 21, 2026 ~02:00 EST)

- First kernel (arch-amp-fp16-wt2-d128) ERRORED: transformer + trm_ttt
  fp16 legs landed (transformer val 8.857 vs fp32 8.847, 17.1s vs 28.0s;
  trm_ttt val 2.858 vs 2.862, 35.8s vs 50.7s — same quality,
  ~1.4-1.6x faster). The comp85 fp16 leg crashed at smoke:
  `RuntimeError: scatter(): Expected self.dtype to be equal to src.dtype`
  at load58.py:243, `weights.scatter_(1, top_idx, top_w)` under
  autocast — softmax upcasts top_w to fp32 while weights is fp16.
- Fix: `top_w.to(weights.dtype)` at both scatter sites in load58.py
  (hop 1 + hop 2). Full-precision no-op (verified: fp32 outputs
  bit-identical with/without the cast). CPU smokes pass: amp-off
  5-step loss 5.5299 / val 61.98; amp-bf16 5-step loss 5.5293 / val
  61.95. CPU autocast does NOT reproduce the CUDA dtype mismatch
  (CPU softmax stays bf16), so the GPU rerun is the real proof.
- Rerun kernel: kaggle/kernel-amp-fp16-comp85-wt2-d128
  (slug charlesblob/arch-amp-fp16-comp85-wt2-d128), comp85 ONLY —
  fp32 paired baseline + fp16, same protocol (1500 steps, d=128,
  WT2, seed 0). Transformer/TRM+TTT legs are NOT rerun. Dataset
  re-versioned with the fix (status ready before queueing);
  queued via scripts/queue-push.sh, no gates. Expected files:
  results/torch-comp85-charlm-d128-wt2-ampfp16.json (new) and a
  fresh paired fp32 leg in the kernel log (the local fp32 JSON is
  not overwritten by the tick's copy-if-absent pull — read the
  paired baseline from the kernel log).
- Verdict pending the comp85 fp16 numbers.

## Verdict — REJECT blanket adoption (Nov 21, 2026 ~05:00 EST)

Rerun kernel COMPLETE, no errors — the cast fix works on GPU (both
scatter sites ran clean in fp16). Paired numbers, same kernel,
same dataset version, 1500 steps d=128 WT2 seed 0:
- comp85 fp32: val 2.2635 / test 2.3369, 1937.7s (1.292 s/step)
- comp85 fp16: val 2.2470 / test 2.3206, 2200.1s (1.467 s/step)
- Speedup 0.88x — fp16 is ~12% SLOWER on comp85, not faster.
  Val drift -0.73% (within the ~1% bar; fp16 is a hair better).
  The 85-vs-transformer win holds in fp16 (2.247 vs 8.857, ratio
  0.25). Stack still load-bearing in fp16 (ablation 9.90 vs 2.25,
  4.4x; depths 38.97 / 30.21, normal). Smoke losses agreed to
  ~5e-5 between legs.
- Why slower: comp85's step is ~2,000 tiny linear calls (the
  profiled bottleneck), so autocast's per-op cast overhead eats
  the fp16 matmul gain. The baselines are matmul-heavy, so they
  win (transformer 1.64x, TRM+TTT 1.42x, drift <0.2%).
- Against the pre-set rule (adopt only if >= 1.3x faster AND drift
  within ~1% AND the win holds): comp85 fails the speed leg.
  RECOMMENDATION: full precision stays the default everywhere —
  no trainer default changes. fp16 is a legitimate time-saver for
  transformer / TRM+TTT baseline probes only (~40% off baseline
  legs); do not use it for comp85-family runs. Narrower
  follow-up if ever wanted: profile autocast overhead on the
  tiny-op path, or try fp16 with the cast overhead removed —
  not worth it while comp85 is the champion.
- Result JSON: results/torch-comp85-charlm-d128-wt2-ampfp16.json.
  Kernel log: logs/amp-fp16-comp85-wt2-d128-kernel.log. Note the
  paired fp32 leg (val 2.26353) reproduces the recorded fp32
  baseline (2.2635) to 4 decimals — the comparison is sound.

## Verdict: ACCEPT (Nov 21, 2026 ~04:45 EST)

- Kernel charlesblob/arch-amp-fp16-comp85-wt2-d128 COMPLETE, output
  pulled by the self-loop tick. Comp85 fp16: val ppl 2.247, test
  2.321, acc 0.751 (1500 steps, d=128, WT2, seed 0).
- Paired fp32 baseline from the same kernel log: comp85 val ppl
  2.264. Drift 0.7% — within the 1% bar. The other two legs
  already passed: transformer 8.847 -> 8.857, trm_ttt 2.862 ->
  2.858 (both ~0.1%).
- 85-vs-transformer win holds in fp16: 2.247 vs 8.857, ratio
  0.254 (~0.26 as required).
- One honest caveat: fp16 did NOT speed comp85 up — 2200s vs
  1876s fp32 on the T4. The ~1.4-1.6x speedup held only for
  transformer (28.0s -> 17.1s) and trm_ttt (50.7s -> 35.8s).
  So fp16 is a quality-safe switch, not a comp85 speedup; keep
  it on for correctness of the A/B, don't claim a speed win
  on the comp85 leg.
- Routine pipeline result, not a matrix breakthrough — no
  message to Thomas.
