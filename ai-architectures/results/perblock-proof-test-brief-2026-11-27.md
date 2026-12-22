# Perblock GPU proof test — launch brief (Nov 27, 2026)

## Status: READY, held for the 7pm EST launch decision

Perblock (cd-headread-perblock) is the confirmed CPU-screen lead.
GPU proof test is built and held. Launch at 7pm EST Fri Nov 27,
2026 (Kaggle quota refresh, Nov 28 00:00 UTC) on exactly ONE path.

## Candidate

- **cd-headread-perblock**, flag `--lattice-headread-perblock`
  (Python kwarg `lattice_headread_perblock`). Each lattice block gets
  its OWN zero-init projection; the head reads per-block. Supersedes
  headread-all (gap 0.275).
- CPU screen (d=64, seq 64, 200 steps, WT2): seed 0 val 8.249 /
  test 8.243, seed 1 val 8.281 / test 8.220, control 8.647 / 8.726.
  Mean gap 0.422, best two-seed screen number yet. Leak gate passed.
- Bar: **3.828** (comp101 best clean). Below = breakthrough.
  Within ~0.15 = close call, second seed before closing.

## Decision rule at 7pm EST (Thomas approved)

Check AWS quota L-DB2E81BA ("Running On-Demand G and VT instances"):
  ~/workspace/custom-connectors/custom.aws/venv/bin/aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --query "Quota.Value"
- If value > 0: launch on **AWS g5.xlarge** (see AWS path below).
  Do NOT launch on Kaggle.
- If value is still 0: launch the **Kaggle kernel** (see Kaggle path
  below). Do NOT launch on AWS.
- Never launch before 7pm EST. Never launch on both paths.

## Kaggle path (expected — AWS still blocked as of 16:01 EST)

- Kernel dir: `kaggle/kernel-comp101-wt2-d128-causal-headread-perblock/`
- Slug: `charlesblob/arch-comp101-wt2-d128-causal-headread-perblock`
- Script: `run_comp101_wt2_d128_headread_perblock.py`
  (smoke 30 steps at 5e-3, then lr probe 200 steps each at 2e-3 /
  5e-3 / 1e-2, then 1500-step headline at the best lr; TF32 off;
  asserts "headread-perblock" in ttt_layer at every stage).
- Dataset `charlesblob/arch-lab` staging dir is synced (perblock
  flag present, verified 16:00 EST). Push-kernel re-syncs + versions
  at launch.
- Launch command (at 7pm, NOT before):
  `bash kaggle/push-kernel.sh kaggle/kernel-comp101-wt2-d128-causal-headread-perblock --push`
  Then record the slug in `logs/kaggle-active.txt` so the 30-min
  tick's kaggle_busy() sees it and holds any other queue entry.
- Do NOT put this kernel in `logs/pending-pushes.txt` (the tick
  would fire it early).
- Expected runtime: probe ~600 steps + 1500 headline steps; at the
  toaster-v2 pace (~1.8 s/step) ~1h, at a slow 7 s/step ~4h.
  Well inside the 12h cap and the refreshed 30h weekly quota.
- Result file (lr tag follows the probe's best lr):
  `results/torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-headread-perblock.json`
  (pull the result JSON + log from Kaggle when the kernel completes;
  selective pull only, never full output).
- Verify TF32 off in the result JSON (`tf32_matmul` /
  `tf32_cudnn` false).

## AWS path (only if quota > 0 at 7pm)

Follow `results/headread-all-proof-test-brief-2026-11-27.md` but
swap the flag to `--lattice-headread-perblock`:
- Command: `python train_comp85_charlm.py --d 128 --steps 1500
  --lm-data wikitext2 --batch 64 --seed 0 --lr 5e-3 --warmup-steps 100
  --lattice --causal-ttt --lattice-headread-perblock`
  with `NVIDIA_TF32_OVERRIDE=0`. No lr probe on the AWS path
  (the brief: no probe needed for this comp101 variant; 5e-3 is
  the proven lr). Note: the Kaggle kernel DOES include a probe
  per the parent task; if the probe picks a different lr, that is
  the Kaggle result's lr.
- Instance g5.xlarge (A10G), us-east-2, ~$1.01/hr, ~65-100 min,
  ~$1.10-1.70. AMI ami-094e97cabf26a776c, key pair cosmo-ec2
  (~/.ssh/cosmo-ec2.pem), SG sg-0ec81d5487d82a599,
  VPC vpc-0b0c341008c905352, SSH user ubuntu.
- Sync `prototypes/torch_lab/` + `data/wikitext2-raw-v1/` to
  `~/ai-lab/novel-ai-architecture/` on the instance. No credentials
  copied to the instance.
- Terminate the instance when done. Verify TF32 off in the result
  JSON. Pull the result JSON back to `results/`.

## Housekeeping done during prep (Nov 27 ~16:00 EST)

- Removed the stale gated-queue entry
  `kaggle/kernel-comp101-wt2-d128-causal-xlstm` from
  `logs/pending-pushes.txt` (logged in `logs/pending-pushes.log`).
  xLSTM leg CLOSED fairly Nov 26 (PC proof 3.929 @ 5e-3, 4.081 @
  2e-3); the entry was held only by the quota guard and would have
  fired right after the 7pm refresh, grabbing the Kaggle GPU ahead
  of perblock. Kernel dir itself was left in place.
- The running MQAR CPU batch (64d-reset, then 64d-xlstm, 64d-focus)
  was NOT touched.

## State at prep time (16:01 EST)

- AWS quota L-DB2E81BA: 0.0. Increase denied ~14:16 EST; appeal
  (case 179580500700253) appears posted by Thomas ~14:46 EST, no
  AWS reply yet.
- Kaggle quota: 1.66h left (2h reserve holds everything until the
  refresh). Refresh Nov 28 00:00 UTC = 7pm EST tonight.
- MQAR 64-pair control LANDED 99.96% vs transformer 5.51%
  (test saturated). 64d-reset still running.
