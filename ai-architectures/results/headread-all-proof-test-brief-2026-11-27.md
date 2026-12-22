# headread-all GPU proof test — EC2 brief (Nov 27, 2026)

## Status: BLOCKED — no GPU instance can launch, $0 spent

The headread-all proof test did not run. The AWS account
(667523684737, Open Horizons, us-east-2) can launch EC2 instances,
but **only free-tier-eligible types**. Every paid type is rejected
at launch with:

`InvalidParameterCombination: The specified instance type is not
eligible for Free Tier.`

This is an account-level block, not an IAM permission problem —
unlike the earlier Toaster EC2 attempt, which was denied on
permissions. That part is now fixed: `RunInstances` dry-run passes
and real launches of free-tier types succeed.

## Evidence (all via the venv AWS CLI, user Muse)

- `sts get-caller-identity` — user Muse, account 667523684737. OK.
- `ec2:RunInstances` dry-run, g5.xlarge + DLAMI — passes
  ("Request would have succeeded").
- Real launch g5.xlarge (DLAMI ami-094e97cabf26a776c) — FAILED,
  not eligible for Free Tier.
- Real launch g5.xlarge (plain Ubuntu ami-09cdee81def788c75) —
  FAILED, same error. So it is not the AMI.
- Real launch g4dn.xlarge — not attempted live (same error class);
  dry-run passes.
- Real launch t2.micro — FAILED, same error. t2.micro is not a
  free-tier type for newer accounts.
- Real launch **t3.micro — SUCCEEDED** (i-0bf610ca0badb80b7),
  then terminated immediately. t3.micro is free-tier eligible
  in us-east-2 (along with t3.small, t4g.micro/small,
  c7i-flex.large, m7i-flex.large, t8i/t9g micro/small).
- Test instance state: shutting-down, terminated by this worker.
  It ran under a minute; $0.

## Why this happens

Accounts created on/after July 15, 2025 are on AWS's new
credit-based Free Tier plan: during the free period the account
cannot be charged, so EC2 refuses any instance type that is not
free-tier eligible — including all GPU types (g5, g4dn) and even
legacy t2.micro. GPU instances are paid types, so they are all
blocked until the account is set up for paid usage.

## Fix needed (Thomas, as account owner)

In the AWS console / billing: add a valid payment method and move
the account off the free-tier-only footing so paid EC2 instances
can launch (or confirm with AWS Support that paid usage is
enabled). Then re-run this task — everything below is ready to go.
Note the connector doc's standing rule: Thomas gets the instance
type and hourly cost before any paid launch — fold that
confirmation into the same ask.

## Planned run (ready to launch once paid EC2 is enabled)

- **Candidate:** ba-headread-all — read ALL five lattices at the
  head through one shared zero-init projection. CPU screen:
  val 8.376 / test 8.304 vs control 8.647 / 8.565 (seed 0),
  confirmed seed 1: 8.448 vs 8.726. Mean gap 0.275, best screen
  number yet, first live direction in 37 candidates.
- **Flag confirmed in code:** `--lattice-headread-all` in
  `prototypes/torch_lab/train_comp85_charlm.py` (line 1687),
  batch-12 file `scripts/cpu-screen/batch12.txt`.
- **Command (mirror of the PC Toaster v2 run, flags changed):**
  `python train_comp85_charlm.py --d 128 --steps 1500 --lm-data
  wikitext2 --batch 64 --seed 0 --lr 5e-3 --warmup-steps 100
  --lattice --causal-ttt --lattice-headread-all`
  with `NVIDIA_TF32_OVERRIDE=0` (TF32 off; verify `tf32_matmul`
  / `tf32_cudnn` are false in the result JSON — the trainer
  records them). No `--ttt-*` flag: headread is a comp101
  variant, not a TTT-layer swap. Do NOT run Toaster.
- **Instance:** g5.xlarge (A10G), on-demand, us-east-2,
  ~$1.01/hr. Expected ~2.6–4 s/step at d=128 → 1500 steps
  ≈ 65–100 min, ≈ $1.10–1.70. Fallback only if g5 is
  unavailable: g4dn.xlarge (T4, ~$0.53/hr, ~10 s/step, ≈ 4 h).
  No p3/p4.
- **AMI:** Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.12
  (Ubuntu 24.04) 20261121, ami-094e97cabf26a776c (us-east-2).
  Fallback: plain Ubuntu 24.04 ami-09cdee81def788c75 + pip
  install torch.
- **Access (already created, reuse on retry):** key pair
  `cosmo-ec2`, private key `~/.ssh/cosmo-ec2.pem` (mode 600);
  security group `sg-0ec81d5487d82a599` (`cosmo-ec2-ssh`,
  SSH 22 from 0.0.0.0/0) in default VPC vpc-0b0c341008c905352.
  Default SSH user on both AMIs: `ubuntu`.
- **Sync:** `prototypes/torch_lab/` + `data/wikitext2-raw-v1/`
  to `~/ai-lab/novel-ai-architecture/` on the instance,
  preserving repo-relative layout (ROOT is derived from the
  trainer file path; results land in `results/`). No
  credentials copied to the instance, ever.
- **Watch:** first ~500 steps for NaN/divergence; headread ran
  clean on CPU at lr 5e-3, so no lr probe is needed for this
  comp101 variant (standing fair-scoring rule: lr probe is for
  new mechanisms; 5e-3 is the proven lr here).
- **Result target:** pull the new
  `results/torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-*-headread-all.json`
  (exact name per trainer suffix rules — list `results/` after
  the run) back to `~/workspace/novel-ai-architecture/results/`.
  Bar: 3.828 (comp101 best clean). Below 3.828 = breakthrough,
  report prominently. Within ~0.15 of the bar = close call, run
  a second seed before closing.
- **Cleanup:** terminate the instance the moment the run
  finishes or is killed; report instance-hours × rate.

## Cost

$0.00 — no GPU instance was launched; the only instance that
ever existed was the t3.micro launch test, terminated within a
minute (free-tier type, $0).
