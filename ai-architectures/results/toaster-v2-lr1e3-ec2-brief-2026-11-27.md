# Toaster v2 lr 1e-3 — EC2 hedge — brief (Nov 27, 2026)

## Status: BLOCKED — no instance launched, $0 spent

The EC2 hedge did not run. The IAM user `Muse` (account 667523684737,
Open Horizons, region us-east-2) has **no EC2 permissions at all**.
`aws sts get-caller-identity` works, but every EC2 call fails with
`UnauthorizedOperation / no identity-based policy allows the action`:

- `ec2:RunInstances` — denied (dry-run confirmed)
- `ec2:DescribeInstances`, `DescribeKeyPairs`, `DescribeSecurityGroups`,
  `DescribeVpcs`, `DescribeSubnets` — all denied
- `iam:ListAttachedUserPolicies`, `ListUserPolicies`, `GetUser` — denied too,
  so the attached policy list cannot even be read

The user was created with an access key but apparently no policy was ever
attached. The connector doc's "verified Nov 27 ~01:33" only ever covered
`sts get-caller-identity`, not any EC2 action.

## Fix needed (Thomas, in the AWS console as root / account owner)

IAM console → Users → **Muse** → Permissions → Add permissions →
Attach policies → **AmazonEC2FullAccess** (simplest), or a scoped policy
allowing at least: `ec2:RunInstances`, `ec2:TerminateInstances`,
`ec2:Describe*`, `ec2:CreateKeyPair`, `ec2:CreateSecurityGroup`,
`ec2:AuthorizeSecurityGroupIngress`, `ec2:CreateTags`.
Then re-run this task — everything below is ready to go.

Note: the connector doc's standing rule says tell Thomas the instance type
and hourly cost before launching paid compute. That confirmation should be
folded into the same ask as the permission fix.

## Planned run (ready to launch once permissions land)

- **Candidate:** Toaster v2 (arXiv:2611.23648) — TTT fast weight as a 2-layer
  MLP. Flag confirmed in code: `--ttt-toaster` in
  `prototypes/torch_lab/train_comp85_charlm.py` (line 1346), layer
  `ToasterLayer` in `models.py` (line 776).
- **Command (mirror of the PC v2 run, lr changed only):**
  `python train_comp85_charlm.py --d 128 --steps 1500 --lm-data wikitext2
  --batch 64 --seed 0 --lr 1e-3 --warmup-steps 100 --lattice --causal-ttt
  --ttt-toaster` with `NVIDIA_TF32_OVERRIDE=0` (TF32 off; verify
  `tf32_matmul` / `tf32_cudnn` are false in the result JSON, as in v1).
- **Instance:** g5.xlarge (A10G), on-demand, us-east-2, ~$1.01/hr.
  Expected ~3–4 s/step at d=128 → 1500 steps ≈ 75–100 min, ≈ $1.30–1.70.
  Fallback only if g5 is unavailable: g4dn.xlarge (T4, ~$0.53/hr, ~10 s/step,
  ≈ 4 h — much worse). No p3/p4.
- **AMI:** AWS Deep Learning AMI (Ubuntu, PyTorch + CUDA preinstalled).
- **Sync:** `prototypes/torch_lab/` (2.9 MB) + `data/wikitext2-raw-v1/`
  (13 MB) to `~/ai-lab/` on the instance, preserving the repo-relative
  layout (`ROOT = .../novel-ai-architecture`, results land in
  `results/`). No credentials copied to the instance, ever.
- **Watch:** first ~500 steps closely for NaN/divergence; v1 at lr 5e-3
  went NaN at step 500 (loss 7.569 → 1.722 at step 250 → NaN at 500,
  val/test NaN, 2701.6 s on a Kaggle T4). If lr 1e-3 diverges early, kill
  it, terminate the instance, report.
- **Result target:** pull
  `results/torch-comp101-charlm-d128-wt2-causal-lr1e3-warmup100-s1500-toaster.json`
  (name per trainer suffix rules) back to
  `~/workspace/novel-ai-architecture/results/`. Bar: 3.828 (comp101 best
  clean). Below 3.828 = breakthrough, report prominently.
- **Cleanup:** terminate the instance the moment the run finishes or is
  killed; report instance-hours × rate.

## Cost

$0.00 — no instance was launched, nothing is running.
