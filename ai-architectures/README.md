# Novel AI architecture burn — setup notes

Owner: Thomas. One-off run: Wed Nov 18, 2026, ~10:10 AM EST to ~6:40 PM EST.
Hard stop before the weekly token reset at 6:48 PM EST. Do NOT touch the 1B
additional tokens. Do NOT burn new-week tokens.

## Environment (checked Fri Nov 13, 2026)
- VM: Linux, Python 3.12.3, 4 CPUs, ~7.7 GB RAM, no GPU, no CUDA.
- numpy 1.26.4 and scipy 1.11.4 are present. torch was NOT installed.
- System pip packages get wiped by deployments, so do not rely on a
  system-wide torch install surviving until Nov 18.
- This workspace keeps a venv at ./venv with CPU torch if the install
  succeeded (see setup.sh). If torch is missing on Nov 18, re-run setup.sh,
  and if that fails, fall back to the pure-numpy prototypes in ./prototypes —
  they need nothing but numpy.

## Layout
- survey/ — literature notes on non-transformer architectures.
- candidates/ — one short file per proposed architecture: mechanism, why it
  could win, what would falsify it.
- prototypes/ — runnable toy tests. harness.py runs a small sequence task
  for any model in models.py and writes results to results/.
- results/ — run logs and numbers only. No invented numbers: only what
  was actually run goes here.
- logs/ — run notes from the Nov 18 burn.

## Toy tasks (CPU-friendly, minutes not hours)
1. Copy / recall: learn to copy a short sequence after a delay. Tests
   long-range memory without huge compute.
2. Parity / counting: a simple algorithmic task transformers find hard
   without chain-of-thought. Tests state tracking.
3. Small language modelling: tiny character-level text, a few thousand
   steps max. Tests general sequence modelling per parameter.

## Rules for the Nov 18 run
- Survey first, then propose, then test. Do not re-skin known models.
- Every number in results/ must come from a run in this workspace.
- If an idea fails, record it and move on. Null results count.
- Final report goes in results/final-report.md, and a short plain summary
  goes back to Thomas in the main chat.

## Smoke test (Fri Nov 13, 2026)
- Pure-numpy harness runs: gated_ssm and mlp_baseline on copy, 100 steps,
  ~0.2s each, results in results/. Both were at chance (~52%) after only
  100 steps with the crude gradients here, so training needs real work on
  Nov 18. Do NOT treat those two files as findings.
- CPU torch install was still running in the background when setup
  finished (venv ~220M, pip installing torch). If torch is missing on
  Nov 18, re-run setup.sh first, then fall back to numpy if it fails.
  Update Nov 13, 18:01: install finished, torch 2.15.0+cpu, CUDA false,
  venv now ~1.2 GB. Setup log says "setup done".
