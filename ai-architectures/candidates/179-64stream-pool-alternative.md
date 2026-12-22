# Candidate 179 — the 64-stream pool alternative (SUPERSEDED, recorded as fallback)

Status: measured, NOT the chosen repair. Q-design-180 (Dec 6 ~21:05 EST) chose
re-spread K=25 + dual eval as deviation (g); the spec, screen script, QUEUE
row, and probe were all updated to respread by the repair agent
(Q-impl-179-repair, in progress). This file records the competing fix so it
is not lost: if respread fails its own pre-registered bar at K=25 and at the
K=10 fallback, the 64-stream pool is a measured alternative that already
passes the same bar at 200 steps on seq-64.

Do NOT merge the two designs. They test different things: the pool keeps one
uninterrupted carry chain per stream for the whole leg (100 consecutive
windows at seq-64); respread resets state to zero every 25 steps, so the
carry chain is capped at 25 windows. A PASS under one is not a PASS under
the other.

## The fix (implemented, then superseded)

`_SeqStreams` in `prototypes/torch_lab/train_hnet_charlm.py` was changed from
8 fixed streams (one per batch row) to a pool of N parallel streams with
round-robin rotation: each step takes the next 8 streams in rotation, each
stream advances one window per visit. State carries across window boundaries
within a stream; reset only at leg start / corpus wrap / file boundary.
The (d) derangement is over all N streams, seeded per leg. 0 added params,
flags-off bit-identical (probe-verified before the respread edit).

- N=64 first (leg: 800 steps x 8 x 64 = 409,600 chars, protocol v2). At
  seq-64 each stream gets 100 consecutive windows (6,400 chars); at seq-256,
  25 windows.
- Eval: `_eval_lm` sequential mode runs max(10, 2*N//B) batches (N=64, B=8
  -> 16 batches, 128 windows, every stream visited twice, half the eval
  windows warm). Warm-only bucket-1 is per-row (from `_SeqStreams.last_warm`).
- Result JSON gains `seq_eval_batches`. `--hnet-seq-streams` help updated
  (later overwritten by the respread help text — see below).
- `prototypes/torch_lab/probe_179_grad.py`: sequential runs use N=64/batch 8;
  derangement checks over 0..63 for seeds 0/1; random-mode assembly check
  drives the pool through one full rotation (8 batches) then reads the 9th
  batch's init against stored states. NOTE: the probe file has since been
  rewritten by the repair agent for respread mechanics — the pool probe
  assertions below refer to the pre-respread probe, log
  `logs/probe-179-grad-g64.log` (also copied over `logs/probe-179-grad.log`).
- `prototypes/torch_lab/eval_179_seq_vs_random.py`: accepts optional third
  arg N (default 64). Untouched by the respread work.

Invocation now requires the respread default to be switched off explicitly
(the trainer now defaults `--hnet-seq-respread-k` to 25 — see landmine
below):

```
--hnet-seq-streams 64 --hnet-seq-respread-k 0
```

## Measured: 200-step trend diagnostic, code, seed 0, OMP=3, seq-64

Same method as deviation (f). All four legs exit 0 (script
`/tmp/diag179-g64.sh`, log `logs/diag179-g64.log`).

| arm | sequential (pool-64) | random | total gap |
|-----|----------------------|--------|-----------|
| (a) | val 7.1418 (CE 1.9660), train loss 1.8832 | val 7.3008 (CE 1.9880), train 1.8939 | **-0.0220 nats** (-0.159 ppl) |
| (b) | val 6.7013 (CE 1.9023), train loss 1.7745 | val 6.7800 (CE 1.9140), train 1.8320 | **-0.0117 nats** (-0.079 ppl) |

Both within the +/-0.10 nats criterion (and negative — sequential reads
slightly BETTER than random on val). Compare the 8-stream build: (a) +0.336,
(b) +0.378 nats. The fix closes the gap at 200 steps on seq-64.

Train-vs-eval decomposition (`eval_179_seq_vs_random.py` on the saved
sequential checkpoints, N=64):

| arm | train component | eval component (val) | eval component (test) |
|-----|-----------------|----------------------|-----------------------|
| (a) | +0.0599 nats (seq-trained worse under random eval: CE 2.0479 vs 1.9880) | -0.0820 nats (seq eval reads easier: 7.1418 vs 7.7519 random-eval) | +0.0162 nats |
| (b) | +0.0713 nats (1.9853 vs 1.9140) | -0.0830 nats (6.7013 vs 7.2812) | +0.0136 nats |

Read it honestly: the total val gap is small because a real training penalty
(+0.06/+0.07 nats, much smaller than the 8-stream +0.316 but nonzero)
cancels against a val-eval sampling offset (-0.08 nats, consistent across
both arms, so it is a property of the 64 val stretches, not the model).
The test split shows the eval offset flips sign (+0.015): sampling noise
across splits is of order +/-0.08 nats on val. The 800-step total is NOT
directly measured — the screen's tripwire (kept, in nats, against
offset-adjusted anchors) is the check that catches it if the cancellation
breaks at 800 steps. Test-split totals, for completeness: (a) seq 7.2775 vs
rand 6.7224 (+0.079 nats); (b) seq 6.7797 vs rand 6.3792 (+0.061 nats).

Probe (pool build, pre-respread edit): PROBE PASS
(`logs/probe-179-grad-g64.log`). (b) reproduces 169(c) exactly (params
1,183,952/1,064,111; 5-step 11.392->6.609 WikiText / 10.608->5.750 code);
derangements valid for seeds 0/1 over 0..63; random-mode assembly
mismatches: none; lookahead diff 7.427e+00; (b)-sequential 5-step code
10.608->5.661 (final gap -0.089 vs random, within +/-0.50), WikiText
11.392->6.537 (-0.071); (c)/(d) code 5.661/5.623. Honest note: at 5-step
scale (c) cannot differ from (b) in training — no stream is revisited
within 5 steps (first revisit is step 8); the carry evidence at probe
scale is the Part 2 window-2 assertions; the carry fires in the 200-step
diagnostic (25 visits/stream at seq-64).

## NOT completed (superseded before finishing)

- Seq-256 200-step diagnostic: script `/tmp/diag179-g64-256.sh` launched,
  leg 1 ((a) seq) killed at 21:36 EST with the kill wave below; legs 2-4
  never ran (leg 2 failed fast on the respread-validation landmine, see
  below). Seq-256 offsets were NOT measured — do not assume the seq-64
  offsets apply there.
- Smoke30s under the pool protocol: script `/tmp/smokes179-g64.sh` killed
  at the ctrl leg (21:36 EST). The smoke JSONs on disk are still the OLD
  8-stream values (ctrl 15.0259, (a) 18.8605, (b) 20.3158, (c) 20.3414,
  (d) 20.9879; wt (a) 13.9421, (b) 13.2136, (c) 13.1508); backups in
  `/tmp/smoke30-8stream-backup/`. The 30-step trend decomposition ((a)/(b)
  smoke checkpoints) never ran.
- Leak gates under the pool protocol: not re-run. (The leak-check cuts are
  self-contained crafted B=2 batches and do not use `_SeqStreams`, so the
  pool change alone does not touch the gate path — but this was not
  re-verified after the respread edit.)
- Spec deviation (g), screen-script anchors, and QUEUE.md were NOT updated
  for the pool design — the spec/screen/QUEUE already carry the respread
  deviation (g). No tripwire anchors were computed for the pool design.
  Had it proceeded, the honest anchor rule was: anchors = random anchors
  adjusted by the measured 200-step offsets (seq-64: (a) 4.4976 x
  exp(-0.0220) = 4.3997, (b) 4.3220 x exp(-0.0117) = 4.2718; seq-256
  unmeasured).

## The respread repair's first number (for comparison, read 21:52 EST)

`results/cpu-screen-179-a-respread200.json`: val (random eval) 8.7129 vs
random anchor 7.3008 -> training gap **+0.1769 nats**, above the repair's own
pre-registered bar of <=+0.10 nats per arm. Sequential-eval offset +0.0067
nats (val_seq 8.7717). Respready count 7 (200/25 = 8 blocks). The (b) leg
had not landed as of 21:52 EST. If (b) lands similar, the pre-registered
fallback is K=10. On the pure-training comparison at 200 steps, the pool
(+0.06/+0.07 nats) beats respread-25 (+0.18 nats) — that is why this file
exists: the pool is the fallback if K=10 also fails the bar.

## Kill wave, 21:36 EST Dec 6 (02:36 UTC Dec 7) — cause unknown

At 21:36:17 EST every 179-trainer process on the VM died with exit 143
(SIGTERM) in the same minute: my diag256 leg 1 and ctrl smoke, and the
other agent's 30-step zz-test (`--hnet-seq-streams 8
--hnet-seq-respread-k 25`, result never landed). Both driver scripts
(`diag179-g64-256.sh`, `smokes179-g64.sh`) then also vanished — no DONE
lines, no further legs. Cause not established: no OOM (oomKills 0), no
command of mine sent a kill. Possibly a broad `pkill -f 179` (which would
match both agents' jobs and the scripts) or a runtime reap. Do not assume;
if it recurs, check `ps` first and look for who holds the kill. My scripts
were NOT relaunched — relaunching would have contended with the repair
agent's in-flight verification and risked a second kill wave.

## Landmine in the current trainer (flag for the repair agent)

`--hnet-seq-respread-k` defaults to 25 (argparse line ~4045 and the
`run_hnet` signature default), while the validation at ~line 2020 raises
`--hnet-seq-respread-k needs --hnet-seq-streams` whenever respread_k is
truthy and no streams are given. Net effect: EVERY random-mode hnet
training run through the CLI now exits 1 unless `--hnet-seq-respread-k 0`
is passed explicitly. The respread design's own tripwire uses dual eval
inside sequential legs, so it is not blocked — but any future random-mode
training run (probe random checks through `run_hnet`, re-measuring a
random anchor, a random-mode diagnostic) will fail silently-fast (exit 1
in ~20 s) until the default is fixed to 0 or the validation is made
explicit-flag-only. The `_SeqStreams` constructor default is already 0;
the 25 lives only in the CLI/`run_hnet` defaults. This file's pool design
is unaffected (it passes k=0 explicitly) but the probe's random-mode
assertions must be re-checked against the current file before anyone cites
a PROBE PASS.

## Files

- This note: `candidates/179-64stream-pool-alternative.md`
- Pool code (still in the trainer, inactive under the respread default):
  round-robin `_SeqStreams`, per-row `last_warm`, derangement over N,
  `seq_eval_batches` in result JSONs. Invoke with
  `--hnet-seq-streams 64 --hnet-seq-respread-k 0`.
- Diagnostic results: `results/cpu-screen-179-a-seq200-g64.json`,
  `cpu-screen-179-a-rand200-g64.json`, `cpu-screen-179-b-seq200-g64.json`,
  `cpu-screen-179-b-rand200-g64.json`; checkpoints
  `checkpoints/cpu-screen-179-{a,b}-seq200-g64-final.pt`; logs
  `logs/diag179-g64.log`, `logs/probe-179-grad-g64.log`.
- Scripts (not re-runnable as-is without the k=0 flag and a check that no
  other 179 job is running): `/tmp/diag179-g64.sh` (done),
  `/tmp/diag179-g64-256.sh` (killed leg 1), `/tmp/smokes179-g64.sh`
  (killed at ctrl).
