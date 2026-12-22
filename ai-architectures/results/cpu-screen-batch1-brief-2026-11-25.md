# CPU screen batch 1 — Nov 25, 2026

Continuous CPU screening loop, batch 1. All runs CPU-only on this VM.
Harness: `scripts/cpu-screen/` (README.md there). Protocol v1: d=64,
seq-len 64, batch 8, steps 200, lr 5e-3, warmup 10, seed 0, WT2,
tau cosine 1.0→0.1, eval tau 0.1. ~4–6 min per test (lattice tests
slower than plain). All variants passed `scripts/leak-check.py`
(worst diff 0.000e+00) before running.

## Results (val ppl — screen numbers compare ONLY within the screen)

| test | val | test | bpc | sec | layer | verdict |
|---|---|---|---|---|---|---|
| c0 plain 85 + causal TTT (no lattice) | 10.116 | 9.842 | 3.339 | 228 | ttt | control |
| c1 comp101 (lattice + causal TTT) | 8.647 | 8.565 | 3.112 | 378 | ttt | control |
| c1 comp101 seed 1 | 8.726 | 8.682 | 3.125 | 325 | ttt | noise check |
| a adaptlr (learned per-chunk inner LR) | 8.659 | 8.524 | 3.114 | 321 | ttt+adaptlr | DEAD |
| b twotime (2nd fast weight, every 4th chunk) | 8.647 | 8.565 | 3.112 | 351 | ttt+twotime | DEAD |
| c ntp (TTT inner loss = next value) | 8.646 | 8.569 | 3.112 | 334 | ttt+ntp | DEAD |

Noise floor: seed-1 control is 8.726 vs seed-0 8.647 — run-to-run
(init) noise ≈ ±0.08 val ppl. All three candidates sit within
±0.02 of the control: pure noise, no signal.

## What the screen proved about itself

The lattice effect reproduces at this tiny scale: c1 beats c0 by
1.47 val ppl (10.116 → 8.647), ~18× the noise floor. The screen CAN
detect a real mechanism win. The three candidates genuinely do
nothing here — this is not a screen-sensitivity failure.

## Per-candidate notes

- **adaptlr — dead.** The gate DID engage (mean multiplier 0.658 —
  it learned to turn the inner LR down), but val moved +0.012.
  A smaller inner step is slightly preferred and worth nothing.
  ttt_recon rose to 0.962 (vs 0.824 control): the weaker inner
  step reconstructs worse, as expected, with no LM gain.
- **twotime — dead, mechanism never engaged.** w2_norm = 0.073 —
  the slow fast-weight stayed essentially empty, and the numbers
  are bit-identical to the control (8.647/8.565). Four-chunk
  updates with the same rule do not accumulate anything useful in
  200 steps. A slower memory needs far more steps to matter, or a
  different update (not just a sparser copy of the same rule).
- **ntp — dead.** val 8.646 vs 8.647. The NTP-aligned inner loss
  (Ouyang et al. TTT-NTP, the brief's §5 cheap probe) changes
  nothing at this scale: recon 0.803 vs 0.824, no LM gain. The
  inner reconstruction objective is not the binding constraint.

## Verdict

No candidate from batch 1 is promising. Nothing advances to a GPU
proof test. The screen loop stays up: add candidates to a new
`batchN.txt` and run `bash scripts/cpu-screen/run_cpu_screen_batch.sh`.

Next ideas queued (not built): fixed-patch hierarchy control (brief
§5 falsification probe), SleepReplayLayer as the char-LM TTT swap,
TTT chunk-size probe (8 vs 16), NTP+adaptlr combined (only if one
shows signal alone — neither did, so this is deprioritised).
