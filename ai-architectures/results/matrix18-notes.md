# Matrix 18 — notes (Cosmo, Mon–Tue Nov 16–17, 2026)

Full section: `results/matrix18-section.md`. Verdicts: 58 KILLED,
59 KILLED, 57 KILLED, 54b mixed-loads KILLED. No PASS in the
matrix. Usage 53% at start, 63% at end (1B untouched).

## What happened, in order

- 58a (two-hop read): the second hop does nothing — hop-2 minus
  hop-1 acc at 128 is -0.03 pts, and the whole model drops 8.8 pts
  vs the hops=1 control (82.1% vs 90.9%). The control reproduces
  52a, so the build is fine and the idea is dead. 58b (val_dim 32)
  ran on Kaggle T4 first (TF32 off, 1611 s train, MQAR 89.4%),
  then a CPU deciding run (89.2%) — GPU and CPU agree to 0.2 pts.
  Value capacity buys ranking (+1.5 at 64) and loses accuracy
  (-1.7 MQAR). Value side dead in both attacks.
- 59 (progressive columns): the strongest composition partial
  yet — MQAR 90.6% AND parity 100% in one model, clean double
  dissociation on all three ablations — but rcopy 19.7% vs a 90%
  bar. The stack went quiet under joint training (depth 4.17 at
  smoke -> 0.86 at headline, never learned to pop). Not
  interference: embedding cosines ~0.00, ablations clean. Named
  follow-up: sequential column training with freezing.
- 57 (per-slot read RMC): the sharpest kill. Every diagnostic 51
  blamed is fixed — read selects (0.86 bits), slots diverse
  (cosine 0.002), gates open (0.36), slots hold content (norm
  5.24) — and MQAR is 7.2%, worse than 51's 10.3%. The write is
  the failure. Multihop diverges exactly like 46/51 (slot norm
  2249 at step ~1000, then NaN). The penalty hurts: 57b (lam=0)
  12.4% beats 57a (lam=1.0) 7.2% and reproduces 51's lam=0
  control (12.5%). RMC line is three kills deep (46/51/57) on
  the same shape.
- 54b: variant correction (see section). tp64 already ran in
  matrix 17 and was KILLED; its JSON was never committed, so the
  phase-12 JSON search missed it and the Kaggle tp64 run was
  pushed as if open. The GPU numbers replicate matrix 17's CPU
  tp64 to 0.1–0.2 pts (88.9% / 60.7% vs 89.0% / 60.5%) — the
  kill is confirmed on two devices. CPU tp64 run stopped ~12 min
  in once the spec note was found. The real matrix-18 item is
  mixed loads {8,64} (flag `--train-pairs-list 8 64`, 53's port,
  cycles per step). Smoke passed (MQAR 83.2%, margin64 +1.41).
  Headline LANDED (2000 steps, local CPU, 1204.9 s): MQAR 94.0%
  (bar 90.35% passes), sweep64 58.6% (bar 66.5% fails) — KILLED.
  Mixed loads split the difference: MQAR higher than tp64's
  (94.0% vs 89.0%), sweep64 lower (58.6% vs 60.5%).

## Decisions and lessons

- Kaggle GPU numbers are NOT drop-in comparable to the CPU table,
  but the two GPU/CPU pairs this matrix measured agree to 0.2 pts
  (58b) and 0.1–0.2 pts (54b tp64). The close-call CPU re-run rule
  stays, but the evidence now says GPU-CPU deltas are small for
  these trainers.
- GPU hit-rate eval dominates wall time: the 58b kernel took
  ~42 min wall for a ~27-min train; the 54b kernel ~47 min wall
  for a ~25-min train. Millions of `.item()` syncs in eval.
- A JSON search is not a verification. The 54b miss happened
  because the result lived only as prose in the spec's Result
  section (JSON never committed). Rule going forward: before
  claiming a variant, read the candidate file's Result section
  in full, not just the results dir.
- `/usr/local/bin/kaggle` vanished mid-matrix (runtime restart
  wiped /usr/local). Kaggle CLI 2.2.5 reinstalled into the venv
  (`venv/bin/pip install kaggle six` — six was missing after the
  install). Use `~/workspace/novel-ai-architecture/venv/bin/kaggle`
  from now on; it survives restarts. Auth (~/.kaggle) intact.
- Runtime restarts killed two runs this matrix (59 headline
  ~12.5 min in; a 54b status poll). Resume-only-missing-runs
  held both times: no finished run was repeated (the 54b tp64
  re-runs were a verification miss, not a restart resume).
- The box is slower this matrix than in matrix 17 (load average
  ~2.5 during the 58 smokes vs ~0.5 before). Step costs are
  reported as measured.

## Open / handed to the coordinator

- 53's standard chain (copy/parity/switch/charlm for 53a) still
  unclaimed — coordinator's.
- 53 follow-ups still parked (58 landed KILLED — no 53+58 lead).
- 59 follow-up not run: sequential column training with freezing
  (true Progressive Networks) — the named next step if anyone
  wants the composition line back.
- 57 follow-up not run: distinct per-slot writes (the notebook
  idea from 46/51) — the named next step for the RMC line.
- Candidate 60 exists in the repo; not matrix-18 work, untouched.
  Cosmortis is running 61 (train at load 128, wide keys) — do not
  touch.
