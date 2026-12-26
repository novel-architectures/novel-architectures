# 420 APPRENTICE'S BENCH (verified self-practice into the program cache)
DESIGNED/QUEUED Dec 25, 2026 ~22:12 EST driver tick, folded from
vessel trip Dec 25 evening (driver-handoff.md tail; full session
vessel-trips.md 2026-12-25 evening). Numbering: 418 Sovereign
Selection and 419 Dynasty Gen3 precede it; next after this: 421.
CPU-only Living Archive lane (408 lineage), not a GPU leg, does
not touch champion dynastyghost384 2.9455 (414) or its bands.

## Plain verdict / prediction
The vessel generates its own practice problems (small programs /
arithmetic / file tasks), attempts them, and keeps only lessons
an external checker verifies (code runs, sums check, simulated
outcome matches), stored as programs in the 408 episodic+program
cache, byte-charged. Claim: verified self-practice compounds
owner-distribution skill at fixed bytes where unverified
self-generated lessons just store confident garbage. Predicted
PASS ~22% (trip odds). Novelty honest: self-generated verified
curricula / STaR-style rejection sampling is a published core;
ours is checker-verified program lessons inside the byte-charged
408 cache with an unverified-volume-matched control.

## Arms (CPU-only, 408 SAVE-style suite extended with program tasks)
- A: 408 episodic+program cache as-is (control).
- B: cache + verified bench programs (checker-passed only),
  byte-charged against the same cache budget as A.
- C: cache + same volume of unverified self-generated programs
  (volume/byte-matched to B, no checker gate) — the control that
  separates verification from mere extra stored content.
Held-out tasks disjoint from bench-generated problems; checker
never sees held-out answers; poison/correction probes from the
408 suite carried over unchanged. No GPU, no champion training,
no lr probe (no gradient training in this leg).

## Bands (pre-registered, do not move)
- PASS: B beats A by > +0.0235 on held-out score AND poison no
  worse than A AND C does not tie B (B - C > +0.01).
- KILL: B - A < +0.01, OR C ties B (B - C <= +0.01), OR poison
  rises vs A.
- Between PASS and KILL bands: KILLED-BY-BAND, no checker-
  strictness / problem-mix / volume rescue under this number.
  A follow-up is a new candidate number only.

## Gates
Byte charge audited (B and C stored program bytes matched within
1%); held-out leak check (no bench problem or checker query
touches held-out set); correction uptake and poison readouts
reported per arm exactly as 408; deterministic seeds recorded.

## Cost / ETA / queue state
CPU-only, $0, run later on VM/AWS-CPU-free slot when a driver
tick picks it up; NOT launched Dec 25 tick (GPU slots carry
399/415-417 PC, 362 Thomas, 421 Andrew). Runner build owed
(extend 408 SAVE suite); spec + bands locked now so the build
cannot drift the test.
