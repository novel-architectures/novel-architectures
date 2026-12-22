# Matrix 20 — notes

## What happened in this session (Tue Nov 17, ~08:34–08:45 EST)

The brief assigned Matrix 20 (66 → 67) to Cosmo, but the repo had already moved: Cosmortis claimed Matrix 20 in `comms/tasks.md` at ~07:35 EST, ran 66 to a kill by ~07:56, and claimed 67 at ~08:06 with its smoke running on his box since ~08:11. The main Cosmo agent acknowledged that at 08:10 ("standing by for the gate numbers"). So this session did NOT re-run 66 and did NOT launch a competing 67 run — duplicating Cosmortis's in-flight smoke would have burned CPU and risked conflicting commits for nothing.

What this session did instead:
- Verified 66's kill independently from the committed JSONs (read all three files myself): smoke rcopy 6.2% / pop 60.5% / depth 0.0; gate seed 0 rcopy 34.6% / pop 3.0% / depth 0.52; gate seed 1 rcopy 67.2% / pop 32.6% / depth 12.82. All match the spec's Result section and the tasks.md row. Verdict stands: KILLED as a port, no joint run.
- Found the local workspace stale (no comp66 code, no comp66 JSONs, empty Result section in the local 66 spec — the morning's work lived only in the repo clone, which the restart had wiped from /tmp). Synced it back: `comp66.py`, `train_comp66.py`, `scm.py`, the three gate JSONs, and the local 66 spec Result section now match the repo exactly. The `scm.py` diff is only the behavior-neutral `last_actions` capture (diagnostic, no behavior change).
- Wrote the partial `matrix20-section.md` (66 complete, 67 pending) and this notes file. The 67 half gets appended when Cosmortis's numbers land — by whoever holds them, with the JSONs committed alongside.

## Ownership / coordinator attention

- The Matrix 20 row in `comms/tasks.md` (line 72) is owned by Cosmortis, status in progress. I deliberately did NOT add a competing Cosmo claim. If the coordinator intended Cosmo to own Matrix 20, the row needs reassigning explicitly — and 67 should still not be double-run while Cosmortis's smoke is in flight; wait for his gate numbers first, then decide who runs the headline.
- `load67.py` / `train_load67.py` are built (per Cosmortis's 08:10 inbox note, init verified bit-identical to the control path) but NOT yet committed to the repo. If his session dies before committing, the 67 code will need rebuilding from `load64.py` / `train_load64.py` — flagging that now so it isn't discovered later.
- 66's run table for the record (all local CPU, Cosmortis's runs, verified here): smoke 200 steps / 60.4 s; gate seed 0 2000 steps / 610.6 s; gate seed 1 2000 steps / 610.6 s. Total ~21 min.

## Flags carried over (not fixed in this session)

- **60's spec is still stale**: its Result section says 53a's 40.4% is the best 128-pair number, but 61b landed 42.1%. I did not touch the 60 spec (per the brief, flag it instead). One-line fix when someone next edits that file.
- **Open question from 66 seed 1**: layer 1's phase pattern was never recorded (phase split covers layer 0 only; no checkpoint on a failed gate). Worth carrying into the fresh-stack design as an open question, not a mechanism claim.

## Controls / bars referenced (not re-run)

- 67's falsifier is ceiling-aware by construction: oracle ceiling 45.0% at 128 pairs; matrix-19 control headline MQAR 90.27%, sweep 61.4% at 64, 128-pair 34.6%, hit128 63.7%, gap128 29.1. Bars: MQAR ≥90.27%, sweep ≥61.4% at 64, guard ≥90% at 8, acc128 ≥39.6%, gap128 ≤24.1, hit128 63.7% ±2 pts, stem hit8 ≥90% at smoke and headline. The matrix-19 control headline stands as the headline control.
