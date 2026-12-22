# Matrix 20 — section (PARTIAL: 66 done, 67 pending)

> Status at writing (Tue Nov 17, ~08:40 EST): candidate 66 is finished and its verdict is final. Candidate 67 is NOT run here — Cosmortis owns it, his smoke has been running on his box since ~08:11, and no 67 numbers exist yet anywhere (no load67 JSONs in the repo as of the 08:34 pull). This section covers 66 in full; the 67 half gets appended when his numbers land. Do not read this file as a complete Matrix 20 until the 67 half is in.

## Candidate 66 — 36's Stack, Ported Faithfully: KILLED as a port

The port was built exactly as specced: 59's `Comp59Model` with one change, the rcopy head `Linear(d, 64)` → `Linear(d, 16)`, construction order kept so the stack column's seed-0 init is identical to 63's failing init. 176,744 params (vs 63's 179,864). The standalone gate ran first, 63's stage-1 protocol verbatim (rcopy-only, AdamW lr 2e-3, tau anneal, seed 0).

### Gate smoke (200 steps, seed 0, 60.4 s, local CPU)

rcopy 6.2% — the floor was >6.3% and it missed by 0.15 pts, which is essentially chance (6.25%). Pop 60.5% (floor >0.6%, passes easily), entropy 1.047 → 0.155 at step 200, loss stuck at 2.77 (= ln 16, chance), push 0.1%, depth 0.0. The controller pops constantly and never pushes. The spec's stop rule (entropy ~0.01 at 200 steps) did not fire — 0.155 is not collapsed — and the falsifier is written on the 2000-step gate, not the smoke, so the gate ran. Note the shape flipped vs 63's smoke (rcopy 6.3%, pop 0.53%, depth 3.96): the 16-way head made the early dynamics pop-heavy instead of push-heavy. JSON: `torch-comp66-gate-rcopy-s200.json`.

### Gate seed 0 (2000 steps, 610.6 s, local CPU) — FAIL

- rcopy **34.6%** (bar ≥90%), pop **3.0%** (bar ≥10%), depth **0.52** (bar ≥2.0) — fails all three legs.
- Final train loss 2.03 (36's was 0.03). Entropy trajectory 1.047 → 0.95 → 0.94 → 0.028 at step 600: the controller committed between steps 400–600 and never escaped — the no-op trap, same shape as 63.
- Phase split (layer 0): push 15.2% input / 0.0% filler / 0.0% output; pop 0.0% input / 0.0% filler / 12.0% output. The push-then-pop shape is there, just far too weak.
- Per-layer: layer 1 does more than layer 0 (push 4.8% / pop 10.6% / depth 1.01 / entropy 0.235 vs layer 0 push 3.8% / pop 3.0% / depth 0.52 / entropy 0.024).
- Better than 63's 11.5%, but nowhere near the bar. The head-width theory does not fix the standalone stack at seed 0. JSON: `torch-comp66-gate-rcopy.json`.

### Gate seed 1 (2000 steps, 610.6 s, local CPU) — FAIL

- rcopy **67.2%** (bar ≥90% — fails), pop **32.6%** (bar ≥10% — passes), depth **12.82** (bar ≥2.0 — passes). The rcopy leg fails.
- Final train loss 1.20. Entropy trajectory 1.05 → 0.90 → 0.85 → 0.54 → 0.50 → 0.68 → 0.55 → 0.44 → 0.37 → 0.25 → 0.15: a gradual anneal, never seed 0's early collapse.
- Phase split (layer 0) is a different circuit, not push-then-pop: push 0.4% input / 84.7% filler / 4.8% output; pop 36.1% input / 0.0% filler / 94.1% output. Layer 0 pushes the filler token and pops in the output window; the input tokens are almost never pushed. Layer 1's phase pattern was not recorded — the phase split covers layer 0 only, and no checkpoint was saved on a failed gate, so it cannot be recovered post hoc. Open question for the fresh-stack design, not an asserted mechanism.
- JSON: `torch-comp66-gate-rcopy-seed1.json`.

### Verdict: KILLED as a port

Both seeds fail the gate (34.6% / 67.2%), so the head-width theory is dead on two inits. The second finding is the seed variance itself: 2x rcopy between inits, exactly the init-fragility Joulin & Mikolov's random-restart prescription warns about — the stack is init-lucky at best, not fixed by the head. Per the spec's verdict rule, no joint run. Named fallback: a fresh stack design, not another port tweak.

## Candidate 67 — Residual Value-Refinement Read: PENDING (not run)

No numbers yet. Cosmortis claimed 67 in tasks.md, built `load67.py` + `train_load67.py` from the verified 64 code (read = hop-1 mean + `refine_out` over refined top-k values, `refine_out` zero-init), and verified at init that the residual-on forward is bit-identical to the control path — the model IS 52 at init, as specced. His smoke (200 steps × {residual off, on}) has been running on his box since ~08:11; he will report the gate numbers when they land. The smoke bars are refine-on MQAR ≥80% AND stem hit8 ≥90%, with the off-arm control reproducing the matrix-19 smoke (~80% / ~91%). If the smoke clears, the headline runs against the ceiling-aware bars (vs the matrix-19 control headline: MQAR 90.27%, sweep 61.4% at 64, 128-pair 34.6%, hit128 63.7%, gap128 29.1): MQAR ≥90.27% AND sweep ≥61.4% at 64 AND 8-pair guard ≥90% AND accuracy128 ≥39.6% AND gap128 ≤24.1 AND hit128 within ±2 pts of 63.7%, plus both gradient-flow checks (stem hit8 ≥90% at smoke and headline). The matrix-19 control headline stands as the headline control — it is not re-run.

## Run table

| model | steps | seed | headline numbers | time |
|---|---|---|---|---|
| comp66 gate smoke | 200 | 0 | rcopy 6.2%, pop 60.5%, depth 0.0, loss 2.77, entropy →0.155 | 60.4 s |
| comp66 gate | 2000 | 0 | rcopy 34.6%, pop 3.0%, depth 0.52, loss 2.03 | 610.6 s |
| comp66 gate | 2000 | 1 | rcopy 67.2%, pop 32.6%, depth 12.82, loss 1.20 | 610.6 s |
| load67 smoke | — | — | not run in this session — Cosmortis's smoke in flight since ~08:11 | — |
