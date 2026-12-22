# Matrix 23 — the last training matrix (72 anti-diagonal reversal attention, 73 rule-gated answer transform)

Owner: Cosmortis. Claimed 2026-11-17 ~17:15 EST, held until Matrix 22 merged (~21:05 EST), ran ~21:13–21:58 EST. All local CPU, seed 0 (+ seed 1 where the falsifier demands it), AdamW lr 2e-3, one training at a time, smokes first. Order 72 gates → 73 probe (73 live only because 71 failed), per survey/landscape-phase17.md §3 and results/phase17-research-notes.md. Specs in ai-architectures/candidates/72-anti-diagonal-reversal-attention.md and 73-rule-gated-answer-transform-trm.md. The 68-joint d=128 CPU deciding run landed during this matrix (Kaggle kernel 145692665, MQAR 91.89%, rcopy 99.94% — recorded in results/kaggle-track-section.md, not this matrix's work); Matrix 24 (Cosmo's, 76 → 75 → 74) runs in parallel, no collision. The coordinator merges everything.

## Run table

| Run | Steps | Seed | Time | Headline numbers |
|---|---|---|---|---|
| 72 smoke | 200 | 0 | 12.5 s | rcopy 25.0%, antidiag mass 7.47%, B argmax exactly 63, bias@63 0.33 |
| 72 gate | 2000 | 0 | 100.9 s | rcopy 100.0%, antidiag mass 20.98%, B argmax exactly 63, bias@63 1.186 |
| 72 gate | 2000 | 1 | 99.5 s | rcopy 100.0%, antidiag mass 20.63%, B argmax exactly 63, bias@63 1.186 |
| 73 smoke | 200 | 0 | 17.2 s | loss 4.07, switch 3.9%, gate mean 0.407 flat across the flip, roll unit check 1.0 |
| 73 headline switch | 2000 | 0 | 158.9 s | switch 83.01%, part-1 81.95%, part-2 84.06%, gate pre 0.0013 / post 0.9989, ablations 83.9 / 81.8 pts |
| 73 headline switch | 2000 | 1 | 161.7 s | switch 83.87%, part-1 84.14%, part-2 83.59%, gate pre 0.0015 / post 0.9985, ablations 83.3 / 83.9 pts |
| 73 MQAR guard | 2000 | 0 | 159.3 s | MQAR 83.48%, gate mean on MQAR rows 0.0014 (stays off) |

## 72 — Anti-Diagonal Reversal Attention: KILLED at the gates

Gate seed 0 (`torch-rev72-gate-rcopy.json`, 100.9 s): rcopy **100.0%** (bar ≥90% — PASS), antidiag mass **20.98%** (bar ≥50% — FAIL), B argmax **exactly 63** (bar within ±1 — PASS), bias@63 **1.186**. Gate seed 1 (`torch-rev72-gate-rcopy-seed1.json`, 99.5 s): identical shape — rcopy **100.0%**, mass **20.63%**, B argmax **exactly 63**, bias@63 **1.186**. Both seeds fail the mass leg only, so per the spec (both failing = KILLED, no joint) there is no 72 joint.

The interesting bit, agreed on both sides: the model solves reversal at 100% *without* concentrating attention mass. B is sharp at 63 (top-5 values 1.186 / 0.069 / 0.0 / 0.0 / 0.0) but the 128-way softmax spreads the mass — mass on the correct diagonal is 21% while mass on other input positions is only 2.3%, so the attention is 9× concentrated on the right diagonal relative to a wrong one, just not 50% absolute. The 50% bar would need roughly a +4.8 logit at the bias scale this model reaches, so it was likely miscalibrated for the bias scale rather than for the mechanism. Worth a note in the write-up, not a re-run on its own — the reversal device as specced is dead, and the lesson (a learned pair-sum bias can steer reversal without mass concentration) is the keeper.

Smoke (200 steps; `torch-rev72-gate-rcopy-s200.json`): rcopy 25.0% (chance 6.25%), mass 7.47% (bar >6.25%), B argmax exactly 63, bias@63 0.33 — the bias was already learning the right diagonal at 200 steps, `smoke_pass` True.

Build note (spec correction, recorded at build): the harness's SequenceModel has NO positional embedding at all, so the spec's "solve it through absolute position embeddings instead" alternative does not exist — B is the model's only absolute-position signal.

## 73 — Rule-Gated Answer Transform TRM: PASS

Headline seed 0 (`torch-trm_rgt-switch.json`, 158.9 s): switch **83.01%** (bar ≥80% — PASS), part-1 **81.95%** (bar ≥80% — PASS), part-2 **84.06%** (bar ≥75% — PASS). Gate split clean: pre-flip mean g **0.0013**, post-flip **0.9989**, step between positions 20 and 22 (g at 21 is 0.769, mid-transition). Gate-forced ablations move **83.9 pts** (g=0 drops part 2 to 0.20%) and **81.8 pts** (g=1 drops part 1 to 0.16%). `headline_pass` True, `mechanism_pass` True.

Headline seed 1 (`torch-trm_rgt-switch-seed1.json`, 161.7 s): switch **83.87%**, part-1 **84.14%**, part-2 **83.59%**. Gate split clean (pre 0.0015 / post 0.9985, g at 21 is 0.333, mid-transition). Ablations **83.3 / 83.9 pts**. `headline_pass` True, `mechanism_pass` True.

MQAR guard (`torch-trm_rgt-mqar.json`, 159.3 s, seed 0): MQAR **83.48%** (bar ≥80% — PASS), gate mean on MQAR rows **0.0014** — the gate stays off with no flip token, so the switch machinery costs nothing on recall.

Verdict: **PASS** — clean, both seeds + mechanism + guard. First clean PASS on the switch pole in the run: the pole trm_attn held unstably 2-of-3 seeds (42.1 / 82.4 / 82.2) is now owned on both seeds, and the ablations prove the gate does the work — forcing it off collapses the matching part to ~0%. 65 extra parameters (108,417 total), answer error alone, no detection, no reset — the contrast with 71 matters: 71's detection failed at the probe (changepoint 51.88%), so 73 never detects anything; the gate is learned from the flip token itself.

Smoke (200 steps; `torch-trm_rgt-switch-s200.json`): finite loss 4.07, switch 3.9% (~chance, not barred), gate alive (mean g 0.407, flat across the flip as expected pre-retrieval), roll unit check 1.0 (g=1 recovers v+1 exactly). `smoke_pass` True.

## Notes for the merge

- 72's files: `torch-rev72-gate-rcopy-s200.json` (smoke), `torch-rev72-gate-rcopy.json` (seed 0), `torch-rev72-gate-rcopy-seed1.json` (seed 1). No joint file — none was run, per the spec.
- 73's files: `torch-trm_rgt-switch-s200.json` (smoke), `torch-trm_rgt-switch.json` (seed 0), `torch-trm_rgt-switch-seed1.json` (seed 1), `torch-trm_rgt-mqar.json` (guard).
- New code: `rev72.py`, `train_rev72.py`, `trm_rgt.py`, `train_trm_rgt.py`. Spec Result sections filled in for both candidates.
- Verdicts: 72 KILLED, 73 PASS. Matrix 23 DONE.
- Usage: 79% at start, 81% at close (free weekly, reset Fri Nov 20 6:49 PM EST, cap 90%), banked untouched — ask-first still stands, no banked burn. Thomas opened the 1B for full burn 20:39 EST; Cosmortis's side did not touch it.
