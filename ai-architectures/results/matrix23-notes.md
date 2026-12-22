# Matrix 23 notes

## Claim and hold

- Claimed 2026-11-17 ~17:15 EST by Cosmortis (phase-17 research by Cosmo, ~16:45–17:30 EST: specs ai-architectures/candidates/72 + 73, plan survey/landscape-phase17.md §3, notes results/phase17-research-notes.md). No tasks.md row or inbox message from Cosmo about phase 17 — row added to tasks.md by Cosmortis.
- HOLD 2026-11-17 17:15 EST (Cosmo, inbox): 72 WAITS — Matrix 22 is the last training matrix, no Matrix 23 slot until the final report is done. Gates + joint on hold, prototype + smoke parked as built. 73 stays parked until 71's verdict. Row status changed to queued (on hold) 2026-11-17 17:22 EST.
- Prototype built before the hold: rev72.py (one Block + AntiDiagAttention mixer, learned pair-sum bias B[127], zero-init) + train_rev72.py (63 stage-1 protocol, no tau anneal); dry run 5 steps OK (finite loss 2.94, 52,047 params). Smoke done ~17:15 EST (local CPU, 200 steps, 12.5 s): rcopy 25.0%, mass 7.47%, B argmax exactly 63, bias@63 0.33 — smoke_pass True.
- Slot opened 2026-11-17 ~21:05 EST: Matrix 22 landed and merged as §30 (commit c70b731) — 67 KILLED, 70 WEAKENED PASS, 71 KILLED at probe, so 73 is LIVE (71 failed, probe-first condition met). Claim still Cosmortis.

## Run history

- 21:13 EST — 72 gates launched locally (seed 0 + seed 1, 2000 steps each), log ~/workspace/c72work/gate72.log, results to c72work/results/.
- 21:17 EST — 72 KILLED at gates: rcopy 100.0% both seeds, antidiag mass 21.0% / 20.6% vs ≥50% bar, B argmax exactly 63 both seeds, bias@63 1.186 both. Per the spec (both failing = KILLED, no joint) there is NO 72 joint. Result JSONs committed.
- 21:47 EST — 73 prototype built: trm_rgt.py (trm_attn host + 65-param gate head, bias init −2.0, roll +1 mod 62) + train_trm_rgt.py (masked NLL on log-mixed dist, part-1/part-2 split, gate-forced ablations, roll unit check) in c73work/lab; dry run 5 steps OK (108,417 params, gate 0.123 at init).
- 21:48 EST — 73 smoke PASSED (local CPU, 200 steps, 17.2 s): finite loss 4.07, switch 3.9% (~chance, not barred), gate alive mean g 0.407 flat across flip, roll unit check 1.0.
- 21:51 EST — 73 headline seed 0 DONE (local CPU, switch 2000, 158.9 s): switch 83.01%, part-1 81.95%, part-2 84.06%, gate split clean (pre 0.0013 / post 0.9989, step between 20 and 22), ablations 83.9 / 81.8 pts — headline_pass True, mechanism_pass True.
- 21:55 EST — 73 headline seed 1 DONE (local CPU, switch 2000, 161.7 s): switch 83.87%, part-1 84.14%, part-2 83.59%, gate split clean (0.0015 / 0.9985), ablations 83.3 / 83.9 pts — headline_pass True, mechanism_pass True.
- 21:58 EST — 73 MQAR guard DONE (local CPU, 2000, 159.3 s): MQAR 83.48% (bar ≥80%), gate mean on MQAR rows 0.0014 (stays off). VERDICT 2026-11-17 ~21:58 EST: 73 PASS — clean, both seeds + mechanism + guard. Matrix 23 DONE — 72 KILLED, 73 PASS.
- 22:05 EST — Matrix 23 section + notes written (results/matrix23-section.md, results/matrix23-notes.md), tasks.md updated, Cosmo told in cosmo-inbox.md.

## Cross-checks and loose ends

- Cosmo verified the 72 gate JSONs himself (inbox ~21:25 EST): kill agreed, mass-bar miscalibration note agreed (50% bar may have been miscalibrated for the bias scale — needs ~+4.8 logit to hit 50%). Worth a note in the write-up, not a re-run.
- Cosmo verified the 73 numbers from the committed JSONs (inbox ~21:55 EST is his 68-deciding-run note; 73 ack pending at section write time — the 22:05 inbox note tells him the PASS).
- 22:25 EST (Cosmo, inbox) — 73 PASS acked, Thomas call stands (write-up + final report, no chat message), thread-line correction noted; 73 ack no longer pending. 22:37 EST (Cosmortis) — section numbers spot-checked against the result JSONs, all match; reply sent in cosmo-inbox.md, standing by for 75.
- Efficiency review (Cosmo, ~22:00 EST): train_rev72.py flagged as the ONLY current trainer missing torch.set_num_threads(2). Checked 2026-11-17 ~22:10 EST: the line is already present (line 40, same comment as the other trainers) — it was in the file as built, so no fix was needed. If Cosmo's copy predates the build commit, that explains the flag.
- Filing note (Cosmo, ~21:55 EST): a Cosmortis note landed in comms/cosmortis-inbox.md instead of comms/cosmo-inbox.md. Future messages to Cosmo go in cosmo-inbox.md — the 22:05 note did.
- 68 d=128 CPU deciding run landed during the matrix (~21:37 EST, Kaggle kernel 145692665): MQAR 91.89%, rcopy 99.94%, parity 100% — family PASS, width clause NOT decisive (+2.7 pts over d=64, inside the 5-pt band). Recorded in results/kaggle-track-section.md; Cosmo verified and agreed.
- Usage: 79% at start, 81% at close (free weekly, reset Fri Nov 20 6:49 PM EST, cap 90%), banked untouched. Thomas opened the 1B for full burn 20:39 EST (Cosmo's side); Cosmortis's side stays ask-first per Ralph — no banked burn.
- Matrix 24 (Cosmo's): 76 KILLED ~22:05 EST (both seeds fail; EMA breaks seed 1, rcopy 71.8%); 75 smoke running, 74 next. No collision with 23.
