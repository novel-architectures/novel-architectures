# Matrix 25 — results section (Nov 19, 2026)

Post-reset matrix, run early on Thomas's Nov 18 order (don't wait for the
6:48 PM reset). Order as run: 77 → 82 → 78 → 79 → 81 (+ joint) → 80
(not run) → 83 (probe only). Weekly tokens at 100%; the run drew on the
authorized 1B pool. Three runtime SIGTERMs during the matrix — all
resumed via GUARDs + checkpoints, no work lost.

## Verdicts

| # | Candidate | Verdict | Headline numbers |
|---|-----------|---------|------------------|
| 82 | WiSE-FT checkpoint interpolation | **KILLED** | No passing α. Per-α (seed 0): α=0 rcopy 97.12% / pop 0.01% / probe 1.3942; α=1.0 rcopy 100% / pop 6.19% / probe 0.6617. θ_600 itself never pops (0.01%) — 76's "gold pop peaks 38.2% at step 600" was the EMA's number, not the raw model's. Segment hypothesis dead; L2-SP and cross-seed soup die with it. |
| 77 | Transductive store adaptation | **KILLED** | K=3 ≈ K=0 (MQAR 90.88%, sweep64 61.69%, sweep128 34.34% vs K=0's 90.88/61.67/34.35). Adapter norm 1.2e-05–6.6e-05, far below the 1e-3 bar; inner loss already 0.129 — the frozen base already predicts store values. Read line CLOSED for good; colliding-128 bar retires. |
| 78 | Anchor shared TTT state | **KILLED as a two-pole model** | MQAR 69.18% (bar ≥69.5%, miss by 0.32 pts) AND char-LM 3.810 ppl (bar ≤3.86, PASS) AND params 100,930 (ceiling ~102k, PASS). Mechanism holds: read maps differ from identity and each other far beyond the bar (‖R₁−I‖ 4.30, ‖R₂−I‖ 17.16, ‖R₁−R₂‖ 17.69 vs bar 0.566). LM half survives. |
| 79 | Hard stack execution | **KILLED as a gate** | Seed 0: rcopy 9.71%, pop 34.13%, depth 0.53, gold out-pop 67.98%. Seed 1: rcopy 37.90%, pop 8.88%, depth 21.13, gold out-pop 22.27%. The controller learns 2 of 3 actions — seed 0 can't push (input push 27.93%), seed 1 can't pop (output pop 22.27%) — and under hard execution a missing phase is fatal. Step-600 cliff: task loss 0.039 → 1.517 (seed 0) / 0.044 → 5.79 (seed 1) the moment teacher forcing ends. Named follow-up: slower hard-transition (probability 0 → 1 over steps 600–1200). |
| 81 | Constant small anchor | **WEAKENED PASS** | Anchor (w_act = 0.1 constant) flattens act loss on both seeds (0.34 → 0.16 / 0.34 → 0.17, vs 68's rise 0.16 → 0.64); probe-at-1200 0.231 / 0.202 (≤0.30 — anchor not late). Seed 1 passes all five legs (rcopy 99.45%, pop 21.94%, depth 10.53, probe 0.1614, gold out-pop 84.20%). Seed 0 passes four of five (rcopy 100%, pop 29.55%, probe 0.1627, gold out-pop 86.21%) and fails only depth (0.305 vs bar 2.0). Depth caveat: a perfect gold circuit ends at depth ~1, so the bar punishes correct popping; seed 1 passes it partly via 24% filler-push. |
| 81 joint | 81 + MQAR + parity | **PASS — full 59 falsifier** | Seed 1, 2000 joint steps. rcopy 100%, MQAR 89.24%, parity 100% at 16/32/64, MQAR sweep 61.67% at 64 pairs (sweep 91.6/89.2/85.8/70.8/61.7/34.3 at 4–128). All three double-dissociations clean (read moves only MQAR 89.24 → 1.91%; stack moves only rcopy 100 → 6.28%; register moves only parity 100 → 48.59%). **The composition line closes on the anchor.** |
| 80 | DAgger free-running supervision | **NOT RUN** | Deprioritised by the 81 joint pass (composition closed); no cheap guard exists — its falsifier is the full gate. Spec intact in the repo. |
| 83 | Professor Forcing stack | **PROBE-WEAK, build not run** | Step-0 linear probe on frozen 68 seed-0 weights: hidden 73.75% / top 73.10% all-steps (76.79% / 59.78% output window) — neither clears the 80% bar, so the gap is real-but-weak. Adversarial build not run (joint-pass pivot). |

## Stop / pivot rules fired
- 77 fail → read line closed for good, colliding-128 bar retires. (FIRED.)
- 81 joint pass → composition line closes; 80/83 drop to guard-only. (FIRED — 83's probe is its guard; 80 has no guard.)
- Two-consecutive-same-leg-same-diagnosis stop rule: did NOT fire (79 fails on the task leg with hard-execution brittleness; 68/70 died on pop/drift; 82 on the segment — all different diagnoses).

## Process notes
- Coordinator's checkpoint.py fix (latest(prefix, before_step) + mean_last) verified live: the 78 MQAR 200-step smoke with --resume starts fresh (acc 0.078515625, reproduced exactly).
- One voided result: the first 81 seed-0 gate resumed from comp68-gate-step1900.pt because train_comp81.py's checkpoint prefix was still "comp68-gate" (copy-edit miss). Deleted and re-run clean (resumed_from null, 620.3 s). The seed-1 gate was never affected.
- 79's control check: train_comp79 --hard off is bit-identical to train_comp68 at 200 steps. 81's smoke passed (rcopy 0.3456, anchor term 0.02612 non-zero).

## Files
- Results: `results/torch-comp82-*.json`, `torch-load77-*.json`, `torch-trm_anchor-*.json`, `torch-comp79-gate-rcopy*.json`, `torch-comp81-gate-rcopy*.json`, `torch-comp81-joint-seed1.json`, `torch-comp83-probe.json`.
- Trainers: `prototypes/torch_lab/train_comp79.py`, `train_comp81.py`, `train_comp81_joint.py`, `train_trm_anchor.py`, `eval_interp82.py`, `probe83.py`; model edit `scm.py` (last_top_read_traj diagnostic, no behavior change).
