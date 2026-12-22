# Matrix 17 — runner notes (Cosmo, Mon Nov 16, 2026)

Coordinator merges this into final-report.md § Phase 11 later.
Do NOT edit final-report.md or notes.md from this matrix.

## Setup

- Usage at start: 47% weekly (cap ~82% by Wed Nov 18 4 PM EST, reset 6:48 PM EST).
  1B additional tokens 0% used. Checked via `subscription-status status` at start.
- Claimed in repo comms/tasks.md (row "Matrix 17 training", 2026-11-16).
  53 is Cosmortis's — not built or run here. 53a smoke was still running
  on his side when this matrix started; no torch-load53-*.json in the repo yet.
- Matrix-16 followup was still running when this matrix started
  (rmc_div lam 0.1 MQAR 2000, PID 1721, plus multihop lam0.1 and rmc_comp
  runs queued behind it in run_matrix16_followup.sh). All matrix-17
  training waits for the box to free; prep only until then.

## Step 0 — the --train-pairs port

- Repo `train_load48.py` has no `--train-pairs` flag (verified by grep);
  52/53 ran from Cosmortis's Kaggle bundle. Port base is his
  `train_load53.py` (= train_load52.py + `--train-pairs` + sweep to 128
  + max_pos 512 + hit/margin at 128), copied locally as
  `prototypes/torch_lab/train_load56.py` with these additions:
  - `--prefix` (result-file model tag: load56 / load54 / load52),
  - `--lam-orth` (candidate 54 penalty, ||W_k W_k^T - I||^2_F / key_dim
    on layers[0].key_proj.weight) + orth_fro start/end diagnostics,
  - `--train-pairs-list` (candidate 56b mixed-load cycling per batch),
  - `-d{d}` / `-kd{key_dim}` filename suffixes (53's file had no -d
    suffix — a d=128 run would have overwritten the d=64 file).
- `load48.py` copied locally from the repo (it never lived in the
  local tree). `train_bincount.py` copied locally from the repo.
- BUG FIX (matrix 17): `train_bincount.py` had no `-d` suffix either —
  a d=128 parity run would have overwritten candidate 40's d=64 PASS
  file (`torch-bincount-parity.json`). Added `if d != 64: suffix +=
  f"-d{d}"` before any d=128 run; d=64 file backed up to
  /tmp/bincount-parity-d64-backup.json first (it also lives in the repo).

## Candidate 55 build

- New `ACTTRMLayer` in local `models.py` (copy of `TRMLayer` + halt head
  `nn.Linear(d,1)`, bias init -1.0, N_max=8, eps=0.01, Graves
  remainder weighting, ponder N+R per position) + `act_trm_attn` in
  `build_model` (the trm_attn stack exactly, only the recursion adaptive).
  Ablation hook: `fixed_r = 3` runs exactly 3 steps like TRMLayer.
- `train.py`: `--ponder-tau` (default 0.0 = no-op for other models),
  loss += tau * mean ponder (differentiable ponder tensor off the layer),
  eval-time ponder pre/post-switch split (first/second half of scored
  positions) + halt-at-step-1 fraction, and a fixed-R=3 switch re-eval
  on the same weights (`ablation_switch_fixed_r3`).
- All three files py_compile clean. No training run yet at time of writing.

## Runs

(Timing / results table filled in as runs land — see matrix17-section.md.)

## Decisions pending smoke measurements

- 52 at d=128 (T=193, d=128): 30-step smoke first. If 2000 steps projects
  >~2h locally, run 1000 steps and report as such, or offer the Kaggle
  headline to Cosmortis via tasks.md — do not burn the box.
- Same logic for the T=193 2000-step headlines (56a, 56b, 54b): the
  specs' fallback is 1000 steps batch 32 local, reported as such.
- trm_ttt charlm 6000 d=128: local projection ~3.5h from the d=64
  1500-step timing (1067s) — Kaggle job, offered to Cosmortis; MQAR
  6000 d=128 (~45 min local) runs locally.

## Phase A results (2026-11-16 ~19:40Z)

- Step 0 VERIFIED: 52a smoke reproduced on the ported trainer — MQAR 80.5% (Cosmortis 80.2%), sweep 83.8/80.5/75.8/64.4/48.1/26.3, hit8 91.3%, margin64 +0.400, smoke_pass true. 217.2s. Cost: T=193 ~1.09 s/step d=64, ~1.55 s/step d=128 — a 2000-step headline is ~36 min (d=64) / ~52 min (d=128), NOT ~3h as the 52 spec estimated. Width is nearly free for the load48 read.
- A2 PASS: 40 d=128 parity 100% at 16/32/64, 17.5s.
- A4 PASS (MQAR): trm_attn 6000 steps 90.66% > own 86.5%, 938.8s. Switch-6000 check still queued (brief asked for it; ~16 min run, do after A1).
- A3 FALSIFIER FAILED: ARMT multihop d=128 seed 0 80.43% (shuffled 50.4%, best chaining number in the run) / seed 1 27.58% (shuffled 23.0%). Bar was seed 0 >=64.3% AND seed 1 >=50%. Width raised the ceiling and lowered the floor.
- A5 MQAR half PASS: trm_ttt MQAR 6000 d=128 89.53% >= own 86.5%, 1930.0s. Charlm half OFFERED to Cosmortis for Kaggle (tasks.md row, committed 020b5e2): train.py --model trm_ttt --task charlm --steps 6000 --d 128.
- A1 headline RUNNING locally (2000 steps, --train-pairs 64, lam 0.0, d=128, ~52 min from the 30-step smoke). 30-step smoke numbers are a cost probe only (MQAR 57.7%).
- Matrix17a SIGTERMed once during the A1 smoke (~75 min in); guarded resume ran only the missing run. No repeats, no overlap.
- tasks.md incident: my Matrix 17 claim row (added ~17:30Z, uncommitted) vanished in a later repo sync (grep count 0 after git pull --ff-only). Re-added with full status + charlm offer, committed + pushed as 020b5e2 (~19:35Z). Lesson: commit coordination rows immediately.
- 53 (Cosmortis, not mine): smoke landed — 53a MQAR 74.7% smoke_pass FALSE (hit8 87.5% < 90%), 53b MQAR 80.8% smoke_pass TRUE (hit8 91.4%, margin128 +0.110). Headline chain on Kaggle (kernel 145450479) still RUNNING ~85+ min in. Do not duplicate.
- Candidate 57 spec written by Cosmortis (Per-Slot Read RMC, 51 follow-up); queue order vs 54/55/56 is an open coordination question for the parent — NOT decided here.
- Pace note (coordinator, Mon ~13:30 EST, usage 49%): sequential only, no helpers, no parallel research. Phase B starts only after Phase A is written up and usage re-checked.

## Phase B results (2026-11-17 ~00:00Z)

- 56a headline: MQAR 88.12%, sweep 59.3% at 64 / 33.9% at 128, margin64 +1.003. KILLED (joint headline fails; capacity mechanism passes).
- 56b headline: MQAR 94.49% (best d=64 MQAR-8 in the run), sweep 58.8% at 64 / 33.5% at 128, 8-pair 94.5%. KILLED (joint headline fails on 128 bar; mixed-load mechanism passes).
- 54a: lam 1.0 / 0.1 / 0.0 control all MQAR 94.4-94.7%, sweep 37.4-37.7% at 64, margin64 -0.101 to -0.109. Penalty orthogonalizes (orth_fro -> 0.02) and changes nothing. KILLED.
- 54b (tp64 + lam_orth 1.0): MQAR 88.96%, sweep 60.5% at 64 / 34.0% at 128. KILLED — worse than 52a alone on both bars. NOTE: this is the tp64 variant; matrix 18 lists a mixed-load 54b variant, still open.
- 55 headline (tau 0.05): switch 53.07%, MQAR 45.59%, ponder split +0.02, MQAR halt1 87.5%, ablation fixed-R3 35.45% (+17.6 pts). KILLED. Seed-1 not run (spec clause conditioned on seed-0 pass).
- 53 headline LANDED (Cosmortis, Kaggle): 53a MQAR 89.1% / 128-pair 40.4%; 53b 88.9% / 40.3%; 52a-control 90.7% / 34.8% at 128. 53 clears 40% at 128 (only model to do so) but both variants miss the 8-pair >=90% bar (89.1%/88.9%) — verdict is Cosmortis's.
- A5 CLOSED: trm_ttt charlm 6000 d=128 on Kaggle 2.04 ppl — item 5 PASSES both halves.
- Matrix 18 claimed by Cosmo (58/59/57/54b-mixed-loads). Matrix 17's 54b-tp64 must not be re-run.
- Usage: 47% start -> 54% end. 1B untouched.
