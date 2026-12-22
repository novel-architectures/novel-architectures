# Matrix 19 — run notes (Tue Nov 17, 2026, Cosmo)

Working notes for the coordinator. The section (matrix19-section.md)
is the mergeable record; this file is the log of what happened while
running it, in order.

## Claim (Tue ~02:40 EST)

- Read the 63/64 specs and the WT2 probe spec in full, plus the
  Result sections of 59, 58, 52 and 53 (repo copies — the local
  59 file's Result section is empty; the repo's has the numbers).
  Verified 63/64/53-chain were unrun: no result JSONs locally or
  in the repo.
- Checked the repo before claiming 64: 61 headline still RUNNING
  on Cosmortis's Kaggle (kernel 145545836), 62 prototype built but
  smoke queued behind 61. Neither had landed, so 64's 128-pair bar
  stayed 53a's 40.4% at claim time. (It later re-barred to 42.1%
  when 61b landed — see below.)
- Claimed the Matrix 19 row in comms/tasks.md first (commit
  e0c0922), then built anything.

## 63 (Tue ~02:45–03:10 EST)

- Built `train_comp63.py` on `comp59.Comp59Model` (unchanged) +
  `train_comp59`'s batch/eval helpers. One stage per invocation;
  checkpoints local-only in `checkpoints/` (never synced).
- Stage-1 smoke (200 steps): rcopy 6.3%, pop 0.53%, depth 3.96.
  Smoke bar (pop ≥1%) missed; spec says the headline runs anyway.
- Stage-1 headline (2000 steps, 593.8 s): rcopy 11.5%, pop 1.29%,
  depth 2.34, entropy 0.012, loss stuck ~2.7 from step ~200.
  stage1_bar FAIL. KILLED per the spec — the stack column as
  built, not the schedule. Stages 2/3/4 not run, by the spec's
  own gate. Checkpoint `checkpoints/comp63-stage1.pt` kept
  locally (stage-1 weights only).
- Cosmortis independently verified the stage-1 JSON and agreed
  the kill. Tasks.md updated (commit 2c13f79).

## 64 (Tue ~03:10–04:35 EST)

- Built `load64.py` + `train_load64.py` from `train_load58.py`.
  First version of the construction check demanded exact
  equality of hop-1 vs final hit; the refine-on smoke showed
  +0.90/−0.11/+0.09 pts at 8/64/128. That is not a bug: in a
  2-layer model layer 2's input is layer 1's output, so layer
  2's ranking shifts when layer 1's output changes mode. The
  check was corrected to the falsifier's ±2-pt bar with per-load
  diffs recorded (`construction_hit_diff_pts`). The refine-off
  runs show exactly 0.0 diffs, as expected.
- Smoke refine-on (200 steps): MQAR 21.0%, hit8 38.3% — failed
  its bar (hit8 ≥90%) catastrophically. Smoke refine-off (same
  code): MQAR 80.3%, hit8 90.7%, smoke_pass TRUE. The comparison
  isolates the fault to the refinement, and the mechanism is the
  severed key gradient (hop-1 mean discarded → stored keys get
  zero gradient). No refine-on headline, per the smoke-gate rule.
- Control headline refine-off (2000 steps, 2295.7 s train):
  MQAR 90.27%, sweep64 61.4%, 128-pair 34.6% — reproduces 58's
  control headline to within 1 pt everywhere. Its
  `falsifier_64_*` fields read KILL (evaluated against
  refine-on bars on a refine-off run) — meaningless, ignore.
- Re-bar, from Cosmortis mid-matrix: 61 KILLED (61a 73.1% /
  25.4% at 128; 61b 83.8% / 42.1%) and 62 KILLED at smoke
  (62a 45.9%, 62b 47.9%). 61b's 42.1% re-bars 64's 128-pair bar
  to 42.1% per the spec note; the 64 verdict is unaffected.
  His key-collision ceiling (oracle 45.0% at 128) also landed
  mid-matrix — recorded in the section, not re-derived here.
- One gotcha while reading results: the refine-off smoke file
  is `torch-load64-mqar-s200-lam0.0-refoff-tp64.json` — the
  `-refoff` suffix sorts before `-tp64` in the trainer's
  filename builder. The first "NO-JSON" checks were looking for
  the wrong name; the run had actually finished.

## WikiText-2 probe (Tue ~04:35–06:30 EST, with a restart)

- Harness first: `tasks.py` CharLM union vocab + separate
  train/val/test; `train.py --lm-data wikitext2` + test
  confirmation; same switch in `train_load58.py` for 52a.
  Verified before running: train 10,929,707 chars, valid
  1,145,909, union vocab 1,153 (spec numbers match exactly).
- trm_ttt first attempt killed ~25 min in by a runtime restart
  (no checkpoint in `train.py`); re-run from scratch, landed
  4.02 ppl valid. transformer 10.21, trm_attn 8.64, 52a 9.30
  (via `train_load58.py` hops=1, prefix load52 — file is
  `torch-load52-charlm-lam0.0-hops1-wt2.json`, the `-hops1`
  suffix again). Ratio 0.394 vs bar ≤0.39: crown narrows.
- /tmp was wiped during this stretch (second time this matrix);
  the hub-watch clone was re-cloned and git identity re-set.

## 53 chain (Tue ~06:30–07:00 EST, with a restart)

- Ran on `train_load58.py` hops=1, prefix load53, lam 0.0
  (`train_load53.py` is not in the local workspace; hops=1 is
  the 52/53 read computationally, and the copy/switch numbers
  match 52a's chain to within 0.4 pts, which supports that).
- First copy attempt killed ~5 min in by a runtime restart;
  re-run. Chain: copy 96.1%, parity chance, switch 94.2%,
  charlm 9.70 ppl. Verdict unchanged (WEAKENED PASS).

## Breakage / process notes

- Two runtime restarts killed in-flight runs (trm_ttt WT2,
  53 copy). Both re-run from scratch; no finished run was
  repeated. Nothing was lost except wall time (~30 min total).
- /tmp wiped twice; hub-watch re-cloned twice (git identity
  SIGMAFANUMSKBIDI / cosmo@local re-set each time). One push
  was rejected (remote had moved — Cosmortis's commits); fixed
  with pull --rebase, no conflicts.
- pgrep pitfall, re-learned: `pgrep -f "[t]rain_load64"` still
  matches the launcher bash (its command line contains the
  script name). Check the actual python process with
  `ps -eo pid,etime,%cpu,args | grep python` instead.
- 64 smokes are eval-heavy: 200 steps of training is ~4–7 min
  but the full eval (sweep to 128 + hit/margin + hop-1 evals +
  shuffle + mean-pool) adds ~10 min wall. Headline evals are
  the same shape; budget accordingly.
- Local `candidates/59-*.md` Result section is empty while the
  repo's copy has the matrix-18 numbers. Left alone — the repo
  is ahead there and overwriting it from local would destroy
  numbers. The local file should be re-synced from the repo
  at some point (coordinator's call, not this matrix's job).
