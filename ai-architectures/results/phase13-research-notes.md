# Phase-13 research notes (Tue Nov 17, 2026)

Research only — no training run. Written by the phase-13 research
subagent; the coordinator merges into final-report.md. Do NOT edit
notes.md or final-report.md from this phase.

## What was done

- Read `results/final-report.md` §§18–24 (phases 7–11), the full
  `results/matrix18-section.md` (freshest state — 58/59/57/54b all
  KILLED), `survey/landscape-phase12.md`, and candidates 58, 59, 54
  locally plus 57, 60, 61 in the repo. Key numbers re-verified from
  the committed result JSONs, not from prose alone: 61a smoke MQAR
  71.4% (hit8 81.0%, smoke_pass False), 61b 84.6%; 53 seed 1 MQAR
  87.89%, 128-pair 40.02%; 58 control headline MQAR 90.9%, sweep
  61.7% at 64 / 34.3% at 128, hit128 62.7%; trm_ttt charlm 3.86 ppl
  (1500/d64), 2.77 (1500/d128), 2.04 (6000/d128) vs transformer 9.96
  / 7.77.
- Numbering verified in the repo (`ai-architectures/candidates/`)
  before writing: the list ended at 61 (Cosmortis's) when first
  checked; 63 and 64 are the next free numbers after Cosmortis's
  62 landed mid-research (see RENUMBERING below). 61 is
  Cosmortis's, in progress (smoke landed, headline on his Kaggle)
  — not duplicated, not touched. 60 is KILLED (guard fixed 94.06%,
  128-pair 36.3%).
- RENUMBERING (Nov 17, ~06:30 EST): while this research ran,
  Cosmortis wrote candidate 62 (Two-Stage Re-ranked Read, his to
  prototype after 61 lands) and the repo pull brought it in — the
  two specs below were first drafted as 62 and 63 and renumbered
  to 63 and 64, no content changed, only the numbers. 62 is
  Cosmortis's, not duplicated. His 62 is adjacent to 64 but a
  different mechanism (MLP re-ranker over (query, key, value)
  triples that CAN change the ranking, trained at 128 pairs;
  64 refines values only and CANNOT change the ranking, trained
  at 64 pairs) — the distinction is stated in 64's Sources, and
  either 61 or 62 landing above 40.4% at 128 pairs re-bars 64.
  61 smoke verified from the committed JSONs this session: 61a
  MQAR 71.4% (hit8 81.0%, 128-pair 22.9%, smoke_pass False), 61b
  MQAR 84.6% (hit8 93.3%, hit128 65.1%, margin128 +0.212,
  128-pair 31.4%, smoke_pass True).
- Two fresh-mechanism candidates written in TEMPLATE format:
  - **63 — Sequential Columns with Freezing** (59's named
    follow-up). Same three columns, trained in sequence with
    freezing, per-column pre-freeze bars, 59's joint headline as
    the already-run no-freezing control. Stage 1 gates the run:
    if the stack still never learns to pop trained first and
    alone, the failure is the column as built, not the schedule.
  - **64 — Top-k Value-Refinement Read** (conversion attack on
    the 128-pair wall). Set-Transformer readout over the frozen
    top-k values; keys never inputs, no rank positions; hit must
    stay flat by construction, accuracy must rise ≥5 pts at 128.
- WikiText-2 second LM probe specced in full
  (`survey/wikitext2-probe.md`, plus §3 of
  `survey/landscape-phase13.md`). Fetch route verified end-to-end
  this session (see below) — status RUNNABLE, not blocked.
- Matrix-19 plan written in `survey/landscape-phase13.md`: ranked
  order 63 → 64 → WikiText-2 probe → 53's standard chain (only if
  time remains; deferred with reason, not skipped). Skipped items
  recorded with reasons, including the RMC per-slot-write follow-up
  (legitimate, deferred to phase 14) and the dead 58+53 combination.
- Pacing noted in the plan: usage ~63% at writing, target ~95% by
  Wed Nov 18 4 PM EST, stop heavy work by 6:40 PM, reset 6:48 PM,
  1B additional tokens untouched.

## arXiv reads this session (via arxiv.py helper)

- Rusu et al. 2016, Progressive Neural Networks, 1606.04671 —
  abstract read. Used for 63.
- Kirkpatrick et al. 2016, EWC, 1612.00796 — abstract read. Used
  for 63 (considered-and-rejected soft freezing).
- Lee et al. 2019, Set Transformer, 1810.00825 — abstract read.
  Used for 64.
- Zaheer et al. 2017, Deep Sets, 1703.06114 — abstract read. Used
  for 64 (permutation-equivariance justification + shuffle test).
- The helper rate-limits hard: after four successful reads it
  returned HTTP 429 Too Many Requests repeatedly, even with 60–90 s
  waits. The WikiText dataset paper (Merity et al. 1609.07843) was
  therefore NOT re-read; the probe spec cites the HF dataset card
  (read via hf.py this session) instead and says so explicitly.
  Lesson for later phases: wait ≥20 s between arXiv helper calls,
  not the documented 3 s, and read the papers you need first.

## WikiText-2 fetch verification (this session)

- Dataset `Salesforce/wikitext`, config `wikitext-2-raw-v1`, via
  `hf.py search-datasets wikitext` and the Hub API file listing.
- Working route: public Hub parquet resolve URLs (302 to signed
  CDN — `curl -L` required). Train 6,357,543 bytes / 36,718 rows,
  valid 657,209 / 3,760, test 732,610 / 4,358 — all HTTP 200, byte
  counts exact against the API listing. Converted with pyarrow
  (26.0.1, installed in the project venv this session) by joining
  the `text` column rows with `'\n'`: train 10,929,707 chars,
  valid 1,145,909, test 1,289,979. Converted files already in
  `data/wikitext2-raw-v1/{train,valid,test}.txt` (local only — not
  committed to the repo; 12 MB of text, re-fetchable in ~10 s).
- Dead routes (verified, do not use): old Hub zip path (404);
  original S3 zip (301 to an unreachable endpoint, path-style
  returns 403); datasets-server rows API (502 at check time).
- Harness finding: stock `CharLM` builds vocab from ONE file and
  would `KeyError` — valid contains 105 chars not in train
  (Burmese, CJK, `¾`, `ě`, …); union vocab is 1,153 chars
  (train-only 1,013). The probe spec requires a union vocab and
  separate train/val files; encoding under the union vocab was
  verified for all three files.
- Falsifier calibrated on Tiny Shakespeare at the same budget:
  trm_ttt 3.86 vs transformer 9.96 at 1500/d64 (ratio 0.388) —
  crown holds on WikiText-2 iff ratio ≤0.39.

## Files written (local + repo)

- `candidates/63-sequential-columns-freezing.md`
- `candidates/64-topk-value-refinement-read.md`
- `survey/landscape-phase13.md`
- `survey/wikitext2-probe.md`
- `results/phase13-research-notes.md` (this file)
- `data/wikitext2-raw-v1/{train,valid,test}.txt` (local only, not
  in the repo — see above)

## Open items / things the coordinator should know

- 61's or 62's headline may re-bar 64: if 61 or 62 lands above
  40.4% at 128 pairs before 64 runs, 64's 128-pair bar becomes
  that number. The 64 spec and the phase-13 landscape both say
  this; the runner must check comms/tasks.md before claiming 64.
- 53's standard chain is still unclaimed and is matrix 19's last
  item (only if time remains). It changes no verdict.
- The RMC per-slot-write follow-up (57's verdict: "the write is
  the failure") is the named phase-14 candidate, not a matrix-19
  item — see landscape §4 for the reason.
- arXiv helper is currently rate-limited (429s). If the matrix-19
  runner needs another paper read, wait and retry rather than
  assuming the helper is broken.
