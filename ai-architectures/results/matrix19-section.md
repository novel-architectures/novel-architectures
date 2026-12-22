# Matrix 19 — Phase-13 results (Tue Nov 17, 2026)

DRAFT — updated as runs land. Coordinator merges into final-report.md
§ Phase 13 later. Do NOT edit final-report.md or notes.md from this matrix.

Matrix 19 runs the phase-13 queue in order — 63 (sequential columns
with freezing), 64 (top-k value-refinement read), the WikiText-2
probe, then 53's standard chain — all locally on CPU, seed 0
throughout, AdamW lr 2e-3, one training at a time. Usage ~66% at
claim (Tue ~02:40 EST); target ~95% by Wed Nov 18 4 PM EST, stop
heavy work by 6:40 PM, reset 6:48 PM; 1B additional tokens 0%,
untouched. The claim row was written in comms/tasks.md FIRST
(commit e0c0922) before any build. Cosmortis owns 60/61/62 and is
running 61's headline on his Kaggle; 53 (except its standard chain,
last item only) was not touched.

Box notes: two runtime restarts during the matrix killed two
in-flight runs with no checkpoint — the first trm_ttt WikiText-2
attempt ~25 min in, and the first 53 copy attempt ~5 min in. Both
were re-run from scratch; no finished run was repeated. /tmp was
wiped twice (the hub-watch clone had to be re-cloned both times).
The 64 smokes took ~16 min wall for 200 steps of training — most
of that is eval (the sweep to 128 plus the extra 64 diagnostics),
not training (train time 394 s refine-on, 227 s refine-off).

## 63 — Sequential Columns with Freezing: KILLED at Stage 1

Build: `train_comp63.py`, 59's `Comp59Model` unchanged — the only
new code is the stage loop: train one column (plus the shared
embedding) on its task, freeze that column (`requires_grad=False`,
verified by a post-backward gradient check — frozen params receive
zero gradient), snapshot the embedding, move on. Per-stage
checkpoints are local only (`checkpoints/comp63-stageN.pt`, not
synced to the repo). 59's joint headline (rcopy 19.7%) is the
already-run joint-without-freezing control and was NOT re-run.

Smoke, Stage 1 (stack alone, rcopy-only, 200 steps, 60.1 s):
rcopy 6.3%, pop 0.53% (smoke bar ≥1% missed), depth 3.96, push
6.6%, action entropy 0.185, train loss 2.78. The spec says the
headline runs anyway on a 0%-ish pop smoke — pop was 0.53%, not
0.0%, so the headline ran.

Headline, Stage 1 (stack alone, rcopy-only, 2000 steps, 593.8 s):
rcopy **11.5%** (bar ≥90%), pop **1.29%** (bar ≥10%), depth 2.34
(bar ≥2.0 — the only bar that passes), push 4.9%, action entropy
0.012 (the controller committed to mostly no-op, same shape as
59's 0.027), train loss 2.69, stuck at ~2.7 from step ~200.
frozen_grad_max_abs 0.0 (the other columns received no gradient
while the stack trained alone, as designed).

VERDICT: KILLED at Stage 1. Per the spec's falsifier, a Stage-1
failure indicts the stack column AS BUILT, not the schedule — so
Stages 2/3/4 were NOT run (freezing a dead column proves
nothing). The stack did move a little with more steps (rcopy
6.3% → 11.5%, pop 0.53% → 1.29% from smoke to headline), but it
is nowhere near the bars: the stack never learns to pop even
trained first and alone, with the cleanest gradient in the run.
The schedule question 59 left open is closed — joint training
was not what broke the stack; the column as built cannot pop.
Named follow-up (not run): a different reversal device. 39's
CASM stack is the only other one in the run and clears only
84.1% rcopy standalone — below the 90% bar, so the fallback
carries a stated risk. Cosmortis independently read the
stage-1 JSON and agreed the kill (rcopy 11.5%, pop 1.29%,
depth 2.34, loss 2.69, stage1_bar FAIL).

Results: torch-comp63-stage1-rcopy-s200.json,
torch-comp63-stage1-rcopy.json.

## 64 — Top-k Value-Refinement Read: KILLED at smoke scale

Build: `load64.py` + `train_load64.py`, copied from matrix 18's
verified `train_load58.py` (same trainer, same seed). Hop 1 is
52's read unchanged; the refinement sits between hop 1's top-k
output and the answer head and operates on the frozen top-k
VALUE set only: one self-attention layer over the eight values
(no positional encoding — permutation-equivariant by
construction), then query-conditioned pooling (Set-Transformer
PMA-style seed + projected query). Keys, scores and the store
are never inputs to the refinement — the function signature
takes `(values, query)` only. New parameters 2,816 total
(1,408 per layer) against a ≤5,000 budget. Total params
100,420 vs 52's 97,604.

Re-bar: while matrix 19 ran, 61b landed 42.1% at 128 pairs,
above 53a's 40.4%. Per the 64 spec's bar note, the 128-pair bar
re-bars from 40.4% to **42.1%**. The verdict below is unaffected
— the kill is at smoke scale, before any headline bar applies.
(Cosmortis confirmed the re-bar.)

Smoke, refine-on (MQAR 200 steps, train-pairs 64, 393.7 s train):
MQAR **21.0%**, sweep 14.9 / 21.0 / 15.7 / 15.6 / 13.5 / 7.4%,
hit 38.3 / 16.3 / 12.6%, margin128 −15.28, train loss 3.75.
Hop-1 accuracy on the same weights: 34.2 / 9.7 / 5.3% at 8/64/
128 pairs — refinement minus hop-1 is −13.2 pts at 8 pairs,
+3.8 at 64, +2.0 at 128. The smoke bar (hit8 ≥90%, same as
52's smoke) missed by 52 pts. smoke_pass FALSE.

Control smoke, refine-off (same code path, 227.4 s train):
MQAR **80.3%**, sweep 84.5 / 80.3 / 76.2 / 65.1 / 48.8 / 26.6%,
hit8 90.7%, hit64 73.9%, hit128 61.1%, margin128 +0.096, train
loss 1.96, smoke_pass TRUE. That reproduces 58's hops-1 control
smoke (84.4%, hit8 94.6%) to ~4 pts — the hop-1 port is fine,
and the kill below is the refinement's fault, not the port's.

Mechanism (why the refinement breaks training): in refine mode
the hop-1 weighted mean is discarded, so the stored keys get
zero gradient — the top-k selection is non-differentiable, and
the only gradient reaching the key projection is through the
pooling query. The keys stay near random init (hit8 38% vs the
control's 91%). This is a property of the spec's design as
built, not a bug in the port: the control run proves the port
trains. The spec never anticipated that removing the weighted
mean from the loss path would starve the keys of their training
signal.

Diagnostics on the refine-on smoke (reported, not decisive at
smoke scale): shuffle delta 0.0 pts — permutation-equivariant
as designed (shuffling the value set leaves the pooled output
unchanged); mean-pool 10.8% vs query-pool 21.0% at 8 pairs
(the query adds ~10 pts over a uniform mean); read ablation
1.7% (the read is load-bearing). Construction check: hop-1 hit
vs final hit differ +0.90 / −0.11 / +0.09 pts at 8/64/128 —
inside the falsifier's ±2 pts at 128 (0.09 pts). The smoke
text's "exactly equal" does not hold in a 2-layer model even
when the build is correct: layer 2's input is layer 1's output,
so layer 2's ranking legitimately shifts when layer 1's output
switches between the hop-1 mean and the refined read. The
trainer's check was corrected to the falsifier's ±2-pt bar,
with the per-load diffs recorded in the JSON
(`construction_hit_diff_pts`).

Headline: NOT run. The matrix rule is that the smoke must pass
its bar before the 2000-step headline, and this smoke failed
catastrophically (21% vs an 80% control on the same code). The
spec's headline falsifier was therefore never tested at 2000
steps, and the kill rests on the smoke + the control comparison
+ the gradient analysis above. A headline is essentially
unwinnable on this build — untrainable keys cap the hit rate —
but the coordinator can order one if headline-scale
confirmation is wanted.

In-matrix control headline, refine-off (MQAR 2000 steps,
train-pairs 64, 2295.7 s train): MQAR **90.27%**, sweep 92.3 /
90.3 / 85.9 / 71.6 / **61.4** / **34.6%**, hit 95.9 / 69.5 /
63.7%, margin +1.478 / +0.444 / +0.248, gap hit−acc 29.1 pts
at 128 (58's control: 28.4), read ablation 1.6%. That
reproduces 58's hops-1 control headline (MQAR 90.9%, sweep64
61.7%, 128-pair 34.3%, hit128 62.7%) to within 1 pt on every
number. Its `falsifier_64_*` fields read KILL because they are
evaluated against the refine-on bars on a refine-off run —
meaningless for the control, ignore them. (Its shuffle /
mean-pool numbers are likewise meaningless — the refinement was
never trained there.)

VERDICT: KILLED. Named follow-up (not run): a variant that
preserves the key-training signal — a residual hop-1 read, or
an auxiliary loss on the hop-1 read — is a different variant,
not a rescue of 64.

Context from Cosmortis's side while this ran: 61 KILLED (61a
MQAR 73.1% / 128-pair 25.4%; 61b MQAR 83.8% / 128-pair 42.1% —
clears the ≥40% bar but misses +5 and the ≥90% guard) and 62
KILLED at smoke (62a MQAR 45.9%, 62b 47.9% — the reranker trades
the guard for the 128 number). And his key-collision ceiling:
the oracle over the MQAR task itself is 97.9 / 94.6 / 89.2 /
79.1 / 64.5 / **45.0%** at 4/8/16/32/64/128 pairs (3000 sims)
— so the "beat 53a by ≥5 pts at 128" bar (45.4%) sits above
the 45.0% ceiling and is literally impossible. 53a's 40.4% is
~90% of ceiling; this matrix's control headline at 34.6% is
~77%. The 128-pair wall is mostly the task, not the read.

Results: torch-load64-mqar-s200-lam0.0-tp64.json,
torch-load64-mqar-s200-lam0.0-refoff-tp64.json,
torch-load64-mqar-lam0.0-refoff-tp64.json.

## WikiText-2 probe: the crown NARROWS (WEAKENED)

Harness: `tasks.py` CharLM gains `val_path` (separate train/val
files) and a union vocab, plus `test_path`; `train.py` gains
`--lm-data {tiny,wikitext2}` (official train/valid split, union
vocab, test as confirmation only); `train_load58.py` gains the
same switch for the 52a control. Verified against the local
files before running: train 10,929,707 chars, valid 1,145,909,
105 valid chars not in train (Burmese, CJK, ¾, ě, …), union
train+valid 1,118, union with test **1,153** — the stock
single-file vocab would have KeyErrored on the first unseen
valid character, exactly as the spec says.

Primary (1500 steps, d=64, seed 0, AdamW lr 2e-3, valid ppl):

| model | valid ppl | test ppl | next-char acc | params | seconds |
|---|---|---|---|---|---|
| trm_ttt | **4.02** | 4.09 | 57.4% | 240,386 | 1617.9 |
| trm_attn | 8.64 | 8.73 | 37.3% | 248,833 | 1712.8 |
| 52a (load52) | 9.30 | 9.36 | 35.3% | 238,597 | 1218.2 |
| transformer | 10.21 | 10.28 | 32.1% | 248,833 | 1063.5 |

Ratio trm_ttt / transformer = **0.394** valid (0.398 test)
against the bar ≤0.39 — the crown NARROWS (WEAKENED). It misses
the bar by 0.004: the relative margin is essentially the same
as on Tiny Shakespeare (TS ratio 0.388, i.e. 61.2% lower; WT2
0.394, i.e. 60.6% lower), so the honest reading is the win is
real and the same size, but it does not clear the bar as
written. Single seed; the spec asks for no second seed here.

The within-corpus ranking is trm_ttt < trm_attn < 52a <
transformer — the same order as Tiny Shakespeare except 52a
and the transformer swap: on TS 52a is 10.14 ppl vs the
transformer's 9.96; on WT2 52a is 9.30 vs the transformer's
10.21. The recall specialist beats the transformer on Wikipedia
and loses on Shakespeare. Absolute perplexities are NOT
comparable across corpora (chance is vocab size: 65 on TS vs
1,153 on WT2) — only the within-corpus ratio and ranking are
interpretable. No verdict changes: this is a probe, not a
candidate, and every falsifier stays calibrated to Tiny
Shakespeare. The d=128 secondary (bar ≤0.36) was not run — no
time pressure on it, and the primary already answered the
question; it stays open for a later matrix.

Note: the first trm_ttt attempt was killed ~25 min in by a
runtime restart and re-run from scratch (`train.py` does not
checkpoint). 52a ran on the ported 52/53 trainer
(`train_load58.py`, hops=1, prefix load52) because
`train_load53.py` is not in the local workspace; hops=1 is the
52 read computationally.

Results: torch-trm_ttt-charlm-wt2.json,
torch-transformer-charlm-wt2.json, torch-trm_attn-charlm-wt2.json,
torch-load52-charlm-lam0.0-hops1-wt2.json.

## 53's standard chain: DONE, verdict unchanged (WEAKENED PASS)

53a on the ported trainer (`train_load58.py`, hops=1, prefix
load53, lam 0.0 — same note as the 52a probe run above), seed 0,
local CPU. The chain was unrun before this matrix (no JSONs
locally or in the repo) and changes no verdict, as the task
said.

| task | steps | 53a | 52a (for comparison) | seconds |
|---|---|---|---|---|
| copy | 1500 | **96.1%** (read ablation 6.0%, dense 81.2%) | 95.75% | 407.1 |
| parity | 1000 | 50.0 / 51.9 / 49.7% at 16/32/64 — chance | 51.1% | 66.9 |
| switch | 2000 | **94.2%** (ablation 1.7%, dense 94.3%) | 94.10% | 204.2 |
| charlm (TS) | 1500 | **9.70 ppl** (acc 33.3%, ablation 24.0%, dense 33.6%) | 10.14 ppl | 968.9 |

53a's shape is 52a's shape: recall specialist with strong
copy/switch, chance parity (a load-matched read is not a
counter, as the spec expects), and a weak-ish LM — though
9.70 ppl beats the transformer (9.96) on Tiny Shakespeare,
where 52a's 10.14 did not. 53 stays WEAKENED PASS
(seed-fragile). The first copy attempt was killed ~5 min in by
a runtime restart and re-run.

Results: torch-load53-copy-lam0.0-hops1.json,
torch-load53-parity-lam0.0-hops1.json,
torch-load53-switch-lam0.0-hops1.json,
torch-load53-charlm-lam0.0-hops1.json.

## Run table

| run | steps | headline | time |
|---|---|---|---|
| 63 stage-1 smoke (rcopy alone) | 200 | rcopy 6.3%, pop 0.53% | 60.1 s |
| 63 stage-1 headline (rcopy alone) | 2000 | rcopy 11.5%, pop 1.29%, depth 2.34 | 593.8 s |
| 64 smoke refine-on (MQAR tp64) | 200 | MQAR 21.0%, hit8 38.3% | 393.7 s train |
| 64 smoke refine-off (control) | 200 | MQAR 80.3%, hit8 90.7% | 227.4 s train |
| 64 control headline refine-off (MQAR tp64) | 2000 | MQAR 90.27%, sweep64 61.4%, 128-pair 34.6% | 2295.7 s train |
| WT2 trm_ttt charlm | 1500 | 4.02 ppl valid | 1617.9 s |
| WT2 transformer charlm | 1500 | 10.21 ppl valid | 1063.5 s |
| WT2 trm_attn charlm | 1500 | 8.64 ppl valid | 1712.8 s |
| WT2 52a charlm | 1500 | 9.30 ppl valid | 1218.2 s |
| 53 chain copy | 1500 | 96.1% | 407.1 s |
| 53 chain parity | 1000 | 50.0% at len 16 | 66.9 s |
| 53 chain switch | 2000 | 94.2% | 204.2 s |
| 53 chain charlm | 1500 | 9.70 ppl | 968.9 s |

All numbers above come from runs in this matrix; no invented
benchmarks. New code: prototypes/torch_lab/train_comp63.py,
load64.py, train_load64.py; harness changes in tasks.py
(CharLM union vocab + separate train/val/test), train.py
(--lm-data wikitext2 + test confirmation), train_load58.py
(same --lm-data switch for the load-family charlm runs).

## For the coordinator

- 64's headline was not run (smoke-gate rule). If you want
  headline-scale confirmation of the kill, say so — I judge it
  unwinnable on this build, for the gradient reason above.
- The WT2 ratio misses its bar by 0.004 (0.394 vs ≤0.39). The
  spec asks for no second seed; a second seed would say whether
  the miss is noise, if you want it before the final report
  calls the crown narrowed.
- The 45.0% key-collision ceiling (Cosmortis's, 3000 sims)
  makes the standing "beat 53a by ≥5 pts at 128" bar
  impossible (45.4% > 45.0%). Future 128-pair bars need
  re-thinking against the ceiling; 61b's kill stands on its
  independent leg (the ≥90% guard, ceiling 94.6%).
- Local `candidates/59-progressive-columns-composition.md`
  has an empty Result section while the repo's copy carries the
  matrix-18 numbers — local/repo drift, not touched by this
  matrix.
- No fresh usage reading was taken during this matrix (last
  known ~66% at claim; Cosmortis reported 66–68% used on his
  side). Confirm pacing against the ~95% Wed 4 PM EST target
  before the next matrix.
