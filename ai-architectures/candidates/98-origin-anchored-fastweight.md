# Candidate 98 — Origin-Anchored Fast Weight (a second TTT state that remembers the start of the sequence)

> Numbering note: numbers verified free in the LOCAL list (`candidates/`)
> before writing — the list ends at 97 (99–102 are the other phase-20
> candidates). Check the REPO list before claiming, per phase 19's
> collision lesson. This is the phase-20 researcher's fifth pick: a
> transfer of this week's Bilateral Log-Linear Attention mechanism
> into 85's TTT column, with a WT2-only falsifier.

## Name
Origin-Anchored Fast Weight (the TTT layer keeps a second fast-weight
state, trained only on the first chunk of the sequence and read at
every position, so early context keeps fine resolution)

## Core mechanism (in plain words)
85's TTT layer (`TTTFastWeightLayer`, chunk=16) updates its fast
weight once per chunk and blends it into a slow state each chunk, then
resets toward the slow state. Every chunk's influence therefore decays
as later chunks arrive: the first chunk of a 128-token sequence has
been blended and diluted 7 times by the end. Early context washes out.
That is a structural property of the chunked TTT design, not a tuning
choice.

Bilateral Log-Linear Attention (Islam & Cong, arXiv:2611.18974, Nov
13) names the same problem in log-linear attention — its hierarchy
"favours finer resolution near the current query while compressing
earlier context into coarser summaries" — and fixes it by pairing the
existing hierarchy with a second hierarchy anchored at the sequence
origin. The two branches together give fine access to both early and
recent context. The result: multi-query associative recall 76.37% ->
96.12%, and RULER needle-in-a-haystack tasks 26.97% -> 50.03% at
6k context.

The transfer into 85's TTT column: keep the existing per-chunk fast
weight W (recent context) exactly as it is, and add a second fast
weight W_origin (same shape, dk x dv = 32x32), updated ONLY on the
first chunk of each sequence (tokens 0–15) with the same
reconstruction inner step, and then FROZEN for the rest of the
sequence. The layer's output at every position is the sum of the two
reads: `o = o_proj(W^T q) + o_proj(W_origin^T q)`, with a learned
scalar gate per read (init 1.0 and 0.5) so the model can weight them.
W_origin is re-initialised to zero at every sequence start, like W.
One variable changes from 85: the second, origin-anchored fast
weight and its read. Total new params: one 32x32 state (not learned —
it is computed per sequence) plus two scalars. The learned projections
(q/k/v/o) are shared between the two reads — no new projection
matrices — so the mechanism cannot win by adding parameters; it can
only win by keeping early information available.

Why this is different from candidate 27 (log-linear GDN, dead in this
run): 27 was a log-linear ATTENTION layer, a replacement for the
mixing mechanism. This is a second STATE inside the existing TTT
layer, which is a different device in a different place, and its
falsifier is WT2 perplexity, not recall. The distinction is stated so
the two are not confused.

## Why it could beat a transformer
- It attacks a named, measured weakness of the exact layer that
  carries 85's LM advantage. The TTT layer is the LM advantage
  (TRM+TTT 2.86 vs transformer 8.85), and its chunked design dilutes
  early context by construction. The Bilateral paper's numbers say
  the fix is worth ~20 pts on recall and ~23 pts on needle tasks in
  their setting — the largest single-mechanism gain in this week's
  literature for early-context access. If even a fraction transfers
  to WT2 perplexity, the d=128 crown (2.26) moves.
- It is nearly free. One extra 32x32 state per sequence, one extra
  inner step per sequence (on the first chunk only), two scalars.
  No new learned parameters of substance, no new trainer, no Kaggle
  for the gate — local CPU at d=128.
- The failure is informative. If W_origin's read gate learns to ~0,
  the model is saying early context does not help LM perplexity at
  this scale — which would mean the TTT layer's dilution is not a
  bottleneck for language modelling, only for recall tasks. That
  distinguishes "early context matters for recall" from "early
  context matters for LM", which the Bilateral paper does not
  separate (its LM evidence is needle retrieval, not perplexity).
- The gate diagnostic makes the mechanism checkable: report the
  learned gate values. A passing headline with the origin gate at
  ~0 is not a pass — it is a build artefact, and the verdict says so.

## What it would fail at
- The first chunk may carry no special information on WT2. The
  Bilateral gain is on recall/needle tasks, where the queried
  information sits at a specific early position. On WT2 charlm, the
  first 16 characters of a 128-token chunk are ordinary text — there
  is no reason the model needs them at fine resolution, and the
  origin read may add noise. The gate diagnostic catches this: if
  the origin gate collapses to ~0 during training, the model has
  voted against the mechanism, and the verdict is KILLED on its own
  diagnosis even if the headline is flat.
- The two reads could interfere. The output is a sum of two reads
  through the SAME o_proj; if W_origin's read is stale or noisy, it
  corrupts W's read at every position. The ablation (origin read
  zeroed at eval) separates this: if zeroing the origin read
  IMPROVES val ppl, the origin state is actively harmful — KILLED,
  with the interference named.
- The falsifier is WT2-only by design, and that is a deliberate
  narrowing. The run's distinct-key MQAR is already solved (65:
  99.8% at every load), so there is no recall leg left to falsify
  against — a recall gain here would be unmeasurable. If the
  candidate only helps recall tasks, this falsifier cannot see it,
  and that limitation is stated here, not hidden. The honest scope
  is: does origin anchoring help language modelling.
- Cost is small but the build touches the TTT inner loop, which is
  the most delicate code in the run (differentiable inner loop,
  create_graph=True). A bug there corrupts the outer training
  silently. The control check (flag off reproduces 85's d=128 val
  2.26 exactly) is mandatory before the headline, not optional.

## What would falsify it (a test that could kill it)
- d=128 gate (mandatory, FIRST, local CPU): 85 + origin-anchored
  fast weight, d=128, 1500 steps, seed 0, 85's exact recipe
  otherwise. Bars: WT2 val ppl < 2.264 (85's number) AND joint
  guard (59's falsifier verbatim) AND origin-read ablation >= 0.02
  ppl (zeroing the origin read at eval must cost at least 0.02 ppl
  — the origin state must be load-bearing). If val >= 2.264,
  KILLED — origin anchoring does not move the LM crown at d=128.
  If val < 2.264 but the ablation is < 0.02, KILLED on its own
  diagnosis (decoration — the headline moved for another reason).
- Origin-gate diagnostic (mandatory, report it): the learned gate
  values for the chunk read and the origin read at the end of
  training. If the origin gate is ~0 (< 0.05), the model voted
  against the mechanism — KILLED on its own diagnosis, whatever the
  headline says. If the origin gate is > 0.3 and the ablation
  passes, the mechanism is genuinely in use.
- Interference check (mandatory, report it): val ppl with the origin
  read zeroed at eval. If zeroing IMPROVES val ppl, the origin state
  is actively harmful — KILLED, with the interference named.
- Joint guard (mandatory if the LM gate passes): 59's falsifier
  verbatim at d=128. If the joint fails while the LM gate passes,
  the origin state helped text but broke the exact-memory legs —
  WEAKENED PASS, with the leg named.
- Verdict rule (stated up front): WT2 val < 2.264 AND joint guard
  holds AND origin ablation >= 0.02 AND origin gate > 0.05 = PASS
  (origin anchoring buys LM perplexity in the hybrid). Val fails =
  KILLED. Headline passes with ablation < 0.02 or gate ~0 = KILLED
  on its own diagnosis. Origin read harmful when zeroed = KILLED
  (interference). Joint fails = WEAKENED PASS.
- No d=192/d=1536 probe in this candidate: the gate is d=128 only.
  A scale probe is the follow-up if the gate passes, not part of
  this falsifier.

## Prototype plan
- Model: `models.py` `TTTFastWeightLayer` gains a second state
  `W_origin (B, dk, dv)`, updated once (on the first chunk only)
  with the same analytic-gradient inner step, frozen thereafter,
  and a second read summed into the output with learned scalar
  gates (`nn.Parameter` x2, init 1.0 / 0.5). Behind a
  `--origin-anchor` flag (flag off = 85 exactly — verify by
  reproducing 85's d=128 WT2 val 2.26 before running the gate).
  The q/k/v/o projections are shared; no new projection matrices.
  Wire checkpoint.py from the first build.
- Trainer: `train_comp85_charlm.py` + the flag for the LM leg;
  the 85 joint trainer + the flag for the guard. Log per-eval: val
  ppl, origin gate values, layer-0/1 mean depth; origin-read
  ablation at the end. Results
  `results/torch-comp98-charlm-d128-wt2.json` and
  `results/torch-comp98-joint.json`.
- Smoke test: d=128, 200 steps, seed 0, flag on. Criteria: finite
  loss, val ppl < 90, origin gate > 0 after 200 steps (the gate
  must not collapse immediately), layer-0 push rate > 0.
- Headline: d=128 gate (1500 steps, local CPU) + joint guard.
  Claim the job in comms/tasks.md before building. One training at
  a time (box rule).
- Cost control: worst case ≈ 1 h local CPU (gate + joint). No
  Kaggle. If the d=128 gate fails, the candidate is dead at ~1 h.

## Sources
- Islam & Cong 2026, Bilateral Log-Linear Attention,
  arXiv:2611.18974 (abstract read this session): origin-anchored
  second hierarchy; MQAR 76.37% -> 96.12%; RULER needle 26.97% ->
  50.03% at 6k context.
- Candidate 85: WT2 val ppl 2.264 at d=128 — the base and the bar.
- Candidate 65: distinct-key MQAR 99.8% at every load — why this
  falsifier is WT2-only.
- Candidate 27 (log-linear GDN): dead in this run — stated as a
  different device (a replacement mixing layer, not a second TTT
  state) so the two are not confused.

## Result (fill in only after running it)
