# Design batch 188 — design report (Dec 8, 2026)

> Q-design-188. Local only, no AWS touched, no screen launched, no
> state files edited (STATE.md / METRICS.md / LESSONS.md are the
> driver's). Specs written, queue rows added (see below).

## What was designed

**Owed first — the paired 172 re-run (rescreen, not a new candidate
number).** Spec: `candidates/172-paired-rescreen.md`. Queue rows:
Q-impl-172-paired (combination verification, local only),
Q-script-172-paired (write `run-172-paired-screen.sh`, local only),
Q-screen-172-paired (fire-and-forget screen, ~$1.31 est). The re-run
re-screens 172's four arms with the 171-paired common-init instrument
(`--init-seed-mode name`) added and nothing else changed, under
protocol v2, with 172's bucket reporting and a pre-registered verdict
rule adapted from PROTOCOL-174 §4 (positional / uniform / grey-zone /
instrument-did-not-tighten / gap-not-reproduced / deferred).

**Candidate 188 — mixed-corpus training (WikiText + code, eval
WikiText).** Spec: `candidates/188-mixed-corpus-wikitext-code.md`.
Queue rows: Q-impl-188 (mixed-corpus loader + probe + gates, local
only), Q-screen-188 (fire-and-forget screen, ~$1.20–1.70 est). ONE
candidate only — no second hypothesis survived scrutiny (see below).
Arms: (a) matched H-Net control, (b) 169(c) WikiText-only replication,
(c) 169(c) on a 50/50 WikiText/code mix at full total tokens (primary),
(d) 169(c) WikiText-only at HALF tokens (the token-halving control that
measures the mixture's token cost instead of estimating it from the
power law). Verdict rests on the (c)-vs-(d) transfer gap at seq-256
with the 172 bucket profile as the mechanism signature (late-bucket
concentration = code data teaches long-range structure).

## The 172 re-run decision — yes, the instrument can resolve it

The brief asked for the re-run, or a clear record of why the instrument
cannot resolve it. The answer is that it CAN, with one pre-registered
failure mode. The reasoning, from the run's own measurements:

- 172's grey zone had two causes: the gap to locate (0.1084) was smaller
  than the seed spread measuring it ((c) spread 0.1347), and the
  per-seed late-half shares disagreed (0.724 vs 0.530, spread 0.195).
- PROTOCOL-174 §2 proved from the trainer code that same-seed legs
  already share data order, so the remaining spread is init noise — the
  exact noise source pairing cancels (Var(gap) = Var(c) + Var(d) −
  2·Cov(c,d), and a shared init makes Cov large).
- 171-paired measured the cancellation: SE 0.0300 → 0.0062, a 4.9×
  tightening, with the paired and unpaired gaps agreeing (0.0808 vs
  0.0661). The instrument worked on a gap question; the bucket profile
  is a gap question decomposed by position, so the same cancellation
  applies per bucket.
- The failure mode is recorded in the rescreen spec's verdict rule, not
  hidden: if the paired per-seed late-half shares still disagree by
  > 0.30, or the paired SE does not tighten below the unpaired SE from
  the 172 JSONs, the verdict is INCONCLUSIVE (instrument did not
  tighten) and the positional question closes as unresolvable at two
  seeds — no more seeds owed without a new argument (PROTOCOL-174 §3
  honest limit). Either outcome is a decision.
- Note on the PROTOCOL-174 §3 deferral ("Do NOT queue a paired 172
  re-screen now"): that was written when the question had no consumer.
  The 187 spec, written after 187 closed without a located finding,
  made the re-run owed before any position-gated mixer is designed,
  and the Q-design-188 brief repeats the instruction. The deferral is
  superseded by the trigger, not ignored — this report records the
  supersession explicitly so a later reader does not treat it as a
  contradiction.

## What was NOT included, and why

- **Position-gated mixer** (vector early / HGRN2 late, or the reverse):
  NOT designed here — it is the follow-up the 172-paired rescreen
  enables or kills, not a parallel candidate. Designing it now would
  rest on the same untested assumption the rescreen exists to test.
  If the positional branch fires, it is the next design, with the gate
  direction the rescreen determines; if the uniform branch fires, it
  is closed with a measurement.
- **186(c) embed-only nGPT on the 169(c) stack**: 186(c) is a data
  point, not a located finding (beats matched H-Net by 0.172 at
  seq-256, fails the bar by 0.328, LOSES at seq-64 by 0.465). Stacking
  it would carry that seq-64 loss into the best config; honest
  expectation is a seq-64 give-back that kills the composition.
- **Top-down feedback** (global-stage summary conditioning the fine
  encoder): the one architecturally untested shape, but the evidence
  cuts against it twice (135: top-stage output barely read where
  available, read share 0.02–0.05; 165: information is not the
  constraint at the decoder). Honest expectation is an unread path —
  no new discriminator, not a hypothesis under the Dec 3 principle.
- **Learned upsampler, soft chunking, label smoothing / EMA / dropout /
  schedule-shape changes, sparse global attention, BPE, diffusion LM,
  MoE at proof scale, distillation, distance curriculum, bigram router
  features, t+2 head as training signal**: all rejected with reasons
  in the 188 spec's "Why only one candidate" section (closed axes,
  0-for-4 training-intervention record, protocol projects, or
  preconditions failed). None is re-proposed.
- **169(c) Kaggle proof leg**: not a candidate — a proof of an existing
  config, and the 163(c) proof just failed (two-seed mean 3.8167 vs
  bar 3.713). Noted in the 188 spec as an open driver/Thomas decision;
  no proof row queued by this design.
- **A second 188 candidate of any other kind**: none survived scrutiny.
  The run is converged on WikiText at screen scale (DEEP-FORMULATIONS
  §6: a future mechanism must lower L∞, raise α, or attack an
  unmeasured wall piece > 0.13 — and §5 sizes every known piece below
  that). The mixed-corpus candidate is the one design that gestures at
  α through an untested axis (the data domain, direction-174 option
  (b)); everything else on the table is a re-test of a closed axis or
  a tie by honest expectation.

## Queue rows added

Appended to `continuous-engine/QUEUE.md` (status "queued", in this
order — the owed 172 re-run first, then 188):

- Q-impl-172-paired, Q-script-172-paired, Q-screen-172-paired
- Q-impl-188, Q-screen-188

Q-design-188 itself is left "dispatched" for the driver to verify and
mark done — the driver owns QUEUE.md/STATE.md status lines.

## Constraints kept

- Local work only: no AWS instance started, no PC touched, nothing
  sent outside the run. No screen launched (the driver owns launches
  after impl verification). STATE.md, METRICS.md, LESSONS.md untouched.
- Spend at design time: ~$66.59 / remaining ~$133.41 (STATE.md Dec 8
  ~07:45). Projected totals if both batches run: 172-paired ~$1.31 +
  188 ~$1.20–1.70 → ~$69.10–69.60, well under the $200 cap.
