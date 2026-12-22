# Candidate 29 — Sleep consolidation (Nested Learning / Hope-lite replay)

## Name
Sleep consolidation — fast-to-slow memory distillation by replay

## Core mechanism (in plain words)
Every model in this run has two memories that never talk
properly: a fast one (TTT fast weights, updated every
chunk, fragile — it forgets) and a slow one (the delta
state / trained weights, stable but sluggish). The brain
solves this by sleeping: during sleep the hippocampus
replays the day's experiences and distils them into
stable long-term weights. Nested Learning / Hope (Google,
2025) builds this into the architecture — a continuum of
memory modules updating at different frequencies, with
knowledge transferred from fast unstable components to
slow stable ones. The "Language Models Need Sleep"
follow-up adds the offline phase explicitly: sleep
distils short-term fragile memories into stable
long-term knowledge WITH REPLAY, then a "dreaming"
phase self-improves with RL-generated synthetic data.
This candidate builds the consolidation half only:
after each wake block, the layer replays the block's
stored (key, value) pairs into the slow state with extra
gradient steps — no new input, just rehearsal. The
dreaming/RL half is NOT built (it needs a reward signal
and synthetic-data generation this harness cannot
express); the file says so, so a win here is a win for
consolidation, not for the whole sleep paradigm.

## Why it could beat a transformer
- It is the one mechanism in the run that addresses the
  switch probe's failure mode from the memory side
  rather than the gating side. GDN-2 (candidate 26)
  tries to erase the stale association; sleep
  consolidation tries to make the RIGHT association
  durable before the rule flips, so there is something
  stable to fall back on. TTT's fast weight is good at
  soft statistics (5.47 ppl) and bad at exact recall
  (14.2% MQAR) partly because it is overwritten every
  chunk and never consolidated — the slow state in our
  TTTFastWeightLayer already exists (0.9/0.1 blend per
  chunk) but it is a leaky average, not a rehearsal.
  Replaying the pairs that matter, twice, is the
  cheapest possible upgrade to that blend.
- The paper basis is the most recent line in this run:
  Nested Learning (Behrouz et al., arXiv:2512.24695,
  submitted 31 Dec 2025; abstract read directly) —
  models as nested optimisation problems, continuum
  memory system with components updating at different
  frequencies, Hope module with promising results on
  language modelling, knowledge incorporation, few-shot
  generalisation, continual learning and long-context
  reasoning. And "Language Models Need Sleep" (Behrouz
  et al., arXiv:2606.03979, submitted 2 Jun 2026, v2
  10 Jul 2026; abstract read directly) — sleep distils
  short-term fragile memories into stable long-term
  knowledge with replay (Knowledge Seeding: upward
  distillation from a smaller self into a larger
  network), with experiments supporting the sleep stage
  on long-horizon, continual learning, knowledge
  incorporation and few-shot tasks. Both are Google
  Research, both are paradigm papers, and neither has a
  toy-scale test anywhere — this is the first.
- It is cheap: the replay buffer is just the (k, v)
  pairs the layer already computed. No new parameters
  except a sleep learning rate.

## What it would fail at
- Replay can just as easily consolidate the WRONG thing.
  On the switch probe, replaying the pre-flip pairs
  twice makes the stale rule MORE durable, not less —
  the exact opposite of what GDN-2's erase gate does.
  If sleep helps MQAR and hurts switch, that is a
  coherent, reportable result (consolidation trades
  stability for adaptivity), not a failure of the build.
- The existing slow blend (0.9 slow + 0.1 fast per
  chunk, fast re-anchored halfway to slow) may already
  be doing everything replay would do. If the
  no-replay control matches the replay model, the
  honest verdict is "the blend was already the
  consolidation", and sleep adds nothing at this scale.
- The paper's results are at 1.7B/8B params with
  knowledge seeding into dormant low-rank experts and
  RL-based dreaming. Our toy has no dormant experts and
  no RL. The gap between the paper and the build is the
  largest of any candidate in this batch — the file
  does not hide that, and a kill here kills the toy
  translation, not the paradigm.

## What would falsify it (a test that could kill it)
- MQAR (2000 steps): if the sleep model does not beat
  its own no-replay control (same layer, replay steps
  = 0) by >= 5 points, kill it — replay bought nothing
  over the blend that is already there. Absolute bar:
  MQAR must also beat plain TTT FastWeight (14.2%),
  or it is worse than the layer it extends.
- Switch (2000 steps): if sleep scores BELOW the
  no-replay control on switch, consolidation hurt
  adaptivity — report the trade-off (MQAR up, switch
  down) rather than killing it outright, but do NOT
  claim it as a switch fix. If it scores below plain
  TTT (8.2%) on switch AND below control on MQAR, kill
  it outright.
- Char-LM (1500 steps): if perplexity is worse than
  plain TTT (5.47), replay hurts the LM pole — demote
  it to a recall specialist even if MQAR passes.
- Replay diagnostic: if the slow state's reconstruction
  loss on replayed pairs does not drop across the sleep
  steps (see below), the sleep phase is not distilling
  anything — the mechanism failed even if accuracy is
  good by luck.

## Prototype plan
- prototypes/torch_lab/models.py: `SleepReplayLayer
  (nn.Module)` — subclass `TTTFastWeightLayer` and
  override the chunk loop. Reuse `Block`,
  `SequenceModel`, `build_model` as usual. The parent
  already has: q/k/v/o projections (dk=dv=32),
  log_lr (inner lr, init log(0.1)), chunk loop with
  analytic gradient on ||W^T k - v||^2, slow-state
  blend (slow = 0.9*slow + 0.1*W; W = 0.5*W +
  0.5*slow), chunk=16 default.
- Exact specification:
  - Hyperparameters: chunk = 32 (wake block size —
    larger than TTT's 16 so there is a block worth
    replaying; the no-replay control uses the SAME
    chunk=32, so chunk size cannot explain any gap).
    n_sleep = 2 replay steps per block. sleep_lr =
    0.5 * inner lr (rehearsal is gentler than wake
    learning — a full-strength replay step would just
    re-overwrite the slow state with the same chunk).
    All three are constructor args with these defaults.
  - Wake phase (per 32-token block, as in the parent):
    compute the chunk gradient on the block's (k, v),
    update fast W, blend into slow, re-anchor W.
    STORE the block's (k, v) detached in a replay
    buffer (a Python list of tensors, per forward
    pass — at most T/32 = 4 blocks for char-LM, so
    the buffer is tiny; it is reset every forward
    pass, it is NOT carried across sequences or
    training steps — cross-sequence replay would be a
    different, continual-learning experiment and is
    explicitly out of scope).
  - Sleep phase (immediately after each wake block,
    before the next block is read — this keeps it
    causal: the sleep for block j can only use blocks
    <= j):
      for s in range(n_sleep):
          resid_s = slow^T k_block - v_block
          grad_s = (2/(32*dv)) * k_block^T resid_s
          slow = slow - sleep_lr * grad_s
    i.e. two extra gradient steps on the SLOW state
    against the same block's reconstruction loss, with
    the fast weight untouched. The read for the block's
    tokens uses the fast W (as in the parent) — the
    sleep phase affects FUTURE blocks (via slow) and
    future sequences only through the trained
    projections, not the current block's output. This
    matters for the falsifier: any MQAR gain must come
    through the slow state carrying consolidated pairs
    into the query positions, which is the mechanism.
  - Diagnostics: `self.last_sleep_gain` = mean
    reconstruction loss on the replayed block BEFORE
    the sleep steps minus AFTER (per forward pass,
    averaged over blocks). Must be > 0 — if it is ~0
    the sleep steps are not distilling anything.
    `self.last_slow_norm` = ||slow||_F at end of
    forward (if the slow state collapses to ~0 or
    explodes vs plain TTT's slow state, the sleep
    phase broke the blend).
- build_model entries:
  - Helper `def sleep(): return Block(d,
    SleepReplayLayer(d, chunk=32, n_sleep=2))` and
    control `def sleep0(): return Block(d,
    SleepReplayLayer(d, chunk=32, n_sleep=0))` — the
    control is the SAME class with replay off, so the
    only difference between the two models is the
    sleep phase. This is the falsifier's control, and
    it must be run in the same matrix.
  - `if name == "sleep_replay": return SequenceModel(
    vocab, d, [sleep(), sleep()], "sleep_replay")`
  - `if name == "sleep_replay0": return SequenceModel(
    vocab, d, [sleep0(), sleep0()], "sleep_replay0")`
  - Expected params: identical to TTT FastWeight per
    layer (~8.3k projections + log_lr) + Block MLP
    33.1k; two layers ≈ **~92k params**, same as
    ttt_fastweight. Sleep adds no parameters (only
    the sleep_lr scalar, which is a fixed hyper-
    parameter, not learned — say so).
- train.py diagnostics: add to the diagnostic loop:
  ```
  if hasattr(obj, "last_sleep_gain"):
      result["sleep_gain"] = obj.last_sleep_gain
      result["slow_norm"] = obj.last_slow_norm
  ```
  The layer sits inside a Block as the mixer, so the
  loop's `layer.mixer` check catches it.
- Tasks, steps, LR: mqar 2000 (headline), switch 2000
  (headline — the trade-off probe), copy 1500, charlm
  1500. Run sleep_replay AND sleep_replay0 on all
  four in the same matrix — the control is part of
  the candidate, not optional. LR 2e-3 (train.py
  default — TTT trained fine at the default; keep it
  so the TTT comparison is clean). Batch 64, seed 0,
  d=64.
- Smoke test: 30 steps on mqar for both models.
  Criteria: finite loss, both `-s30.json` files
  exist, sleep_gain > 0 (small is fine at step 30,
  zero is a bug — check the sleep loop actually runs),
  slow_norm finite and within 2x of the control's.
  Cost: 2 extra small gradient steps per 32-token
  block — expect within 15% of TTT's timings (MQAR
  ~200s at 2000 steps).

## Sources
- Behrouz et al., "Nested Learning: The Illusion of
  Deep Learning Architectures", arXiv:2512.24695,
  submitted 31 Dec 2025. Abstract read directly:
  nested optimisation problems with own context flow,
  expressive optimizers, self-modifying learning module,
  continuum memory system, Hope module, promising
  results on language modelling, knowledge
  incorporation, few-shot generalisation, continual
  learning, long-context reasoning.
- Behrouz et al., "Language Models Need Sleep:
  Learning to Self-Modify and Consolidate Memories",
  arXiv:2606.03979, submitted 2 Jun 2026 (v2 10 Jul
  2026). Abstract read directly: sleep distils
  short-term fragile memories into stable long-term
  knowledge with replay; Knowledge Seeding (upward
  distillation from a smaller self); Dreaming phase
  (RL-generated synthetic curriculum, NOT built here);
  experiments support the sleep stage on long-horizon,
  continual learning, knowledge incorporation and
  few-shot tasks.
- Sleep-time Compute (Lin et al., arXiv:2504.13171,
  Apr 2025) is the adjacent idea — pre-computing
  useful quantities offline to cut test-time compute
  ~5x on Stateful GSM-Symbolic/AIME. Deliberately NOT
  the basis for this candidate: it is an inference
  procedure for prompted LLMs, not a weight mechanism,
  and it has no toy-scale translation in this harness.
  The consolidation half of Nested Learning / Sleep is
  the buildable part; sleep-time compute is cited here
  only to record that it was considered and set aside.
- TTT FastWeight (candidate 02) is the parent layer:
  char-LM 5.47 ppl, MQAR 14.2%, slow blend already in
  the code.

## Result (fill in only after running it)
