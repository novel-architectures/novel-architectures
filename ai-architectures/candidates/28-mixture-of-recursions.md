# Candidate 28 — Mixture-of-Recursions (adaptive recursion depth per token)

## Name
Mixture-of-Recursions (MoR)

## Core mechanism (in plain words)
TRM (candidate 13) recurses a fixed 3 times on EVERY
token, and its test-time recursion dial does nothing on
parity and halves switch accuracy at r=6 — the latent
never converges (z_delta ~1.0–1.9), so extra steps just
wander. MoR keeps the shared recursive block but lets a
lightweight router decide PER TOKEN how many recursions
that token gets: easy tokens exit after 1 step, hard
tokens keep thinking for 3. Compute goes where the
thinking is needed, and — the point for this run — the
tokens that decide the answer (query tokens, parity bits
late in the sequence) can get more depth than filler.
This is the adaptive-compute half of the TRM story that
TRM never had: same shared weights, different depth per
token, learned end-to-end.

## Why it could beat a transformer
- It attacks the exact weakness phase 3 measured in TRM.
  TRM owns recall (MQAR 56.7%, confirmed at two seeds,
  79.5% at 6000 steps, 82.4% at d=128; trm_attn 86.5%)
  but its recursion is uniform and its dial is dead.
  MoR is the published fix for uniform recursion: Bae
  et al. reuse a shared stack across recursion steps for
  parameter efficiency while lightweight routers assign
  recursion depth per token, focusing quadratic attention
  computation only where it is useful (arXiv:2507.10524,
  submitted 14 Jul 2025, v3 25 Oct 2025, NeurIPS 2025;
  abstract read directly). At 135M–1.7B params, at equal
  training FLOPs and smaller model sizes, MoR "significantly
  lowers validation perplexity and improves few-shot
  accuracy" vs vanilla and recursive baselines, with higher
  throughput. Those are vendor numbers at 135M+ — but the
  mechanism maps onto our measured failure (uniform depth,
  dead dial) more directly than any other unbuilt paper.
- It is also the cheapest strong candidate left: one
  router (a single linear layer) on top of the TRM code
  we already have. No new memory, no new optimizer, no
  new task.
- Parity is the secondary prize. A parity circuit needs
  depth proportional to sequence length; a fixed-depth
  model cannot grow it, and TRM's fixed r=3 failed
  parity at every length. A router that gives late parity
  bits more recursions is the first mechanism in the run
  that can even in principle allocate depth where the
  running XOR lives. If anything in this batch cracks
  parity, the adaptive-depth family is the best bet
  after HRM (candidate 24, in matrix 12).

## What it would fail at
- The router can collapse. The two classic failures are
  (a) every token exits at step 1 (the model becomes a
  1-step transformer and loses TRM's recall), and (b)
  every token runs all 3 steps (the model becomes plain
  TRM and the router is decorative). Both are silent:
  accuracy looks fine in case (b) and the mechanism
  contributed nothing. The diagnostics below exist to
  catch exactly this — a MoR run without the depth
  histogram is uninterpretable.
- Exited tokens still have to be attended to: if a token
  exits at step 1, later recursion steps still need its
  key/value as context (the paper's recursion-wise KV
  caching). Getting this wrong — e.g. masking exited
  tokens out of attention entirely — breaks recall, and
  looks like "MoR is worse than TRM" when it is really
  an implementation bug.
- The paper's gains are perplexity/few-shot at 135M+,
  not recall at 100k params. At toy scale the router has
  2000 steps to learn which tokens are hard, from a
  signal (the task loss) that only arrives at the query
  positions. It may never learn, and then MoR is TRM
  with overhead.

## What would falsify it (a test that could kill it)
- MQAR (2000 steps): if MoR does not beat plain TRM
  (56.7%) at a mean recursion depth <= 2.2 (i.e. it
  uses LESS compute than TRM's fixed 3 and still wins),
  kill it — adaptive depth bought nothing on the task
  TRM owns. Absolute floor: MQAR below TRM at any depth
  is a kill even if the depth is low, because a cheaper
  worse model is not a win.
- Parity N=32 (1000 steps, chance 50%): if it does not
  beat chance clearly (bar: >60%), the adaptive-depth
  parity story fails with TRM's — report it as such,
  don't reframe it as an LM result. If it clears 60%,
  it is the first model in the run to learn parity.
- Char-LM (1500 steps): if perplexity is worse than
  plain TRM (9.93), the router hurts the LM pole —
  demote it to a recall specialist even if MQAR passes.
- Router diagnostic: if mean depth is < 1.2 or > 2.9,
  or if the depth histogram is identical on MQAR and
  char-LM (the router is not responding to the task),
  the router collapsed — report that as the mechanism
  failing, not the idea failing.

## Prototype plan
- prototypes/torch_lab/models.py: `MoRLayer(nn.Module)`
  — subclass or copy `TRMLayer` (the shared-block
  recursion) and add the router. Reuse `Block`,
  `CausalAttention`, `SequenceModel`, `build_model`
  exactly as TRM does.
- Exact specification:
  - Shared block: `self.block = Block(d,
    CausalAttention(d))`, identical to TRMLayer.
    RMAX = 3 recursion steps (same as TRM's r_train).
  - Router: `self.router = nn.Linear(d, 1)`, init
    weight zeros, bias 0.0 (continue-probability 0.5
    at start — no prior on depth). At the start of
    recursion step r (r = 1, 2, 3), compute s_t =
    sigmoid(router(z_t)) per token from the CURRENT
    latent z (before the block application). Token
    continues if s_t > 0.5 AND r < RMAX; otherwise it
    exits and its z is frozen for all later steps.
    (Token-choice routing, per the paper's token-choice
    scheme; the paper also has an expert-choice
    top-k variant — we use token-choice because a
    fixed top-k per step would force exactly k tokens
    to continue even when none need to, and the
    capacity accounting is harder to audit at toy
    scale. Labelled choice.)
  - Update rule per step: z_new = block(z + x) computed
    on the FULL sequence (exited tokens included —
    their KV is still context, per the paper's KV
    caching: only ACTIVE tokens' representations are
    recomputed, exited tokens keep their cached
    values). Then z = where(active, z_new, z).
    Implementation: compute the block output for all
    tokens (simpler and correct; the FLOP saving is
    NOT realised in this toy implementation — the
    saving is measured, not executed, via mean depth.
    Say so in the code comment: a production MoR
    would skip the block for exited tokens; here we
    compute it and discard it, so wall time is TRM's
    wall time and the efficiency claim is tested via
    the depth diagnostic, not via speed.)
  - Gradient path: the hard exit decision has no
    gradient (like MoD's top-k). Give the router a
    gradient the way the MoD paper does: multiply the
    block output by the router score, i.e. z_new =
    z + s_t * (block(z + x) - z) for active tokens,
    so s_t is on the gradient path. (If the runner
    implements hard exits without this, the router
    never learns — this line is the difference
    between a router and a random mask.)
  - Load balancing: add NO auxiliary loss in v1.
    Instead the diagnostic watches collapse. If mean
    depth collapses to 1.0 or 3.0, the v2 fix is an
    auxiliary loss (mean continue-rate vs target
    0.5, MSE, weight 0.01) — do NOT add it
    pre-emptively; a collapsed router with no aux
    loss is a finding, a router propped up by an aux
    loss is a different experiment.
  - Diagnostics: `self.last_mean_depth` = mean
    recursion depth over tokens in the last forward
    pass (1.0–3.0); `self.last_depth_hist` = fraction
    of tokens exiting after 1 / 2 / 3 steps (list of
    3 floats); `self.last_z_delta` = same as TRM's
    (mean |z_R - z_{R-1}| — if MoR's z_delta shrinks
    vs TRM's ~1.0–1.9, adaptive depth fixed the
    convergence problem in a measurable way; if it
    stays ~1.0+, say so plainly even if accuracy is
    good).
- build_model entry:
  - `if name == "mor": return SequenceModel(vocab, d,
    [MoRLayer(d)], "mor")`
  - Expected params: one Block (~50k: attention
    16.4k + MLP 33.1k + LNs) + router 65 ≈ **~50k
    params**, same as TRM (58k reported — the small
    difference is TRM's exact Block count; report the
    measured number from the result file). Param-matched
    with TRM by construction — the comparison is a
    mechanism comparison, not a size comparison.
- train.py diagnostics: add to the diagnostic loop:
  ```
  if hasattr(layer, "last_mean_depth"):
      result["mean_depth"] = layer.last_mean_depth
      result["depth_hist"] = layer.last_depth_hist
  ```
  MoRLayer sits directly in `model.layers` (like
  TRMLayer), so the `layer` check catches it; note
  `last_z_delta` is already collected for any layer
  that has it.
- Tasks, steps, LR: mqar 2000 (headline), parity 1000
  (headline), copy 1500, switch 2000, charlm 1500.
  LR 2e-3 (train.py default — TRM trained fine at
  the default; do not change it, the TRM comparison
  must be clean). Batch 64, seed 0, d=64.
- Smoke test: 30 steps on mqar. Criteria: finite
  loss, `torch-mor-mqar-s30.json` exists, mean_depth
  in (1.2, 2.9) (outside that range at step 30 the
  router has already collapsed — check the init
  before training further), depth_hist sums to 1.0.
  Cost: same as TRM (the block runs 3x regardless) —
  expect TRM's timings (MQAR ~230s).

## Sources
- Bae et al., "Mixture-of-Recursions: Learning Dynamic
  Recursive Depths for Adaptive Token-Level Computation",
  arXiv:2507.10524, submitted 14 Jul 2025 (v3 25 Oct
  2025), NeurIPS 2025. Abstract read directly:
  shared stack reused across recursion steps, lightweight
  routers assign recursion depth per token, recursion-wise
  KV caching, 135M–1.7B params, at equal training FLOPs
  significantly lower validation perplexity and better
  few-shot accuracy than vanilla and recursive baselines.
  Code: github.com/raymin0223/mixture_of_recursions.
- TRM (candidate 13) and its phase-3/4 numbers are the
  baseline: MQAR 56.7% (seed 0) / 56.2% (seed 1),
  copy 84.0% / 88.2%, switch 31.5% / 31.1%, char-LM
  9.93 ppl, z_delta ~1.0–1.9, dial dead on parity and
  harmful on switch (31.5% -> 16.0% at r=6).
- Mixture-of-Depths (Raposo et al., arXiv:2404.02258,
  2024) is the non-recursive twin — same per-token
  adaptive-depth idea without weight sharing. Deliberately
  NOT a separate candidate: MoR covers adaptive depth
  with recursion, which is the family that owns recall
  here; MoD would be a second bet on the same idea.
  If MoR's router works, MoD is the obvious follow-up.

## Result (fill in only after running it)
