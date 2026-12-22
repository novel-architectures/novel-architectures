# Candidate 25 — ATLAS v2 (Omega rule + polynomial feature maps + Muon-lite)

## Name
ATLAS v2 — the unbuilt half of candidate 14

## Core mechanism (in plain words)
Take the Omega-rule layer we already built (candidate 14,
killed as v1) and add the two ingredients the ATLAS paper
says make it work — the ones phase 4 deliberately left out.
First, polynomial feature maps on keys and queries: instead
of writing the raw key k into the fast-weight memory, write
phi(k) — all pairwise products of the key's coordinates
(plus the raw key). A memory that stores products can
represent interactions between features, which a plain
linear memory cannot. Second, a Muon-lite inner optimizer:
the memory update is orthogonalised (Newton-Schulz
iteration, a few steps) so the update does not collapse
onto one dominant direction. The Omega rule itself stays:
the memory is optimised over a sliding window of c tokens
together, not one token at a time.

## Why it could beat a transformer
- Phase 4 killed Omega v1 for the wrong reason to kill the
  whole idea: v1 was the Omega rule alone, with no feature
  maps and no Muon, and it scored 7.5% MQAR against plain
  TTT's 14.2%. But the ATLAS paper's own story is that the
  three changes are the point — its abstract names all
  three shortcomings of prior fast-weight memories
  (capacity bounded by the feature map, online one-token
  updates, inexpressive memory management) and ATLAS fixes
  all three (arXiv:2505.23735, 29 May 2025). We tested one
  third of the paper and killed the paper. The v2/v3 ladder
  (feature maps, then Muon) was explicitly left unbuilt in
  the phase-4 verdict because v1 was too far behind — that
  was a judgement call, and it is the one judgement call in
  this run most worth revisiting, because v2 changes the
  expressivity class.
- The polynomial map is the sharpest parity-relevant
  ingredient left untested. CRAM (candidate 20) proved the
  negative: a plain pairwise energy is a linear threshold
  function and parity is not linearly separable, so plain
  CRAM scored chance by construction. A polynomial feature
  map is the direct escape from that proof — products of
  bits are exactly what an XOR circuit is made of — and
  unlike CRAM's latent escape (which failed in practice
  with hard-EM), the map is a fixed, differentiable
  expansion, so gradient descent can actually use it.
- Paper-reported numbers (read from the paper itself,
  arXiv:2505.23735 v1, §6, Tables 2/5): at 1.3B params /
  100B tokens Atlas gets WikiText perplexity 14.97 vs
  Gated DeltaNet 16.42 and Transformer++ 18.53, and
  average commonsense accuracy 57.62 vs 55.32 (GDN) and
  52.25 (Transformer++); OmegaNet (maps + Omega, no Muon)
  is 14.91 ppl / 57.23 avg — i.e. most of the gain over
  GDN comes from the maps + Omega rule, Muon adds a
  little on top. The abstract's headline is +80% accuracy
  over Titans on BABILong at 10M context. All of these
  are vendor numbers at 760M–1.3B params, not toy-scale
  predictions.

## What it would fail at
- The feature map explodes the memory size: a degree-2
  polynomial map on a dk=32 key has 561 coordinates (see
  §Prototype plan — the phase-7 sketch said 528, which
  was wrong: it counted only the pairwise products and
  dropped the linear terms and the constant), so the
  fast-weight matrix goes from 32x32 to 561x32 — 17x the
  memory for the same d=64 model. At toy scale that may
  just be a bigger table that overfits the training
  pairs and generalises worse (the same way PKM's 212k
  params bought nothing on MQAR).
- Muon-lite is the fiddliest part: Newton-Schulz needs a
  few iterations per inner step and can diverge if the
  matrix is ill-conditioned. If it destabilises training,
  the honest verdict is "v2 unbuildable at this scale",
  not "ATLAS wrong".
- Omega v1 was also slow (char-LM 1967s, ~4x plain TTT).
  The map makes it slower. If it is both slower and no
  better, it is dead twice over.

## What would falsify it (a test that could kill it)
- MQAR (2000 steps): if ATLAS v2 does not beat plain TTT
  (14.2%), kill it — the feature maps and Muon add nothing
  on recall, and v1's kill stands for the whole ATLAS
  family at this scale.
- Parity N=32 (1000 steps, chance 50%): if it does not
  beat chance clearly (bar: >60%), the polynomial-map
  story fails — multiplicative expressivity was supposed
  to be the one thing that could crack parity, and if it
  doesn't show up here, it doesn't show up at toy scale.
  If it clears 60% (let alone 70%), it is the first
  fast-weight model to learn parity, and the CRAM proof
  has its counterexample.
- Char-LM (1500 steps): if perplexity is worse than plain
  TTT (5.47), the map hurts the LM pole — demote it to a
  recall/parity specialist even if the other bars pass.
- Muon diagnostic: if the Newton-Schulz residual (see
  below) does not shrink across its 3 iterations, or the
  atlas_maps ablation (no Muon) matches v2 on every task,
  Muon bought nothing — report that, don't credit it.

## Prototype plan (BUILD-READY — phase-8 revision, Nov 15 2026)

### Paper ground truth (what was actually read)
- ATLAS, Behrouz et al., arXiv:2505.23735, 29 May 2025.
  Abstract + §3–§5 read in full (ar5iv HTML v1).
  Omega rule, eq. (10)–(11): memory M_t minimises the
  windowed loss sum_{i=t-c+1..t} gamma_i ||M phi(k_i) -
  v_i||^2, i.e. the update is a gradient step on the
  whole window, not one token. gamma_i in [0,1] are
  input-dependent gates (hard pruning of window tokens).
  Polynomial map, eq. (22): phi_p(x) = [x^beta]_{|beta|
  <= p}, degree <= p monomials; capacity bound is
  C(dk+p, p) independent pairs (Prop. 2). Atlas proper,
  eq. (32)–(33): M_t = alpha_t M_{t-1} - eta_t
  NewtonSchulz-k(S_t), S_t = theta_t S_{t-1} + grad of
  the windowed loss, k = 5 in the paper (NS-5), and k is
  explicitly called an internal test-time compute
  parameter. Note: the paper's Atlas uses the
  infinite-dimensional phi* (exponential kernel) in
  eq. (32); the polynomial phi is OmegaNet's map. This
  build uses the polynomial map (OmegaNet's) + Muon,
  which is Atlas-minus-phi*, and says so — do NOT
  claim it is the paper's exact Atlas.
- Omega v1 in this repo (candidate 14, models.py
  OmegaLayer) already implements the windowed gradient
  against a DETACHED previous state (first-order
  approximation, no unrolling through W updates). v2
  keeps that approximation — it is what makes CPU
  training affordable — and adds the map + Muon on top.

### The correction to the phase-7 sketch
The sketch said "dk=32 -> 528 dims". Wrong. Degree <= 2
monomials of a 32-dim vector: constant 1 + linear 32 +
pairwise products i<=j, 32*33/2 = 528. Total
C(34,2) = 561. A 561x32 memory with a per-token NS
iteration is too slow on CPU (see cost note below), so
the build below projects the key down FIRST and maps
the small key. This is a deliberate, labelled deviation:
phi is applied to a 16-dim projected key, not the
32-dim key.

### Exact specification
File: `prototypes/torch_lab/models.py`, new class
`OmegaV2Layer(nn.Module)`, subclassing `OmegaLayer`
(line ~337) and overriding the projections and the
update. Reuse `Block`, `SequenceModel`, `build_model`
exactly as the phase-7 candidates do (cf. `ARMTLayer`,
`HRMLayer` in the same file).

Hyperparameters (fixed unless noted):
- d = 64 (model width, as everywhere). dv = 32.
- dk_map = 16. k_proj: Linear(d, 16, bias=False);
  q_proj: Linear(d, 16, bias=False); v_proj: Linear(d,
  32, bias=False); o_proj: Linear(32, d, bias=False).
- phi(k) for k in R^16: phi = [1, k_1..k_16,
  k_i*k_j for 1<=i<=j<=16]. Dimension D_phi =
  1 + 16 + 136 = 153. Implement with a precomputed
  index tensor of the 136 (i,j) pairs (torch.triu_indices
  (16, 16)) and `k[:, :, iu] * k[:, :, iv]` — do NOT
  build the full 16x16 outer product and flatten it
  (that would be 256 dims with duplicates and the wrong
  normalisation).
- NORMALISATION (required, not optional): L2-normalise
  k over its 16 dims before phi (`k = k /
  k.norm(dim=-1, keepdim=True).clamp(min=1e-6)`), and
  L2-normalise phi(q) before the read. Without this the
  pairwise products explode the memory norm and the
  run diverges the way surprise_delta did. The paper
  normalises keys/queries too (§5.1).
- Window c = 8, as in v1. gamma gates: gamma_proj:
  Linear(d, 1), sigmoid, init bias 0 (gamma ~ 0.5);
  gamma_i weights the i-th window token in the gradient.
  (Paper: gamma in [0,1], input-dependent, hard gates.)
- Decay alpha_t: a_proj: Linear(d, 1), sigmoid, weight
  init 0, bias init +2.0 (alpha ~ 0.88) — same init as
  `DeltaLayer.a_proj`. Applied as W <- alpha_t * W
  before the window update. (v1 had no decay; the
  paper's Atlas has alpha_t. This is new in v2.)
- Inner lr: log_lr parameter, init log(0.1), as in v1
  (`OmegaLayer.log_lr`). Momentum theta = 0.9 FIXED
  (not learned — one fewer moving part; the paper's
  theta_t is learned, note the deviation).
- Muon-lite: after computing the windowed gradient G
  (153x32) and the momentum S_t = 0.9*S_{t-1} - G
  (note the sign: S accumulates the NEGATIVE gradient,
  matching paper eq. (33)/(35)), orthogonalise with
  3 Newton-Schulz iterations (paper: 5; we use 3 for
  CPU cost):
    X0 = S / (||S||_F + 1e-6)
    X_{k+1} = X_k @ (3I - X_k^T X_k) / 2, k = 0,1,2
    (I is 32x32; X^T X is 32x32 — cheap)
    update = X_3 * ||S||_F        # restore magnitude:
    direction orthogonalised, step size kept
    W = alpha_t * W_detached - lr * update
  Log `self.last_ns_resid` = ||X_3^T X_3 - I||_F after
  the 3 iterations (should be << 1; if it stays > 0.5
  the NS step is not orthogonalising and Muon is
  decorative). Also log `self.last_gamma_mean`.
- Momentum buffer S: zeros (B, 153, 32) per forward
  pass, carried across t within the sequence, reset
  per sequence (like W). It is NOT a parameter.
- Per-step loop (same shape as `OmegaLayer.forward`,
  window lo = max(0, t-c+1)):
    kw = k[:, lo:t+1]  (B, w, 16) -> phik (B, w, 153)
    vw = v[:, lo:t+1]  (B, w, 32)
    resid = phik @ W_detached - vw        # (B, w, 32)
    grad = (2/(w*dv)) * sum_i gamma_i *
           phik_i outer resid_i           # (B, 153, 32)
           via einsum("bwk,bwd->bkd", gamma*phik, resid)
    S = 0.9*S - grad
    W = alpha_t * W_detached - lr * NS3(S) * ||S||_F
    o_t = phi(q_t) @ W   (phi(q_t) normalised)
  Gradients flow into the current window's k/v and
  into log_lr / gamma_proj / a_proj, NOT through the
  history of W (detached, as in v1 — same note in the
  code).

### build_model entry
- Helper `def omega2(): return Block(d, OmegaV2Layer(d))`
  and ablation `def atlas_maps(): return Block(d,
  OmegaV2Layer(d, use_muon=False))` — same class, flag
  skips the NS step (plain GD on the momentum: W =
  alpha*W_det - lr*S). This separates the two
  ingredients exactly as the falsifier requires.
- `if name == "atlas_v2": return SequenceModel(vocab, d,
  [omega2(), omega2()], "atlas_v2")`
- `if name == "atlas_maps": return SequenceModel(vocab,
  d, [atlas_maps(), atlas_maps()], "atlas_maps")`
- Expected params: per layer ~6.3k (projections +
  gamma/a/log_lr) + Block MLP 33.1k = ~39.4k; two
  layers ~78.7k + embedding/head ~8.2k (vocab 64) =
  **~87k params**. Same for atlas_maps (Muon adds no
  parameters). Param-matched with TTT (92k) and the
  transformer (108k) within the usual tolerance — say
  the number in the report, don't hide it.

### train.py diagnostics
`train.py` only logs attributes it knows. Add to the
diagnostic loop (next to the `last_z_delta` /
`last_hop_entropy` lines):
```
if hasattr(obj, "last_ns_resid"):
    result["ns_resid"] = obj.last_ns_resid
if hasattr(obj, "last_gamma_mean"):
    result["gamma_mean"] = obj.last_gamma_mean
```
Both live on the mixer (`layer.mixer`), which the loop
already checks via `objs`. Without these lines the
Muon diagnostic is silently lost — the NSA lesson.

### Tasks, steps, LR
- mqar 2000, parity 1000 (headline), copy 1500,
  charlm 1500, switch 2000. Same steps as the v1 runs.
- LR: start 5e-4 (v1 ran at the train.py default 2e-3
  and survived, but DeltaNet diverged at 2e-3 and this
  layer is strictly more expressive; 5e-4 is the safe
  choice, same as DeltaNet's surviving LR). If loss is
  flat after the smoke test, retry ONE run at 2e-3 —
  do not silently re-run the whole matrix at a new LR.
- Batch 64, seed 0, d=64, AdamW + cosine as in
  `train.py` (do not change the optimiser for this
  candidate — the comparison with v1/TTT must be clean).

### Cost / time gate (read this before running)
- Per-token work vs v1 is ~50x in FLOPs (153-dim map
  + NS-3), but v1's wall time is dominated by Python
  loop overhead on small einsums, so expect ~2-3x v1
  wall time, NOT 50x: rough projection MQAR ~15 min,
  parity ~20 min, copy ~30 min, char-LM ~60 min,
  switch ~15 min per model. atlas_v2 + atlas_maps
  full pass ≈ 4–5 h. These are extrapolations from
  v1 timings (MQAR 485s, char-LM 1967s), not
  measurements — the smoke test is the check.
- SMOKE TEST (mandatory, NSA lesson): 30 steps on
  mqar for both atlas_v2 and atlas_maps before the
  matrix. Criteria: finite loss, no NaN, result file
  `torch-atlas_v2-mqar-s30.json` exists, ns_resid
  finite and < 1.0, gamma_mean in (0.05, 0.95).
  Measure seconds/step; if projected char-LM exceeds
  90 min, DROP char-LM for atlas_maps (keep it for
  atlas_v2 only) and say so in the report — do not
  burn the matrix on a slow ablation.

### What would falsify it — restated with the build
Same bars as above. Kill on MQAR < 14.2% (TTT) or
parity < 60%; demote on char-LM > 5.47 ppl. If
atlas_maps == atlas_v2 on all tasks, Muon is dead
even if the maps survive.

## Sources
- Behrouz et al., "ATLAS: Learning to Optimally
  Memorize the Context at Test Time", arXiv:2505.23735,
  submitted 29 May 2025. Abstract + §§3–5 read
  (ar5iv v1). Omega rule eq. (10)–(11), polynomial
  map eq. (22), Atlas/Muon eq. (32)–(33) with NS-5,
  Table 2 (1.3B: Atlas 14.97 WikiText ppl, 57.62 avg
  commonsense; OmegaNet 14.91 / 57.23; GDN 16.42 /
  55.32; Transformer++ 18.53 / 52.25), abstract +80%
  over Titans on BABILong at 10M context. All
  paper numbers are vendor numbers at 760M–1.3B.
- Titans (Behrouz et al., Google, Dec 2024), the
  predecessor ATLAS improves on; candidate 14
  (atlas-omega-rule.md) is the v1 file this builds on.
- Muon optimizer: Jordan et al. 2024 (cited via ATLAS
  §5; NS iteration as in the paper, k=5 -> our k=3).

## Result (fill in only after running it)
