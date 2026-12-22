# Candidate 27 — Log-Linear Gated DeltaNet (Fenwick-tree multi-scale state)

## Name
Log-Linear Gated DeltaNet

## Core mechanism (in plain words)
Stop keeping one fixed-size state. Keep a logarithmically
growing set of states instead: the prefix is partitioned
into buckets of exponentially increasing size (a Fenwick
tree), so recent tokens get fine-grained small buckets and
old tokens get coarse large buckets. A query reads from
O(log T) bucket states, each summarising its own time
scale. The state is no longer a single 32x32 matrix that
must compress everything — it is a ladder of matrices,
one per scale, and the total size grows only
logarithmically with sequence length. In the paper's
framing this replaces the causal mask in linear attention
with a data-dependent hierarchical matrix; in our terms
it is the first mechanism in this run that breaks the
fixed-size-state wall without becoming full attention.

## Why it could beat a transformer
- It is the only candidate whose paper reports directly on
  our exact task, MQAR, with a before/after on the same
  base model: Guo et al. report Log-Linear Gated DeltaNet
  improving MQAR (64 key-value pairs) from 79.0 to 84.4,
  and Log-Linear Mamba-2 from 89.6 to 92.9
  (arXiv:2506.04761, submitted 5 Jun 2025, v3 1 Mar 2026,
  ICLR 2026). NOTE: those MQAR numbers are the paper's
  reported results as summarised in secondary write-ups,
  NOT read from the paper itself — the abstract (read
  directly) only says the log-linear variants "perform
  well compared to their linear-time variants". Treat
  79.0 -> 84.4 / 89.6 -> 92.9 as secondary-source
  numbers; the construction below is from the paper
  itself (§3, read via ar5iv v3).
- It is also the natural MQAR-16 candidate alongside ARMT:
  at 16 pairs the single-state models have to compress
  twice as much into the same matrix, while the log-linear
  state just adds one more bucket. The falsifier is clean
  because the paper's claim is a scaling claim, and
  MQAR-16 is where scaling shows up.
- It generalises the thing we already have: the log-linear
  framework applies on top of any linear attention
  variant, so we build it on our existing DeltaLayer
  (models.py line 68) rather than starting from scratch.

## What it would fail at
- At our sequence lengths the ladder is nearly empty. Our
  MQAR sequences are ~25 tokens long (8 pairs + queries);
  log2(25) is under 5 buckets, and most of them hold one
  or two tokens. The multi-scale advantage the paper
  measures at 64 pairs and 4K contexts may simply not
  exist at toy length — the buckets would be a complicated
  way of writing "recent tokens", which a sliding window
  already does (and NSA's window branch is still untested).
  MQAR-16 (49 tokens) is the shortest probe where the
  ladder has anything to do.
- It is the most complex to implement correctly of the
  phase-7 list: the Fenwick bucket assignment, the
  hierarchical mask, and the per-bucket delta updates all
  have to line up causally, and a bug in any of them looks
  exactly like "the mechanism doesn't work" (the NSA
  shape bug in phase 4 is the cautionary tale — it cost a
  whole matrix). Budget a real 30-step smoke test before
  the matrix runs.
- Expect it to be slow: O(T log T) with a delta update per
  bucket, on CPU. And expect char-LM to be unremarkable —
  the paper's LM gains are real but small next to the TTT
  hybrids' 3.27 ppl.

## What would falsify it (a test that could kill it)
- MQAR-16 (16 pairs, 2000 steps, new probe): if Log-Linear
  GDN does not beat the transformer head-to-head on
  MQAR-16, kill it — its claim is retrieval that scales
  with length, and a loss at 16 pairs means the ladder
  buys nothing at this scale. Absolute floor: MQAR-16
  under 40% is a kill.
- MQAR-8 (2000 steps): if it does not beat plain DeltaNet
  (12.0%) by a wide margin (bar: >30%), kill it — at the
  length where the ladder is nearly degenerate it should
  at least match a better DeltaNet, and a miss means the
  implementation is not even a better delta rule.
- Copy (1500 steps): if it does not beat DeltaNet (47.5%),
  the multi-scale state does not help sequential recall
  either — demote it to a curiosity even if MQAR-8 passes.

## Prototype plan (BUILD-READY — phase-8 revision, Nov 15 2026)

### Paper ground truth (what was actually read)
- Guo, Yang, Goel, Xing, Dao & Kim, "Log-Linear
  Attention", arXiv:2506.04761, submitted 5 Jun 2025
  (v3 1 Mar 2026), ICLR 2026. Abstract + §2–§3.3 read
  (ar5iv v3). The construction:
  - §3.1: the prefix [0,t) is partitioned into <=
    L = ceil(log2 t + 1) + 1 disjoint buckets by the
    Fenwick scheme, guided by lssb(t) = the index of
    the least significant set bit of t. Bucket sizes
    are powers of two; level l >= 1 has size 2^(l-1),
    plus a sentinel level-0 bucket of size 1.
  - Output, eq. (3): o_t = sum_l lambda_t^(l) q_t^T
    S_t^(l), where S_t^(l) summarises bucket l and
    lambda_t^(l) >= 0 are data-dependent per-level
    weights from a linear projection of x_t. Distinct
    lambdas are essential — if all lambda are equal
    it collapses to plain linear attention.
  - Decoding recurrence, §3.1: with t 1-indexed,
    S_t^(l) = v_t k_t^T if l = 0; 0 if
    0 < l <= lssb(t); sum_{l'=0}^{l-1} S_{t-1}^(l') if
    l = lssb(t)+1; S_{t-1}^(l) if l > lssb(t)+1. I.e.
    the new token goes into the finest bucket, all
    buckets up to lssb(t) are merged and promoted one
    level coarser, and a new level appears when t is a
    power of two. O(log T) states, O(log T) read.
  - §3.3: the Gated DeltaNet variant composes the
    masks: M = M^S ⊙ M^H, where M^S is the gated
    (decay) mask and M^H the hierarchical mask — the
    delta-rule transition is preserved inside each
    bucket and the hierarchy weights across buckets.
- The paper's training algorithm is a chunkwise
  parallel scan (Triton kernels). We do NOT build
  that: the toy build is the sequential decoding
  recurrence above, which is the paper's own decoding
  procedure. Labelled deviation, not a shortcut taken
  silently.

### Exact specification
File: `prototypes/torch_lab/models.py`, new class
`LogLinearGDNLayer(nn.Module)` — standalone (do not
subclass DeltaLayer; it owns a list of bucket states,
not one state). Reuse `DeltaLayer`'s projection shapes
and inits by copying them, and reuse `Block` /
`SequenceModel` / `build_model` as usual.

Hyperparameters (fixed):
- d = 64, dk = 32, dv = 32 (same as DeltaLayer).
- LMAX = 8 levels (0..7). Max sequence in the run is
  char-LM T = 128 = 2^7, so 8 levels cover every task;
  MQAR-8 (T~25) uses levels 0..4, MQAR-16 (T=49)
  levels 0..5. Do NOT size LMAX per task — one class,
  all tasks.
- Projections: q_proj, k_proj: Linear(d, 32,
  bias=False); v_proj: Linear(d, 32, bias=False);
  o_proj: Linear(32, d, bias=False). a_proj: Linear(d,
  1), b_proj: Linear(d, 1) — scalar decay/write gates
  exactly as in DeltaLayer, same inits (a bias +2.0,
  b bias -2.0). lambda_proj: Linear(d, LMAX) — the
  per-level weights; init weight zeros, bias constant
  +0.5, so lambda starts at softplus(0.5) = 0.97 ≈ 1
  for every level (i.e. the model starts as plain
  multi-bucket linear attention and has to LEARN to
  weight scales differently — if lambda never
  separates, the hierarchy did nothing, and the
  diagnostic below catches it).

State: `buckets` = list of 8 tensors (B, 32, 32),
zeros at the start of each forward pass. These are
activations, not parameters.

Forward (per step t, 0-indexed in code, 1-indexed
t1 = t+1 for the Fenwick math):
```
q = q_proj(x)/sqrt(32); k = k_proj(x); v = v_proj(x)
alpha = sigmoid(a_proj(x)).squeeze(-1)   # (B,T)
beta  = sigmoid(b_proj(x)).squeeze(-1)
lam   = softplus(lambda_proj(x))          # (B,T,8), >= 0
buckets = [zeros(B,32,32) for _ in range(8)]
for t in range(T):
    t1 = t + 1
    lssb = (t1 & -t1).bit_length() - 1    # index of lowest set bit
    # 1. decay every bucket by this step's scalar alpha
    #    (toy stand-in for the paper's composed decay mask M^S;
    #     labelled deviation — per-bucket exact decay
    #     composition is what the chunkwise scan does)
    buckets = [alpha[:,t,None,None] * S for S in buckets]
    # 2. merge buckets 0..lssb into level lssb+1 (paper recurrence)
    merged = sum(buckets[0:lssb+1])      # (B,32,32)
    for l in range(0, lssb+1):
        buckets[l] = zeros_like(buckets[l])
    buckets[lssb+1] = merged
    # 3. delta-rule write of the current token into level 0
    #    (delta from a zero state: S0 = beta * k v^T,
    #     since err = v - 0 = v)
    kt, vt, qt = k[:,t], v[:,t], q[:,t]
    bt = beta[:,t,None,None]
    buckets[0] = bt * einsum("bk,bd->bkd", kt, vt)
    # 4. read: weighted sum over levels
    o = sum_l lam[:,t,l,None] * einsum("bkd,bk->bd", buckets[l], qt)
```
  Worked check the builder must verify before
  training (do it on paper, 5 tokens): t1=1, lssb=0:
  merge bucket 0 (empty) into level 1, write token 0
  into level 0. t1=2, lssb=1: merge levels 0+1 into
  level 2, write token 1 into level 0. t1=3, lssb=0:
  merge level 0 into level 1, write token 2 into
  level 0. t1=4, lssb=2: merge levels 0+1+2 into
  level 3, write token 3 into level 0. If your
  implementation does not produce exactly this
  sequence of bucket contents, the Fenwick part is
  wrong — fix it before the matrix, do not train
  through it.
  Causality check: the read at step t uses buckets
  built from tokens 0..t only (level 0 holds token t
  itself, like DeltaLayer reading after the write).
  No bucket ever contains a future token — assert
  this in the smoke test by running a forward pass
  with the last 4 tokens zeroed and confirming the
  first T-4 outputs are unchanged (cheap, decisive).
- Diagnostics: `self.last_lambda` = mean lambda per
  level over the last forward pass (list of 8 floats).
  If all 8 are within 10% of each other, lambda never
  separated — the hierarchy is decorative, report it
  even if accuracy is good. `self.last_bucket_norms`
  = mean Frobenius norm per level (did the coarse
  buckets actually accumulate anything, or is all the
  mass in level 0?).

### build_model entry
- Helper `def loglin(): return Block(d,
  LogLinearGDNLayer(d))`
- `if name == "loglin_gdn": return SequenceModel(vocab,
  d, [loglin(), loglin()], "loglin_gdn")`
- Expected params: per layer q/k/v/o 4x2048 = 8192 +
  a/b 130 + lambda_proj 64*8+8 = 520 ≈ 8.8k; Block
  MLP 33.1k; per Block ~41.9k; two layers ~83.9k +
  embedding/head ~8.2k (vocab 64) = **~92k params**.
  Param-matched with DeltaNet (92k) — the comparison
  is clean by construction. State (not params): 8
  buckets x 32x32 = 8192 floats per batch element,
  8x a DeltaLayer state — say so; it is the point of
  the paper, not a hidden cost.

### train.py diagnostics
Add to the diagnostic loop:
```
if hasattr(obj, "last_lambda"):
    result["lambda"] = obj.last_lambda
    result["bucket_norms"] = obj.last_bucket_norms
```
The loop already checks `layer.mixer`, and the layer
sits inside a Block as the mixer.

### Tasks, steps, LR
- mqar16 2000 (headline), mqar 2000, copy 1500,
  charlm 1500. The new probes already exist:
  `tasks.py` has `batch_mqar16` / task "mqar16"
  (VOCAB 64) and `DEFAULT_STEPS` in train.py already
  lists mqar16: 2000 — verify this before running,
  do not re-add them.
- Baselines in the SAME matrix: transformer and
  deltanet on mqar16 (no published numbers exist yet
  for either — without them the MQAR-16 falsifier is
  unjudgeable; this was already the phase-7 instruction
  and it still holds).
- LR 5e-4 (same reason as candidate 26: DeltaNet
  diverged at 2e-3; this is DeltaNet with more
  moving parts).
- Batch 64, seed 0, d=64.

### Cost / smoke test
- Per-token work: 8 buckets x (decay + read) — the
  read is 8 einsums of 32x32 per token, ~8x a
  DeltaLayer read, plus one delta write. Expect
  ~3-5x DeltaNet wall time (MQAR ~25 min at 2000
  steps is the rough projection; char-LM is the
  expensive one, ~1.5-2 h — consider 1000 steps for
  char-LM if the smoke test projects over 2 h).
- SMOKE TEST (mandatory, NSA lesson): 30 steps on
  mqar AND on mqar16 before the matrix. Criteria:
  finite loss, no NaN, both `-s30.json` files exist,
  lambda finite, and the causality check above
  (zero the last 4 tokens, first T-4 outputs
  unchanged). If the causality check fails, STOP —
  the bucket code is leaking future tokens and every
  number after it is meaningless.

### What would falsify it — restated with the build
Same bars as above. Kill on MQAR-16 loss to the
transformer or MQAR-16 < 40%; kill on MQAR-8 <= 30%;
demote on copy <= 47.5%. Report lambda and bucket
norms either way — a win with flat lambda is a win
for "8 delta states", not for the hierarchy.

## Sources
- Guo, Yang, Goel, Xing, Dao & Kim, "Log-Linear
  Attention", arXiv:2506.04761, submitted 5 Jun 2025
  (v3 1 Mar 2026), ICLR 2026. Abstract + §§2–3.3
  read (ar5iv v3): Fenwick partition §3.1, output
  eq. (3), decoding recurrence (lssb merge/promote),
  GDN composition M = M^S ⊙ M^H §3.3, O(T log T) /
  O(log T) memory. MQAR numbers (GDN 79.0 -> 84.4,
  Mamba-2 89.6 -> 92.9 at 64 pairs) are the paper's
  reported results as summarised in secondary
  write-ups, NOT read from the paper — flagged as
  such wherever used.
- Code: github.com/HanGuo97/log-linear-attention.

## Result (fill in only after running it)
