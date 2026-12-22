# Candidate 15 — Differentiable Neural Computer (external memory matrix)

## Name
Differentiable Neural Computer (DNC)

## Core mechanism (in plain words)
A small recurrent controller wired to an explicit external
memory matrix (N locations x W width — RAM, not a state
vector). The controller learns to read and write it with
differentiable attention: content-based addressing (find the
location whose contents match a key — this is associative
recall, done properly), temporal linkage (follow the order
things were written, so it can walk a sequence forward or
backward), and allocation/deallocation (write to free
locations, free locations no longer needed, so memory is
reused instead of overwritten). The memory size N is
independent of the parameter count — you can grow the RAM
without growing the network.

## Why it could beat a transformer
- It was designed for our exact tasks. MQAR is associative
  recall by content addressing; copy-with-delay is allocate,
  write in order, read back in order via temporal linkage.
  The original paper shows a DNC learning graph reasoning,
  shortest paths and family-tree inference from the memory,
  and generalising to new graphs. (Graves et al., DeepMind,
  Nature 2016, doi:10.1038/nature20101.)
- The improved DNC is the number that matters for us.
  Csordás & Schmidhuber (arXiv:1904.10278, submitted
  23 Apr 2019; abstract read directly) diagnose three
  problems in the original: (1) no key-value separation,
  so the value corrupts the content-addressing score;
  (2) deallocation causes aliasing; (3) chaining reads
  through the temporal linkage matrix exponentially
  degrades the address distribution. Their fixes (memory
  masking, deallocation, link-distribution sharpness
  control) improve the mean error rate on bAbI by 43%.
  Copy is the task our DeltaNet only half-learned (47.5%
  vs transformer 80.3%) — this is a mechanism built to
  ace it. NOTE: the "zero error and 3x faster convergence
  on large repeated copy" claim in the phase-2 version of
  this file is NOT in the abstract I read — the abstract
  claims the 43% bAbI improvement and improved arithmetic
  performance. Do not cite the repeated-copy zero-error
  figure unless someone reads the full paper; it is
  struck from the build spec below.
- It breaks the Jelassi pigeonhole limit in the honest way:
  the state is not a fixed-size vector that must compress
  everything, it is an addressable store that grows with N.
  That is a structural change to storage, which is the
  standard our phase-1 survey set.
- The switch probe fits too: deallocation is a built-in
  forgetting mechanism — when the rule changes, old
  associations can be freed instead of lingering in a
  decaying state vector.

## What it would fail at
- It is notoriously hard to train. The original DNC is a
  pile of interacting subsystems (usage vector, linkage
  matrix, allocation gate, read/write gates, sharpness),
  and small errors in any of them silently break the whole
  thing. The 2019 paper exists precisely because the
  original was unreliable. At toy scale on CPU, with our
  time budget, this is the highest implementation-risk
  candidate on the list.
- It is old (2016) and the field moved on for a reason:
  later work found the same tasks could be done more simply,
  and DNCs never scaled to language modelling — there is
  no published char-LM-style result to lean on. Expect it
  to be good at MQAR/copy and mediocre-to-bad at Tiny
  Shakespeare.
- Memory size N is a free parameter that can quietly become
  the whole result: with N large enough to hold the entire
  MQAR task, it is a lookup table, not a learned
  architecture. The falsifier has to control for that.
- The controller is an LSTM in the original; we would use
  our d=64 setup, so it is a reimplementation, not a
  reproduction, and direct comparison to the 2016/2019
  numbers is not valid.

## What would falsify it (a test that could kill it)
- Copy-with-delay first (its home turf): if it does not beat
  DeltaNet's 47.5% and get close to the transformer's 80.3%
  (bar: >= 70%), kill it — it failed the task it was built for.
- MQAR with N fixed small (e.g. 16 locations for 8 pairs,
  so it cannot just memorise the whole task by brute force):
  if it does not beat the transformer's 46.7%, the addressing
  is not doing what the theory says at this scale.
- Training stability: if the linkage/allocation machinery
  never learns (allocation gate stuck, read weights diffuse)
  after 2000 steps, kill it as un-trainable at toy scale
  rather than wrong in principle — and say which.

## Prototype plan (BUILD-READY — phase-8 revision, Nov 15 2026)

### Verdict first: implementable, as DNC-lite — with the linkage kept, the controller shrunk, and a labelled fallback
The phase-7 survey called DNC "highest implementation
risk" and left it unbuilt. That is still true, but it is
implementable in one matrix IF the build is cut down to
exactly the subsystems below and the fallback is decided
in advance. The full 2016 DNC (4 read heads, LSTM
controller, full linkage in both directions) is NOT the
build — it is too many interacting parts to debug on CPU
in one pass. The build is DNC-lite: 1 read head, 1 write
head, GRU controller, separate key/value memories (the
2019 fix #1), allocation + deallocation with masking
(fix #2), forward linkage only with power sharpening
(fix #3, simplified). If DNC-lite's diagnostics show the
linkage never sharpens, the fallback is DNC-nolink
(content addressing + allocation only) run as a second
model in the same matrix and labelled as that — NOT
reported as "DNC". Do not silently drop the linkage
mid-matrix and keep the name.

### Paper ground truth (what was actually read)
- Graves et al., Nature 2016, doi:10.1038/nature20101
  (original DNC — known from the literature; equations
  below are the standard DNC formulation as used in
  every reimplementation, cross-checked against the
  2019 paper's description of the three problems).
- Csordás & Schmidhuber, arXiv:1904.10278, submitted
  23 Apr 2019 (abstract read directly, Nov 15 2026):
  three problems — (1) lack of key-value separation
  makes the content lookup noisy and flat, since the
  value influences the score although only the key
  should; (2) deallocation causes aliasing; (3)
  chaining reads with the temporal linkage matrix
  exponentially degrades the address distribution.
  Fixes: memory masking, de-allocation, link
  distribution sharpness control. Result claimed in
  the abstract: 43% relative improvement in mean error
  rate on bAbI, plus improved arithmetic tasks.

### Exact specification
File: `prototypes/torch_lab/models.py`, new class
`DNCLayer(nn.Module)` — standalone layer (like
`RLTLayer`/`TRMLayer`: it takes x (B,T,d) and returns
(B,T,d)). It is NOT a Block mixer — it contains its
own controller, so it sits directly in the
`SequenceModel` layers list.

Hyperparameters (fixed):
- d = 64. Memory: N = 32 locations, key width Wk = 16,
  value width Wv = 16. Two separate memories: Mk
  (N x 16, keys — used ONLY for addressing, fix #1)
  and Mv (N x 16, values — written and read). Total
  stored floats per batch element: 32x32 = 1024, same
  as a DeltaLayer state — the "grows with N" claim is
  real but N=32 keeps it honest.
- 1 read head, 1 write head. (Paper: 4 read heads.
  Labelled cut.)
- Controller: nn.GRU(input d + Wv = 80, hidden d = 64,
  batch_first=True) run step-by-step (not batched over
  T — the memory update is sequential anyway, so loop
  t = 0..T-1; do NOT call the GRU on the whole
  sequence at once, the read vector at step t depends
  on the memory written at step t-1).
  Controller input at step t: concat(x_t, r_{t-1})
  where r is the previous read vector (16-dim, zeros
  at t=0). This is the original DNC's controller
  wiring (input + previous reads).

Interface (all from the controller hidden state h_t,
one Linear(d, I) with I counted below — a single
projection, split by slicing, exactly as the original
does with its interface vector):
- write key kw (16), read key kr (16), write value
  vw (16), erase vector e (16, sigmoid),
  beta_w (1, softplus + 1 — content sharpness, >= 1),
  beta_r (1, softplus + 1),
  g_w write gate (1, sigmoid), g_a allocation gate
  (1, sigmoid), f free gate (1, sigmoid),
  read modes pi (3, softmax): [content, forward
  linkage, backward linkage] — backward mode is
  included in the softmax but its weight is FORCED to
  0 in v1 (forward linkage only; the pi slot exists
  so the code matches the paper's 3-mode form and a
  later version can enable it by deleting one line).
  Total I = 16+16+16+16+1+1+1+1+1+3 = 73.
  Init: interface Linear weight ~ N(0, 0.02) (small —
  the gates must start near their biases, not random),
  biases: g_w -2.0 (write mostly off at start),
  g_a 0.0, f -2.0 (free almost nothing at start),
  e 0.0 (erase ~0.5 — will be learned down), betas
  bias such that softplus gives ~1 (bias -2.3 gives
  softplus ~0.1, +1 = 1.1 — close enough; state the
  numbers in the code comment).
- Read-out: r_t (16) -> read_proj Linear(16, d,
  bias=False); layer output at step t = h_t +
  read_proj(r_t). (Original: controller output +
  read vectors through a linear layer; same shape.)

Per-step update (t, all tensors per batch element;
usage u (B,N), linkage L (B,N,N), memories Mk, Mv):
1. Content addressing (keys ONLY — fix #1):
   sim_w = cosine(kw, Mk) (B,N); cw = softmax(beta_w
   * sim_w). Same for read: sim_r, cr =
   softmax(beta_r * sim_r). Cosine, not dot product
   — the original uses cosine similarity; dot product
   lets memory norm dominate the score.
   Masking (fix #2): content weights are multiplied
   by a freed-mask m (B,N), m = 1 at locations freed
   since the last write and 0 elsewhere... precisely:
   maintain `freed` (B,N) = locations whose usage was
   just freed (f * w^r_{t-1} > 0.5); set Mk/Mv rows at
   freed locations to ZERO on free, and multiply cw/cr
   by (1 - freed) before renormalising. A freed slot
   must not match any key until it is rewritten — that
   is the aliasing fix in implementable form.
2. Retention + usage (deallocation, fix #2):
   psi = 1 - f * w^r_{t-1}              # (B,N)
   u = (u + w^w_{t-1} - u * w^w_{t-1}) * psi
   (u is the usage BEFORE this step's write; w^w_{t-1}
   is the previous write weights. At t=0 all zeros.)
3. Allocation weights: sort u ascending; let
   order = argsort(u). a[order[i]] =
   (1 - u[order[i]]) * prod_{j<i} u[order[j]].
   Implement with a loop over N=32 (cheap) or
   cumprod on the sorted usage — cumprod is fine:
   a_sorted = (1-u_sorted) * cat([ones, cumprod
   (u_sorted, dim=1)[:, :-1]], dim=1); scatter back.
4. Write weights: w^w = g_w * (g_a * a +
   (1 - g_a) * cw).
5. Memory write (erase + add, separately on Mk/Mv):
   Mk = Mk * (1 - w^w outer e) + w^w outer kw
   Mv = Mv * (1 - w^w outer e) + w^w outer vw
   (e is shared across Mk/Mv — one erase vector, as
   in the original.)
6. Linkage (forward only, fix #3 simplified):
   L = (1 - w^w_i - w^w_j) * L + w^w_i outer
   w^w_{t-1, j}; then zero the diagonal (L[i,i] = 0).
   Sharpening (fix #3): when READING through the
   linkage, use L_sharp = L^2 / (row_sum(L^2) + eps)
   (power sharpening, gamma = 2 — the paper sharpens
   the link distribution; power-2 with renormalisation
   is the implementable version, labelled as such).
   Do NOT sharpen L itself in place (that would
   compound every step).
7. Read weights: w^r = pi0 * cr + pi1 * (L_sharp^T @
   w^r_{t-1}) + pi2 * (L_sharp @ w^r_{t-1}), with
   pi2 forced to 0 in v1 (see above). Renormalise
   w^r to sum 1.
8. Read vector: r_t = w^r^T Mv  (values only).
   Output: h_t + read_proj(r_t).
- Diagnostics (set every forward pass, read by
  train.py): `self.last_read_entropy` = mean entropy
  of w^r (sharp ~ 0, diffuse ~ log 32 = 3.47 —
  diffuse means guessing); `self.last_alloc_gate` =
  mean g_a; `self.last_free_gate` = mean f;
  `self.last_linkage_use` = mean pi1 (forward-linkage
  mode weight). If read entropy stays > 3.0 after
  2000 steps, addressing never learned — the kill
  clause "un-trainable" fires on this number.

### build_model entry
- `if name == "dnc": return SequenceModel(vocab, d,
  [DNCLayer(d)], "dnc")`
- Fallback (build in the same file, same matrix):
  `if name == "dnc_nolink": return SequenceModel(
  vocab, d, [DNCLayer(d, use_linkage=False)], "dnc_nolink")`
  — same class with a flag that forces pi1 = 0 (and
  skips the linkage update entirely). Labelled as
  content+allocation only.
- Expected params: GRU(80 -> 64): 3*(80*64 + 64*64
  + 2*64) = 3*(5120+4096+128) = 28,032; interface
  Linear(64, 73) = 4,745; read_proj 16*64 = 1,024;
  total layer ≈ 33.8k + embedding/head ~8.2k (vocab
  64) = **~42k params**. That is LESS than half the
  transformer (108k) — a win at 42k would be strong
  evidence, a loss is weaker evidence than a
  param-matched loss. Say so in the report; do NOT
  pad the model to 100k just to match (padding would
  be a different architecture). If the runner wants a
  param-matched variant, the honest one is
  [Block(attn), DNCLayer] at ~92k — build it only as
  a named variant "dnc_attn", not silently.

### train.py diagnostics
Add to the diagnostic loop:
```
if hasattr(obj, "last_read_entropy"):
    result["read_entropy"] = obj.last_read_entropy
    result["alloc_gate"] = obj.last_alloc_gate
    result["free_gate"] = obj.last_free_gate
    result["linkage_use"] = obj.last_linkage_use
```
DNCLayer sits directly in `model.layers` (not inside
a Block), so the loop's `layer` check catches it —
verify this when adding the lines, because every other
diagnostic so far came from a mixer.

### Tasks, steps, LR
- copy 1500 (headline — its home turf), mqar 2000,
  mqar with N=16 control (see below), switch 2000,
  charlm 1500 LAST with low expectations.
- N control: the falsifier wants MQAR at N=16 (8
  pairs in 16 slots). N is a constructor arg, so run
  `dnc` with N=32 for copy/MQAR and add a second
  build entry `dnc_n16` (DNCLayer(d, N=16)) for the
  MQAR control run only. Do NOT run the whole matrix
  at N=16 — one control run is the point.
- LR 5e-4 (same reason as candidates 26/27; DNC is
  the most gate-heavy model in the run and the most
  likely to diverge at 2e-3). Batch 64, seed 0, d=64.
- Parity: do NOT run parity for DNC except as a
  1-run curiosity if the matrix has spare time — DNC
  is a memory machine, not an iterator, and the file
  already says a parity win would be a bonus, not the
  point. Don't spend matrix time on a task the
  candidate doesn't claim.

### Cost / smoke test
- Per-token work: N=32 linkage update is 32x32 =
  1024 mults, allocation sort is trivial, GRU step is
  ~28k mults — total per token is SMALLER than a
  DeltaLayer step. The cost is Python loop overhead
  (same sequential loop as every other layer). Expect
  timings in line with RLT/TRM (MQAR ~200-400s),
  not Omega (485s+). If a run takes > 3x that, the
  linkage loop is the suspect (vectorise it with the
  cumprod form above, don't loop over N in Python).
- SMOKE TEST (mandatory): 30 steps on copy AND mqar.
  Criteria: finite loss, no NaN, both `-s30.json`
  files exist, read_entropy < 3.4 (i.e. not perfectly
  uniform — some addressing signal by step 30 is not
  required, but entropy ABOVE log(32) means a bug),
  alloc_gate in (0.01, 0.99), no shape errors on the
  linkage matmul (the NSA lesson: the (B,N,N) @ (B,N)
  is the line most likely to be wrong).

### What would falsify it — restated with the build
Copy >= 70% (vs DeltaNet 47.5%, transformer 80.3%)
or kill; MQAR at N=16 > transformer 46.7% or kill;
read_entropy > 3.0 after 2000 steps = un-trainable,
kill as such and say which subsystem (allocation
gate stuck? linkage_use ~ 0? read diffuse?) from the
diagnostics. If dnc_nolink matches dnc, the linkage
bought nothing — report that, don't credit DNC.

## Sources
- Graves et al., "Hybrid computing using a neural
  network with dynamic external memory", Nature 2016,
  doi:10.1038/nature20101.
- Csordás & Schmidhuber, "Improving Differentiable
  Neural Computers Through Memory Masking,
  De-allocation, and Link Distribution Sharpness
  Control", arXiv:1904.10278, submitted 23 Apr 2019
  (abstract read directly Nov 15 2026): three
  problems (no key-value separation; deallocation
  aliasing; linkage chaining degrades the address
  distribution), fixes (masking, de-allocation,
  sharpness control), 43% relative improvement in
  mean error rate on bAbI. The repeated-copy
  zero-error figure from the phase-2 version of this
  file is NOT in the abstract and is struck — do not
  cite it.
- Note: this is NOT a re-skin of sorted-key memory
  (candidate 04, killed at 7.4% MQAR). Sorted-key sorted
  keys at write time and bisected at read time with no
  learned addressing, no allocation and no temporal order.
  DNC has all three, and a separate memory matrix instead
  of a state vector.

## Result (fill in only after running it)
