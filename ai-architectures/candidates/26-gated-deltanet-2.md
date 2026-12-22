# Candidate 26 — Gated DeltaNet-2 (decoupled erase and write)

## Name
Gated DeltaNet-2

## Core mechanism (in plain words)
Same delta rule as the DeltaNet we already tested, but the
single scalar gate that used to do two jobs is split in
two. An erase gate b_t (channel-wise, on the key side)
decides which coordinates of the old memory to subtract;
a write gate w_t (channel-wise, on the value side) decides
which coordinates of the new value to commit. The update
is S = decay(S) + k (w⊙v − read)^T, where the read uses
the erase-gated key. A model can now do the three things a
memory actually needs to do separately: forget broadly by
decay, remove one stale association by erasing, and store
only the value channels that should persist by writing.
Tie the two gates to the same scalar and it collapses back
to KDA; also collapse the decay and it is plain Gated
DeltaNet. It is a strictly more expressive update rule,
not a bigger state.

## Why it could beat a transformer
- It is the direct answer to the failure mode our switch
  probe exposes. Every recurrent model in this run scores
  under 11% on switch while the transformer gets 48.6% —
  the fixed state cannot let go of the old rule. The
  switch task is literally a stale-association problem:
  the old key->value mapping has to be erased when the
  rule flips, and a tied scalar gate cannot erase the old
  association without also refusing the new write. GDN-2's
  erase gate is the first mechanism in this run that can
  do exactly that operation.
- The vendor numbers are the strongest of any recurrent
  layer in the run's surveys, and they are on multi-key
  retrieval — our task family. Hatamizadeh et al. report,
  at 1.3B parameters on 100B FineWeb-Edu tokens, that
  Gated DeltaNet-2 is the strongest of Mamba-2, Gated
  DeltaNet, KDA and Mamba-3 on language modelling,
  commonsense reasoning and retrieval, with the clearest
  gains on RULER multi-key needle-in-a-haystack:
  MK-NIAH-1 at 4K goes 28.0% (KDA) -> 37.8% (GDN-2),
  and S-NIAH-3 at 2K goes 63.2% -> 89.8%
  (arXiv:2605.22791, submitted 21 May 2026, revised
  6 Nov 2026, NeurIPS 2026). Those are still far from
  reliable retrieval — the paper's own numbers say so —
  but they are the biggest relative jump on multi-key
  interference of any delta-rule variant. NOTE: the
  RULER numbers are the paper's Table 3 as reported in
  secondary write-ups, NOT read from the paper itself —
  the abstract (read directly) only claims "strongest
  overall results among Mamba-2, Gated DeltaNet, KDA,
  and Mamba-3" and "improves the evaluated multi-key
  retrieval setting". Treat the Table 3 figures as
  secondary-source numbers; the equations below are
  from the paper itself (§3.1, read via ar5iv v2).
- It is the cheapest candidate to build: two extra
  projections on top of the DeltaLayer we already have
  (models.py line 68), no new task, no new optimizer.

## What it would fail at
- Plain DeltaNet died at 12.0% MQAR and the whole
  fixed-state family plateaus at 12-14% no matter how long
  you train it (6000 steps: 13.0%). A better gate is still
  a gate on the same fixed-size state, and the Jelassi
  pigeonhole argument still applies: 8 random pairs in a
  32x32 state is a capacity problem, not just an editing
  problem. The most likely outcome is a modest gain
  (12% -> 20%?) that still loses to the transformer by 2x.
- The paper's numbers are at 1.3B/100B tokens. At d=64
  and 2000 steps the erase/write gates may never learn to
  separate — they can collapse back to the tied scalar,
  which is exactly the failure the paper's ablations warn
  about (channel-wise write alone: 30.6, erase alone:
  35.2, both: 37.8 on MK-NIAH-1 at 4K — secondary-source
  numbers, same caveat as above).
- Expect it to stay a mediocre LM: the paper's LM gains
  over KDA are small, and our char-LM is dominated by TTT
  hybrids (3.27 ppl) anyway.

## What would falsify it (a test that could kill it)
- MQAR (2000 steps): if GDN-2 does not beat plain
  DeltaNet (12.0%) by a wide margin (bar: >30%), kill it
  — the decoupled gates buy nothing on recall at this
  scale, and it is a delta-rule variant like the dead one.
- Switch (2000 steps): if it does not beat plain
  DeltaNet (7.9%) by a wide margin (bar: >20%), kill it
  — the erase gate was supposed to be the switch fix, and
  a miss there means the mechanism does not do what the
  theory says.
- Char-LM (1500 steps): if perplexity is worse than plain
  DeltaNet (7.35), the gates hurt even the soft-statistics
  pole — kill it outright rather than demoting it.
- Gate diagnostic: if the learned erase and write gates
  correlate above 0.9 across the eval set, they collapsed
  to the tied scalar — report that as the mechanism
  failing, not the idea failing.

## Prototype plan (BUILD-READY — phase-8 revision, Nov 15 2026)

### Paper ground truth (what was actually read)
- Hatamizadeh, Choi & Kautz, "Gated DeltaNet-2:
  Decoupling Erase and Write in Linear Attention",
  arXiv:2605.22791, submitted 21 May 2026 (v2 6 Nov
  2026), NeurIPS 2026. Abstract + §2–§3.1 read (ar5iv
  v2). Gated Delta Rule-2, eq. (8)–(10):
    e_t = b_t ⊙ k_t,   z_t = w_t ⊙ v_t
    Sbar_t = D_t S_{t-1},  D_t = Diag(alpha_t)
    r_t = Sbar_t^T e_t
    S_t = Sbar_t + k_t (z_t - r_t)^T
  i.e. S_t = (I - k_t (b_t⊙k_t)^T) D_t S_{t-1}
             + k_t (w_t⊙v_t)^T.
  Gates, eq. (11): b_t = sigma(W_b x_t),
  w_t = sigma(W_w x_t). Decay, eq. (12):
  alpha_t = exp(-exp(a) ⊙ softplus(W_f x_t + delta)),
  channel-wise over the key dim, computed in fp32.
  Reductions: b_t = w_t = beta_t * 1 recovers KDA;
  alpha_t also scalar recovers Gated DeltaNet.
  The paper also notes a [0,2] erase-gate variant
  (negative-eigenvalue); we do NOT build that — [0,1]
  sigmoid only, noted as a deviation.
- Our `DeltaLayer` (models.py, line ~68) implements the
  scalar version: S <- alpha*S + beta*(v - S^T k) k^T,
  alpha/beta scalar sigmoids per step, beta init
  sigmoid(-2) = 0.12, alpha init sigmoid(+2) = 0.88.
  GDN-2 replaces the scalar beta with the two
  channel-wise gates and the scalar alpha with a
  channel-wise decay vector. Everything else (sequential
  loop over T, einsum shapes, o_proj read) stays.

### Exact specification
File: `prototypes/torch_lab/models.py`, new class
`GDN2Layer(DeltaLayer)` — subclass `DeltaLayer` and
override `__init__` and `forward`. Do NOT edit
`DeltaLayer` itself (it is the baseline; the phase-4
NSA bug came from editing shared code).

Constructor (d=64, dk=32, dv=32 — same as DeltaLayer):
- Inherit q_proj, k_proj, v_proj, o_proj from
  `DeltaLayer.__init__` (call super().__init__(d, dk,
  dv)). DELETE the inherited scalar gates by replacing
  them: `self.b_proj` (scalar write gate) is not used
  in v2 — leave it constructed but unused, or better,
  do not call the parent's gate init for it; simplest
  correct approach: call super().__init__, then
  overwrite:
  - `self.a_proj = nn.Linear(d, dk)` — channel-wise
    decay logits (was Linear(d, 1)). Init: weight
    zeros, bias constant -2.0. (Why -2: alpha =
    exp(-softplus(-2)) = exp(-0.127) = 0.88, matching
    DeltaLayer's alpha init of sigmoid(+2) = 0.88.)
  - `self.erase_proj = nn.Linear(d, dk)` — b_t.
    Init: weight zeros, bias constant -2.0, so b_t
    starts at sigmoid(-2) = 0.12 (weak erase, like
    DeltaNet's beta init — the model starts close to
    plain DeltaNet and has to LEARN to erase).
  - `self.write_proj = nn.Linear(d, dv)` — w_t.
    Init: weight zeros, bias constant -2.0, so w_t
    starts at 0.12 as well.
  - `self.b_proj` from the parent is unused; leave a
    comment saying so (do not delete the attribute —
    `DeltaLayer.__init__` creates it and nothing reads
    it in the subclass forward).
- Decay parameterisation (deviation, labelled): the
  paper uses alpha = exp(-exp(a) ⊙ softplus(W_f x +
  delta)) with a learned per-channel vector a. We use
  the simpler alpha = exp(-softplus(a_proj(x))),
  which has the same range (0,1]^dk, the same
  init (0.88), and one fewer learned vector. If the
  gates collapse, this simplification is a suspect,
  not an excuse — say so in the report.

Forward (per step t, shapes (B, dk)/(B, dv)):
```
q = q_proj(x)/sqrt(dk); k = k_proj(x); v = v_proj(x)
alpha = exp(-softplus(a_proj(x)))        # (B,T,dk) in (0,1]
b = sigmoid(erase_proj(x))               # (B,T,dk)
w = sigmoid(write_proj(x))               # (B,T,dv)
S = zeros(B, dk, dv)
for t in range(T):
    kt, vt, qt = k[:,t], v[:,t], q[:,t]
    at = alpha[:,t].unsqueeze(-1)        # (B,dk,1) — row-wise decay
    Sbar = at * S
    et = b[:,t] * kt                     # erase-gated key
    zt = w[:,t] * vt                     # write-gated value
    r = einsum("bdk,bk->bd", Sbar, et)   # read under erased key
    S = Sbar + einsum("bk,bd->bkd", kt, zt - r)
    o = einsum("bkd,bk->bd", S, qt)
```
  Note the two asymmetries that ARE the paper: the
  read uses e_t (erase-gated key) while the write
  direction stays k_t; the written value is z_t, not
  v_t. Getting either backwards (reading with k_t, or
  writing v_t) silently rebuilds KDA — the smoke test
  cannot catch that, only the gate diagnostic can, so
  the builder must check these two lines by eye.
- Numerical safety: alpha in (0,1] by construction;
  b, w in (0,1) by sigmoid; S cannot blow up the way
  surprise_delta did (no unbounded gate anywhere).
  Keep train.py's grad clip (1.0) as-is.
- Diagnostics (set in forward, read by train.py):
  `self.last_gate_corr` = Pearson correlation between
  the flattened b and w values over the last forward
  pass (compute on detached CPU tensors; if either
  gate has zero variance, record 1.0 — collapsed by
  definition). `self.last_erase_mean`,
  `self.last_write_mean` = mean b / mean w.
  If gate corr > 0.9, the gates collapsed to the tied
  scalar — the falsifier's diagnostic clause fires.

### build_model entry
- Helper `def gdn2(): return Block(d, GDN2Layer(d))`
- `if name == "gdn2": return SequenceModel(vocab, d,
  [gdn2(), gdn2()], "gdn2")`
- Expected params: per layer q/k/v 3x2048 = 6144 +
  o_proj 2048 + a_proj 64*32+32 = 2080 + erase 2080 +
  write 2080 + unused b_proj 65 ≈ 14.5k; Block MLP
  33.1k; per Block ~47.6k; two layers ~95.2k +
  embedding/head ~8.2k (vocab 64) = **~103k params**.
  Slightly under the transformer (108k); close enough
  to call param-matched, and the number must be
  reported, not rounded away.

### train.py diagnostics
Add to the diagnostic loop (next to the `nsa_gates`
lines):
```
if hasattr(obj, "last_gate_corr"):
    result["gate_corr"] = obj.last_gate_corr
    result["erase_mean"] = obj.last_erase_mean
    result["write_mean"] = obj.last_write_mean
```
The loop already checks both `layer` and
`layer.mixer`, and GDN2Layer sits inside a Block as
the mixer — so this works with no other change.

### Tasks, steps, LR
- mqar 2000 (headline), switch 2000 (headline),
  copy 1500, charlm 1500. Same steps as the DeltaNet
  runs so the comparison is clean.
- LR 5e-4 — MANDATORY, not a suggestion. DeltaNet
  diverged at 2e-3 in phase 1; this layer has strictly
  more gating freedom, so run at the safe LR from the
  start (`train.py --lr 5e-4`). Do not run at the
  2e-3 default and then report a NaN as a finding.
- Batch 64, seed 0, d=64. Ablation (cheap, do it if
  the main runs pass): a tied-gate control is already
  in the repo — plain `deltanet` at the same LR. No
  extra build needed; compare against its numbers
  (MQAR 12.0%, switch 7.9%, char-LM 7.35 ppl).

### Smoke test
30 steps on mqar, criteria: finite loss, no NaN,
`torch-gdn2-mqar-s30.json` exists, gate_corr finite,
erase_mean and write_mean in (0.01, 0.99) (a gate
pinned at 0 or 1 at step 30 means the init is wrong).
Cost: same loop as DeltaLayer, ~2 extra small
projections per step — expect within 10% of
DeltaNet's timings (MQAR ~520s at 2000 steps).

### What would falsify it — restated with the build
Same bars as above. Kill on MQAR <= 30% or switch
<= 20%; kill outright on char-LM > 7.35 ppl. Report
gate_corr in the result file either way — a win with
gate_corr 0.95 is a win by a tied gate, i.e. not a
win for the mechanism.

## Sources
- Hatamizadeh, Choi & Kautz, "Gated DeltaNet-2:
  Decoupling Erase and Write in Linear Attention",
  arXiv:2605.22791, submitted 21 May 2026 (v2 6 Nov
  2026), NeurIPS 2026. Abstract + §§2–3.1 read
  (ar5iv v2): Gated Delta Rule-2 eq. (8)–(10), gates
  eq. (11), decay eq. (12), reductions to KDA /
  Gated DeltaNet, 1.3B / 100B FineWeb-Edu, strongest
  among Mamba-2, Gated DeltaNet, KDA, Mamba-3.
  RULER Table 3 numbers (MK-NIAH-1 4K 28.0 -> 37.8;
  S-NIAH-3 2K 63.2 -> 89.8; ablations write-only
  30.6 / erase-only 35.2 / both 37.8) are the paper's
  Table 3 as reported in secondary write-ups, NOT
  read from the paper — flagged as such wherever used.
- Code: github.com/NVlabs/GatedDeltaNet-2.

## Result (fill in only after running it)
