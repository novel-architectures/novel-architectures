# Blank-slate design brief — Nov 23, 2026

Design-only. No training run launched. Thomas picks the candidate first.
GDN-2 runs in parallel as the last cheap test on the current family; this
brief does not depend on its outcome.

## 0. Where we stand (verified numbers)

- Best clean causal: **3.725 val (d=192, 3000 steps)** = 1.897 bits/char.
  Target **2.0 ppl = 1.00 bpc**. Gap: **0.90 bpc**.
- DeltaNet proof test (landed Nov 23 04:13 EST): val **3.938** / test
  **4.100** (d=128, 1500 steps, T4, ~50 min) — did NOT pass the 3.828
  bar. Per-token memory made it slightly worse.
- Width is flat: d128 3.828 → d192 3.725 → d256 3.73. Lattice gave 11%.
- GDN-2 was already killed on synthetic tasks at d=64 (Matrix 13):
  MQAR 12.1% vs DeltaNet 12.0%, switch 8.0% vs 7.9% — the gates
  separated cleanly (gate_corr ~0) and bought nothing. The binding
  constraint is fixed-state capacity, not gate coupling. The parallel
  char-LM leg tests the soft-statistics pole, where GDN-2 was
  marginally better (7.11 vs 7.35 ppl at d=64); if it beats 3.828 the
  family gets a reprieve discussion, otherwise it is done.
- The whole architecture programme so far bought 1.10 bpc (plain
  transformer 3.145 → 101 at 2.050). The remaining 0.90 bpc is the
  hard half. Nothing in the literature moves perplexity 2x at small
  scale with one mechanism swap: published swaps move ~0.05–0.3 ppl
  at matched scale.

## 1. The scale claim — CORRECTED

The Nov 21 note said "beating 2.0 plausibly needs 20–100M params on
WikiText-103, seq 512, tens of thousands of steps." Direction right,
numbers shaky, low end too optimistic. Two errors in the note:

1. **The GPT-2 "~0.82 bpc on WT2" conversion was wrong.** GPT-2
   reports WT2 word/BPE ppl 18.34. Dividing bits-per-word by 5.22
   chars/word treats the number as per-word; per BPE token
   (~4.0–4.5 chars/token) it converts to 0.93–1.05 bpc. The honest
   GPT-2 char figure is **~0.93–0.98** (enwik8 0.93 bits/byte, text8
   0.98 bpc, zero-shot, trained on 40GB WebText).
2. **The Al-Rfou numbers were text8, not enwik8.** On enwik8: T12
   (41M) 1.11, T64 (235M) 1.06. Transformer-XL: 12L (41M) 1.06, 18L
   (88M) 1.03, 24L (277M) **0.99** (Dai et al. 2019, arXiv:1901.02860
   — the 0.99 figure is correct).

Closest clean evidence (enwik8, bpc): 41M → 1.06–1.11, 88M → 1.03,
195M (SRU++) → 0.95, 277M → 0.99, 1.5B (GPT-2) → 0.93. Plain
transformers cross 1.00 bpc only at **~200–300M params**. The only
sub-100M model at ≤0.95 is Focus (22M → 0.94, Lutati et al. 2023,
arXiv:2305.14952 — a *mechanism*, adaptive IIR filters,
leaderboard-reported, no code) or dynamic evaluation (test-time
adaptation, 277M → 0.94, Krause et al. 2019). No Chinchilla-constant
plug-in is valid here: the constants are fit on subword tokens, and
the irreducible loss E = 1.69 nats/token already exceeds the target
char loss (0.693 nats/char). The empirical char exponent is shallow
(α ≈ 0.036 in bpc): each 10× of params buys only ~0.08 bpc.

**Corrected range** (WT-103-trained plain transformer, long training,
WT2-char bpc, uncertainty ±0.1 bpc — i.e. the whole question):

| Size | Rough WT2-char bpc | Verdict |
|---|---|---|
| 20M | ~1.10–1.20 (val ppl ~2.14–2.30) | falls short |
| 100M | ~1.03–1.10 (val ppl ~2.04–2.14) | borderline, probably short |
| 200–300M | ~1.00–1.05 (val ppl ~2.00–2.07) | where the evidence puts the crossing |

Two more corrections that matter for planning:

- **WT-103 training + WT2 eval is the standard protocol, not a
  mismatch.** WT2 and WT-103 share the identical validation and test
  sets (Merity et al. 2016, arXiv:1609.07843). Same source (Good/
  Featured Wikipedia), just more articles. Use the **raw** WT-103
  text (wikitext-103-raw-v1), not the word-level version that
  replaces rare words with `<unk>` — char training needs the
  original case, punctuation and numbers.
- **WT2 alone cannot train a 20–100M model.** Chinchilla-optimal
  (20 chars/param) needs 400M chars for 20M (37 WT2 epochs) and
  2.0B chars for 100M (183 epochs). Muennighoff et al. 2023
  (arXiv:2305.16264): ~4 epochs of repeats are nearly free, returns
  decay to zero beyond that. WT-103 (540M train chars) is therefore
  **required, not optional**: 20M needs 0.74 epochs, 100M needs
  3.7 epochs — inside/just at the free-repeat zone.

**Compute pricing** (20k steps, batch 64, seq 512 = 655M chars =
1.22 WT-103 epochs; FLOPs ≈ 6·N·D; T4 65 TFLOPS fp16 peak):

| Run | FLOPs | T4 @30% MFU | T4 @15% MFU | A100 @40% |
|---|---|---|---|---|
| 20M, 20k steps | 79 PFLOP | **1.1 h** | 2.2 h | 0.18 h |
| 100M, 20k steps | 393 PFLOP | **5.6 h** | 11.2 h | 0.88 h |
| 100M, Chinchilla-optimal 61k steps | 1.20 EFLOP | **17.1 h** | 34 h | 2.7 h |

The 30% MFU column is optimistic for a small PyTorch model on a
T4 (kernel-launch/optimizer-bound); 15% is the realistic pessimistic
case. T4 has no BF16, FP16 only. AdamW states are ~16 bytes/param,
so 100M fits easily in 16GB.

**Feasibility vs the ~16h Kaggle quota left (refresh Nov 28 00:00
UTC, 12h cap/kernel, 2 slots):** 20M fits trivially. 100M at 20k
steps fits the quota (5.6–11h) but may not fit one 12h session at
low MFU — checkpoint and split. **100M trained properly (61k steps)
does not fit: 17–34h.** That run needs rented GPUs or multiple
Kaggle weeks.

**Cost correction: "$1–2/hr for an A100 on AWS" is wrong.** AWS
on-demand (Aug–Oct 2026 price lists): p4d.24xlarge (8× A100 40GB)
$21.96/hr sold as a whole node ($2.75/GPU-hr as accounting only);
p5 H100 $55.04/8 = $6.88/GPU-hr. AWS spot p4d ~$8.91–14.32/hr per
node ($1.11–1.79/GPU-hr, interruptible). The $1–2/hr A100 figure is
**Lambda/RunPod** pricing ($1.29–1.79/hr A100 80GB; H100
$2.49–3.78/hr — secondary pricing guides, verify before
budgeting). Either way a single 100M Chinchilla-optimal run is
~$4–7 on a rented A100, ~$3–6 on H100. **The single run is cheap;
the sweep (sizes × seeds × ablations) is what costs money, and
$100 covers roughly 15h of AWS H100, 36h of AWS A100-node-
equivalent, or 55–77h of Lambda A100.** Do not write a grant
around a 20–100M scale-up; reserve grants for a 200M+ campaign or
a mechanism bet that has first beaten the 100M scale baseline.

**Honest verdict on scale:** "just scale the current family" is the
most credible *first* move, but not a credible *complete* plan at
20–100M. The team's real problem right now is starvation, not
scale: 1.90 bpc after seeing 12M chars. Moving to WT-103 + 12–60k
steps at 20M is cheap (~1–2h on a T4) and will measure the
family's own scaling slope — that measurement is worth more than
any literature extrapolation, because no published char-WT2 curve
exists at these sizes.

## 2. Candidate 1 — MARCH-style state anchors

**The mechanism (in plain words).** The recurrence is untouched.
Every C tokens, the cumulative recurrent state is checkpointed as a
*state anchor*, each paired with a compact learned routing key.
Each token softmax-attends over all causally visible anchors (+ a
learned null route) and adds the historical readout to the
current-state readout. The state trajectory becomes a retrievable
bank instead of a single overwritable slot. This is the only
mechanism in this survey that genuinely escapes the fixed-state
bound: bank size grows O(T/C). (Jelassi et al., arXiv:2402.01032:
a fixed state of M numbers holds at most d_k independent key–value
pairs; only growing memory, an exact retrieval path, or nonlinear
memory escape it.)

**Source.** Zhang et al., "MARCH: Scaling Recurrent Memory with
Content-Routed State Anchors", arXiv:2608.12435, Aug 12 2026,
Shanghai AI Lab / Tsinghua. Verified to exist (abstract + mechanism
match this description). 793M GDN backbone, 50B tokens, 16K ctx:
commonsense avg 40.1 → **41.5**; LongBench avg 11.9 → **14.9**
(+25% rel.); in-context retrieval avg 20.5 → **23.3** (+14% rel.);
wins 19/24 NIAH settings, perfect S-NIAH-1 at 32K (2× train
length). **No WikiText perplexity reported; no sub-100M run.** All
numbers author-reported. No public code found.

**Build.** Wrap the existing DeltaLayer (the paper's backbone is
GDN, and our DeltaLayer is fixed with unit-norm keys): `state.clone()`
every C=32 tokens, one small key projection per anchor (v1: pooled
hidden state — skip the anchor-token machinery), per-token query,
softmax over anchors + null, add readout. Pure PyTorch, no new
kernels. **Hours to a day.**

**Proof test 1a — recall first, where the paper's gains live.**
Synthetic MQAR / switch / copy, d=64, 2000 steps, same protocol as
the GDN-2 Matrix 13 runs so the comparison is clean. Bars: **MQAR
>30%** (vs DeltaNet 12.0%, GDN-2 12.1%), **switch >20%** (vs 7.9% /
8.0%). Kill if it clears neither — the mechanism's whole claim is
recall, and at d=64 the anchor bank is the only new capability.

**Proof test 1b — char-LM.** comp101-with-DeltaNet + anchors,
d=128, 1500 steps, WT2, seed 0, lr 5e-3, warmup 100, causal flags,
TF32 off. Bar: **beat 3.828** (GPU-adjusted: a GPU number ~0.26
better than CPU 4.140 is parity, not a win). Kill on char-LM if
worse than plain DeltaNet 3.938. Caveat that decides how to read
1b: at seq 128 with C=32 there are only **4 anchors**, so expect a
small effect; the decisive char-LM read is at seq 512 (16 anchors)
on the scale leg (Candidate 3).

**Diagnostics (report either way):** anchor routing entropy (is it
routing or uniform?), null-route rate (is the historical branch
used at all?), anchor count. If routing entropy is near-maximum
(uniform) the routing did not learn in 1500 steps — report that as
the mechanism failing to train, not the idea failing.

**Compute assessment for 2.0.** At 1.2M this cannot reach 2.0 —
mechanism swaps move ~0.05–0.3 ppl at matched scale. Its value is
as a mechanism win that rides on top of scale. Unproven on WT2 ppl
at any scale; the paper reports no ppl. The honest hope is that it
lifts the slope of Candidate 3, not that it bends the 1.2M number
to 2.0.

**Leak discipline.** Anchors are checkpoints of *past state only*;
the routing query at position t sees only anchors with boundary
≤ t; null route included. The DeltaNet path is causal by
construction. Before any ppl is believed, run the causality
self-test: perturb future tokens and require outputs before the
perturbation to be bit-identical (extend `leak-check.py` or an
equivalent future-token invariance test to the anchor read path).
No anchor may include state updated on future tokens.

## 3. Candidate 2 — Griffin-style hybrid backbone (the premise test)

**The mechanism (in plain words).** Interleave 1 full causal
self-attention layer per 2–3 recurrent (stack + TTT / DeltaNet)
layers in comp101. Full attention over the whole 128-char window —
at seq 128 the "local window" IS the context — so this is just
attention where it matters. It is the only exact-retrieval path in
the survey: attention gives exact token retrieval inside the
window, which directly attacks the Jelassi bound instead of
re-budgeting inside it. Source: De et al., "Griffin: Mixing Gated
Linear Recurrences with Local Attention for Efficient Language
Models", arXiv:2402.19427 (Hawk is the pure recurrence, strictly
weaker than a delta rule; Griffin is the hybrid that matters).
Hawk-3B beats Mamba-3B downstream on half the tokens; Griffin-7B/
14B match Llama-2 on ~7× fewer tokens. All ≥2B / trillions of
tokens, author-reported.

**Why this is the premise test, stated bluntly.** It concedes the
pure-recurrence premise — and that is the point. comp101 already
has TwoHop attention; this is *full* self-attention, a different
read (exact token-level retrieval over all positions, not 2-hop).
If a hybrid with full attention does not beat comp101, no
recurrence tweak will — the program pivots to scale alone. If it
does beat it, the lesson is that exact retrieval was the missing
capability all along, and the recurrence layers are the tax, not
the engine.

**Build.** Hours: standard causal self-attention blocks interleaved
with the existing recurrent blocks. No new kernels.

**Proof test — char-LM.** d=128, 1500 steps, WT2, seed 0, same
recipe as the DeltaNet leg (lr 5e-3, warmup 100, causal, TF32 off),
param-matched as close as possible — attention adds QKV/O
projections, so report the param count, do not hide it. Bars:
**beat 3.828 to survive**; beating the plain transformer 8.847 is
a sanity check, not a bar. **Stack ablation must still matter:**
report stack ablation + pop rate + action entropy. If the ablation
gap collapses (killing the stack barely moves ppl), the recurrence
is dead weight and the model is a transformer in a costume — kill
it on those grounds even if ppl is good, because it answers the
premise question in the negative for recurrence. Kill if ≤3.828.

**Proof test — recall (build check, not a bar).** MQAR / switch at
d=64, 2000 steps. Attention should trivially clear the recall bars
(the transformer gets 48.6% on switch). If it does not, the build
is broken, not the idea — fix the build, do not report the number.

**Compute assessment for 2.0.** Same as Candidate 1: cannot reach
2.0 at 1.2M. Its value is diagnostic. It also sets the ceiling
question: a 1.2M pure-transformer baseline is already known
(8.847), so the hybrid's number tells us what recurrence is
actually contributing at this scale.

**Leak discipline.** Full attention must be causally masked
(standard). Read-before-update on the TTT/DeltaNet layers stays.
`leak-check.py` Stage 1 gate applies to the whole model.

## 4. Candidate 3 — WT-103 scale ladder (the route to 2.0)

This is the only leg with published evidence of reaching 1.00 bpc
— at 200–300M, not 20–100M. The ladder measures the family's own
slope instead of extrapolating enwik8, and every rung is a
measurement first and a pass/fail second.

**Rung 0 — pipeline (unblocks everything).** Candidate 91:
transformer WT-103 d=128/1500 baseline. Designed Nov 20, **NOT
RUN**. Infrastructure exists (data staged at
`data/wikitext103-raw-v1/`, loader built, vocab 5008, chunked
encoder). Sanity bar: val ppl < 15 (WT2's transformer was 8.85 on
the same kind of text; ≥15 means the corpus/loader is suspect).
Then candidate 92 (TRM+TTT WT-103) and 93 (comp101 WT-103) at
d=128/1500 — the same-model comparisons that make the ladder
meaningful. ~1h on T4 each including queue. **No mechanism claim
on WT-103 means anything until rung 0 lands.**

**Rung 1 — the decisive measurement.** comp101 at d=512 (~20M
params), WT-103, seq 512, 12k steps (Chinchilla-optimal for 20M:
400M chars), batch 64, causal flags, TF32 off. LR: re-probe first
— the d=128 LR (5e-3) is not the d=512 LR; one short LR probe
(500 steps) before the headline. Schedule: WSD trunk preferred so
longer branches are cheap (one trunk, cooldown branches per
length). Expected: **~1.10–1.20 bpc (val ppl ~2.14–2.30)**. This
rung is a measurement, not a pass/fail — it survives unless the
pipeline breaks or the number is wildly off the enwik8 curve (val
ppl >2.6 at 20M would say the family scales worse than a plain
transformer and the mechanism is a tax, not a win). Cost: ~1–2h
T4. Fits the Kaggle quota easily.

**Rung 2 — 100M.** d≈1024–1280, WT-103, seq 512. First 20k steps
(undertrained, 393 PFLOP, 5.6–11h T4 — fits the 16h quota, split
across the 12h session cap with checkpoints). Then extend to 61k
steps Chinchilla-optimal **only if rung 1's slope justifies it**
(17–34h T4 — does NOT fit Kaggle; rented A100 ~$4–7 per run,
Lambda/RunPod pricing). Expected: 20k steps ~1.05–1.15 bpc; 61k
steps ~1.03–1.08. Bar for continuing to rung 3: 100M/61k within
~0.05 bpc of 1.00 (val ppl ≤2.08) — else the crossing is beyond
300M and the campaign needs rethinking, not more money.

**Rung 3 — 200–300M (grant/AWS territory, Thomas's call).**
WT-103, seq 512, tens of thousands of steps. Single runs are
single-digit dollars rented; a sweep (sizes × seeds × ablations)
is what costs money — $100 covers ~55–77h Lambda A100. Do NOT
write a grant around a 20–100M scale-up; grants are for a 200M+
campaign or a mechanism bet that has first beaten the 100M scale
baseline.

**Leak discipline.** Same as all legs — causal flags,
read-before-update, `leak-check.py` gate, tau=0.1 eval. One
WT-103-specific trap: WT-103 and WT2 share val/test sets, so
training on WT-103 and evaluating on WT2 is the standard protocol
— but the model must NEVER train on the val/test articles (they
are disjoint files; the loader already separates them — verify at
rung 0, do not assume).

## 5. Cheap probes and add-ons (not full candidates)

- **Fixed-patch hierarchy control (MegaByte/SpaceByte-style).**
  Half–1 day. Fixed patches of 4–8 bytes, small local encoder +
  global model, no teacher, no learned router. Proof test d=128/
  1500 vs the flat baseline, matched params. **Kill rule: if it
  does not beat the flat baseline, cross the whole byte-hierarchy
  family off — including H-Net — and never port H-Net.** Ceiling
  is parity with a subword transformer, not a 2.0 path. It is a
  falsification probe, not a contender. (H-Net, arXiv:2507.07955:
  760M-class 0.743 vs 0.756 bits/byte, ~2% BPB, no evidence below
  760M/100B tokens, multi-day port, router may not learn in 1500
  steps. BLT needs a ~100M auxiliary entropy LM. SpaceByte,
  arXiv:2404.14408, roughly matches subword, does not beat it.)
- **TTT-NTP loss swap.** Hours, inside the existing TTT: swap the
  inner reconstruction loss for an NTP-aligned target (Ouyang et
  al., arXiv:2606.21803 — pretrained 0.6–8B only, RULER +2.9–4.1
  pts, code public). Test at d=128/1500 vs the plain TTT control.
  Not a new architecture; a cheap objective experiment. Kill if
  ≤ plain TTT. (In-Place TTT, Feng et al., arXiv:2604.06169, is the
  same direction — TTT reusing the MLP down-projection — and is
  also a deployment trick for big pretrained models, not a
  from-scratch mechanism.)
- **Backup — Toaster / TTT-MLP deep nonlinear memory.** Li et al.,
  arXiv:2611.23648, Nov 18 2026. Two linear memories cascaded
  around an activation, hidden targets via target propagation; beats
  KDA at 0.2–1.6B; 3:1 hybrid beats the attention baseline by 0.18
  (C4) / 0.44 (PG19) ppl. 1–2 days. Still fixed-size in bits —
  better bits, same ceiling — and inner-loop stability is a real
  debugging risk given the DeltaNet NaN history. Only after
  Candidates 1–2. Code not yet public.

## 6. Killed outright — do not build

- **Diffusion LMs (MDLM / SEDD / LLaDA / D3PM).** Trails AR by
  10–25% in ppl at matched scale even after tens of billions of
  tokens (MDLM 110M LM1B ≤27.04 at 33B tokens vs AR 22.32 exact;
  SEDD text8 1.32 bpc vs AR 1.23). Its headline metric is an ELBO
  upper bound, incomparable to exact AR ppl. Needs ~1000× our
  token budget; a 1500-step test would be uninterpretable noise.
  MDM-Prime-v2 (arXiv:2603.16077), which claimed diffusion beats
  AR compute-optimally, was **withdrawn** after the authors
  conceded its loss is not a valid ELBO.
- **H-Net port.** Scale-only play (§5); no sub-760M evidence.
- **Mamba-3** (arXiv:2603.15569). Rotation improves state tracking,
  state size unchanged — same fixed-state family, 1.5B-only numbers,
  Triton kernel to port.
- **RWKV-7** (arXiv:2503.14456). A generalized delta rule — the
  exact family already killed on our matrix.
- **Muir** (arXiv:2611.08376, Nov 5 2026). GDN-2 with a smarter gate
  budget and readout gain (−1.8–2.0% ppl vs GDN-2). Our own kill
  ("gates bought nothing") applies verbatim. JAX appendix code only.
- **Titans / ATLAS full ports.** Real nonlinear memory, but still
  fixed-size, no public code, days of work for a half-escape.
- **Select-TTT** (arXiv:2610.36794). Query-gated write strength
  with no query in WT2 pretraining — the signal does not exist.
- **E²-TTT** (arXiv:2608.21308). Exact chunkwise kernel for
  per-token dynamics — a fidelity fix; at seq 128 our dynamics are
  already exact.
- **BPE/subword.** Changes the metric (~1% bpc), breaks the
  char-boundary memory tasks.
- **FineWeb-Edu for WT2 ppl.** Downstream gains do not transfer
  across the distribution shift to Wikipedia val ppl.
- **Distillation as a plan.** Marathe et al., arXiv:2609.12303: a
  byte student distilled from a token teacher beats token students
  late with 1/6th the data; teacher ceiling ~0.95 bpc-equivalent
  is barely below target. A gamble, not a plan — though the teacher
  (GPT-2-124M) is public on Hugging Face, so it is feasible if
  Thomas ever wants the gamble.

## 7. Recommendation — what to prove first

**Prove Candidate 3 rung 0 + rung 1 first (the 20M WT-103
measurement), and build Candidate 1 (MARCH) in parallel.**

Reasons, in order:

1. Rung 1 is the cheapest decisive measurement in the whole brief
   (~1–2h T4, fits Kaggle easily). It measures the family's own
   slope instead of extrapolating enwik8, and no mechanism ranking
   at 1.2M is trustworthy for the scale decision — rankings at
   1500 steps may not transfer to 12k steps at 20M.
2. Rung 0 unblocks every WT-103 claim. Candidate 91 has been
   designed since Nov 20 and never run; until it lands, no
   WT-103 number means anything.
3. MARCH's build (hours–day) and recall test (d=64, ~10 min) are
   independent of the scale leg, so they run in parallel without
   competing for the same decision. If MARCH clears the recall bars
   it becomes the mechanism that rides on rung 2; if it fails, the
   fixed-state story is closed and the program is scale-only.
4. Candidate 2 (Griffin) follows at d=128: it is the premise test,
   and its answer (does attention earn its keep?) is most useful
   once rung 1 has set the scale context.

Sequence: rung 0 (~1 day, mostly queue) → rung 1 (~1–2h compute)
+ MARCH build/recall in parallel → Griffin at d=128 → re-test the
surviving mechanism at 20M scale → Thomas decides rung 2 (100M)
on the slope, and rung 3 (200–300M) on rung 2.

**What Thomas picks:** rung 1 scale, MARCH, Griffin, or a different
order. Nothing launches until he picks.

## 8. Measurement and leak discipline (all proof tests)

- Report causal val ppl at matched d/steps/seed **and** bpc
  (bpc = log2 ppl) — always both, never ppl alone.
- Gains <~0.02 bpc are inside eval noise (10 val batches) —
  multi-seed before believing small wins.
- Always report stack ablation + pop rate + action entropy (an idea
  that improves ppl while shrinking the ablation gap replaced the
  stack, it did not improve it); lattice tap ablations for
  101-derived models (the TTT tap currently contributes ~0).
- One mechanism per run or attribution is impossible.
- Keep leaky numbers dead (causal flags on, tau=0.1 eval). The
  d=192 1.810 must never be cited as a causal result. No causal
  number under 2.001 exists anywhere in this run.
- Every new layer with a window / cache / read-after-update must
  pass a causality self-test (future-token invariance) before its
  ppl is believed — the SR-TTT retraction (arXiv:2603.06642, v2 Jul
  2026: +23% NIAH was an off-by-one leak + non-causal cache,
  corrected advantage zero) is the warning. `leak-check.py` is the
  Stage 1 gate in the pipeline; extend it to any new read path.
- Scale transfer is the main risk everywhere: all cited numbers are
  150M–1.5B / 15–100B tokens / ≥2K context except where stated;
  effects can invert at 1.2M/1500 steps.

## 9. Sources

- MARCH: Zhang et al., arXiv:2608.12435 (verified: abstract and
  mechanism match; commonsense 41.5 vs 40.1 GDN confirmed).
- Griffin/Hawk: De et al., arXiv:2402.19427.
- H-Net: Hwang, Wang & Gu, arXiv:2507.07955.
- BLT: arXiv:2412.09871. SpaceByte: Slagle, arXiv:2404.14408.
  MegaByte: Yu et al., arXiv:2305.07185. MambaByte: Wang et al.,
  arXiv:2401.13660.
- MDLM: Sahoo et al., arXiv:2406.07524. SEDD: Lou, Meng & Ermon,
  arXiv:2310.16834. LLaDA: Nie et al., arXiv:2502.09992. D3PM:
  Austin et al., arXiv:2107.03006. DUEL: arXiv:2603.01367. TUBE:
  arXiv:2605.24292. MDM-Prime-v2: arXiv:2603.16077 (withdrawn).
- Mamba-3: Lahoti et al., arXiv:2603.15569. RWKV-7: Peng et al.,
  arXiv:2503.14456. Muir: Gangavarapu, Tabak & Schaefer,
  arXiv:2611.08376. Titans: Behrouz et al., arXiv:2501.00663.
  ATLAS: Behrouz et al., arXiv:2505.23735. Toaster: Li et al.,
  arXiv:2611.23648.
- TTT-NTP: Ouyang et al., arXiv:2606.21803. In-Place TTT: Feng et
  al., arXiv:2604.06169. Select-TTT: Wu et al., arXiv:2610.36794.
  E²-TTT: Zhong et al., arXiv:2608.21308.
- Al-Rfou et al., arXiv:1808.04444. Dai et al. (Transformer-XL),
  arXiv:1901.02860. Krause et al. (dynamic eval),
  arXiv:1904.08378. Focus: Lutati et al., arXiv:2305.14952.
  GPT-2: Radford et al. 2019. Merity et al. (WikiText),
  arXiv:1609.07843. Muennighoff et al., arXiv:2305.16264.
  Hoffmann et al. (Chinchilla), arXiv:2203.15556. Jelassi et al.,
  arXiv:2402.01032. Marathe et al., arXiv:2609.12303. SR-TTT
  retraction: arXiv:2603.06642 v2.
- Local prior art: `results/goated-research-2026-11-21.md`,
  `research/memory-mechanisms-beyond-ttt-2026-11-21.md`,
  `research/training-recipes-scaling-tokenization-2026-11-21.md`,
  `candidates/26-gated-deltanet-2.md` (Matrix 13 kill),
  `candidates/91-wt103-pipeline-transformer-baseline.md` (not run),
  `candidates/16-product-key-memory-layers.md` (killed),
  `candidates/28-mixture-of-recursions.md` (killed),
  `results/fresh-start-deltanet-brief-2026-11-23.md`.
