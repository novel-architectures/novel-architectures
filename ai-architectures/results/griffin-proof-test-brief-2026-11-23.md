# Griffin-style hybrid backbone — proof-test brief

Date: Nov 23, 2026 ~23:35 EST. Owner: Cosmo. Status: BUILDING.
Thomas's call Nov 23 ~23:27 EST: work on something doable now while
the rung-1 headline is quota-blocked until the Nov 28 refresh.
Griffin is blank-slate Candidate 2 (results/blank-slate-design-
2026-11-23.md section 3). The scale ladder (Candidate 3) and the
MARCH char-LM leg are the other live legs; this one runs in parallel
on the second Kaggle slot.

## What it is

Interleave 1 full causal self-attention layer per 2–3 recurrent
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
14B match Llama-2 on ~7x fewer tokens. All >=2B / trillions of
tokens, author-reported.

## Why this is the premise test, stated bluntly

It concedes the pure-recurrence premise — and that is the point.
comp101 already has TwoHop attention; this is *full* self-attention,
a different read (exact token-level retrieval over all positions,
not 2-hop). If a hybrid with full attention does not beat comp101,
no recurrence tweak will — the program pivots to scale alone. If it
does beat it, the lesson is that exact retrieval was the missing
capability all along, and the recurrence layers are the tax, not
the engine.

## Design decisions (v1, labelled)

- One `Block(d, CausalAttention(d))` at the end of the recall
  column, after the TTT block: TwoHop, TwoHop, DeltaNet, Attention
  — the Griffin 3:1 rhythm. `CausalAttention` is the proven
  transformer mixer (nn.MultiheadAttention, upper-triangular mask);
  no new attention code was written.
- The stack column is untouched (2 SCM layers), so the stack
  ablation stays interpretable: ablating the stack still removes
  only the SCM contribution.
- Lattice wrap when `--lattice`: the Griffin block is a
  LatticeBlock like the other recall-column blocks (its own lattice
  conditions the attention query + block MLP); 6 lattice blocks
  total (was 5).
- Base is comp101-with-DeltaNet (same base as the DeltaNet/GDN-2/
  MARCH proofs): stack + lattice MLP tap + causal memory, DeltaNet
  TTT layer, lr 5e-3 + warmup 100, d=128, WT2, 1500 steps.
- Flag `--griffin` (comp85.py + train_comp85_charlm.py +
  leak-check.py), default off = bit-identical default build
  (verified: default comp101 1,196,074 params, unchanged).
  Own checkpoint namespace `-griffin`, own result suffix.
- Attribution controls: `set_griffin_ablate()` bypasses the
  attention block (recall column == comp101-DeltaNet verbatim,
  same trained weights) — the trainer reports
  `ablation_griffin_val_perplexity` on every Griffin run. If the
  Griffin ablation barely moves ppl, the attention earned nothing.
- Param count: Griffin comp101 1,425,451 (+231,168 vs DeltaNet
  1,194,283 — the attention Block + its lattice). Param-matched as
  close as possible; the addition is reported, not hidden.

## Recall build check — not run as a separate training leg

The brief (section 3) asks for MQAR/switch at d=64, 2000 steps as
a build check (attention should trivially clear the bars; the
transformer gets 48.6% on switch). It is NOT run here, for three
stated reasons: (1) local training is banned by the pipeline
discipline; (2) the attention mechanism is already proven in this
harness (transformer baseline: switch 48.6%); (3) the build is
covered instead by the leak-check gate (causality of the new read
path), the 30-step smoke (finite), and the Griffin-ablation
comparison (the layer is live: ablated logits differ by 0.69 max).
If the headline's Griffin ablation shows the attention did
nothing, that is reported as the build failing to earn its keep.

## Recipe (proof test)

- Model: comp101 + DeltaNet + Griffin attention, `--lattice`,
  `--causal-ttt` (no-op on the DeltaNet path — causal by
  construction), `--ttt-deltanet`, `--griffin`
- d=128, 1500 steps, WT2, seed 0, batch 64, AdamW lr 5e-3,
  warmup 100, TF32 off
- Kernel: `kaggle/kernel-comp101-wt2-d128-causal-griffin`
  (slug `charlesblob/arch-comp101-wt2-d128-causal-griffin`)
- Result: `results/torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-griffin.json`

## Bar

- Thomas's bar: val **~2.0** — that's what counts as good.
  Near-term target: **below 3.0**.
- Minimum to scale: beat **3.828** (best clean d=128).
- Kill outright: worse than the DeltaNet proof test **3.938** —
  the attention hurt even the soft-statistics pole.
- Stack ablation must still matter: report stack ablation + pop
  rate + action entropy. If the ablation gap collapses (killing
  the stack barely moves ppl), the recurrence is dead weight and
  the model is a transformer in a costume — kill it on those
  grounds even if ppl is good, because it answers the premise
  question in the negative for recurrence.
- Reference: CPU 101-causal s1500 val 4.140. GPU-vs-CPU gap ~0.26
  ppl at d=128, so a GPU number ~0.26 better than 4.140 is parity,
  not a win.

## Gates (pipeline, in order)

- (a) Leak check: **PASS** — `leak-check.py --lattice
  --causal-ttt --ttt-deltanet --griffin --d 128`, worst diff
  0.000e+00 (both cuts). The full-attention read path is causally
  masked; future tokens do not move past logits.
- (b) Construction: default comp101 bit-identical (1,196,074
  params); DeltaNet comp101 1,194,283; Griffin comp101 1,425,451
  (+231,168); 6 lattice blocks; Griffin-ablated logits differ
  from unablated by 0.693 max — the layer is live.
- (c) Local 30-step smoke: **FINITE** (483.6s) — train loss 4.563
  (step 0: 7.581, falling), val 13.757, test 14.034, acc 0.288
  (DeltaNet smoke for comparison: train 4.662, val 14.442, test
  14.741, acc 0.287 — slightly better, early read only, don't
  over-read). Params 1,425,451 as expected. Griffin ablation
  14.087 (vs 13.757 — bypassing attention costs +0.33 ppl at 30
  steps, the layer is doing something); stack ablation 14.380
  (stack alive). Lattice diag finite (6 gate means 0.51–0.63).
  Result filed:
  `results/torch-comp101-charlm-d128-s30-wt2-causal-warmup100-griffin.json`.
- (d) Time guard: eta 6,000s (2x the DeltaNet headline's 2,983s;
  the attention block is a small fraction of step cost — the
  DeltaNet Python loop dominates). Quota at queue time: 8.08h GPU
  left, refresh Nov 28 00:00 UTC; MARCH char-LM (eta 12,000s)
  spends first on the other slot. After MARCH, remaining minus
  the 2h reserve still clears 6,000s even if MARCH runs long.
  Kernel re-guards from its own measured GPU smoke.
- (e) Queue: **QUEUED** — `queue-push.sh --eta-seconds 6000`, entry
  in `logs/pending-pushes.txt`, no gates (smoke is the gate, filed
  before queueing). Dataset re-versioned with the Griffin code
  (comp85.py + train_comp85_charlm.py synced, version created,
  status READY confirmed before queueing). Tick pushes when a slot
  is free; MARCH char-LM went COMPLETE during queueing, so slot 1
  is free and Griffin should push on the next tick. Quota at queue
  time: 8.00h GPU left, refresh Nov 28 00:00 UTC — 6,000s eta fits
  the 2h-reserve guard with room to spare.
- 1B pool authorized ~00:21 EST Nov 23 — SLOW DOWN lifted for
  this leg.

## What happens next

Tick pushes the kernel when a slot is free (~1h on T4). On
COMPLETE: selective pull, file the JSON, verdict in the fixed
template vs the 3.828 bar and the 3.938 DeltaNet number, plus the
stack-ablation gap and the Griffin-ablation gap. A pass (beats
3.828 with the stack ablation still alive) makes Griffin the
mechanism that rides on the scale leg; a fail closes the premise
question and the program is scale-only. Do NOT start rung 2, the
headline chunks, or any other leg.
