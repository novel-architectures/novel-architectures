# How to make this model goated — research synthesis, 2026-11-21

Research-only. No runs launched. Three parallel research agents + my own
searches (web, arXiv, OpenAlex, HF). Full agent reports:
- `~/workspace/research/memory-mechanisms-beyond-ttt-2026-11-21.md`
- `~/workspace/stack-recursion-research-2026-11-21.md`
- `~/workspace/novel-ai-architecture/research/training-recipes-scaling-tokenization-2026-11-21.md`

## Where we actually stand (verified numbers)

- Causal: 85 val **4.657**, 101 (lattice) val **4.140**, plain transformer **8.847**.
  WikiText-2 char-level, d=128, ~1.2M params, 1500 steps, batch 64, seq 128.
  Target: beat **2.001** causally (hard), **1.201** (stretch).
- In bits-per-char: 101 = 2.05 bpc; the 2.001 target = 1.00 bpc. The gap is
  **1.05 bpc** — and the whole architecture programme so far bought 1.10 bpc
  (transformer 3.145 → 101 2.050). Halving again is the hard part. Blunt
  assessment from the training research: a realistic ceiling at current
  scale with recipe fixes + longer training is ~3.0–3.5 ppl. Reaching 2.001
  plausibly needs a scale jump (~20–100M params, WikiText-103, seq 512,
  tens of thousands of steps). History backs that: 1.0 bpc on char-Wikipedia
  took 41M params → 1.18 bpc, 235M → 1.13 (Al-Rfou et al. 2019),
  Transformer-XL 24-layer → 0.99 on enwik8; GPT-2 1.5B is ~0.82
  bpc-equivalent on WT2.
- The runs are undertrained: 1500 steps × 8192 chars/step = 12.3M chars =
  **1.13 WT2 epochs, 10.2 tokens/param**. Per Muennighoff et al. 2023 up to
  ~4 epochs of repeats are nearly free. The 3000-step causal 101 now
  running is the first causal read on longer training.

## Corrections to things the team believed (all verified in code/JSONs)

1. **The d=192 val 1.810 is LEAKY.** `torch-comp85-charlm-d192-wt2.json`
   has no `causal_ttt` field (pre-fix run). Scale has NOT beaten 2.001
   causally yet — no causal number under 2.001 exists. Same for probe B
   (1.896) and TRM+TTT 2.86. The scale direction is real, the numbers are
   not causal evidence.
2. **The stack is SOFT, not hard.** `SCMLayer` uses softmax actions and
   convex blends of shifted stacks, tau anneals 1.0→0.1. A hard argmax mode
   exists (candidate 79) but has no straight-through estimator, so the
   controller would learn only via aux CE, which doesn't exist for LM.
   The preprint's "hard, discrete stack" wording must change.
3. **The stack barely pops and saturates.** Causal 85: layer0 push 53.1%,
   **pop 0.05%**, noop 46.9%, mean depth 67.9; layer1 pop 0.21%. The
   stored tensor caps at 32 slots (`max_depth=32`) while the depth
   counter is unbounded — after ~60 pushes it holds only the last ~32
   pushes. It is a push-only recent-item buffer, not a LIFO stack.
   Nothing is ever retrieved from depth.
4. **The lattice win rides the MLP tap, not the TTT-query tap.**
   101-causal lattice ablations (same weights): TTT tap zeroed → 4.141
   (vs 4.140 full — contributes ~nothing); MLP tap zeroed → 22.52;
   ctrl tap zeroed → 4.995; all zeroed → 26.90. The +11% over 85 is
   carried by the lattice's MLP tap, not the query conditioning the
   design intended. Recheck attribution before building more
   TTT–lattice interaction.
5. **Live Muon trap in the CLI.** `run_charlm85()` defaults `muon_lr=0.02`,
   but argparse `--muon-lr` still defaults to **5.8e-4** — the value
   proven Nov 21 to freeze the trunk (30-step val ppl 453). Any CLI Muon
   run without explicit `--muon-lr 0.02 --muon-mech-lr 0.02` silently
   runs the frozen recipe. Our Muon class also has no weight decay
   (Liu et al. call that a crucial scaling ingredient) and `--resume`
   refuses Muon.
6. **Recipe basics are missing.** No warmup at all. No custom init —
   embeddings are PyTorch-default N(0,1) (norm ~11 vs GPT-2's 0.02,
   ~50× off-spec). Head untied (~147k params, 12% of the model).
   Zero dropout/regularisation. AdamW β2=0.999, wd 0.01, LR 2e-3 —
   unswept.

## Ranked ideas (impact per effort, blunt)

### Tier S — do first

**S1. Recipe basics + LR sweep + Muon done right.** LR is unswept; no
warmup; init 50× off-spec; head untied; Muon CLI trap live. Fix the
`--muon-lr` default first (one line, live bug), then sweep LR (1–4e-3),
add warmup, β2=0.95, init 0.02, tie the head (new candidate — breaks
seed-draw parity with 81 if done in place). Evidence: Liu et al. 2025
(arXiv:2502.16982) — Muon ~2× compute efficiency at scale with WD;
BabyLM 2025 — Muon 11.21→7.95 ppl (single fixed LR flatters it);
Kar Sep 2026 (arXiv:2609.37535) — Adam systematically underestimates
rare tokens, Muon doesn't; our 1153-char vocab with 105 valid-only chars
is exactly that regime. Counter-evidence: "When Does Muon Actually Win?"
(OPT 2026, arXiv:2610.21555) — Muon wins equal-data at 17–34M but
AdamW wins on wall-clock for language (reference Muon call 56–70% of
training time). Impact: plausibly the largest cheap gain; LR alone is
usually worth several %. Effort: hours (sweep) to 1 day (Muon WD +
resume). Files: `train_comp85_charlm.py`, `comp68.py` (init/tying).
Risk: init/tying changes break seed parity — new candidate, not in place.

**S2. Causal scale re-baseline: d=192/256, 3000–6000 steps, causal 101.**
Zero code, GPU hours. The leaky d=192 number (1.810) suggests big
headroom but proves nothing causally; the first causal scale read is
the 3000-step 101 now running. Every architecture idea must be re-tested
at d192/3000 — rankings at d128/1500 may not transfer. Impact: −50%+
vs d128/1500 if the leaky scale trend holds causally (it did not hold
for the leak, so verify, don't assume). Files: none (flags only).
Risk: none architecturally — but keep param-matched controls so a scale
win isn't misattributed to architecture.

**S3. Fix the stack pathology, then sweep depth/width.** Diagnose pop≈0
on train; raise `max_depth` 32→128 (= seq len, nothing falls off) and
`push_dim` 16→32, one at a time; if pop stays ~0, add a pop incentive
(aux loss / bias init). Evidence: no paper ablates max_depth on natural
LM (unclaimed territory); StackTrans (Zhang et al. 2025,
arXiv:2507.15343) uses depth = seq len, uncapped. Our stack ablation
(85 causal: 4.66→25.08 killed) says the mechanism is load-bearing, so a
stack that actually works as LIFO has headroom. Impact: honest range
0 to −15% — could be nothing if the push-buffer is what helps.
Effort: hours, `scm.py` + `comp68.py`/`comp85.py` (args already exist).
Risk: forcing unwanted pops can hurt; measure pop rate + action entropy
on every run.

### Tier A

**A1. StackTrans-style global read + multi-head stack.** Replace the
top-only read with a learned query-over-stack attention; split the stack
into 2–4 heads. Evidence: StackTrans (arXiv:2507.15343, NeurIPS 2025) —
360M beats 2–3× larger models; the paper says top-only reading "may
cause unstable training"; our controller entropy (0.49/0.41 nats) shows
hedging. Also mitigates the S3 saturation. Impact: plausible −5–15%,
possibly ~0. Effort: ½–1 day, `scm.py` read path only. Risk: a second
retrieval path may duplicate the TwoHop column; watch the stack ablation.

**A2. Swap TTT → DeltaLayer (Gated DeltaNet, already built).**
The delta rule *is* one GD step on the same reconstruction loss our TTT
uses (Sun et al. call DeltaNet "TTT-Linear", arXiv:2407.04620). The
difference is granularity/gating: TTT = 1 step per 16-token chunk, global
LR; delta = 1 step per token, learned per-token β_t + decay α_t. At
128 chars, chunk-averaging plausibly washes out rare chars. Evidence:
Gated DeltaNet (Yang, Kautz, Hatamizadeh, ICLR 2025, arXiv:2412.06464) —
1.3B Wiki ppl 16.42 vs Mamba-2 16.56, DeltaNet 17.71. Our `DeltaLayer`
already *is* GDN. Impact: unknown at 1M scale, could be ±. Effort:
hours, no new code (`comp85.py` hard-codes `TTTFastWeightLayer` — swap
the one line). Risk: per-token layers are 128-step Python loops vs
TTT's 8 chunk steps — watch wall-time against the 12h Kaggle cap.

**A3. Per-token learned inner LR + momentum in TTT.** The most standard
ingredient we lack (Titans θ_t, GDN β_t); ours is one global scalar.
Impact: plausible −3–10%. Effort: hours, `models.py`
`TTTFastWeightLayer`. Risk: low.

**A4. Multi-step inner loop + chunk sweep + adaptive steps by surprise.**
More inner steps per chunk (k=2,3 — nobody in the literature does >1;
a vendor blog claims ~15% at 4 steps, weak evidence), chunk sweep
4/8/32 (TTT's own ablation supports finer chunks: 2048→16 gave
14.05→12.35 ppl at 125M), and adaptive steps (AdaPonderLM
arXiv:2603.01914 / PonderLM-3: 3 steps on surprising chunks, 1 on easy
ones — the cleanest test-time-compute idea for this slot). Impact:
plausible −5–15% combined. Effort: hours–1 day. Risk: low, but add one
mechanism per run or attribution is impossible — TTT already stacks
three smoothers (fast W + 0.9/0.1 slow + 0.5 re-anchor).

**A5. LM-aligned TTT objective (In-Place TTT / TTT-NTP).** Replace the
reconstruction loss with a next-token-aligned target. Evidence: In-Place
TTT (Feng et al., arXiv:2604.06169, ICLR 2026 Oral) — Qwen3-4B RULER
64K 74.3→78.7%; TTT-NTP (Ouyang et al., arXiv:2606.21803) — +3–4
points on RULER, +5.6 on LongBench-v2. This is the only objective-level
change in the report. Impact: unknown at 1M/from-scratch, plausible
−5–15%. Effort: 1–2 days, `models.py`. Risk: both papers are
pretrained-LLM settings; transfer to from-scratch 1M is unproven.

**A6. Gated DeltaNet-2: decoupled erase/write.** Decouples tied scalar β
into a channel-wise erase gate (key axis) + write gate (value axis).
Evidence: Hatamizadeh et al., May 2026, arXiv:2605.22791, NeurIPS 2026
— 1.3B Wiki ppl 15.90, best vs Mamba-2/GDN/KDA/Mamba-3; the erase gate
carries ~90% of the gain over KDA. Follow-on Muir (Nov 15, 2026) adds
another 1.8–2.0% over GDN-2 at 166M–1.34B. Impact: the biggest
principled single-layer upside in the report. Effort: ~1 day, new layer
in `models.py`. Risk: the 1.3B/100B-token numbers may shrink or invert
at 1.2M/1500 steps.

**A7. Finish the lattice (input injection, feedback, Jacobi).**
101 implements only the base lattice. Evidence: Latent Lattice LMs
(Duggal et al., arXiv:2611.21608, Nov 16 2026) — 406M/20B tokens,
15.41→14.40 ppl (−6.5%); +hyper-connections → 13.61. Add-ons in order:
input injection (token embedding into every layer's update), top-to-
bottom feedback, Jacobi sweeps (middle layers 3×/token). Impact:
plausible extra −3–8%. Effort: hours (injection) to 1 day (Jacobi).
Risk: paper has no public code; 400M-scale numbers may not transfer;
and the tap attribution (correction 4 above) says the MLP tap, not the
TTT tap, carries the win — build on the MLP side first.

**A8. Looped/recursive backbone, 2026-style (STRM / RecursiveGPT / URM).**
Share one block across depth R=8–16× with per-iteration norms, or
STRM's single-state EMA with jittered rates + slow-channel readout.
Evidence: RecursiveGPT (Gülbahar et al., arXiv:2608.26973, Aug 2026) —
124M recursive beats 1.22B standard on BLiMP (80.06 vs 79.71) at 100M
words, wins outright at 10M words; R peaks at 16. STRM (Glass et al.,
arXiv:2611.23677, Nov 18 2026) — +3.8 Sudoku-Extreme, +8.4 PPBench,
+5.4 ARC-AGI-1 over TRM, matched params/compute. URM (Gao et al.,
arXiv:2512.14693) — 53.8% ARC-AGI-1 vs TRM 40%. The factorised-
embedding half is independently useful: embedding+head are ~295k/1.02M
params (29%) at d=128. Impact: unknown for ppl — research bet; all
evidence is puzzles/BLiMP, not LM perplexity. Effort: 1–3 days.
Risk: recurrence optimisation is fragile; "What Limits Recursive
Reasoning Models" (arXiv:2609.39967, 2026) finds optimisation explains
most HRM/TRM/URM variance and explicit hierarchy isn't needed — budget
half the time for optimisation debugging, read that paper first.

### Tier B — one run each, low expectations

**B1. Swap TTT → OmegaV2Layer (already built).** ATLAS (Behrouz et
al., arXiv:2505.23735) — Omega rule (sliding-window update) + polynomial
feature maps + Muon; 760M WikiText 18.92 vs Transformer++ 25.21. Our
code's own comment says NS residual ~5.2, so Muon is decorative at this
scale; the swap tests the maps/window, not Muon. Effort: hours.
**B2. SWA + Gated DeltaNet hybrid.** Short sliding window (32–64) for
local structure + gated-delta long memory (GDN-H1 recipe: 15.91 vs
16.42 pure at 1.3B). At T=128 a window of 64 covers half the context,
so marginal value is small — mainly A2's companion. Effort: 1 day.
**B3. Hyper-connections (n=2–4 streams).** Parallel residual streams,
learned read/write mixes (Zhu et al. 2024 — 1.3B, n=4 → −0.6 ppl at
equal params; Hyperloop arXiv:2604.21254, 2026 — 135.7M ppl 14.40 vs
238M vanilla 14.65). Caveat: a 2026 DeepSeek-V4-Flash audit found late
mixers near-identity (+1.9% if removed) vs early mixers (+41%) — much
of the benefit is early-layer routing, which our lattice may already
provide. Effort: ½ day. Test without lattice first or attribution is
muddy.
**B4. Fine-grained MoE on the MLP (only at d≥256).** 32–64 micro-
experts + 1 shared, top-6 routing (DeepSeekMoE arXiv:2401.06066;
MoE-MLA-RoPE arXiv:2508.01261 — 17–202M, −6.9% val loss). But all
evidence is ≥17M params with far more tokens; at 1.2M/12M chars each
micro-expert starves and the router likely collapses. Effort: 1 day.
Gate on S2 first.
**B5. Curriculum as warmup.** Zhang et al. 2025 (arXiv:2506.11300) —
18–45% fewer steps to baseline, up to +3.5% as warmup; but Luo et al.
ICLR 2026 shows curriculum's advantage mostly vanishes under LR decay
— it needs WSD/moderate decay to work. One cheap warmup-then-random
experiment after the optimiser/schedule work.
**B6. Context 128→512.** Only lever with a directly measured number:
−0.07 bpc (Al-Rfou Table 2). Cheap to test, small gain.
**B7. WSD / constant+cooldown schedule.** Hu 2024 (MiniCPM); Hägele
2024 (arXiv:2405.18392) — ~parity vs tuned cosine at fixed length, but
one trunk serves every length (kills the re-run-per-length tax) plus
free SWA gains. Warning: stable-phase loss looks worse mid-run by
design. Effort: hours. Best paired with B5.

### Tier C — dead ends (one line each)

- **BPE/subword tokenization: NOT a lever.** It changes the metric,
  not the model — ~1% in bpc (Significance-Gain BPE, arXiv:2603.19261,
  2026: −12% token-ppl but only −0.9–1.0% bpc on WT-103). It would
  also break MQAR/reverse-copy/parity, which are char-boundary tasks.
  Stay char-level; report bpc alongside ppl.
- **Data quality filtering (FineWeb-Edu style):** gains are downstream
  benchmarks, not WT2 ppl (distribution shift). Won't help.
- **Distillation from a GPT-2-124M teacher:** only idea with a teacher
  ceiling (~0.95 bpc-equivalent) barely below target (Marathe et al.
  Sep 2026, arXiv:2609.12303 — byte students beat token students late,
  with 1/6th the data). A gamble, not a plan.
- **HGRN2:** worse LM ppl than GDN at 1.3B (17.69 vs 12.17 LMB).
- **Infini-attention:** we already have both halves (TTT + TwoHop);
  reproductions struggled.
- **Mamba-2 as a replacement:** strictly weaker than GDN (no delta
  correction); control only.
- **Mamba-3 / RWKV-7 full ports:** days–weeks; the stack already does
  state tracking. RWKV-7 (arXiv:2503.14456) independently confirms the
  GDN-2 direction — cite it, don't port it.
- **MIRAS:** a framework/menu, not a build (arXiv:2504.13173).
- **TTCD (arXiv:2608.01672):** long-window teacher supervises fast
  weights — needs a teacher, low priority.
- **Dynamic eval on slow weights:** Saka 2026 (arXiv:2610.33025) —
  Gated-DeltaNet hybrids gain <1% (already adapting), costs 36–38
  GSM8K points.
- **Mixture-of-Depths** (arXiv:2404.02258): isoFLOP ppl parity, ~50%
  faster sampling — speed, not quality; top-k router is non-causal at
  inference.
- **Multi-stack / 2-stack PDA:** Turing-complete in theory, zero
  published natural-LM gains; we can't use one stack's pop yet.
- **Truly hard stack via STE/argmax:** no straight-through gradient;
  controller learns only from aux CE, nonexistent for text.
- **In-Place TTT as a drop-in:** needs a *pretrained* model; we train
  from scratch.
- **PEER / million experts:** no small-scale LM evidence, router dwarfs
  our model.
- **Surprise gating, naive version:** SR-TTT v2 was RETRACTED
  (arXiv:2603.06642, Jul 2026) — v1's +23% NIAH was an off-by-one leak
  + non-causal cache; corrected advantage is zero, and surprisal gating
  is position-biased (early needles stored 0–1%). Any surprise gate
  needs a causality self-test. (Our `SurpriseDeltaLayer` is already
  built — test it, don't trust it.)
- **MLA+RoPE / GQA:** efficiency, not ppl (Mehta et al.
  arXiv:2506.09342 — 30M, MLA+RoPE r=d/2 → −45% KV cache, +0.3% val
  loss). Only if KV/inference becomes the constraint.

## Nov 2026 papers most directly relevant

- **arXiv:2611.23677** — Simpler Tiny Recursive Models (Glass et al.,
  Nov 18 2026): STRM beats TRM on Sudoku/PPBench/ARC. Most actionable
  Nov paper for the TRM backbone. (A8)
- **arXiv:2611.21608** — Latent Lattice Language Models (Duggal et al.,
  Nov 16 2026): the lattice paper; 101 is the base version only. (A7)
- **arXiv:2605.22791** — Gated DeltaNet-2 (May 2026, NeurIPS 2026):
  decoupled erase/write, best recurrent LM at 1.3B. (A6)
- **arXiv:2604.06169** — In-Place Test-Time Training (Feng et al.,
  ICLR 2026 Oral): NTP-aligned TTT objective. (A5)
- **arXiv:2606.21803** — TTT-NTP (Ouyang et al.): same direction,
  +3–4 RULER points. (A5)
- **arXiv:2608.21308** — E2-TTT (Zhong et al.): closed-form chunk
  transition reproducing per-token recurrence — per-token expressivity
  at chunk cost. (A4-adjacent)
- **arXiv:2608.12435** — MARCH (Aug 2026): content-routed state
  anchors scale recurrent memory past fixed size; beats GDN variants.
  Worth a read before any memory-capacity work.
- **arXiv:2610.36794** — Select-TTT (Wu et al., Oct 27 2026):
  query-conditioned write strength, no new params. Portable lesson:
  modulate write strength — conditioning writes on lattice/stack state
  is an untested combination for us.
- **arXiv:2609.37535** — Kar (Sep 2026): Adam underestimates rare
  tokens, Muon doesn't. (S1)
- **arXiv:2609.12303** — Marathe (Sep 2026): byte-student distillation.
  (Tier C gamble)
- **arXiv:2611.02270** — Hinted Scaling Laws (van Adrichem et al.,
  Nov 1 2026): forecast large-model accuracy from hinted easy versions
  of benchmarks; useful for our near-floor probes.
- **arXiv:2609.39967** — What Limits Recursive Reasoning Models (2026):
  optimisation > architecture for recursive models. Read before A8.

## Recommended TOP 3 (in order)

1. **Recipe basics + LR sweep + Muon done right (S1).** Fix the
   `--muon-lr` default (live bug), sweep LR, add warmup, β2=0.95,
   init 0.02, tie the head. Hours of work, no new architecture, and
   every one of these is currently wrong or unswept. It is also the
   only tier-S item that is pure upside with no attribution risk.
2. **Fix the stack (S3).** `max_depth` 32→128, push_dim sweep, pop
   diagnostics on train. The stack is our novel claim and the mechanism
   is currently a push-only buffer that never pops — a stack that
   actually works as LIFO is the single most on-brand improvement
   available, and it costs hours.
3. **Swap TTT → DeltaLayer and add per-token inner LR (A2 + A3).**
   Hours, no new code for the swap, and it directly answers the
   mechanism question: is per-token gated delta better than one chunk
   gradient step? The TTT's own recon loss (5.41 / 4.10) says the
   memory barely fits its chunk — it is the weakest mechanism in the
   model.

After those three: causal scale re-baseline (S2, already partly in
flight via the 3000-step 101), then A5 (LM-aligned objective) and A6
(GDN-2) as the two biggest principled bets, then A7 (finish the
lattice on the MLP side) and A8 (looped backbone) as research bets.

## Measurement discipline for every idea

- Report causal val ppl at matched d/steps/seed *and* at d192/3000
  steps; rankings at 1500 steps may not transfer.
- Always report stack ablation + pop rate + action entropy (an idea
  that improves ppl while shrinking the ablation gap replaced the
  stack, it didn't improve it); always report lattice tap ablations
  for 101-derived models (the TTT tap currently contributes ~0).
- Eval is 10 val batches; gains <~0.02 bpc are inside noise — multi-
  seed before believing small wins.
- Keep leaky numbers dead (causal_ttt=True, tau=0.1 eval). The d=192
  1.810 must never be cited as a causal result.
- Scale transfer is the main risk everywhere: all cited numbers are
  760M–1.5B / 30–100B tokens / ≥2K context; effects can invert at
  1.2M/1500 steps. One mechanism per run or attribution is impossible.
