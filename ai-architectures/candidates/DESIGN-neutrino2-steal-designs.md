# DESIGN (unnumbered, driver assigns) — NEUTRINO-2 STEAL DESIGNS

Status: Thomas order Dec 23, 2026 "steal everything" from Fermion
Neutrino-2 stack. Designs only. Do not launch from this file;
driver owns numbering and STATE/QUEUE. Queue context: 375-378
running/queued, 379 4x horizon recommended, FABRIC Holonomy
Delta unnumbered, transformer decider unnumbered, PAQ Ghost
eval-only unnumbered, Scrap S-399 waiting. Nothing here
preempts those; ranking at bottom.

Champion reference (exact): longghost384 d384 H6 dk32 dv64
10blk untied, ternary SwiGLU h528, bf16 tied embedding vocab
1153, params 12,486,000, ternary symbols 11,980,800, est coded
3,443,486B, cap 3,442,470B, coded rate 0.19811 B/symbol
(1.585 bits/symbol), embedding 885,504B (25.7% of cap),
scales/norms/gates residual ~184,466B, state 122,880 floats
(245,760B bf16), ghost recipe 0.5CE+0.5*T^2KL T=2 from shared
teach512 in-leg discarded, lr1.25e-3. 3000-step champ ghost384
3.2801 abs gate 3.3036; 6000-step champ longghost384 3.1650
abs gate 3.1885. Screening convention (direction check Dec 23):
screen at 3000 vs ghost384, promotes/near-misses retest at
6000 vs longghost384. Bands all designs unless noted: PROMOTE
seed0 gap >+0.01, PASS 2-seed mean >+0.0235 + abs gate at that
horizon, KILL seed0 <-0.01, else killed-by-band. Gates all:
leak 0, packed-match, coder roundtrip exact, actual coded <=
cap + disclosed entropy noise, VERIFY_ONLY before training,
heartbeat, shuffled-scale recorded-not-gated. Cost baseline:
3000-step screen leg ~21min seed0 PC + shared teacher/control;
6000-step retest ~42min seed0; full 2-seed 6000 leg ~70-90min.

## Math correction that shapes everything below

Five-value alphabet does NOT beat ternary entropy coding on
bytes. More levels = more entropy: five-value same shape at
1.70-2.10 bits/symbol costs +173kB to +772kB over cap.
Fermion's 1.45 bits/param all-in beats bf16/NVFP4, not our
1.585 bits/symbol codes. Our all-in is ~2.2 bits/param because
the bf16 embedding (885,504B) and scales/norms residual
(~184kB) drag it. The stealable byte pile is the embedding,
not the alphabet. Designs 1-2 reflect that.

---

## 1. EMBEDDING CODING (biggest byte pile) — candidate-ready

Claim stolen: sub-2-bit everything, no bf16 holdouts.
Design: embcode384. Exact champion trunk; tied embedding
quantized instead of bf16. Two pre-registered arms, driver
picks one as candidate, other diagnostic seed0:
- A int8 embedding: 442,752B, saves 442,752B vs bf16, buys
  ~2.23M ternary symbols reinvested as +2 blocks (12blk,
  symbols 14,377,920, codes est +475kB, trim MLP h528->512
  to fit cap; exact ledger at build, actual coded governs).
- B five-value coded embedding: ~102,386B at 1.85 bits,
  saves ~783,118B, buys ~3.95M symbols = +3 blocks (13blk)
  with MLP trim. Bigger swing, bigger quality risk.
Arms: candidate + ghost384 control in-leg + shared teach512.
Embedding STE, per-row fp16 scales counted in ledger, tied
head uses dequantized rows (packed-match must cover head).
Collision: 348 factorized embedding killed -0.041 (low-rank
structure); this is coding, not factorization. 326 tern-emb
precedent in history; driver check LESSONS before numbering
to avoid exact repeat. Allocation lane was declared done;
this reopens coding lane only, disclosed.
Predicted: A gap +0.01 to +0.04, P(PASS) ~35%. B gap -0.02
to +0.05, P(PASS) ~25%. Depth reinvestment is the proven
direction (325); embedding quality loss is the tax.
Cost: standard screen + retest.

## 2. FIVE-VALUE QUALITY-PER-BIT — candidate-ready

Claim stolen: five levels retain accuracy better per bit.
Design: five384. Champion trunk, five-value {-2..+2} x row
scale STE on all ternary matrices, shape shrunk to fit cap at
assumed 1.85 bits/symbol: affordable symbols ~10.26M vs champ
11.98M, so 10blk MLP h528->384 (symbols 10,321,920) or 9blk
h528 (10,782,720, needs <=1.76 bits measured). Pre-register
9blk h528 primary, histogram gate: if measured entropy
>1.85 bits and actual coded >cap+noise, verdict is
void-build not kill (376 ledger precedent). Arms: candidate +
ghost384 + teach512. Diagnostic: five-value same-shape
over-cap arm seed0 only, prices alphabet quality ignoring
bytes; never crownable.
Predicted: gap -0.03 to +0.02, P(PASS) ~15%. Ternary entropy
coding is already efficient; five-value must win on gradient
quality, not bytes. Cheap to test, closes the question.
Collision: none direct. 329 Entropy Raid is ancestor.

## 3. MoE STORED-vs-ACTIVE — candidate-ready

Claim stolen: 26.4B stored / 5.4B active density.
Design: moe384. Exact champion mixer/embedding; dense SwiGLU
h528 (608,256 symbols/blk) replaced by E4 experts h132 top-2:
stored 608,256/blk identical, active 304,128/blk (half MLP
compute). Router: linear d384->4 per block, fp16, counted
(10x384x4x2=30,720B, trim MLP h132->128 to pay). Aux load
balance 0.01, router z-loss disclosed. Arms: candidate +
ghost384 + teach512. Extra gates: expert utilization entropy,
no expert >40% tokens, active params/token in summary,
router collapse = mechanism-not-engaged void, not kill.
Pre-register: tie at half MLP compute is vessel-relevant but
NOT a PASS; PASS still gap >+0.0235.
Collision: 377 Mixture of Depths (router, depth axis) — moe384
must not launch adjacent without driver noting router-family
overlap; different axis (width experts vs depth) disclosed.
Reserve mycelium MLP is cousin; driver check.
Predicted: gap -0.04 to +0.02, P(PASS) ~15% at proof scale
(expert data starvation, 6000 steps). Scaling-potential flag
mandatory either way: MoE economics improve with scale/data.
Cost: screen; router overhead ~1.1x step.

## 4. LOOPED LAYERS, COMPUTE-MATCHED REMATCH — candidate-ready, low priority

Claim stolen: middle layers looped 3x, 24 stored -> 48 applied.
Reconcile 353: weight-shared looped depth killed -0.015 at
proof scale storage-matched with extra compute; 325 untied
depth > width. Loop trade (compute for stored bytes) flips
sign at 26B MoE scale where stored bytes bind; at 3.44MB
char scale it lost. One fair rematch design exists:
loop384: 7 unique blocks, middle 3 looped to 10 applications,
saved codes ~712kB reinvested width d384->416 (symbols scale
~1.17x on unique blocks; exact ledger at build) OR depth of
unique blocks 7->8 looped to 12 applications. Arms: candidate
+ ghost384 + teach512, MACs/token disclosed both arms,
compute-unmatched disclosed like 373. Bands standard.
Predicted: gap -0.02 to +0.015, P(PASS) ~12%. Queue last of
the GPU designs; a second kill closes looping at proof scale
permanently, a pass reopens scale-dependent lane.
Collision: 353 direct ancestor, disclosed. FABRIC is
orthogonal (state rotation, not weight sharing).

## 5. SPECULATIVE DECODING HEAD — vessel design, no GPU number yet

Claim stolen: draft head 2.7% footprint, 44.4->102 tok/s.
Design (eval/decode lane, Legion-adjacent): draft head =
1-block d384 ternary student of champion logits, stored
budget <=92,947B (2.7% cap), trained on-policy on champion
generations. Gates: bitwise-identical verified outputs vs
plain decode on fixed prompt set (lossless or it does not
ship), acceptance rate reported, measured tok/s gain >=1.5x
on 4060 Ti and CPU ternary path. Context: SK6 persistent
kernel ~6,600 tok/s champion decode already; decode is not
the bottleneck at 3.44MB. This design activates at BPE/GB
scale vessel model. No candidate number; kernel lane owns.
Predicted at vessel scale: 1.8-2.3x decode if acceptance
>=0.7. Cost now: zero. Cost later: draft training leg.

## 6. STATE COMPRESSION — eval-only design, free, parallel

Claim stolen: Fermion-KV cache shrink; ours is fixed state.
Design: frozen longghost384 checkpoint, state dtype sweep
bf16 (245,760B) / int8 (122,880B) / int4 (61,440B) with
per-head scales + error feedback, eval loss delta on held-out
char WT2 + long-context recall probe vs transformer decider
arm when it exists. Pass: delta <+0.01 at 2x shrink. Also
snapshot-code-restore roundtrip size (vessel-trip STATE IN A
TEXT MESSAGE overlap; coordinate, do not duplicate).
No GPU number unless eval signal; PAQ Ghost precedent.
Predicted: int8 delta <+0.005 (~70%), int4 delta +0.01-0.03.
Cost: CPU eval hours, zero training.

## 7. INTELLIGENCE-DENSITY REPORTING — adopt now, no candidate

Design: champion report panel every verdict: val loss, stored
MB actual coded, bits/param all-in, state KB fixed, active
params/token, decode tok/s measured, RAM at 4K/32K/131K
context (champ flat ~246KB state vs transformer KV linear).
Pareto chart loss vs stored bytes across 263/314/323/325/
329/345/373 champion line for paper/channel. Honest unit
nats/byte until BPE benchmarks exist; never pts/GB at char
scale. Cost: reporting convention only.

## 8. TEACHER COMPRESSION / PRODUCT VESSEL — Thomas decision, parallel track

Claim stolen: compress strong open model, ship local agent.
Design: two-track vessel. Research track unchanged. Product
track: best license-clean open model fitting PC (4060 Ti
16GB) / laptop class, sub-2-bit or NVFP4 quant, local
OpenAI-compatible endpoint, Collider-shaped harness (Apache-
2.0, fork-study permitted), Cosmo memory/personality layer.
Inkling-2-Mini Apache-2.0 reported; Neutrino-2 weight license
unclear, verify before any build-on. Ghost recipe is our
recovery-distillation competence if we compress ourselves.
No candidate number, no queue slot; integration time only.
Strategic value: usable vessel now, hedge if novel arch
stalls; does not advance RSI claim, disclosed plainly.

## Ranked queue after 378 / 379 horizon / FABRIC / transformer decider

1. Design 1 EMBEDDING CODING (arm A int8 first): biggest byte
   pile, proven reinvestment direction, P(PASS) ~35%.
2. Design 3 MoE: density axis, scaling flag, after 377 router
   readout to avoid router-family confusion.
3. Design 2 FIVE-VALUE: cheap, closes alphabet question,
   P(PASS) ~15% but decisive either way.
4. Design 4 LOOPED REMATCH: last GPU design, P(PASS) ~12%,
   second kill closes lane at proof scale.
Parallel free: Design 6 state eval, Design 7 reporting now.
Deferred: Design 5 speculative head at vessel scale.
Thomas decision: Design 8 product track.
Collisions flagged: 348/326 embedding history (D1), 377 MoD
router (D3), 353 loop (D4), PAQ Ghost eval-only precedent
(D6), STATE-IN-A-TEXT-MESSAGE trip (D6), SK6/Legion decode
lane (D5), 376 ledger-void precedent (D2 histogram gate).
