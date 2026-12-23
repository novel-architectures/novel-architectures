# DESIGN (unnumbered, driver assigns) — TRANSFORMER DECIDER

Status: ready to queue after 378 and the 379 horizon decision.
Do not launch from this file; driver owns numbering and STATE/QUEUE.
No matched transformer baseline exists at champion shape/bytes/steps
(Nov comparisons were unmatched: d128 transformer 9.132 vs ours
4.161; 99M wide-shallow 12.10 vs candidate 97 3.51, depth caveat).
This leg answers Thomas's question: what would a transformer score
at the current champion stage (longghost384 3.1650, 6000 steps)?

## Question
At identical stored bytes (cap 3,442,470B actual coded), identical
data/token budget, identical teacher-ghost recipe, does the ternary
DeltaNet champion beat a ternary transformer — and by how much?
This is a decider, not a candidate: the transformer arm cannot take
the crown, it prices the crown.

## Transformer shape (tf384) and byte math
Mirror the champion trunk, spend the headroom the champion spends
on gates/nonquant on MLP width instead:

- d384, 10 blocks, H6 heads dk64 (full d/H), RoPE (zero stored
  bytes; learned pos-emb would cost 256x384x2 = 196,608B and is
  rejected), pre-norm RMSNorm, no biases, SwiGLU MLP h560,
  causal SDPA, bf16 tied embedding vocab 1153 (char WT2, same as
  champion), final RMSNorm.
- Ternary STE on every matrix (Q,K,V,O, gate, up, down), same
  quantizer as champion: levels -1/0/+1 x absmean row scale,
  fp16 row scales, arithmetic-coded codes, embedding unquantized.
- Ledger at champion coded rate 0.19811 B/symbol
  (2,373,566B / 11,980,800 symbols, 1.585 bits/symbol):
  - ternary symbols: 10 x (4x384x384 attn + 3x384x560 MLP)
    = 12,349,440 -> est coded codes 2,446,599B
  - fp16 row scales: 30,400 rows x 2B = 60,800B
  - bf16 tied embedding: 1153x384x2 = 885,504B (25.7% of cap,
    identical to champion; embedding share is not the variable)
  - RMSNorm weights fp16: 21 x 384 x 2 = 16,128B
  - est total 3,409,031B, ~33.5kB under cap. Actual coded is
    entropy-dependent; gate is actual <= cap + disclosed entropy
    noise per 345/373 precedent, saving >=8% vs 2-bit.
- Reference points: exact mirror h528 = 11,980,800 ternary
  symbols (identical count to champion) est 3,334,718B, 107.8kB
  under cap — underspend penalizes the transformer, rejected.
  h576 est 3,446,187B, over cap, rejected. L11 h464 est
  3,416,074B also fits but starves MLP and breaks the mirror;
  rejected pre-registered, no shape rescue after seeing results.
- Stored params ~12.80M (12,349,440 ternary + 442,752 emb +
  8,064 norm). Champion stores 12,486,000. Byte cap governs,
  not param count; disclose both.

## Arms (per seed, identical batches/init stream across students)
Data: wikitext2-raw-v1 char, batch 32 x seq 256, same batch order
as 373. 3000 steps = 24.576M chars, 6000 = 49.152M chars.

- teach512 teacher: exact 345/373 recipe, in-leg per seed,
  discarded. Shared by both KD students.
- Control: longghost384, 6000 steps, exact 373 recipe in-leg.
  (Re-measured, never compare against the recorded 3.1650 alone.)
- Treatment: tfghost384, 6000 steps, WSD stretched 2x warmup200,
  loss 0.5*CE + 0.5*T^2*KL T=2 from shared teach512, AdamW
  wd0.01, lr from probe below.
- Diagnostic seed0 only: tfplain384, CE-only 6000 steps, prices
  KD on the transformer (champion readout: longplain 3.1897,
  KD +0.0247). If tfplain ~= tfghost, KD is DeltaNet-specific;
  if both gain ~+0.025, KD is recipe-general.
- Optional diagnostic seed0 only, driver discretion on PC time:
  tfghost384 at 3000 steps (WSD warmup100) vs recorded ghost384
  3.2801 for the 3000-step-stage answer. A 3000-step readout
  cannot be taken from the 6000-step WSD run; do not fake it
  from tail snaps.

## LR probe (fairness, pre-registered)
Transformers and DeltaNets do not share an optimal lr; forcing
1.25e-3 could rig the decider either way. Probe tfghost shape
CE-only, seed 99 (never a verdict seed), 400 steps, lr grid
{0.625e-3, 1.25e-3, 2.5e-3}, same batches. Winner by val loss
locked before the leg; tie within 0.005 -> 1.25e-3 (champion lr).
Probe cost ~3x400 steps, ~8min PC. No lr rescue after verdict.
Control keeps champion lr1.25e-3 exactly.

## Bands (pre-registered, do not move)
Gap = tfghost384 tail64 - longghost384 tail64 in-leg
(positive = champion better), two-seed mean governs.
- CHAMP BEATS TRANSFORMER: mean gap > +0.0235 (2x noise SD
  0.01177) and gates pass. Claim allowed: champion beats a
  byte-matched ternary transformer at 6000 steps, this scale.
- TRANSFORMER BEATS CHAMP: mean gap < -0.0235. Claim required,
  plainly: at matched bytes the transformer is ahead; DeltaNet
  case then rests on state/decode, not loss. Triggers direction
  check (hybrid attention 367 already parked on Andrew Kaggle).
- TIE: |mean gap| <= 0.0235. Claim: loss parity at matched
  bytes; champion wins on fixed state + decode (below).
- Seed1 runs regardless of seed0 gap unless |gap0| > 0.10
  (decisive either way, save the PC time). No rescue arms.

## Gates
Leak 0 all arms (causal mask audit: future-token perturbation
test on tf arms, same standard as champion leak check);
packed-match (decoded ternary codes reproduce eval logits);
coder roundtrip exact per matrix; actual coded <= cap +
disclosed entropy noise, saving >=8%; batch/init identity
across student arms per seed; VERIFY_ONLY pass before training
(watchdog launch chain); heartbeat wired; shuffled-scale
recorded-not-gated per 373 precedent. Attention-specific:
assert no attention to pad/future in SDPA mask, RoPE applied
to Q/K only, KV-cache decode matches full-forward logits on a
256-token probe (cache correctness gate, champion has no
equivalent failure mode — that asymmetry is part of the result).

## State / KV-cache disclosure (required in summary)
- Champion DeltaNet state: 122,880 floats fixed, 245,760B bf16
  (491,520B fp32), independent of context length.
- Transformer KV cache: 2 x 10 layers x 384 = 7,680 values/token,
  15,360B/token bf16. At seq256: 3,932,160B — larger than the
  stored model itself, 16x champion state. At 4k context:
  62.9MB vs champion 0.25MB, 256x. Stored bytes are matched;
  runtime memory is not, and never quote the decider without
  this line.
- Decode cost note: champion fused recurrent decode measured
  ~0.15ms/token persistent kernel (SK6, not yet adopted) /
  0.864ms/token clean graph path. Transformer decode is
  O(context) attention per token plus cache bandwidth; at
  seq256 the matvec work is comparable, but there is no
  fixed-state recurrent form and no equivalent of the SK6
  persistent-token kernel without cache traffic growing per
  token. Measure tf decode ms/token in-leg (batch1, seq256
  cache) and record; do not predict it here.

## Prediction (honest, no measured claim)
tfghost384 6000 steps: 3.14-3.23, central ~3.185.
Reasoning: published matched-param comparisons are mixed and
scale-dependent — param-matched Transformer slightly ahead on
WikiText ppl in log-linear attention (21.13 vs Gated DeltaNet
21.73 at ~780M, ~0.028 nats), Gated DeltaNet ahead of
Transformer++ in its own paper (different recipe). At our scale
(seq256 char, 49M chars, ternary STE, embedding 25.7% of bytes)
attention's exact-recall edge is worth less than at 16k context,
and ternary QK logits are an untested risk the champion does
not carry. KD gain assumed recipe-general +0.02-0.03.
Implied: P(champ beats tf by >0.0235) ~40%, P(tie) ~35%,
P(tf beats champ by >0.0235) ~25%. A tie is a good result for
the vessel case given the state/decode asymmetry; a clear tf
win is the outcome that changes direction.

## Cost / queue position
Seed0 (teach + control6000 + tfghost6000 + tfplain6000 diag)
~55-65min PC; seed1 (no diag) ~40min; probe ~8min. Full leg
~1.6-1.75h PC, $0. Queue after 378 and after the 379 horizon
decision: if 4x horizon passes, driver should consider running
the decider at the new champion horizon instead (12000 steps,
~2x cost) so the answer matches the then-current champ; if
horizon saturates, run as specced at 6000. Do not preempt
374-378 mechanism screens for this; it prices the crown, it
does not move it.
