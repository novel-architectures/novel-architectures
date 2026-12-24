# CORRECTION Dec 24, 2026 — 395 DEMOTED TO OFFLINE DIAGNOSTIC ONLY

**The +0.8..+1.45 hybrid claim is REFUTED (unit artifact).**
Champion 3.0272 is **perplexity**, CE = 1.1076 nats/char. Trigram
2.044 nats loses by 0.94 nats, 9-gram 1.329 loses by 0.22, best
in-cap table (ctx<=4, 1.53MB) 1.465 loses by 0.357 (`verify-ngram.md`
in logs/holy-swarm-2026-12-24/). Bands are ppl: PROMOTE > +0.01 ppl,
PASS > +0.0235 ppl (=0.0078 nats) abs <= 3.0507 ppl, KILL < -0.01 ppl.

**Demotion: no training slot.** 395 is an offline logits-blend
diagnostic only: dump champion logits on exact tail64 windows, blend
against ctx3/ctx4 interpolated tables at counted bytes (funded
ledger, shuffled-table control, lambda fit off-val). It earns a
training slot only if the offline blend gains **> +0.01 ppl net at
counted bytes**. Predicted gross gain ~0.00..+0.03 ppl, net likely
<=0 after funding the table out of the ghost. Original spec below
kept for the record; its predicted gap +0.30 / P 50% / EV 0.150 and
Stage-0 fork are superseded by this header. Queue order behind 394:
397 > 396 > 398 > 399, 395 diagnostic (see SYNTHESIS.md correction
and QUEUE-PROPOSAL.md).

---
# 395 LOCAL-MEMORY HYBRID GHOST (exact n-gram table + frozen PAQ comparator, byte-funded)
DESIGNED Dec 24, 2026, holy-swarm wave-2 synthesis, queue behind 394.
Spec only: NOT launched, runner NOT built, STATE/QUEUE untouched.
Sources: math-bounds.md D1, external-scouting.md #5 (Engram),
clusterC-substrate.md #50 (PAQ). Champion xxlongghost384 tail64
3.0272 (24000 steps, cap 3,442,470B). Horizon only paying lane;
mechanism add-ons 0-for-8; tables/retrieval proof-collapse prior
219/230/248 (adversarial-audit.md G).

## Plain verdict / prediction — CLAIM PENDING VERIFICATION
Math lane measured on WT2 val first 300k chars (CPU, add-alpha
0.01): trigram table ~0.12MB val CE 2.054, 5-gram 1.46-1.91MB
1.588, champion 3.027, unigram 3.187. Claimed hybrid gap
+0.8..+1.45. This synthesis did NOT re-measure it. Window
mismatch (300k vs tail64 full val), smoothing, and byte
accounting are unverified, and a counted table may violate the
spirit of the architecture cap even if it fits the letter.
Sober planning numbers, heavily discounted for all three:
predicted gap +0.30 (range +0.00..+1.00), P(PASS) ~50%,
EV 0.150. If Stage 0 confirms anything near the claim, this is
not a candidate tweak, it is a premise break: the champion is
local-statistics-bound, ~0.16 nats below unigram, and every
mechanism/horizon conclusion re-prices. Novelty honest: n-gram/
PPM tables, Engram lookup, and PAQ context mixing are all
published; ours would be the byte-funded interpolation inside
the ternary ghost ledger and the matched comparison. No
invention claim.

## Mechanism
p = lambda(ctx-count bucket) * p_table + (1-lambda) * p_neural.
Table: sparse interpolated ctx2-4 (trigram+4-gram, backoff to
bigram/unigram), counts from WT2 train ONLY, frozen before any
eval. Lambda: one scalar per context-count bucket (<=16
scalars), fit on a held-out slice of TRAIN, never on val.
PAQ comparator: frozen (non-adaptive) context-mixing predictor
blended the same way, offline only, same byte cap. Online-
adaptive PAQ (learns on the val stream) is disclosed
non-crownable under current rules and is a diagnostic ceiling
only; it does not earn a slot and must never be quoted as a
champion number.

## Cheap falsification FIRST (Stage 0, CPU/eval-only, no slot)
1. Recompute table CE and hybrid CE on the EXACT tail64 val
   windows/protocol, champion logits from one frozen eval pass.
2. Exact stored-byte ledger of the table (keys+counts+coder),
   leak check: no val/test counts, decontamination manifest.
3. Identity check: lambda=0 reproduces champion 3.0272 within
   0.001. Shuffled check: permuted context keys (same bytes)
   must lose >=50% of any hybrid gain.
Fork, pre-registered: Stage-0 gap <=+0.01 = KILL, no slot
spent. +0.01..+0.10 = proceed to 6000-step screen below.
>+0.10 = STOP before training; report to Thomas/driver for a
crown-rules decision (counted table inside cap: letter vs
spirit) — that decision is made before, not after, a crown.

## Arms (6000-step mechanism screen, only if Stage 0 forks there)
- Control: longghost384 recipe at 6000 steps, int8 embedding +
  entropy coding applied (the funding changes), lambda=0, no
  table. Isolates the table from its funding raid.
- Treatment: identical training; table+lambda as above at eval
  (and optionally gated injection layer 1-2, Engram-style, only
  if Stage 0 says output interpolation is the weak form — pick
  ONE form in VERIFY_ONLY before training, no form shopping).
- Shuffled-table arm: eval-only on treatment checkpoint,
  permuted keys, same bytes.
Teacher teach512 exact 345/373 recipe, shared, discarded.
PROMOTE at screen earns a NEW numbered 24000-step proof leg;
screen gap is never a crown (219 lesson).

## Byte ledger (asserted in runner, hard cap)
Total stored <= 3,442,470B, no entropy-noise disclosure for
this candidate (the table must fit honestly). Funding, measured
in Stage 0 before training: int8 embedding saves 443kB
(885,504B bf16 -> ~442,752B); ternary entropy coding saves
>=171kB iff measured H<=1.585 (math lane S5; measure actual
p0/H of champion weights, CPU minutes). Table budget =
measured freed bytes, initial target <=600,000B, shrinks
byte-for-byte if freed bytes fall short; trunk untouched.
Lambda scalars and coder metadata counted. If int8 embedding
alone costs >0.01 in control vs champion-shape reference, that
cost is charged to this candidate's gap, not hidden.

## Bands (pre-registered, do not move)
- PROMOTE seed0 gap0 (control - treatment, tail64) > +0.01
  + engagement gate -> seed1 / proof-leg design.
- PASS two-seed mean gap > +0.0235 AND abs <= 3.0507 AND gates
  both seeds. Crown only abs < 3.0272.
- KILL seed0 gap0 < -0.01, or Stage-0 gap <= +0.01, or
  shuffled table retains >=50% of gain (selection is fake).
- No rescue: no ctx-length, alpha, lambda-fit-set, or table-
  size variants under this number after a kill.

## Engagement gate
Lambda by bucket reported; table hit-rate and mean context
count on val reported; hybrid must beat BOTH table-alone and
neural-alone diagnostics or the interpolation claim is dead
even if the band passes (then it is a table, not a hybrid,
and the crown-rules fork applies).

## Anti-re-pitch gate (5 lines, mandatory)
1. Ancestor: 219 table capacity SCREEN PASS then proof
   collapse (shuffled ties), 230/248 same, 217 product-key
   collapsed/lost to shuffled, 354 product-key no verdict.
2. Difference: exact counted statistics interpolated at the
   output, byte-funded by measured raids, vs learned embedding
   tables inside the net; sign flips because local char
   statistics are the measured deficit (trigram 2.054 vs
   champion 3.027, pending Stage-0 verification), not a hope.
3. Engagement: lambda/hit-rate above; lambda~0 or hit-rate~0
   = ENGAGEMENT-FAIL regardless of band.
4. Shuffled/identity: permuted-key table and lambda=0 identity
   (within 0.001 of champion), both in Stage 0.
5. EV: +0.30 x 50% = 0.150, family base rate tables 0-for-3
   at proof; crosses under-3.0 alone if real; Stage 0 costs
   CPU minutes, screen ~0.6 PC-h. Cheapest decisive test on
   the board, which is why it is first despite the prior.

## Runner-build notes (owed, not built)
Stage 0 is a CPU script + one frozen champion eval pass; no
training runner until the fork says so. Then clone
kaggle/kernel-385-pc to kernel-395-pc, 6000-step arms, ledger
asserts (table bytes, int8 emb, entropy coder roundtrip
exact, leak 0, packed/materialized match 0.005), VERIFY_ONLY
first, heartbeat wired. Driver owns queue/slots.
