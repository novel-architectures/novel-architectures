# Candidate 218 — Deep-narrow bounded gated conv LM

> Design batch 218–219, Dec 14, 2026, during 215 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 215/216/217 queued ahead of this.
> 214 located finding is the strongest recent signal:
> bounded tanh x sigmoid gated FULL conv 6L d168 k2 dil1
> beat (e) H-Net at both lengths (5.9895/6.5991 vs
> 6.2737/6.9980), decisive gap +1.3240, but worst bar miss
> +0.2158 (seq64) — no proof, no rerun. A revival needs a
> new hypothesis for closing that gap (214 lesson). This
> is that hypothesis: depth, not width/RF-chasing (212's
> dilation harm) and not saturation control (214 gates
> saturated anyway and still won).

## Hypothesis (one line)

Deep-narrow bounded gated conv (9L d140, RF lag 9) beats
the 214 shape (6L d168, RF lag 6) at matched params by
>0.2 at seq256, because more gated composition steps —
not wider channels — is what the seq64 bar gap needs.

## Why this is different

- Not a 214 rerun: depth/width tradeoff is the variable;
  214's exact shape is arm (c), the decisive control, so
  the screen also replicates 214 in-screen.
- Not 212: dilation 1 every layer, no RF chasing; RF
  grows only via depth (lag 9).
- Not 208: bounded candidate x gate, no pooling state.

## Architecture sketch

9 blocks d=140 (params 872,340, -0.3% vs (e) 875,120;
exact asserted at impl), pre-LN, FULL causal conv k2
dil1 -> 2d split, out = tanh(candidate) * sigmoid(gate),
gate bias +1, residual, no MLP, no pos emb, tied head —
214 block verbatim, only depth/width change. Screen lr
5e-3, warmup 10, batch 8. Proof d=256 seq-256 batch 32
1500.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) deep-narrow 9L d140 primary.
- (c) 214 shape decisive: 6L d168 bounded gated
  (875,448, +3,108 vs (b) — conservative). DECISIVE
  (c)-(b) > 0.2 seq-256 — if 214 shape ties/wins, depth
  bought nothing and the bounded-gated line stays
  located, not proof-eligible.
- (d) gate lag-16 on the deep shape (init identical to
  (b)); gap > 0.05 expected if gate alignment matters
  at depth (214: +0.91).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: gate mean/saturation + candidate |tanh|
per block (depth saturation profile vs 214's), buckets,
clip fraction.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: causal padding asserted,
future-swap diff 0.0 b/c/d both seq, future-tap leaky
must FAIL. Grad probe: gate grad nonzero every block,
RF lag9 nonzero / lag10 exactly 0 for (b). Proof only on
PASS/near-miss, lr probe first, no GPU while 204 owns
Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; deeper residual stack + gate/candidate
saturation compounding is the risk (log both per block,
first-batch assert finite; watch clip fraction vs 214);
pre-norm + residual + clip 1.0, fail-fast. Proof/16k lr
probes as standing (probe past 2000 on exact schedule
before any 16k).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, depth adds nothing
  over 214 shape; bounded-gated stays a located finding.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
