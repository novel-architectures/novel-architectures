# Candidate 265 — Manifold mixup bounded conv LM

> Design Dec 15, 2026 ~04:05 EST during 257 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 258-264; driver dispatches.
> Evidence: architecture-axis proof gains Dec 14-15 were
> +0.00..0.06 (251-255 killed); training-signal axis is
> thin (254 MTP aux hurt, 259 NEFTune / 261 mask queued).
> Interpolation between examples (mixup/manifold mixup)
> has never run here: every leg trains on exact char
> sequences only, so decision boundaries between contexts
> are unconstrained. Distinct locus from noise (259 adds
> unstructured noise) and masking (261 deletes input):
> mixup trains on convex combinations of two real
> contexts with convex-combination targets.

## Hypothesis (one line)

214-form trunk trained with embedding-level manifold
mixup (per-batch lambda ~ Beta(0.2,0.2), partner =
batch-roll by 1, loss = lambda*CE(y_a) +
(1-lambda)*CE(y_b), eval clean) beats the same trunk
clean-trained at identical params by >0.1 val ppl at
proof scale, because interpolated contexts regularize
the tied head/trunk features that exact-sequence
training overfits at 1500 steps.

## Why different / closed axes avoided

Not 259 (structured interpolation between real examples,
not embedding noise), not 261 (nothing masked/deleted),
not 254 (targets are real next-chars of both parents,
not future aux), no architecture/param change (params
identical all arms), conv trunk so s/step ~0.07 class
(one forward, two CE terms; timing guard before probes
per 256 lesson). Partner is batch-rolled, same positions
— no future leak (mixing is across sequences, causal
structure per position unchanged).

## Expected proof-scale behaviour (not just screen gap)

Proof-scale leg per PROTOCOL-V3.md (v2 = negative filter
only; driver may send straight to proof as new family).
PASS = gap (c)-(b) > 0.1 AND (d) shuffled-partner does
not tie (b) (>0.02 worse). Prior proof gains +0.02..0.06
make >0.1 a deliberately hard bar; mixup gains in LM
literature are usually small — a +0.03 with lambda
diagnostics engaged is a located finding, still KILLED.

## Arms

- (b) manifold mixup primary, exact 214-form d256.
- (c) DECISIVE clean exact-214-form d256, identical
  params/init/data order.
- (d) shuffled-partner mixup: same lambda draws, partner
  embeddings position-rolled by T//2 within sequence
  (same marginals/interpolation magnitude, destroyed
  position correspondence; targets still partner's
  rolled next-chars) — isolates real-context
  interpolation vs generic embedding-space smoothing.
Diagnostics: lambda distribution, per-parent CE split,
train/eval gap vs (c), gate/cand stats, bucket CE.
Leak: mixing across batch sequences only; future-swap
0.0 b/c/d (partner sequence fixed under swap of own
future — assert swap test holds partner fixed), leaky
centered-tap control FAILS.
Probe: conv value+gate grad nonzero, RF lag6/lag7,
init b=c=d bit-identical (mixup is training-only).
Protocol: proof-scale leg d256 batch32 1500 lr probe
first (probe on primary with mixup active), PASS as
above. Kill: proof gap <=0.1 or d-tie = KILLED, no rescue.
Stability: bounded cand, pre-LN, clip 1.0, lambda in
[0,1] convex by construction, fail-fast; lr probe past
risk point (Dec 11 rule). Timing guard before probes.
