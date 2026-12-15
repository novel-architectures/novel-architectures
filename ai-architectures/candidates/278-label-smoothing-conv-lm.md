# Candidate 278 — Label-smoothing objective bounded conv LM

> Design Dec 15, 2026 ~06:20 EST during 263 DeltaNet proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 264-277; driver dispatches.
> Evidence: objective axis tried 254 MTP aux, 272 focal
> reweighting (queued), 274 deep supervision (queued).
> Label smoothing — softening the one-hot target
> itself — has no dedicated candidate. Char LM targets
> are genuinely uncertain (many plausible next chars),
> so penalizing overconfidence could calibrate the
> trunk better at proof scale; or it just taxes fit.

## Hypothesis (one line)

Exact 214-form trunk d256 trained with label
smoothing eps=0.1 (uniform over vocab) beats exact
trunk with hard targets by >0.1 val ppl at proof
scale, because hard one-hot targets waste capacity
on overconfident logits for inherently ambiguous
next characters.

## Why different / closed axes avoided

Not 272 (target distribution softened, not per-token
loss reweighting by difficulty), not 254/274 (no aux
heads/losses, same single CE), not 270 distillation
(no teacher; smoothing mass is uniform, not learned),
not architecture (same params/RF/steps). Eval always
hard-target CE/ppl, identical across arms.

## Expected proof-scale behaviour

Judged at proof scale d256/1500 (PROTOCOL-V3.md):
PASS = gap (c)-(b) > 0.1 AND (d) random-target
smoothing control (eps=0.1 mass placed on one
uniformly random other token per position, same
target entropy, wrong identity) worse than (b) by
>0.02 — (d) tying means any target softening works
and uniform identity is not the lever. Diagnostics:
mean max-prob / logit margin vs (c) (smoothing
should reduce overconfidence), train/val gap,
bucket CE, realized smoothing mass.

## Arms

- (b) label-smoothing primary, exact 214-form d256,
  1,874,688 params, eps=0.1 uniform, train only.
- (c) DECISIVE exact 214-form trunk d256, hard
  targets (anchor val ~3.8418 @2.5e-3).
- (d) random-target control: (b) params/init, eps=0.1
  on a per-position random non-target token (seeded
  per step, train only).
Leak: objective-only change, future-swap 0.0 b/c/d;
leaky control (future-shifted branch) must FAIL.
Probe: smoothed loss = (1-eps)CE + eps*uniform term
asserted on a fixed batch, grad nonzero all blocks,
init b=c=d bit-identical, RF lag6 live/lag7 0.
Protocol: proof-scale leg d256 batch32 1500, lr probe
first on (b) judged by hard-target val ppl (Dec 11:
smoothing changes gradient scale near convergence —
probe on exact schedule, clip 1.0, fail-fast).
Kill: proof gap <=0.1 or d-tie = KILLED, no rescue
(no eps sweep), label-smoothing axis closed.

## Result (fill in only after running it)
