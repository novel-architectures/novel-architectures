# Candidate 266 — ReZero branch-scale bounded conv LM

> Design Dec 15, 2026 ~04:05 EST during 257 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 258-265; driver dispatches.
> Evidence: every 2xx block adds its full branch to the
> stream from step 0 (x += branch, branch_ratio logged
> but never controlled); early training must simultaneously
> learn features and unlearn the damage of six random
> branches. Residual branch scaling (ReZero/LayerScale)
> has never run here. 234 interpolation and 160 gated
> residual changed the mixing form; a per-block learnable
> scalar on the branch with small init is a different,
> cheaper locus: optimization trajectory, not capacity.

## Hypothesis (one line)

6L bounded gated conv with per-block learnable branch
scalar alpha_i (x += alpha_i * branch_i, alpha init 0.1,
unconstrained) beats single-stream exact-214-form at
matched params by >0.1 val ppl at proof scale, because
near-identity init lets blocks earn their stream
contribution in order instead of fighting random-branch
noise through the short 1500-step budget.

## Why different / closed axes avoided

Not 253 multi-stream / 257 depth-read (read side
unchanged, single stream), not 234 interpolation
(additive residual kept, scalar only), not 242
stochastic depth (no dropping, deterministic), not
sharing/norm/optimizer/kernel/table change; RF stays
lag6, conv trunk s/step ~0.07 class (timing guard
before probes per 256 lesson). Params: +6 scalars
(+0.0003%), d256 all arms, trunk init shared b=c=d.

## Expected proof-scale behaviour (not just screen gap)

Proof-scale leg per PROTOCOL-V3.md (v2 = negative filter
only; driver may send straight to proof as new family).
PASS = gap (c)-(b) > 0.1 AND (d) frozen-alpha does not
tie (b) (>0.02 worse). If alphas stay near 0.1 and (d)
ties, gain (if any) is just residual damping, not
learned ordering — say so even if numbers pass. Prior
proof gains +0.02..0.06; >0.1 deliberately hard.

## Arms

- (b) ReZero primary, alpha_i learnable init 0.1.
- (c) DECISIVE exact-214-form d256 (alpha fixed 1,
  no scalar params).
- (d) frozen alpha_i = 0.1 all blocks (same params/
  init shape, scalar unused/frozen) — isolates learned
  alpha trajectory vs constant residual damping.
Diagnostics: alpha_i trajectory/final per block,
effective branch ratio alpha_i*branch_ratio, stream
RMS per block, gate/cand stats, bucket CE.
Leak: scalar per block, same-position; future-swap 0.0
b/c/d, centered leaky FAILS.
Probe: alpha grad nonzero every block (b), conv
value+gate grad nonzero all arms, RF lag6/lag7, init
fwd diff b-c recorded (not near: alpha 0.1 init is
deliberately off-214), trunk init b=c=d shared.
Protocol: proof-scale leg d256 batch32 1500 lr probe
first (alpha init may want hotter lr — probe decides),
PASS as above. Kill: proof gap <=0.1 or d-tie = KILLED,
no rescue.
Stability: bounded cand, pre-LN, clip 1.0, alpha
unconstrained but branch bounded so stream growth is
at most linear in alpha; alpha logged, fail-fast
non-finite; lr probe past risk point (Dec 11 rule).
Timing guard before probes.
