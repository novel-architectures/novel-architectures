# Candidate 254 — Multi-token prediction auxiliary-loss bounded conv LM

> Design Dec 14, 2026 ~23:20 EST during 251 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 252/253; driver dispatches.
> Evidence: every architecture-axis proof gain Dec 14 was
> +0.02..0.06; the training objective itself has never
> been varied (246 SAM optimizer killed, 242 stochastic
> depth killed — both make steps harder; MTP adds signal
> per step instead). Trunk is underfit at screen/proof
> steps (242/246 lessons), so denser supervision is the
> untested direction that fits the diagnosis.

## Hypothesis (one line)

Exact-214-form trunk + auxiliary heads predicting t+2
and t+3 (loss weight 0.3 each, heads discarded at eval)
beats the same trunk trained single-token at matched
params by >0.1 val ppl at proof scale, because aux
future-token signal forces longer-horizon features the
t+1 loss alone under-trains.

## Why different / closed axes avoided
Not optimizer (246), not regularization (242), not head
capacity (231 MoS killed — aux heads are training-only,
eval head identical), no state/retrieval/attention/
norm/table/kernel change. Params: aux heads tied-emb
projections d->d each; (c) widened to match total
params incl. aux heads so gap is not a param edge.

## Expected proof-scale behaviour (not just screen gap)
Aux-loss gains are known to shrink with training length;
screen gap will overstate. Judged ONLY at proof scale:
PASS = gap (c)-(b) > 0.1 at d256/1500 AND (d) shuffled-
future aux (predict random-offset tokens, same loss
scale) does not tie (b) (>0.02 worse) — (d) tying means
generic extra gradient noise, not future signal.
Diagnostics: aux loss t+2/t+3 vs main, grad norm share
aux vs main, val bucket CE (late positions should gain
most if horizon features form).

## Arms
- (b) MTP primary (t+1 main + 0.3*t+2 + 0.3*t+3).
- (c) DECISIVE single-token, widened matched params.
- (d) shuffled-future aux control, same shapes/weights.
Leak: aux targets are labels only, never inputs;
future-swap on inputs 0.0 for eval logits; leaky
control = aux head fed shifted input must FAIL gate.
Probe: aux head grad nonzero, trunk grad from aux path
nonzero (zero main loss, check), RF lag6/lag7 eval path,
init b=d shared.
Protocol: v2 screen ONLY as negative filter (kill
gap<=0.1 or d-tie), else proof-scale leg d256 batch32
1500 lr probe first (aux loss raises grad scale — probe
past risk point, clip 1.0, fail-fast), PASS as above.
Kill: proof gap <=0.1 or d-tie = KILLED, no rescue,
objective axis closed.
