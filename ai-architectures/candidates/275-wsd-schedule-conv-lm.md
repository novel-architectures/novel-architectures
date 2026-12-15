# Candidate 275 — Warmup-stable-decay schedule bounded conv LM

> Design Dec 15, 2026 ~05:58 EST during 262 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 263-274; driver dispatches.
> Evidence: every proof leg 251-262 used warmup100 +
> cosine to 10% peak over 1500 steps; schedule shape
> itself has never been varied. Trunk is underfit
> (train/val gap ~0.03, 259) and cosine spends half
> the run below 50% peak lr. Holding peak longer then
> decaying fast (WSD) is the schedule family modern
> LLM runs prefer over cosine at fixed tokens.

## Hypothesis (one line)

Exact-214-form d256 trained warmup100 / stable peak
1000 steps / linear decay 400 steps to 10% peak beats
cosine schedule by >0.1 val ppl at proof scale, same
params/tokens/peak lr, because more steps near peak
fit the underfit trunk further before cooldown.

## Why different / closed axes avoided

Not 273 small-batch (batch fixed 32, update count
fixed; only lr-vs-step shape changes), not lr sweep
(probe picks peak on (b) as usual, same peak all
arms), not EMA/tail averaging (260 closed; no weight
averaging, final iterate judged), not curriculum/data
order (same batch seeds/order all arms).

## Arms

- (b) WSD primary: exact-214 d256, warmup 100 linear,
  stable peak steps 100-1100, linear decay 1100-1500
  to 10% peak. Params/init identical to (c).
- (c) DECISIVE cosine exact-214 d256 (anchor ~3.8418
  @2.5e-3), warmup100 cosine to 10% as all prior legs.
- (d) area-matched cosine control: cosine schedule
  with peak scaled so total lr area (sum over steps)
  equals (b) WSD area — same total lr dose, cosine
  shape. (d) tying (b) = lr dose, not stable-phase
  shape, is the lever. Peak scale factor computed and
  recorded at pre-leg (~1.2x expected).
Leak: identical trunk, future-swap 0.0 eval b/c/d;
leaky control future-tap must FAIL. Probe: lr area
per arm asserted, init b=c=d, eval fwd b=c=d at init,
grad/RF lag6/lag7.
Protocol: proof-scale d256 batch32 1500, lr probe
first on (b) 400 steps exact WSD shape scaled to
probe horizon (warmup100/stable200/decay100, recorded
at pre-leg; probe only picks peak), PASS gap (c)-(b)
> 0.1 AND (d) worse than (b) by > 0.02. 258 caveat:
report (c) vs 3.8418 anchor.
Diagnostics: loss at steps 500/1000/1100/1300/1500
(cooldown drop size), clip fraction stable vs decay,
train/val gap, gate/cand stats, bucket CE.
Kill: gap <=0.1 or d-tie = KILLED, no stable-length
sweep rescue, schedule-shape axis closed.
