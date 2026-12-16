# Candidate 288 — Error-feedback delta write (sigma-delta memory)

> Design Dec 16, 2026, novelty-first batch after 280.
> Queued NOT launched, behind 287.

## Hypothesis
263 beta <1 means every write only partially corrects:
residual e_t = v_t - S k_t is mostly discarded (resid ratio
~0.99 in every leg — correction barely lands). Carry the
uncorrected part forward: next write target becomes
v_{t+1} + gamma * (1-beta_t) e_t, gamma learned per head
init 0.5. Like sigma-delta modulation, quantization error
is fed back instead of lost, so the state converges to the
true association over a few tokens instead of asymptoting
short. Beats plain 263 by >0.05 val at matched 3000 steps
d255, params +1 scalar/head/block.

## Why novel / not closed
Not surprise gating (281: write less when residual small,
killed — this writes the residual itself, later). The
write target becomes a function of past write error: a new
state variable (error buffer) in the recurrence, untested
in this run. Gamma -> 0 = mechanism refused.

## Arms / gates
- (b) error-feedback delta; (c) DECISIVE plain 263;
  (d) shuffled-error control: error buffer taken from a
  permuted sequence in the batch, same magnitude statistics
  (error content must matter, not just extra write energy).
- Sequential dependence through e_t: chunk16 form needs the
  feedback inside the triangular solve (e enters linearly,
  fold into effective v rows; equiv vs loop asserted, abort
  to loop form only if timing guard passes). Lr probes 600
  exact schedule, timing guard first, leak gate (error is
  same-sequence past only), grad probe (gamma grad nonzero).
- PASS (c)-(b) >0.05 AND (d)-(b) >0.02. Else axis closed.
- Est ~2.3h; Kaggle post-refresh or AWS under $200 cap.
