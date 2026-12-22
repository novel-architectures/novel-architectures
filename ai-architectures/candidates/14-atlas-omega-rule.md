# Candidate 14 — ATLAS / Omega-rule test-time memorisation

## Name
ATLAS (Omega-rule memory with polynomial feature maps)

## Core mechanism (in plain words)
Same family as Titans and our TTT FastWeight (candidate 02),
but three changes that each attack a different weakness:
(1) the **Omega rule**: the memory is not updated on the
current token alone — it is optimised over a sliding window
of the last c tokens together, so the memory learns the local
*context*, not one token at a time (c=1 reduces to
DeltaNet/TTT-Linear; larger c is mini-batch gradient descent
on a window, recomputed each step); (2) **polynomial /
exponential feature maps** on keys and queries, which expand
the memory's capacity beyond a flat matrix; (3) the **Muon
optimizer** (with weight decay) for the memory update, which
approximates second-order information via Newton-Schulz
orthogonalisation instead of plain gradient descent. The
paper also generalises this into "DeepTransformers", where
attention itself is replaced by a learnable Omega-rule memory.

## Why it could beat a transformer
- It is the direct successor to Titans from the same group,
  and it beats Titans where Titans was supposed to win.
  On the MAD synthetic benchmark it averages 79.50 vs
  Titans 76.44, transformer 75.46 and Gated DeltaNet 71.04
  — ahead on copying (91.4 vs 83.5 Titans), fuzzy in-context
  recall (54.9 vs 49.7) and compression (51.6 vs 49.6).
  On BABILong it improves Titans' long-context performance
  by +80% accuracy at 10M context length. (Behrouz et al.,
  Google, May 2025, arXiv:2505.23735.)
- Each change maps onto a failure we actually saw. Our
  TTT FastWeight was the best language modeler (5.47 ppl)
  but weak at recall (14.2% MQAR): a windowed update should
  hold multi-token associations (exactly what MQAR tests —
  a key *and* its value together) better than a one-token
  update. Polynomial feature maps attack the fixed-state
  capacity limit without just making the state bigger.
  And the Muon update attacks the optimisation problem:
  plain gradient descent on a memory converges to spurious
  local minima, per the paper.
- The window size c and the Muon step count k are both
  test-time compute dials: more compute at inference can
  mean better memorisation, which is a genuinely different
  scaling axis from parameters.

## What it would fail at
- It is three mechanisms at once, and at toy scale they may
  not separate: if it wins we won't know which of the three
  did it; if it loses we won't know which to blame. The
  honest prototype is the Omega rule alone first, then add
  feature maps, then Muon — three builds, not one.
- Muon / Newton-Schulz inside the sequence loop is
  expensive and fiddly on CPU; the paper's Muon step is
  the part most likely to be skipped or approximated away,
  and then it is just "TTT with a window", which is a much
  smaller claim.
- No public code link turned up in my search — the paper
  is the spec. That means reimplementation risk: the
  chunkwise parallel form of the Omega rule is the
  nontrivial part, and getting it wrong silently turns it
  back into plain TTT.
- Our surprise-gated candidate diverged (NaN) in phase 1;
  any test-time memory with a learned update is one bad
  learning rate from the same fate. The Muon step is
  supposed to stabilise this, but that is a claim to test,
  not a guarantee.

## What would falsify it (a test that could kill it)
- Ablation ladder, MQAR first: Omega rule (c=4-8) vs plain
  TTT FastWeight at the same size. If the windowed update
  does not beat TTT on MQAR, the Omega rule buys nothing
  at toy scale — kill that part.
- Feature maps: polynomial degree-2 keys vs plain keys, same
  window. If no MQAR gain, the capacity expansion is not
  the bottleneck here.
- Char-LM: if it does not at least match TTT FastWeight's
  5.47 perplexity, it has traded away the one thing this
  family is good at. Kill it.
- Stability: NaNs or loss spikes at two learning rates, as
  with surprise-delta, is a kill — same failure mode, no
  second chance.

## Prototype plan
- prototypes/torch_lab/models.py: OmegaNetLayer. d=64, dk=dv=32.
  v1: windowed inner loss only — inner objective sums the
  reconstruction loss over the last c=4 tokens with learned
  per-token in-window gates gamma, one gradient step per
  position (chunkwise form can come later; at seq 128 the
  naive form is affordable). v2: add polynomial feature map
  phi(k) = [k, k^2 elementwise] (degree 2) on keys/queries.
  v3: replace the inner gradient step with a 1-step
  Newton-Schulz orthogonalised update (Muon-lite); if that
  proves too slow on CPU, note it and keep v2 as the result.
- Tasks: MQAR (2000 steps) first — the falsifier. Then
  copy-with-delay, char-LM, switch probe (a windowed memory
  should notice a rule change faster than a one-token one
  if the window re-optimises).
- Log the inner loss and the learned gamma gates: if gamma
  collapses to ~0 for all but the current token, the model
  has voted the window down to c=1 and it is just TTT again.

## Sources
- Behrouz et al., "Atlas: Learning to Optimally Memorize the
  Context at Test Time", May 2025, arXiv:2505.23735.
  (Google Research; Titans authors' follow-up.)
- Background: Behrouz et al., "It's All Connected: A Journey
  Through Test-Time Memorization…", arXiv:2504.13173, which
  unifies Titans, TTT, retention and the Omega rule.
- Note: distinct from phase-2 work (TTT inside a hybrid,
  bounded surprise gating). This is a different inner
  objective and a different inner optimizer, not a
  re-ratio of those.

## Result (matrix8, Sun Nov 15, 2026 — v1 only, seed 0, d=64)

| Task | Omega v1 | Plain TTT | Transformer |
|------|----------|-----------|-------------|
| MQAR 2000 | 7.5% (loss 3.77, 485s, 91k params) | 14.2% | 46.7% |
| Copy 1500 | 12.6% (loss 2.69, 982s, 85k) | — | 80.3% |
| Char-LM 1500 | 8.88 ppl (36.0% next-char, 1967s, 92k) | 5.47 | 9.96 |
| Switch 2000 | 5.5% (loss 3.92, 511s, 91k) | 8.2% | 48.6% |

Source files: `results/torch-omega-{mqar,copy,charlm,switch}.json`.
Stable — no NaNs, no loss spikes — but weak on every task, and
slow (char-LM took 1967s, ~4x plain TTT's 499s).

**Verdict: KILLED (v1).** Every falsifier fails: MQAR 7.5% does not
beat plain TTT (14.2%), so the windowed update buys nothing on
recall — it is worse than the one-token update it was meant to
improve; char-LM 8.88 does not match TTT's 5.47, so it traded away
the one thing this family is good at; copy 12.6% and switch 5.5%
are near chance. The window did not hold multi-token associations
better, and the first-order approximation (inner gradient against
the detached previous state) may be part of why — but at toy scale
the honest read is that v1 is just a worse TTT that costs 2–4x the
compute. The v2/v3 ladder (polynomial feature maps, Muon-lite) was
not built: with v1 this far behind plain TTT, there is no evidence
either addition would close the gap, and the falsifier kills the
Omega-rule part here.
