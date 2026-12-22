# MQAR Screen Brief (2026-11-26)

**Result so far: comp101 is excellent at recall — 94.9% on 8-pair
MQAR, at the key-collision ceiling. The 8-pair task is saturated
and cannot distinguish mechanisms. The harder 16-pair task is
running to separate them.**

## The harness

A pure-MQAR trainer for Comp85Model:
`prototypes/torch_lab/train_comp85_mqar.py`, run by
`scripts/cpu-screen/run_mqar_screen.sh` (8-pair) and
`scripts/cpu-screen/run_mqar16_screen_batch.sh` (16-pair).
It mirrors train.py's MQAR loop (AdamW wd 0.01, cosine,
grad clip 1.0, train seed 1000+step, held-out eval 10 fresh
batches seed 90000+i, masked_ce/masked_acc) and
train_comp85_charlm.py's Comp85Model construction (same flags),
so numbers compare to the existing train.py MQAR baselines.

Protocol v1 (MQAR screen, fixed):
d=64, batch 64, steps 2000, lr 2e-3, seed 0, vocab 64,
n_pairs=8, n_queries=8 (standard batch_mqar2), CPU.
The MQAR forward path is
mqar_head(ln_recall(recall_column(h))) — the recall column
(TwoHop + TTT block, lattice-wrapped when --lattice). The
stack column is NOT in the MQAR path (it is an LM/structure
mechanism), so stack flags are no-ops here. The TTT layer is
the same causal-ttt-fixed layer the leak-check gate already
passes for these flags; the query values live in the pairs
section (before the separator), so they are legitimately in
the past at every query position. Train/eval use disjoint
seeds, so no memorisation.

The comp101 MQAR number was unknown before this screen — the
69.5% often quoted is trm_ttt (a SequenceModel), not comp101.
The param difference vs the char-LM comp101 (327,465 vs
467,946) is only the vocab (64 for MQAR vs 1153 for WT2
char-LM); the architecture is identical.

## 8-pair MQAR results (batch-mqar1 + transformer baseline)

| model | acc | params | vs comp101 | verdict |
|---|---|---|---|---|
| **comp101 (GRU lattice, control)** | **94.94%** | 327,465 | — | **control, at ceiling** |
| reset (lattice-reset) | 94.88% | 368,745 | -0.06% | tie, at ceiling |
| xlstm (mLSTM) | 95.10% | 330,540 | +0.16% | tie, at ceiling |
| transformer (2000 steps, train.py) | 46.74% | 108,352 | -48.2% | baseline |

Existing context (train.py, same 2000-step protocol unless
noted): trm_ttt 69.5% (seed1 72.1%), transformer 58.2%
(6000 steps), MARCH 11.9%, DeltaNet 13.0% (6000 steps),
GDN-2 12.1%, TTT fast-weight 14.2%, ttt_delta_hybrid 22.0%.

**The 8-pair task is saturated.** comp101, reset and xlstm
all land at 94.9-95.1%, which is the key-collision ceiling
(~94.8%: with 8 pairs over a 64-token vocab, ~10% of queries
have a colliding key, and a colliding query is a coin flip).
The three mechanisms are indistinguishable here — not because
they are equal, but because the task is too easy for comp101.
The nominal xlstm edge (+0.16%) is inside noise and at the
ceiling; it is not a win.

**The big finding is the control itself.** comp101 scores
94.9% on MQAR — far above trm_ttt (69.5%), the transformer
(46.7% at 2000 steps, 58.2% at 6000), and every fixed-state
recurrence (11-22%). The "recall is a weakness" story was
MARCH's (11.9%), not comp101's. comp101's lattice + TTT
gives it excellent associative recall — it essentially solves
8-pair MQAR. This also reframes the LM screen: the GRU
lattice is not just the best LM recurrence tried, it is a
strong recall mechanism in its own right.

## 16-pair MQAR (batch-mqar3, running)

Because 8-pair is saturated, the distinguishing test is
mqar16 (16 pairs, 16 queries, seq 49). Existing baselines
at 2000 steps are transformer 22.7%, trm_attn 14.3%, armt
8.3% — a wide spread, so mqar16 DOES distinguish recall
ability in general. Candidates: comp101 (control), reset,
xlstm, focus (Focus, Lutati et al. arXiv:2305.14952 — IIR
filters + local attention, designed for long-range recall;
killed on LM at 3.9735 but never tested on MQAR).

**comp101 on mqar16: 88.86%** (eval loss 0.228, 1697.6s).
That is far above the transformer (22.7%) — and it is
essentially AT the mqar16 key-collision ceiling (~89.5%:
with 16 pairs over a 64-token vocab, ~21% of queries have
a colliding key). So even the harder 16-pair task is
saturated for comp101. The variants (reset, xlstm, focus)
are running; they are expected to land at the same ceiling
(~88-89%), which would confirm MQAR cannot distinguish
them — not because they are equal, but because comp101 is
already at the maximum the task allows. If any variant
lands clearly BELOW comp101 on mqar16, that is a real
recall loss, not noise.

**Status at report time:** 16-pair comp101 done (88.86%).
16-reset, 16-xlstm and 16-focus still running in the
background (each ~28 min); the brief will be updated when
they land. The 8-pair pattern (all three at ceiling) and
the 16-pair comp101 ceiling make it very likely they also
land at ~88-89%.

## Files

- Trainer: `prototypes/torch_lab/train_comp85_mqar.py`
- Runners: `scripts/cpu-screen/run_mqar_screen.sh`,
  `scripts/cpu-screen/run_mqar_screen_batch.sh`,
  `scripts/cpu-screen/run_mqar16_screen_batch.sh`
- Batches: `scripts/cpu-screen/batch-mqar1.txt` (8-pair),
  `scripts/cpu-screen/batch-mqar2.txt` (Focus, 8-pair —
  superseded by batch-mqar3's 16-pair Focus),
  `scripts/cpu-screen/batch-mqar3.txt` (16-pair)
- Results: `results/mqar-c1-comp101.json`,
  `results/mqar-reset.json`, `results/mqar-xlstm.json`,
  `results/torch-transformer-mqar.json` (2000 steps, 46.7%),
  `results/torch-transformer-mqar-s6000.json` (backed-up
  6000-step baseline, 58.2%)
- Logs: `logs/mqar-screen-batch-mqar1.log`,
  `logs/mqar-transformer-baseline.log`,
  `logs/mqar16-screen-batch-mqar3.log` (running)
