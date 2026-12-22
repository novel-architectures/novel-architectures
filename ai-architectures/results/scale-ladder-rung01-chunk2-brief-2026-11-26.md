# Scale ladder rung 1 — chunk 2 verdict: HEALTHY, on trajectory

**Date:** Nov 26, 2026 ~05:38 EST (chunk 2 finished on Thomas's PC) / diagnosis ~07:30 EST
**Result file:** `results/torch-comp101-charlm-d512-s12000-wt103-causal-warmup100-seq512-c2.json`
**Checkpoint:** `comp101-charlm-d512-causal-seq512-step6000.pt` (197MB, on the VM at `~/workspace/`)

## What happened

Chunk 2 (comp101, d=512, seq 512, WT-103, steps 5100–6000 of 12000, lr 2e-3,
warmup 100, causal, lattice, TTT, TF32 off, RTX 4060 Ti) finished cleanly:
exit 0, 900 steps executed in 10528.8s (~11.7 s/step), resumed from the
step-5100 checkpoint after the overnight stall. Final train loss 1.140
(down from 1.230 at chunk 1). The idle-trainer had waited out Thomas gaming
Cyberpunk 2077 the previous evening, restarted at 02:42 EST once the PC
had been idle, and exited cleanly after the job completed.

Trainer-reported numbers (eval tau 0.1 — the premature-sharp-tau artifact,
same as chunk 1):
- **Val 11.02 / test 10.94** (eval loss 2.399, heldout acc 0.344)
- Stack ablation val 6.12 (better than full at tau 0.1 — stack still hurts
  at sharp tau, as in chunk 1)
- TTT recon loss 34.31 (down from 51.92 at chunk 1)

## The real number: matched-tau re-evaluation

Tau sweep on the pulled step-6000 checkpoint
(`scripts/tau-sweep-chunk2.py`, CPU, same 10 val batches at each tau):

| tau | val ppl | val loss | acc |
|-----|---------|----------|-----|
| 0.1 (trainer's eval tau) | 11.02 | 2.399 | 0.344 |
| 0.3 | 3.59 | 1.279 | 0.622 |
| **0.55 (training tau at step 6000)** | **3.07** | **1.120** | **0.668** |
| 0.8 | 3.20 | 1.162 | 0.656 |
| 1.0 | 3.38 | 1.218 | 0.639 |

Val at training tau **improved 3.33 (chunk 1) → 3.07 (chunk 2)**, ahead of
the 500-step probe (3.83) and on trajectory. Val loss at matched tau
(1.120) is *below* the final train loss (1.140): no overfitting. The best
tau is the training tau itself (0.55 beats both 0.3 and 0.8), which is what
a healthy anneal looks like — the model is best exactly where it trained.

Stack ablation (recall-only) at tau 0.55: val **6.06** vs full **3.07** —
the stack helps by ~3.0 ppl, same as chunk 1 (~2.9 ppl). The stack is
healthy at training tau; it only hurts at the premature sharp tau 0.1.

TTT recon improved 52 → 34.3 between chunks 1 and 2, but remains far above
the 500-step probe's 4.90. It still does not drive val (the lattice routes
around the TTT tap), so it stays an open question, not a blocker.

## Verdict

**Chunk 2 is HEALTHY. No regression vs chunk 1, no NaN, no overfitting.**
The 11.02 is the same tau-mismatch artifact as chunk 1's 8.12 and must
NOT trigger the kill rule — the kill rule (val > 2.6) applies only to the
finished 12k run at tau 0.1.

## Chunk 3 launched

- `job.txt` updated on the PC: `--stop-after 9000`, result
  `...-c3.json`, everything else identical. "AI Trainer" task confirmed
  enabled; `start-now.txt` created and the task run at 07:26 EST.
- Trainer verified started and resumed from the step-6000 checkpoint.
  No games running at launch; PC had been idle ~2.8h.
- **ETA ~9–10h, done around 17:00 EST today (Nov 26).** Chunk 3's
  training tau at step 9000 will be 0.232, so its tau-0.1 number will
  still read high — judge it at tau 0.232, same as before.
- Next check: chunk-3 completion (step-9000 checkpoint + `...-c3.json`).
