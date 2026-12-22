# Scale ladder rung 1 — chunk 1 verdict: NOT a failure, a tau-mismatch eval artifact

**Date:** Nov 25, 2026 ~11:32 EST (chunk 1 finished on Thomas's PC) / diagnosis ~13:30 EST
**Result file:** `results/torch-comp101-charlm-d512-s12000-wt103-causal-warmup100-seq512-c1.json`
**Checkpoint:** `comp101-charlm-d512-causal-seq512-step3000.pt` (197MB, on the VM at `~/workspace/`)

## The alarming number

Chunk 1 (comp101, d=512, seq 512, WT-103, 3000 of 12000 steps, lr 2e-3,
warmup 100, causal, lattice, TTT, TF32 off, RTX 4060 Ti, 33088.7s):
- **Val 8.1157 / test 8.2686** (eval loss 2.0938, heldout acc 0.4023)
- Train loss 1.2304 (step 0: 9.167, step 2000: 1.265, step 3000: 1.218)
- TTT recon loss 51.92; stack ablation val 6.434 (BETTER than the full 8.116);
  lattice diag zero 27.74, ttt 8.13, mlp 23.68, ctrl 10.19.

Against the LR probe (Nov 23, same config, 500 steps, T4, lr 2e-3: val 3.826)
and the full-12k expectation (~2.1–2.3), 8.12 looks catastrophic. It is not.

## What the re-evaluation proved

**1. The 8.12 reproduces from the checkpoint — it is real, not a broken eval.**
CPU re-eval of the pulled step-3000 checkpoint (`scripts/reeval-chunk1.py`,
exact trainer eval: same model build, tau 0.1, same 10 batches seeded
90000+i): **val 8.1175, acc 0.4020** vs the trainer's 8.1157 / 0.4023.
The weights genuinely score 8.12 at tau 0.1. The eval path and the
checkpoint are faithful; nothing is stale or misloaded.

**2. The 8.12 is a premature-sharp-tau eval artifact — the model is healthy.**
Tau sweep on the same checkpoint (`scripts/tau-sweep-chunk1.py`, CPU,
same 10 val batches at each tau):

| tau | val ppl | val loss | acc |
|-----|---------|----------|-----|
| 0.1 (trainer's eval tau) | 8.12 | 2.094 | 0.402 |
| 0.5 | 3.77 | 1.328 | 0.609 |
| **0.868 (training tau at step 3000)** | **3.33** | **1.202** | **0.643** |
| 1.0 | 3.34 | 1.207 | 0.641 |

The 12000-step cosine anneals tau 1.0 → 0.1 over the whole run, so at step
3000 the model has only ever trained at tau ≥ 0.868 (LR still ~1.75e-3).
The trainer evaluates every chunk boundary at tau 0.1 — a temperature the
model has never experienced. The stack (the only tau-dependent part:
`_set_tau` touches only the stack mixers) cannot make sharp decisions yet,
so forcing tau 0.1 breaks it. The LR probe never had this problem: its
500-step schedule annealed tau to 0.1 by its end, so its eval matched its
training. The d=128 comp101 run (1500 steps) likewise ended at tau 0.1.

At its training tau, chunk 1 scores **val 3.33 — better than the 500-step
probe (3.83)** and on a healthy trajectory toward the ~2.1–2.3 expectation.
Val loss at tau 0.868 (1.202) is *below* the train loss (1.230): there is
no train/val gap at matched tau, i.e. **no overfitting**.

**3. The stack is healthy at training tau; it only breaks at sharp tau.**
Stack ablation (recall-only) at tau 0.868: val **6.24** vs full **3.33** —
the stack helps by ~2.9 ppl, exactly as at d=128 (full 4.16 < ablation
4.52). At tau 0.1 the same ablation is 6.43 vs full 8.12: the stack *hurts*
there. The stack flipped from helping to hurting purely because of tau.

**4. The TTT recon loss (52) is real but does not drive val.**
Recon is 52.12 at *every* tau (identical value — it is tau-independent,
as expected since `_set_tau` never touches the TTT). It degraded from 4.90
at the 500-step probe to ~52 at step 3000. But the lattice already routes
around it: zeroing the TTT tap changes val by 0.01 (8.116 → 8.127), while
zeroing mlp (23.68) or ctrl (10.19) hurts badly. So the TTT being broken
does not explain val 8.12, and it does not block the run — the stack
carries it. Why recon degraded 4.9 → 52 (training-time drift vs 4060 Ti
rounding) is an open question, worth a probe, but it is not the headline
problem. Note the lattice TTT tap was already a non-factor at d=128
(zeroing it: 4.161 → 4.162).

## Hypotheses ruled out

- **(a) Overfitting — no.** Val loss at matched tau (1.202) is below train
  loss (1.230). The model saw ~98M chars (18% of WT-103 train) once, in
  random-window batches keyed by step — a 16M model does not memorise that
  in one pass. The apparent train/val gap is entirely the tau mismatch.
- **(b) Eval artifact — no.** CPU re-eval reproduces 8.12 to 0.002 ppl.
  The eval is faithful; the *choice* of eval tau is the artifact.
- **(c) Hardware-rounding degradation — no, as the primary cause.** The
  weights reproduce exactly on CPU and score 3.33 at training tau. If the
  4060 Ti had corrupted the weights, they would be bad at every tau. A
  rounding contribution to the TTT recon drift cannot be excluded, but it
  is not what made val 8.12.
- **(d) The stack hurting at scale — no.** The stack helps (+2.9 ppl) at
  training tau. It only hurts at the premature sharp tau.

## Verdict

**Chunk 1 is HEALTHY. The 8.12 is a misleading intermediate number and
must NOT trigger the kill rule** — the kill rule (val > 2.6) applies to the
finished 12k run at tau 0.1, not to a chunk-1 eval at a tau the model has
not reached. At its training tau, chunk 1 is at val 3.33, ahead of the
probe, and the headline trajectory is intact.

## Recommendation: CONTINUE to chunk 2

- **Chunk 2 on the PC.** The checkpoint is already there, the idle-trainer
  + `--resume` setup is in place, and it costs no Kaggle quota (1.74h left,
  refresh Nov 28; a 3000-step chunk needs ~9.2h of GPU, so Kaggle cannot
  cover it before the refresh anyway). Kaggle after Nov 28 would also need
  the 197MB checkpoint uploaded as a dataset. The PC already restarted +
  shut down after chunk 1 per Thomas's instruction, so chunk 2 needs the PC
  on/idle again and `job.txt` updated to chunk 2 (steps 12000, `--resume`,
  `--stop-after 6000`, result `...-c2.json`). Do NOT launch chunk 2 from
  this diagnosis — it needs the go-ahead and the PC work.
- **Fix the chunk-eval protocol.** Record val at the *current training tau*
  alongside the tau-0.1 number for chunks 2–4. The training tau at the
  chunk boundaries is 0.55 (step 6000), 0.232 (step 9000), 0.10 (step
  12000) — so chunk 2's tau-0.1 number will still look alarming and chunk
  3's less so; only the finished run's tau-0.1 number is the kill-rule
  input. Judge intermediate chunks on the current-tau number.
- **Open question (not blocking):** why TTT recon degraded 4.9 → 52
  between step 500 and 3000. Worth a small probe (e.g. recon vs step on
  a T4 re-run, or key-magnitude diagnostics), but the lattice routes
  around the TTT, so it does not gate chunk 2.
