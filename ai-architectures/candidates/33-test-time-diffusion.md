# Candidate 33 — Test-Time Diffusion (discrete denoising LM)

## Name
Test-Time Diffusion (masked discrete diffusion language model, iterative refinement at inference)

## Core mechanism (in plain words)
Every model in this run so far generates left-to-right, one token at a time, and never revisits a token it already produced. This candidate throws that away: generation starts from a sequence of ALL-MASK tokens and refines it over T steps. At each step the same small transformer looks at the whole partially-filled sequence, predicts every masked position at once, and unmasks the most confident tokens; the rest stay masked for the next step. The model conditions on its own current guess (self-conditioning), so each step is the model improving its own previous output — a self-improvement loop at inference time, not at training time. Training is the masked-diffusion objective: take a real sequence, mask a random fraction of tokens (uniform masking rate), train the model to predict the masked ones. That is the whole training change — one objective, no new architecture. The compute knob at test time is T (number of refinement steps), directly comparable to TRM's recursion depth: same model, more thinking per sequence. Two variants: (a) absorbing-state diffusion (mask token is the noise state, the standard MDLM/SEDD setup); (b) confidence-ordered unmasking with a small re-masking step — tokens the model later becomes unsure about get re-masked and re-predicted, so early mistakes are fixable instead of locked in.

## Why it could beat a transformer
- Global consistency is the one thing left-to-right models cannot do, and it is exactly what parity needs. Parity (len 32) is unsolved by everything in this run so far — every candidate fails it. Parity is a global constraint: flipping any one bit flips the answer, so a left-to-right model has to carry the running XOR perfectly in its state for 32 steps and never slip. A diffusion model sees the whole sequence at once and can propagate the constraint in both directions over T refinement steps: it can fix a wrong bit late, after seeing the rest. If ANY candidate in this batch is going to crack parity, it is this one — and cracking parity at toy scale would be the single biggest result of the run.
- It is also the most direct test of Thomas's recursive-intelligence goal at inference time: the model iteratively improves its own output. TRM recurses on a hidden state; diffusion recurses on the OUTPUT itself, which is inspectable, and each step is a full self-correction pass. A model that can refine its own answer is one step from a model that can refine its own reasoning.
- Published evidence the mechanism works: SEDD (Lou et al., 2024) showed discrete diffusion LMs match autoregressive models on standard LM benchmarks at matched scale; MDLM (Sahoo et al., 2024) simplified it to masked diffusion with a clean objective and showed it beats prior diffusion LMs and is competitive with AR models; LLaDA (Nie et al., 2025) scaled masked diffusion to 8B and matched LLaMA-3-8B on several benchmarks. The mechanism is real at scale — the open question is whether it wins at toy scale on OUR tasks (MQAR, copy, switch, parity), where the baselines are already strong (TRM+attn 85%+ on MQAR).
- It composes with what already works: the denoiser can BE a TRM+attn model — run the recursion inside each diffusion step, so the model gets both iterative refinement over the output and recursion over the hidden state. If MoR (candidate 28) also works, diffusion steps are another axis of per-token compute to allocate. The composition test (diffusion + TRM+attn denoiser) is the interesting one if the flat version shows promise.

## What it would fail at
- Diffusion LMs are SLOW at inference: T forward passes per sequence vs 1 per token for AR. At T=16 steps the compute is 16x a single forward pass — the comparison has to be at matched compute, not matched steps, or the win is fake. The falsifier below is written at matched compute for exactly this reason. If diffusion only wins when given 16x the compute, that is not a win.
- Diffusion models are known to be weaker than AR models on plain next-token LM at small scale (MDLM itself reports a perplexity gap vs AR at matched size). On charlm, diffusion may lose outright — and that is a real finding, not a bug: it would mean iterative refinement helps structured global tasks (parity, MQAR) and hurts free-form LM.
- The re-masking variant can oscillate: the model unmasks a token, loses confidence, re-masks it, unmasks it again, and never converges. If the unmasking schedule does not converge within T steps, the output is garbage — the smoke test below checks convergence, not just accuracy.
- MQAR is a retrieval task, and diffusion's strength (global consistency) may not help it: the answer is a copied value, and a left-to-right model that attends to the right key already does that well (TRM+attn 85.3-86.5%). Diffusion has to beat that number to matter on MQAR, and it might not — its real shot is parity, not MQAR.

## What would falsify it (a test that could kill it)
- Parity len 32 (the headline test): run masked diffusion with T=16 steps. If it solves parity (above 90%) where every other candidate in the run is at chance, keep it and promote it — that is a breakthrough result. If it is at chance like everything else, the global-consistency story is wrong at toy scale: demote it, do not kill it outright on parity alone, but note the failure plainly.
- MQAR (2000 steps, matched compute): diffusion with T steps vs TRM+attn at the same total forward-pass budget (T diffusion steps = T recursion depth). Bar: beat 86.5% (TRM+attn) at matched compute. If it is below the flat transformer (46.7%) at matched compute, kill it — iterative refinement is not worth the cost on retrieval.
- CharLM (1500 steps): if perplexity is worse than the flat transformer (9.96) at matched compute, note it as a failure on free-form LM — the candidate survives only as a structured-task specialist, and the spec must say so.
- Convergence (mandatory diagnostic): log the fraction of tokens re-masked per step and the number of steps to full unmasking. If the model oscillates (re-mask rate stays above 10% after step 8) or fails to fully unmask within T steps, that is a kill on the stability criterion even if accuracy looks fine on one seed — an inference procedure that does not converge is not a procedure.
- Ablation (mandatory): same denoiser architecture run as a plain autoregressive model (T=1, left-to-right) at the same steps and seed. Report both numbers side by side. If diffusion is worse than its own AR twin on MQAR and charlm, the refinement loop added cost for nothing.

## Prototype plan
- New file prototypes/torch_lab/diffusion.py:
  `MaskedDiffusion(nn.Module)` — wraps the existing small transformer from models.py (d=64, same as the rest of the run) as the denoiser. Adds a mask token to the vocab, a timestep embedding (T steps, sinusoidal), and self-conditioning: the denoiser input concatenates the current partially-filled sequence with the model's previous prediction (logits from the last step), so each step sees what it guessed before.
- Training objective (new function in train.py or a new script
  prototypes/torch_lab/train_diffusion.py): sample a masking rate r ~ Uniform(0, 1) per sequence, mask that fraction of tokens, loss = cross-entropy on masked positions only (the MDLM objective — simple, one line, no ELBO weighting). Train on the same tasks and steps as the rest of the run.
- Inference (new function in diffusion.py): start from all-mask, T=16 steps. Each step: predict all masked positions, unmask the top-k most confident (k = remaining / steps left), optionally re-mask the least confident previously-unmasked tokens (variant b). Log re-mask rate and steps-to-converge in the result JSON.
- Tasks, steps, LR: parity 1000 steps (headline), mqar 2000, copy 1500, switch 2000, charlm 1500 (secondary). Same LR schedule as the flat transformer baseline (AdamW, same LR) — the only change is the objective and the inference procedure, so the comparison is clean. T=16 for the headline runs; also run T=4 and T=32 once to show the compute scaling curve.
- Smoke test: T=4 on copy, 200 steps. Criteria: finite loss, the model unmasks everything within 4 steps, re-mask rate goes to ~0 by the last step. If it does not converge on copy, do not run the full matrix — fix the schedule first.
- Diagnostics: log per-step confidence (mean max-prob of unmasked tokens) and re-mask rate in the result JSON — a diffusion model that is confident and wrong is a different failure from one that is uncertain, and the numbers tell them apart.
- Cost control: T=16 steps = 16 forward passes per sequence at inference, so inference is ~16x the flat transformer. Training cost is the SAME as the flat transformer (one forward pass per training step — the diffusion objective is just a different loss on the same pass). This is the cheapest candidate in the batch to TRAIN and the most expensive to RUN, which is exactly the trade this run should be measuring.

## Sources
- Lou et al., "Score Entropy Discrete Diffusion" (SEDD), ICML 2024. Discrete diffusion LMs match AR models on standard benchmarks; the absorbing-state formulation this candidate uses.
- Sahoo et al., "Simple and Effective Masked Diffusion Language Models" (MDLM), NeurIPS 2024. Masked diffusion with a clean cross-entropy objective; the training recipe for this candidate (uniform masking rate, CE on masked positions only). Code: github.com/kuleshov-group/mdlm.
- Nie et al., "Large Language Diffusion Models" (LLaDA), 2025. Masked diffusion scaled to 8B, matching LLaMA-3-8B on several benchmarks; the scale proof that the mechanism is not a toy artifact.
- Shi et al., "Diffusion Language Models Are Versatile" / MDLM follow-ups on infilling and planning: diffusion's bidirectional context is why it can do global planning tasks that AR models struggle with — the parity argument in this spec.
- TRM+attn (candidate 19) and the flat transformer are the baselines this must beat — their numbers live in ai-architectures/results/ (MQAR 85.3-86.5% vs 46.7%, charlm 9.96 ppl). Parity (len 32) is unsolved by everything in the run — see ai-architectures/results/final-report.md.

## Result (fill in only after running it)

KILLED by its own falsifier (2026-11-15, seed 0, d=64, T=16 unless noted).
Prototype: ai-architectures/prototypes/torch_lab/diffusion.py +
train_diffusion.py (commits 42a55a50, 2299f87d). Denoiser: 2-layer
bidirectional transformer, learned positions, mask token, sinusoidal
timestep embedding, self-conditioning via previous logits.

- Parity 1000 steps: 51.4% (chance). Train loss 0.693 = ln 2 — nothing
  learned. Denoiser unmasks everything in step 1 (confidence 0.504) and
  never refines; T=4/16/32 identical. FAIL: global-consistency story
  wrong at toy scale. (torch-diffusion-parity.json)
- MQAR 2000 steps: 14.3% vs TRM+attn 85.3-86.5% and flat transformer
  46.7%. Below the flat transformer = KILL per this spec.
  (torch-diffusion-mqar.json)
- Copy 1500 steps: 14.3% at T=16, but 43.7% at T=4 and 12.9% at T=32.
  Train loss 0.92 — the denoiser LEARNS copy in training, but iterative
  refinement destroys its own predictions: more steps = worse.
  (torch-diffusion-copy-remask.json; smoke T=4/200 steps 10.6%)
- Switch 2000 steps: 11.0% at T=16 (T=4 11.6%, T=32 9.4%) vs transformer
  48.6% and TRM+attn 82.4%. More steps hurt here too.
  (torch-diffusion-switch-remask.json)
- CharLM 1500 steps: masked-recovery accuracy 14.9% at all T (not
  perplexity — not comparable to the AR 9.96). Train loss 3.26.
  (torch-diffusion-charlm-remask.json)
- AR twin (same denoiser architecture as plain AR, 2000 steps, seed 0):
  MQAR 46.7%, train loss 2.08 — reproduces the recorded baseline exactly.
  The refinement loop added cost for nothing on retrieval.
  (torch-diffusion-ar-twin-mqar.json)
- Stability: all runs converged, final re-mask rate 0.0 — no oscillation
  in the no-remask variant; the kill is on accuracy, not stability.
- Cross-check: an independent second implementation of the same spec
  (separate code, keys kept visible at target positions, sinusoidal
  positions) got MQAR 8.6% and parity 48.6% at the same steps/seed — same
  verdict. The failure is not an implementation artifact.

Lesson for the run: at toy scale the masked-diffusion objective learns
far slower than next-token training (train loss 3.65 vs 2.09 on MQAR at
2000 steps), and the refinement loop does not fix what training did not
learn — on copy it actively degrades it. Diffusion's headline shot was
parity; parity is still unsolved.

