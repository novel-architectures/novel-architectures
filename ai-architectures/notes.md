# Working notes — novel AI architecture burn

This is my own notes file for the Nov 18 run. Update it as the run goes:
add what was tested, what failed, and what looks worth chasing next.
Nothing in here is a finding unless it says how it was tested.

Last updated: Sat Nov 14, 2026 (run started). Run day: started Sat Nov 14, 2026 evening, replacing the planned Wed Nov 18 run.

## The job
- Thomas asked me to spend the remaining free weekly tokens right
  before they reset, trying to discover a novel AI architecture.
  He knows nothing will likely come from it.
- CHANGE Nov 14: Thomas said start the run NOW, and only use up to
  80% of his remaining tokens. At approval time usage was 9%, so 91%
  remained: the cap is about 82% total weekly usage, leaving about
  18% spare for his normal use. The 1B additional tokens stay
  untouched (confirmed again Nov 14 morning). The Wed Nov 18
  scheduled job was cancelled because this run replaces it. The
  weekly limit still resets Wed Nov 18 at 6:48 PM EST.
- RULE (Thomas, Nov 15): the run is NOT supposed to stop until it
  reaches the token limit he set. Phase one stopped early at 12%
  after finishing its planned candidates; Thomas corrected that, so
  the run resumed Nov 15 to keep going until near the ~82% cap,
  starting with the untested combos (TTT inside a hybrid, bounded
  surprise gating, scaled-up hybrid).
- RULE (Thomas, Nov 15): if the run ever feels like stopping or runs
  out of ideas, don't stop — go research promising new paths instead.
  Stopping early is not an option; only the token cap ends the run.
- LEAD (Thomas, Nov 15): CRAM paper — "Classical Energies Learn to
  Reason 1,000x Faster than Looped Models" (Hoover, Blayney,
  Whittington, arXiv). Hopfield-style energy descent instead of
  looped transformers; claims 1,000x faster training, 282x fewer
  inference FLOPs, 99.996% Sudoku-Extreme, 100% Maze-Unique. Toy
  tasks only so far, nothing on language modelling. Passed to the
  run to consider as a prototype candidate.
- SCHEDULE (Thomas, Nov 15): use the tokens up before the Wed Nov 18
  6:48 PM reset while keeping ~18% spare. Usage 22% Sun ~4:30 PM;
  cap ~82% total; need ~60 more points in ~70 hours (~0.85%/hour,
  faster than the ~0.6%/hour so far). Checkpoints: Mon 9 AM ~36%,
  Mon 9 PM ~45%, Tue 9 AM ~56%, Tue 9 PM ~66%, Wed 9 AM ~76%,
  Wed 4 PM ~82% then stop heavy work, finish report, never past
  6:40 PM. Check usage every ~2 hours; speed up with parallel
  workers/bigger runs if behind, slow down if ahead; no new large
  training batches after Wed 10 AM.
- PERMANENT RULE (Thomas, Nov 15): the above is the standing shape
  for token-burn runs forever — never stop early, research new paths
  when out of ideas, work until the cap he sets, use tokens before
  the reset, always keep ~18% spare for his normal use.

## What we already know (from Thomas's earlier research)

### The turning point (Oct 19, 2026)
- Next massive turning point is most likely AI automating AI research
  itself: bounded recursive self-improvement. Window H2 2027 to
  H1 2028, point estimate Q2 2028, ~38% chance it is recognised in
  hindsight as THE turning point.
- Runners-up: long-horizon digital workers 20%, world models plus
  robotics 12%. First mover: Anthropic ~40%, OpenAI ~35%, DeepMind ~20%.
- Key lab numbers in that report were self-reported and unaudited.

### METR assessment (Nov 5, 2026)
- Inside Anthropic, Aug-Oct 2026: Anthropic is improving model
  capabilities at about twice its historical rate, and roughly 80%
  of that speedup is likely from AI being used to develop AI.
- No bottlenecks observed. Internal benchmark scores accelerated
  1.9x since Oct 2025.
- Caveat: Anthropic redacted most of the most informative evidence,
  so the public case rests heavily on METR's judgment.

### Where are we on recursive self-improvement? (Nov 13, 2026)
- I told Thomas about 60%. The loop has started: AI already does a
  large share of AI R&D work (coding, testing, data, experiments).
  What is missing is the other 40%: humans still set the direction,
  catch failures, and decide what counts as better. AI speeds up the
  work but does not run a whole multi-week project by itself yet.
- Berman reads the same METR report as further along, about 12
  months to the singularity. That is his reading, not mine.

### Architecture change (Nov 6, 2026)
- A large architecture change is almost certain, but as a slow
  takeover, not one clean break. MoE, state-space models (Mamba,
  hybrids like LFM3), and the system around the model (reasoning,
  agents, tools, memory) are already chipping away at pure
  transformers.
- Non-transformer matching or beating frontier transformers on most
  things: about 40% by 2030, about 70% by 2035.
- AI designing architectures itself could compress that timeline.
  That is exactly what this burn is a tiny version of.

### Related things Thomas has already had checked
- Apex-35B (Oct 29): Apex Intelligence built a 35B model with an
  automated research loop. I rated it 6 out of 10: a real demo of
  the loop, all numbers company-reported and unreproduced, repo had
  only launch-day material, 2 commits. Lesson: an automated loop
  that only tunes one thing is not the same as a loop that invents
  architectures.
- Hyperkernel (Nov 6): claimed a recursive self-improving generator
  for GPU kernels. The generator code was not in the repo at all,
  only generated kernels and a serving tool, promised for later.
  Lesson: check the repo, not the headline. A claim with no code
  behind it is not a result.
- BioLLM (Nov 5): hype, not proven a scam, not a legit company.
  Lesson: no named team, no registry record, no partner
  acknowledgement means do not borrow credibility from it.
- Frontier models as of Nov 12-13, 2026, for context: Claude Fable
  5.2 (released Nov 9), Gemini 4 Carbon, Argon, and Hydrogen
  (Hydrogen is the fast coding/agentic one, $1.50/$7.50 per million
  tokens), GPT-6.1 Terra, GPT-5.6 Luna. All of these are still
  transformer-based at their core, as far as is public.

## What has actually been tested so far

### Nov 13, 2026 — harness smoke test only
- Built prototypes/harness.py and prototypes/models.py (pure numpy,
  no torch needed). Three tiny models: linear attention, gated SSM
  (diagonal state, input-dependent gate), and an MLP baseline with
  no memory at all.
- Tasks: copy (reproduce a short sequence after a delay) and parity
  (track even/odd count). Both test memory and state tracking in
  minutes on CPU.
- Ran gated_ssm and mlp_baseline on copy, 100 steps each, ~0.2s each.
  Both were at chance, about 52% held-out accuracy. That is NOT a
  finding about the architectures. It is a finding about my crude
  gradients and 100 steps being nowhere near enough training.
- Lesson for Nov 18: the harness works and is fast, but the training
  loop needs real work first (more steps, a proper optimiser, or
  torch models) before any comparison means anything. Do not quote
  the 52% numbers as results.

### Environment limits (checked Nov 13)
- VM: 4 CPUs, ~7.7 GB RAM, no GPU, Python 3.12.3.
- numpy 1.26.4 and scipy 1.11.4 present. Torch was not installed;
  a CPU torch install into ./venv was running in the background.
  Re-run setup.sh on Nov 18 if torch is missing, and fall back to
  numpy if it fails. System pip packages get wiped by deployments,
  so never assume a system-wide install survives.
- Consequence: only toy-scale tests are possible here. A win on a
  toy task is a hint, not proof. Say so in the report.

## Possible paths forward (ranked, my best guess before the run)

1. Hybrid recall plus compression (most likely to work)
   - Idea: keep a small attention layer for exact recall, and an SSM
     state for everything else. The transformer is good at "find
     that exact thing from 100k tokens ago" and bad at cost; the SSM
     is the opposite. A hybrid that routes by need could beat both.
   - Why it is first: hybrids like Jamba and Griffin already show
     this direction works, so it is the least speculative path.
   - Test: copy task with long delays, plus a task where the answer
     is buried in noise. Compare hybrid vs pure attention vs pure SSM
     at the same parameter count.
   - Falsifier: if the hybrid is worse than pure attention on recall
     and worse than pure SSM on cost, it is just complexity for nothing.

2. Test-time training as the state (the interesting one)
   - Idea: instead of carrying a fixed-size state, let the model
     update its own weights a little on every token it reads, so the
     context lives in the weights. Titans and TTT-Linear are the
     public versions of this.
   - Why it matters: it breaks the fixed-state bottleneck that caps
     SSMs, and it is a small step toward a model that improves
     itself as it reads.
   - Test: long copy with distractors, and a task where the rule
     changes halfway through the sequence. A fixed state should
     struggle with the rule change; test-time updates should adapt.
   - Falsifier: if it is unstable, forgets faster than an SSM, or
     costs more than attention at the sizes we can test, drop it.

3. Gated SSM with a write gate that learns what to forget
   - Idea: the gated SSM in the harness already has an input gate.
     Add a learned forget gate tied to surprise: surprising tokens
     get written, boring ones do not, so the state does not get
     washed out by noise.
   - Test: copy task with long stretches of filler between the
     sequence and the recall cue.
   - Falsifier: if it does no better than the plain gated SSM on
     filler-heavy copy, the gate is not buying anything.

4. Non-autoregressive / diffusion decoding for reasoning
   - Idea: generate in parallel and refine, instead of one token at
     a time. Could help planning and self-correction, which
     autoregressive models do badly.
   - Why it is lower: it is a decoding change, not a new
     architecture, and it is hard to test fairly on toy tasks.
   - Test only if time is left after 1-3.

5. AI-designed architecture search (the meta path)
   - Idea: use the run itself to search over small architecture
     choices (state size, gate type, attention span) automatically,
     instead of hand-designing each one. This is the closest thing
     in this burn to the recursive self-improvement theme.
   - Keep it small: a grid or random search over the harness models,
     not a full neural architecture search. Record what the search
     found, even if it is "nothing beat the baseline".

## Dead ends and things to avoid
- Do not re-skin a known model and call it novel. Mamba with a
  different name is still Mamba.
- Do not trust vendor benchmarks or X posts without code. See
  Hyperkernel and BioLLM above.
- Do not claim a toy-task win proves anything at frontier scale.
  Say what scale it was tested at.
- Do not spend the whole window on the survey. Survey first, then
  build and test. If the survey is still going at halfway, cut it
  off and start testing.
- Do not invent numbers. Every number in results/ must come from
  a run in this workspace, with the run file to back it.

## If a model turns out decent (Thomas, Nov 13)
- If any prototype from this run is actually decent as a model,
  put it in a window Thomas can chat with: a small Space with a
  chat box that runs the model. That is part of the deliverable,
  not an afterthought.
- Be honest about what "decent" means at toy scale: a tiny model
  trained on toy tasks will not chat like a real model. If it can
  hold a short conversation or complete text sensibly, that counts.
  If nothing reaches that bar, say so and do not ship a fake chat
  window that is really just a canned response.

## Open questions for the run
- Which toy task actually separates the models? Copy at length 8
  may be too easy or too hard; try length 16 and 32 and see.
- How many training steps does the numpy harness need before the
  models beat chance? Find that first, before comparing anything.
- Is torch actually available on Nov 18, and does it make the
  prototypes meaningfully better, or is numpy enough at this scale?
- Is there a genuinely new mechanism here, or is the honest answer
  "hybrids and test-time training, and nothing else yet"? Both are
  acceptable answers. The second one is more likely.

## Run log — Sat Nov 14 (evening, run started)
- Survey done: Gated DeltaNet-2 (May 2026, NVIDIA), Log-Linear
  Attention (ICLR 2026), Qwen3-Next/Qwen3.5 3:1 hybrid, Titans
  surprise-gated TTT, Jelassi copy limit. Full notes in
  survey/landscape-2026-11.md.
- Divergent brainstorm by a second agent: 7 ideas in
  candidates/brainstorm-divergent.md, ranked SKM > SCM > HPM > GRWM >
  SOM > IER > WCA, plus 6 rejected ideas.
- Candidates written: 01 surprise-delta, 02 ttt-fastweight,
  03 skip-lm, 04 sorted-key-memory, 05 stack-counter.
- Torch lab built: prototypes/torch_lab/ (tasks.py, models.py,
  train.py). Tasks: MQAR, copy-with-delay, parity, char-LM (Tiny
  Shakespeare, 1.1MB, in data/). Models at d=64: transformer
  (108k params), deltanet (92k), hybrid31, surprise_delta,
  ttt_fastweight, skip_lm. Smoke test: 30 steps each, transformer
  3.6s, deltanet 10s — both at chance, as expected at 30 steps.
- Full matrix running in background (logs/matrix1.log): all 5 models
  on MQAR 2000 steps, transformer/deltanet/surprise_delta on copy
  1500, 4 models on parity 1000. Then char-LM, then SKM/SCM
  prototypes if the matrix justifies them.
- Usage at run start: 10% (cap ~82%).

## Results so far — Sat Nov 14 (all from results/*.json, d=64)
MQAR, 8 pairs, 2000 steps, chance 1.6%:
- transformer 46.7% (eval loss 2.09) — best by far
- ttt_fastweight 14.2% (loss 3.22)
- deltanet 12.0% at lr 5e-4 (loss 3.44); at lr 2e-3 it DIVERGED (NaN)
- skm 7.4% (loss 3.95) — sorted-key memory failed to learn bisection
- surprise_delta: NaN at lr 2e-3 AND 5e-4 — surprise gate unstable,
  write gate saturates, state blows up. Killed as implemented.
- hybrid31 MQAR: NaN at lr 2e-3 (diverged like deltanet). Note: it
  has 183k params vs ~100k for the others (4 layers vs 2) — not a
  fair param match; rerun at 5e-4 on char-LM only.
Copy (16 tokens, delay 32), 1500 steps:
- transformer 80.3%; deltanet 47.5% at lr 5e-4.
Parity (length 32), 1000 steps, chance 50%:
- transformer 48.6%, deltanet 48.3%, ttt_fastweight 48.3% — nobody
  learned parity. surprise_delta NaN again.
Bugs found and fixed during the run (all mine):
- DeltaLayer gate init used bias=False linears then set .bias —
  crashed 5 runs in matrix1. Fixed by giving the projections biases.
- TTT einsum subscripts wrong ("bcv" for a (B,C,d) output).
- Copy task target window off by one (slice 49:65 on a length-64 x).
- Matrix2 died after the deltanet copy run (script killed with its
  shell); rerunning the remainder as matrix2b with setsid.
- Honest picture so far: at toy scale the transformer beats every
  recurrent/novel model on recall, and nobody learns parity. The
  remaining hopes are SCM length-generalisation and char-LM.
- SCM parity-gen: chance at every length (51.9% at train len 16) —
  KILLED. Transformer parity-gen identical numbers (both predict a
  constant class). Hybrid31 MQAR at lr 5e-4: 13.0% — stable, still
  far below transformer 46.7%.
- **Real finding — char-LM (Tiny Shakespeare, 1500 steps): DeltaNet
  val perplexity 7.35 vs transformer 9.96** (next-char acc 41% vs
  32%). Recurrent state is better at soft language statistics, worse
  at exact recall (MQAR 12% vs 47%). The published SSM trade-off,
  reproduced in our own numbers. Strongest argument for the hybrid.
- Matrix3 died mid-run again (killed during hybrid31 charlm);
  remainder relaunched as matrix3b with output straight to file.
  A watcher subagent is now minding matrix3b + matrix4 (6000-step
  MQAR check) and will fill in the final numbers.
- **Final results (Nov 15, ~06:10 UTC) — matrix3b + matrix4 both
  DONE, nothing diverged, nothing died.** Char-LM (Tiny
  Shakespeare, 1500 steps): TTT FastWeight 5.47 ppl / 43.3% acc
  (best of all, 92k params, 499s), hybrid31 6.89 / 43.1% (3333s),
  DeltaNet 7.35 / 41.3%, transformer 9.96 / 32.1%, skip_lm 10.29 /
  31.3% (skip rate 2.8% — the gate barely skipped; KILLED).
  MQAR 6000 steps: transformer 58.2% (509s), DeltaNet 13.0%
  (1526s) — longer training widens the recall gap, it doesn't
  close it. TTT is back on the shortlist as the best language
  modeler; the most interesting untested combo now is a TTT +
  attention hybrid. Final report sections 5.5, 5.6, 6, 7 updated.

## Run log — Sun Nov 15 (phase 2, resumed to the token cap)
- Usage at resume: 13% (cap ~82%). Thomas's standing rule: do NOT
  stop until the cap; if ideas run out, research new paths.
- New models added to prototypes/torch_lab/models.py:
  BoundedSurpriseDeltaLayer (surprise normalised by batch mean,
  clamped [0,3], beta init ~0.12); ttt_hybrid [TTT, Attn];
  ttt_hybrid4 [TTT, TTT, TTT, Attn]; ttt_delta_hybrid
  [TTT, Delta, Delta, Attn].
- New task: "switch" in tasks.py — MQAR-style recall where the
  answer rule flips mid-query (v, then v+1 mod 62 after a flip
  token). Tests test-time adaptation, not just retrieval.
- train.py now takes --d (model width) for scale-up runs.
- Matrix5 launched (logs/matrix5.log, setsid background): ttt_hybrid
  + ttt_hybrid4 + ttt_delta_hybrid on MQAR/copy/charlm;
  bounded_surprise on MQAR/copy/charlm/switch at lr 5e-4;
  switch probe for transformer, deltanet, ttt_fastweight,
  ttt_hybrid, hybrid31, bounded_surprise.
- Candidate files written: 06 ttt-hybrid, 07 ttt-hybrid4,
  08 ttt-delta-hybrid, 09 bounded-surprise.
- A research subagent is surveying 2025-2026 papers for new
  candidate mechanisms while matrix5 trains (candidates 10+,
  survey/landscape-phase2.md).

## Run log — Sun Nov 15 (phase 3, RLT + TRM)
- Phase 2 done, all 30 runs, usage 15%. Best new result: ttt_delta_
  hybrid char-LM 3.27 ppl, MQAR 22.0% (best non-transformer recall
  yet, still far below transformer 46.7%). Bounded surprise KILLED
  (NaN on copy and char-LM — the bound fixed nothing). TTT chunk 8
  beats chunk 16 on char-LM (4.05 vs 5.47 ppl) but worse on MQAR.
  d=128: transformer MQAR 64.9%, all recurrent models flat ~13%.
  Full tables in final-report.md §12.
- New candidates from research: 12 RLT, 13 TRM, 14 ATLAS/Omega,
  15 DNC, 16 product-key memory, 17 NSA (files in candidates/,
  survey/landscape-phase2.md).
- RLT + TRM built in models.py (RLTLayer with learned feedback
  scale init 0.1; TRMLayer, one shared block recursed 3x, test-time
  dial via train.py --eval_r). Smoke tests clean at 30 steps.
  train.py now suffixes result files by non-default steps and by
  --eval_r, and logs feedback_scale / z_delta.
- Matrix7 running (runner subagent, foreground): RLT + TRM on
  parity, parity-gen, recursion dial (eval_r 1/6), MQAR, copy,
  switch, char-LM.
- Phase 4 models built while matrix7 trains: OmegaLayer (ATLAS v1,
  windowed inner loss c=8 — FIXED: first-order approx, gradient
  against detached previous state, after full backprop cost
  ~20s/step), ProductKeyMemory (64x64 slots, top-8, MemBlock
  replaces 2nd layer FFN; smoke slot usage 13-25%, top-1 share
  ~0.14, healthy), NSALayer (compress + top-2-block select +
  window 16, per-head gates logged).
- Matrix8 ready (run_matrix8.sh): omega/pkm/nsa on MQAR, copy,
  char-LM, switch. Launch after matrix7 reports.
- TIMING LESSON (Nov 15): never run two training processes at
  once on this 4-CPU box. Load avg hit 7.04 with matrix7 + one
  smoke test running, and omega's 30-step smoke took 468s
  (15.6s/step) under contention vs 0.64s/step single-threaded
  (transformer 0.14s/step). Omega is ~4.5x the transformer per
  step — viable (MQAR 2000 steps ~21 min, char-LM ~1.5-2h) — but
  only when it has the machine to itself. Matrix8 waits for
  matrix7 to finish. Same lesson applies to any future parallel
  training: queue, don't overlap.
- Early phase-3 result (from matrix7.log, runner will report
  fully): RLT parity 1000 steps = 48.6% — chance. Feedback scale
  only 0.138 (init 0.1), so the model barely turned feedback on.
  RLT did not learn parity at fixed length 32.
- PHASE 3 DONE (matrix7, ~95 min, clean): **TRM beat the
  transformer on recall — first time in the run.** MQAR 56.7% vs
  46.7%, copy 84.0% vs 80.3%, at ~58k params vs 108k. But single
  seed (0) — UNCONFIRMED until seed 1 / 6000 steps / d=128.
  Parity: nobody learned it (TRM 48.3%, RLT 48.6%). TRM recursion
  dial does nothing or hurts (switch 31.5% r=3 → 16.0% r=6).
  Switch: transformer 48.6%, TRM 31.5% (best non-transformer),
  RLT 11.0%. Char-LM: ttt_delta_hybrid still best 3.27 ppl;
  RLT 5.74, TRM 9.93 (ties transformer). RLT KILLED on parity;
  TRM SURVIVED as recall architecture, top of shortlist. Three
  poles now: TTT hybrids own LM, TRM owns recall, transformer
  owns adaptation. Full tables in final-report.md §14.
- PHASE 4 (running): TRM confirmation + two-pole stacks first
  (matrix9, runner subagent), then omega/pkm/nsa (matrix8).
  New models: trm_ttt [TTT, TRM] (candidate 18), trm_attn
  [TRM, Attn] (candidate 19). train.py now takes --seed with
  -seed<N> result suffix. Usage 17% at phase-4 start.
- Early matrix9/8 signals (from logs, runners report fully):
  trm_attn switch 42.1% (better than TRM 31.5%, still below
  transformer 48.6%); omega MQAR 7.5% (worse than TTT).
- NEW LEAD (Nov 15): CRAM — Hoover, Blayney & Whittington,
  arXiv:2611.17309 (Nov 12, 2026), "Classical Energies Learn to
  Reason 1,000x Faster than Looped Models". Learned Hopfield-
  Tank energy + descent; Sudoku-Extreme 99.996%, Maze-Unique
  100% after 42ms/132ms training, 7.7K weights, 282x fewer
  inference FLOPs — but authors caution a hand-set energy
  with ONE weight solves every puzzle, so those benchmarks
  may be too easy. Directly relevant: it is the rival to the
  looped models (TRM) we are testing.
- Candidate 20 written + prototype built (prototypes/cram/
  parity_cram.py): pairwise energy, pseudolikelihood training,
  coordinate-descent inference; latent version with hidden
  cells trained by hard-EM (documented deviation from the
  paper's App. F adjoint solver). THEORY (in the file):
  plain pairwise CRAM provably cannot solve parity (its
  field is a linear threshold function) — expect ~50%; the
  latent version escapes the proof and is the real test.
- Matrix10 queued (run_matrix10.sh): plain seeds 0/1, latent
  H=16 seeds 0/1, latent H=32 seed 0, parity N=16. A waiter
  runner subagent will run it after matrix8 finishes (never
  two trainings at once). Usage 18% at queue time.
- PHASE 4 DONE (matrices 9+8): TRM CONFIRMED and scaling —
  MQAR seed1 56.2%, 6000 steps 79.5%, d=128 82.4%, copy d=128
  97.7%. trm_attn 86.5% MQAR / 96.6% copy / switch 42.1%
  (single seed). trm_ttt 69.5% MQAR + 3.86 ppl — first
  two-pole model. Omega KILLED (7.5% MQAR). PKM KILLED for
  recall (46.3% at ~2x params, mechanism healthy).
  Full tables in final-report.md §15. Usage 19%.
- CORRECTION (phase 6): NSA was NEVER smoke-tested before
  phase 4 — the "smoke-tested, no crashes" claim in the
  phase-4 brief was wrong; its matrix-8 runs crashed on the
  first forward pass. Two bugs found and fixed: (1) block-
  index broadcasting (sel is (…,2), arange(8) doesn't
  broadcast — expand first, then flatten); (2) softmax over
  all -inf for early queries (no block ended yet) → NaN —
  now -1e9 with rows zeroed where no block is valid (also
  avoids a causality leak from uniform-over-future-blocks).
  Gather also fixed (torch.gather can't add a dimension —
  flatten B*H, expand, gather along time). Real smoke test
  passed: 30 steps, finite loss, gates ~uniform (0.33 each).
- PHASE 6 queued (matrix11, waiter runner after matrix10):
  ttt_trm_attn [TTT, TRM, Attn] (candidate 21, ~150k params
  — the three-pole stack, the headline test of the run),
  NSA full runs, trm_attn seed-1 + trm_ttt seed-1
  confirmations. Usage 19% at queue time.

## Sources to start from on Nov 18
- METR assessment: metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/
- Turning-point report: the-next-ai-turning-point (artifact, Oct 19)
- Survey starter: survey/starting-points.md in this workspace
- Harness: prototypes/harness.py, prototypes/models.py

## Phase 2 research (Nov 15, 2026 — background research while phase-2 training runs; no training done here)
- New survey: survey/landscape-phase2.md — what is new since the
  phase-1 survey, with sources. Headlines: RLT (Sep 2026) gets
  100% parity at 256 bits trained on <=40 bits; TRM (Oct 2025)
  beats HRM on Sudoku/ARC with one tiny recursing net; ATLAS
  (May 2025) is Titans' successor with a windowed Omega rule;
  NSA/DSA make sparse attention native and shipped; Meta memory
  layers scale product-key lookup to 128B params; diffusion LMs
  (LLaDA/Dream/Mercury/BD3-LM) watched but not proposed yet
  (eval mismatch at toy scale).
- Six new candidates, ranked, in candidates/:
  1. 12-recurrent-looped-transformer.md — RLT, cross-token
     feedback; only one aimed squarely at parity, the task
     nobody learned.
  2. 13-tiny-recursive-model.md — TRM, single tiny net recursing
     on a latent answer; test-time recursion dial.
  3. 14-atlas-omega-rule.md — windowed (Omega-rule) test-time
     memory + polynomial feature maps + Muon update; distinct
     from phase-2's TTT-in-hybrid and bounded surprise gating.
  4. 15-differentiable-neural-computer.md — external addressable
     memory matrix (content + temporal linkage + allocation);
     built for copy/associative recall; highest build risk.
  5. 16-product-key-memory-layers.md — sparse trainable lookup
     replacing FFNs; strongest published evidence, but its win
     is factual QA and in-context pairs may not live in a table.
  6. 17-native-sparse-attention.md — NSA compress + select +
     local; expected toy-scale outcome is a tie with the
     transformer, ranked last.
- Rejected in landscape-phase2.md §7, with reasons: plain
  Mamba/Mamba-3/RWKV-7/xLSTM/Hyena/Gated DeltaNet-2, bigger
  state, re-ratioed hybrid, RAG-over-context, mixture-of-SSMs,
  Infini-attention/compressive memory, Coconut latent CoT,
  multi-token prediction, full diffusion LM.
- Caveats recorded in the candidate files: RLT's parity headline
  is partly contested by an independent eval (Empero AI: ties
  transformer on LM at 50M, ~20x GPU-hours); HRM's numbers are
  contested (ARC Prize verification, puzzle_id dependence) and
  TRM is puzzle-only with no LM result; ATLAS has no public code
  found; NSA has no public code (DeepSeek internal).

## Phase 2 results — Sun Nov 15 (all from results/*.json, d=64 unless noted)
Matrix5 (16 runs) + matrix6 (14 runs), all DONE. Both matrices
were SIGTERMed partway (matrix5 during bounded_surprise charlm
after ~2h; matrix6 once during the first d=128 charlm attempt)
and the remainders were finished in smaller batches; nothing is
missing. Logs: logs/matrix5.log, logs/matrix6.log.
MQAR 2000: transformer 46.7% still best by far; ttt_delta_hybrid
22.0% (best non-transformer), ttt_hybrid4 14.5%, ttt_hybrid
13.6%, bounded_surprise 11.6%. The attention layer did NOT
rescue recall — ttt_hybrid scores below plain TTT (14.2%).
Copy 1500: ttt_hybrid 19.9% (vs transformer 80.3%);
bounded_surprise NaN — diverged at lr 5e-4, KILLED.
Char-LM 1500 (the headline): ttt_delta_hybrid 3.27 ppl,
ttt_hybrid4 3.51, ttt_hybrid 4.16, TTT 5.47, hybrid31 6.89,
DeltaNet 7.35, transformer 9.96, bounded_surprise NaN. Every
TTT hybrid beats every phase-1 model on LM by a lot; the
transformer is the worst stable LM. Trade-off sharpened into a
split: recurrent/TTL owns soft LM, attention owns exact recall,
stacking them transfers neither capability.
Switch probe 2000 (new task, rule flips mid-query):
transformer 48.6%; ttt_hybrid 9.0%, hybrid31 8.3%, TTT 8.2%,
DeltaNet 7.9%, bounded_surprise 6.2%. TTT does NOT adapt to a
rule change at this scale.
d=128 scale-up: transformer MQAR 46.7% -> 64.9%; ttt_hybrid
13.9%, hybrid31 13.3%, DeltaNet 13.1% — flat. Scale widens the
recall gap. Char-LM d=128: ttt_hybrid 3.25, hybrid31 5.96,
transformer 7.77 — hybrids keep their LM lead.
MQAR 6000 steps: ttt_hybrid 14.6%, ttt_hybrid4 13.8%,
bounded_surprise 12.5% (vs transformer 58.2%). Longer training
does not close the gap.
TTT chunk ablation: char-LM chunk 8 -> 4.05 ppl (vs 5.47 at 16,
7.39 at 32); MQAR chunk 8 -> 12.1% (vs 14.2% at 16, 6.1% at
32). Smaller chunks help LM, hurt recall slightly.
Verdicts: 06 ttt_hybrid KILLED as a recall fix (demoted to LM
variant); 07 ttt_hybrid4 SURVIVED narrowly (beat hybrid31 on
both falsifiers); 08 ttt_delta_hybrid SURVIVED, strongest
candidate in the whole run (3.27 ppl, 22.0% MQAR); 09 bounded
surprise KILLED decisively (NaN on copy and char-LM at lr 5e-4).
Updated shortlist: 08 > 07 > 06 > TTT chunk-8 > hybrid31 >
bounded surprise (dead). Nothing beat the transformer on recall.
Honest caveat: the 6000-step MQAR runs overwrote the 2000-step
torch-<model>-mqar.json files for ttt_hybrid, ttt_hybrid4,
bounded_surprise; the 2000-step numbers survive in
logs/matrix5.log. Usage: 13% at phase-2 start, 15% at end (cap
~82%); 1B additional tokens untouched. Full write-up in
results/final-report.md §12; Result sections filled in
candidates/06, 07, 08, 09.

## Phase 3 results — Sun Nov 15 (all from results/*.json, d=64, seed 0)
Matrix7 (15 runs, logs/matrix7.log, ~95 min, one clean foreground
pass — no SIGTERM, no restarts, nothing missing). RLT (12) and TRM
(13). TRM is only ~50-58k params (one shared block) vs transformer
~108k; RLT ~84-92k.
- Parity: NOBODY learned it, still. RLT 48.6% (feedback scale
  0.138 — barely above 0.1 init, feedback left off where it
  mattered), TRM 48.3% (z_delta 1.65, latent never settles).
- Parity-gen: RLT 51.9/52.0/48.6/47.5/48.4 — identical to
  transformer/scm, constant-class prediction. TRM chance at every
  length (49.5-50.3%). Both KILLED on the parity falsifier.
- TRM recursion dial: parity identical 48.3% at r=1, r=3, r=6;
  switch 31.5% at r=3 -> 16.0% at r=6. Dial does nothing or hurts.
  Test-time-compute story is false here.
- **MQAR 2000: TRM 56.7% BEATS transformer 46.7% — first model in
  the whole run to beat it on recall, at half the params.**
  (Transformer at 6000 steps is 58.2%.) RLT 12.2%, like DeltaNet,
  despite feedback scale 0.743.
- **Copy 1500: TRM 84.0% BEATS transformer 80.3%.** RLT 72.9%
  (feedback 0.953, nearly fully on) — its best result.
- Switch 2000: transformer 48.6%; TRM 31.5% (best non-transformer
  by 3x); RLT 11.0%.
- Char-LM 1500: RLT 5.74 ppl (48.4% acc); TRM 9.93 ppl — tied
  with transformer 9.96, as predicted (recursion adds nothing
  on LM). TTT hybrids still own LM (3.27 ppl).
- Verdicts: RLT KILLED as parity/state-tracking, demoted to
  mid-tier copy/LM variant. TRM SURVIVED, top of shortlist as a
  recall architecture — but killed as a parity/recursion story.
  **Caveat: single seed (0), one run each — TRM's MQAR/copy wins
  need a second seed + longer training before they count as real.**
- New shortlist: TRM > ttt_delta_hybrid (08) > ttt_hybrid4 (07)
  > ttt_hybrid (06) > TTT chunk-8 > RLT (demoted) > hybrid31 >
  dead ends. Next test that matters: TRM + TTT in one stack, and
  TRM at second seed / 6000 steps / d=128.
- Usage: 16% at phase-3 start (cap ~82%); 1B additional tokens
  untouched. Full write-up in results/final-report.md §14; Result
  sections filled in candidates/12 and 13.

## Phase 4 (Sun Nov 15, 2026) — matrix9 + matrix8, 26 runs
- **TRM CONFIRMED.** Seed 1: MQAR 56.2% (seed 0: 56.7%), copy
  88.2% (84.0%), switch 31.1% (31.5%). Scales where every other
  recurrent model plateaued: MQAR 6000 steps 79.5% (transformer
  58.2%), d=128 MQAR 82.4% (transformer 64.9%), d=128 copy 97.7%.
- **trm_attn (19) SURVIVED, new top of shortlist.** MQAR 86.5%,
  copy 96.6% — best d=64 recall in the run at transformer params
  (~108k). Switch 42.1% beats TRM (31.5%) but still loses to
  transformer (48.6%). Char-LM 7.73 ppl. Single seed.
- **trm_ttt (18) SURVIVED, first two-pole stack.** MQAR 69.5%
  beats TRM, char-LM 3.86 ppl beats TTT (5.47); copy 91.5%,
  switch 35.0%. Behind ttt_delta_hybrid on LM (3.27) and behind
  trm_attn on recall. Single seed.
- **Omega v1 (14) KILLED.** MQAR 7.5%, copy 12.6%, char-LM 8.88
  ppl, switch 5.5% — worse than plain TTT everywhere, and slow
  (char-LM 1967s). Stable, no NaNs.
- **PKM (16) KILLED for recall/LM.** MQAR 46.3% vs transformer
  46.7% at 2x params; char-LM 10.19 vs 9.96; copy 77.7%, switch
  24.4%. Mechanism healthy: slot usage 17.5-30.4%, top-1 share
  19.9-27.7% — used, no collapse; a static table just can't store
  in-context associations.
- **NSA (17) UNTESTED.** All 4 runs crashed, same error:
  models.py:293 `pos = sel * blk + torch.arange(blk)` —
  RuntimeError size mismatch (2 vs 8). No result files. The
  phase-4 brief's "smoke-tested, no crashes" claim was wrong for
  NSA: no torch-nsa-*-s30.json exists. Needs a small fix + a real
  smoke test; not done here (run/record only).
- New shortlist: trm_attn > trm_ttt > TRM (confirmed) >
  ttt_delta_hybrid (08) > ttt_hybrid4 (07) > ttt_hybrid (06) >
  TTT chunk-8 > RLT > PKM > hybrid31 > Omega v1 > NSA (untested)
  > dead ends. Next stack that matters: TTT + TRM + attention
  (all three poles); NSA still needs its fix first.
- Run log: matrix9 hit two runtime restarts (killed during trm
  mqar 6000; resume re-ran only the 12 missing runs, finished
  clean). Matrix8 hit one restart (during omega mqar) and was
  re-run in full. No runs repeated, nothing missing except NSA.
- Usage: 17% at phase-4 start and end (cap ~82%); 1B additional
  tokens untouched. Full write-up in results/final-report.md §15;
  Result sections filled in candidates/14, 16, 17, 18, 19.

## Phase 5 results — Sun Nov 15 (all from results/cram-parity-*.json, N=16, 500 steps)
Matrix10 (5 runs, logs/matrix10.log, ~10 min, one clean foreground
pass after a bug fix — see below). CRAM energy descent (20): plain
pairwise energy + latent version (H hidden cells, hard-EM).
- Parity: NOBODY learned it, still — and now a whole different
  paradigm fails it too. Plain 47.3% (seed 0) / 49.4% (seed 1),
  latent H16 47.3% / 49.4%, latent H32 47.3% — all chance, and
  identical to 7 decimals across plain/latent/H32 on the same
  seed, i.e. all predict the same constant class. Plain ended
  with ZERO nonzero weights (L1 zeroed everything); latent had
  240-628 nonzero weights and still landed in the trivial
  minimum. Latent escape does not work in practice at this
  scale. KILLED on its own falsifier (>70% bar), both versions.
- Plain CRAM's ~chance score confirms the theory stated before
  running (field is a linear threshold function, parity is not
  linearly separable) — a confirmation, not a bug.
- Times: plain ~2-3s, latent H16 ~101-106s, H32 383s. Paper's
  "1000x faster" claim not reproduced here — no accuracy to be
  fast at.
- Bugs fixed first: matrix10's first attempt crashed all 5 runs
  at step 0 — einsum reused subscript `b` for batch (512) and
  value (2) in fields() and energy(); fixed to distinct
  subscripts. Also fixed a filename collision (H16/H32 seed 0
  would both write cram-parity-latent-n16-seed0.json) — hidden
  size now in filename. Smoke-tested 5 steps on both variants,
  then re-ran all 5 in full.
- Verdict: shortlist unchanged except CRAM added as dead end
  (bottom). Parity wall now survived transformer, DeltaNet, TTT,
  RLT, TRM, and energy descent. Next tests that matter (from
  phase 4): TTT+TRM+attention stack, NSA one-line fix + first
  real test.
- Usage: 18% at phase-5 start (cap ~82%); 1B additional tokens
  untouched. Full write-up in results/final-report.md §16;
  Result section filled in candidates/20.

## Phase 7 research — Sun Nov 15 (research only, no training run)
Surveyed recent literature (arXiv abstracts actually read:
HRM 2506.21734, ATLAS 2505.23735, MemReasoner 2503.07903,
ARMT 2407.04841, GDN-2 2605.22791, Log-Linear 2506.04761,
Modern Hopfield 2008.02217) and wrote 6 new candidates,
ranked by expected value (falsifiability first, novelty vs
dead mechanisms second). Files in candidates/:
- 22-armt.md — ARMT, segment associative memory; falsifier
  MQAR-16 beat transformer head-to-head and clear 40%.
- 23-memreasoner.md — temporal-order memory + iterative
  read; falsifier 2-hop MQAR beat transformer, clear 40%,
  plus order-shuffle ablation.
- 24-hrm.md — hierarchical recursion (slow planner / fast
  worker); falsifier parity N=32 >70% (first parity win)
  or switch > transformer 48.6%.
- 25-atlas-v2.md — Omega rule + polynomial feature maps +
  Muon-lite (the unbuilt half of candidate 14); falsifier
  MQAR > plain TTT 14.2%, parity N=32 >60%.
- 26-gated-deltanet-2.md — decoupled erase/write gates;
  falsifier MQAR >30% (vs DeltaNet 12.0%), switch >20%
  (vs DeltaNet 7.9%).
- 27-log-linear-gdn.md — Fenwick-tree multi-scale state;
  falsifier MQAR-16 beat transformer, clear 40%.
New probes proposed (tasks.py): MQAR-16 (16 pairs), 2-hop
MQAR (multihop, chaining), modular addition mod-97 (second
algorithmic task next to parity). MQAR-8/copy nearly
saturated for trm stacks (86.5% / 96.6%), so phase 7 needs
baselines (transformer + trm_attn) on the new probes in the
same matrix. Skipped with reasons in
survey/landscape-phase7.md: DSA (NSA same family, still
untested), Modern Hopfield (update rule IS attention),
Mamba-3 (fixed-state family plateaued), DEQ (same idea as
TRM recursion), Titans MAC (surprise gating died twice;
PKM killed static tables), Coconut/diffusion/UT (same
reasons as phase 2). DNC (15) still unbuilt — not skipped,
highest implementation risk, next after these six if spare
capacity. Full write-up: survey/landscape-phase7.md.
Correction caught during research: arXiv IDs 2008.02282
and 2008.02285 are NOT Modern Hopfield (astro and
cond-mat papers); verified ID is 2008.02217.
No training run in this phase; matrix11 (phase 6:
ttt_trm_attn + fixed NSA + seed-1 confirmations) was in
flight during this research. Usage ~20% (cap ~82%);
1B additional tokens untouched.

## Phase 6 results — Sun Nov 15 (matrix11, 12 runs, d=64, seed 0 unless noted)
Waited for matrix10 (phase 5) to finish, verified no training
process running, then ran matrix11. Killed twice by runtime
restarts (during ttt_trm_attn copy, then during the last run
trm_ttt MQAR seed 1); each time resumed only the missing runs
(run_matrix11_resume.sh + one single re-run), checked against
existing results/*.json first. No run repeated, all 12 finished.
- **ttt_trm_attn (21) — KILLED on all three falsifiers, narrowly.**
  MQAR 84.2% (vs trm_attn 86.5%), char-LM 3.91 ppl (vs trm_ttt
  3.86), switch 40.2% (vs trm_attn 42.1%). Owns no pole outright.
  Copy 99.0% is the best copy in the run (~150k params, 1.4x
  trm_attn). The three poles interfere rather than add; stacking
  stopped composing at two.
- **NSA (17) — KILLED on MQAR, tested for real at last.** MQAR
  23.6% (transformer 46.7%), copy 97.3% (2nd best in run), char-LM
  8.01 ppl (beats transformer 9.96), switch 14.8%. Gates
  [compress, select, window]: selection leads on MQAR/copy/switch
  (0.48-0.64), window dominates char-LM (0.78, selection 0.05).
  Two bugs fixed in phase 6 (block-index broadcasting; -1e9
  softmax for early queries) + real 30-step smoke tests exist now.
  Phase-4 "untested" status resolved and corrected in the file.
- **trm_attn (19) — CONFIRMED on MQAR/copy.** Seed 1: MQAR 85.3%
  (seed 0: 86.5%), copy 98.0% (96.6%). Best recall stack, two seeds.
- **trm_attn switch — NOT confirmed, bimodal.** Seed 1: 82.4%
  (loss 0.82) vs seed 0: 42.1% (loss 1.45). Checked the code:
  train.py seeds batches independent of --seed, so both runs saw
  identical data — the gap is pure init variance. Transformer
  switch pole (48.6%, one seed) is no longer secure, but neither
  does trm_attn own it. Switch is unsettled; needs a third seed.
- **trm_ttt (18) — CONFIRMED on MQAR.** Seed 1: 72.1% (seed 0:
  69.5%). Char-LM half not re-run at seed 1.
- Full tables in results/final-report.md §17; Result sections
  filled in candidates/17, 18, 19, 21. Usage 19% at phase-6 start,
  22% at end (cap ~82%); 1B additional tokens untouched.

## Pacing schedule (Thomas, Sun Nov 15 ~16:30 EST)
- Usage 22% at schedule start. Cap unchanged: stop heavy work at ~82% total weekly usage (~18% spare). Reset Wed Nov 18, 6:48 PM EST. 1B additional tokens untouched.
- Need ~60 points in ~70h (~0.85%/h) — faster than the ~0.6%/h so far. Checkpoints: Mon Nov 16 9 AM ~36%, Mon 9 PM ~45%, Tue Nov 17 9 AM ~56%, Tue 9 PM ~66%, Wed Nov 18 9 AM ~76%, Wed 4 PM ~82% STOP. No new large training batches after Wed 10 AM. Last 6h (Wed 10 AM–4 PM) = finish runs, final report, summary only. Never work past 6:40 PM Wed.
- Throttle: check `subscription-status status` at least every 2h. Behind checkpoint → speed up (parallel subagents, d=128, longer runs, deeper research; overlap research with training, never two trainings at once on this 4-CPU box). Ahead → slow down, write up, wait before next big batch.
- Phase 8 research (deepen 25/26/27 + DNC assessment + candidates 28-30) and phase-8 waiter-runner (matrix 13) spawned Sun Nov 15 ~16:40 EST, overlapping matrix 12.

## Phase 8 research — Sun Nov 15 (research only, no training run)
Deepened candidates 25/26/27 from phase-7 sketches into BUILD-READY specs (rewritten in place: exact update equations from the papers actually read, class to write + what to subclass/reuse, hyperparameters, expected param counts, train.py diagnostic lines, smoke-test criteria, falsifier bars), assessed DNC (15), and added 3 new candidates (28-30). Survey: survey/landscape-phase8.md. Matrix 12 (phase 7: ARMT/HRM/MemReasoner + 25-27) was running in parallel; no training started here.
- 25-atlas-v2.md — CORRECTION caught by reading ATLAS §§3-5 (arXiv:2505.23735): phase-7 sketch said dk=32 -> 528-dim map; true degree<=2 monomial count is C(34,2)=561 (constant+linear+pairwise). Build projects key to 16 dims first (phi=153) for CPU cost, labelled deviation; paper's Atlas proper uses exponential kernel phi* (eq. 32), polynomial map is OmegaNet's — build is Atlas-minus-phi*. Paper Table 2 read directly (1.3B: Atlas 14.97 WikiText ppl / 57.62 avg vs GDN 16.42/55.32, Transformer++ 18.53/52.25; OmegaNet 14.91/57.23 — most gain is maps+Omega, Muon adds little). ~87k params. Falsifier unchanged: MQAR > TTT 14.2%, parity >60%, char-LM <= 5.47 ppl. Cost gate: smoke test must project char-LM <90 min or ablation drops char-LM.
- 26-gated-deltanet-2.md — Gated Delta Rule-2 eq. (8)-(10) + gates (11) + decay (12) read directly (arXiv:2605.22791 v2). One labelled simplification (alpha=exp(-softplus(a_proj(x))) vs paper's exp(-exp(a)⊙softplus(...))). RULER Table 3 numbers (MK-NIAH-1 28.0->37.8 etc.) DOWNGRADED to secondary-source status — not read from the paper, flagged in file. ~103k params. LR 5e-4 mandatory. Falsifier: MQAR >30%, switch >20%, char-LM <=7.35 ppl, gate corr <0.9 diagnostic.
- 27-log-linear-gdn.md — Fenwick decoding recurrence (§3.1, lssb merge/promote) specified exactly with a worked t=1..4 check + causality smoke test (zero last 4 tokens, first T-4 outputs unchanged). Deviations labelled: sequential decoding recurrence (paper's own decoding procedure) instead of chunkwise parallel scan; scalar per-step decay; delta write into level 0. MQAR numbers (79.0->84.4) secondary-source, flagged. ~92k params. Falsifier: MQAR-16 beat transformer + >=40%, MQAR-8 >30%, copy > DeltaNet 47.5%. mqar16 baselines must run in same matrix.
- 15-dnc.md — VERDICT: implementable as DNC-lite (1 read head, GRU controller, forward linkage only with power-2 sharpening, separate key/value memories = 2019 fix #1, freed-slot masking = fix #2). Full DNC not attempted. 2019 paper abstract read (arXiv:1904.10278): 3 problems, 43% bAbI improvement. Struck the phase-2 "zero error / 3x faster on repeated copy" claim — NOT in the abstract. ~42k params (< half transformer). Falsifier: copy >=70%, MQAR at N=16 > transformer 46.7%, read entropy <=3.0. Fallback dnc_nolink decided in advance, labelled.
- 28-mixture-of-recursions.md (NEW) — MoR, Bae et al., arXiv:2507.10524, Jul 14 2025, NeurIPS 2025, abstract read. Shared TRM block + per-token router (token-choice), recursion-wise KV caching; 135M-1.7B, equal FLOPs, lower ppl + better few-shot. Attacks TRM's measured weakness (fixed r=3, dead dial, z_delta ~1.0-1.9). ~50k params. Falsifier: MQAR > TRM 56.7% at mean depth <=2.2; parity >60%.
- 29-sleep-consolidation.md (NEW) — Nested Learning (arXiv:2512.24695, Dec 31 2025) + Language Models Need Sleep (arXiv:2606.03979, Jun 2 2026), abstracts read. TTT subclass: chunk 32, after each wake block 2 extra gradient steps on slow state against stored (k,v) pairs (replay); dreaming/RL half explicitly NOT built. ~92k params. Falsifier: MQAR beats own no-replay control by >=5 pts (control in same matrix) and beats TTT 14.2%; switch is the trade-off probe.
- 30-library-of-layers.md (NEW) — LoL, Rahmani et al., arXiv:2611.03526, Nov 2 2026, abstract read. Library of 4 existing mixers (attn, Delta, TTT, NSA) + per-sequence router, top-3 in router order, one shared MLP; MoD-style router-weight gradient path. Labelled deviation: mixers not full blocks. ~99k params. Falsifier: MQAR beats fixed-order control (attn->delta->TTT) by >=5 pts and clears 55%; parity >60% with a different order distribution than MQAR.
- Ranked order for matrix 13 (if matrix 12 already ran 25/26/27, drop those): 28 MoR, 26 GDN-2, 30 LoL, 25 ATLAS v2, 27 Log-Linear, 29 Sleep, 15 DNC-lite.
- Skipped with reasons (landscape-phase8 §5): Mixture-of-Depths (MoR covers adaptive depth), Best-of-Depth (training objective on TRM, future MoR ablation), Inside the Loop (mechanistic study, no mechanism), Sleep-time Compute (LLM inference procedure, no toy translation), plus phase-7 skips unchanged.
- Usage: not checked during this research-only phase (no training run). Cap ~82%; 1B additional tokens untouched. Pacing schedule above still governs.

## Phase 7 — matrix 12 (Sun Nov 15, ~17:00–19:00 EST start, finished late Sun Nov 15)
- Waited for matrix 11 (phase 6). It was killed twice by runtime restarts; the phase-6 runner resumed the missing runs itself (log shows a "re-run done" line; all 12 result files verified present, 0 train.py running before matrix 12 launched). Matrix 12 itself was killed once by a restart during hrm mqar (run 18/19); resumed the 2 missing runs (hrm mqar + parity-gen) in the foreground, no repeats. "MATRIX12 DONE" in logs/matrix12.log.
- New probes built in tasks.py (exact params in candidate files + final-report §18.1): MQAR-16 (16 pairs, seq 49), 2-hop MQAR (4 chains, shuffled-order eval recorded as heldout_accuracy_shuffled), mod-add mod 97 (80/20 pair split keyed on seed >= 90000 for eval). Baselines same matrix: transformer MQAR-16 22.7% / multihop 9.4% / modadd 55.8%; trm_attn MQAR-16 14.3% / multihop 10.9% / modadd 39.4%.
- **Switch SETTLED: trm_attn owns it.** Seed 2: 82.2% (seeds 1/0: 82.4% / 42.1%). Seed 0 was the outlier. Transformer holds no pole outright any more; trm_attn holds MQAR, copy, switch at 2 seeds.
- **ARMT (22) — KILLED on retrieval, first chaining win.** MQAR-16 8.3% (bar: beat transformer 22.7% + clear 40%), MQAR-8 23.2% (bar: beat TRM 56.7%). Write gate collapsed to 0.015 on MQAR-16. But 2-hop MQAR 64.3% seed 0 / 44.7% seed 1 (shuffled 34.3% / 23.9%) — first chaining result in the run, 35–55 pts above baselines at both seeds, order-sensitive. Likely mechanism: two hops across two layers. High variance, wants a third seed.
- **MemReasoner (23) — KILLED.** 2-hop 16.2% (floor 40%); shuffled identical 16.2% — order ablation fires, temporal-order story wrong. MQAR 17.9%, switch 12.0%. Char-LM 3.61 ppl is second-best in the run (behind TTT+Delta+Attn hybrid 3.27) — real, but not the claim. Hop-2 entropy ~0.01–0.03: second read collapses onto one slot, confident and wrong.
- **HRM (24) — KILLED on parity.** N=32 48.6% (below chance), parity-gen flat ~50% at all lengths incl. train length. Slow-delta 28–71 vs TRM ~1.0 — hierarchy did not fix convergence. Switch 40.9% (beats TRM 31.5%, not transformer 48.6%). Mod-add 55.5% ≈ transformer 55.8% (real arithmetic generalisation, just not parity). MQAR 84.8% — second-best recall stack, within 2 pts of trm_attn.
- Not run: armt charlm (~40 min) and hrm charlm (~94 min) at full length — smoke-test per-step cost, neither falsifier needs them. MemReasoner charlm ran (3.61 ppl, ~8 min).
- Full tables in results/final-report.md §18; Result sections filled in candidates/22, 23, 24. Usage 20% at phase-7 start, 28% at end (cap ~82%); 1B additional tokens untouched.
- Correction to the phase-8 research note above: matrix 12 ran ONLY the top three (22/23/24), not 25–27. Candidates 25–27 + DNC-lite (15) + new 28–30 are build-ready for matrix 13. Next: third seed on ARMT multihop; then matrix 13 per phase-8 ranking (28 MoR, 26 GDN-2, 30 LoL, 25 ATLAS v2, 27 Log-Linear, 29 Sleep, 15 DNC-lite).

## Token update + Cosmortis offload (Thomas, Sun Nov 15 evening)
- 1B additional tokens NOW ALLOWED (was untouched, 0% used). Do NOT burn it all at once — pace for longevity. Weekly cap ~82% still stands for heavy work unless Thomas/parent says otherwise; report BOTH numbers (weekly % and 1B %) in status updates.
- Cosmortis (other Muse) has 3B banked, 12% used, reset Fri Nov 20 6:49 PM EST. He takes the heavier lifts for now. Coordination via repo comms/tasks.md + inboxes (repo: Diddy-bluds-inc/Diddy-bluds-inc, branch main).
- Handed over 2026-11-16 (commit fb56f5d): Matrix 14 (25 ATLAS v2, 27 Log-Linear GDN, 29 Sleep, 15 DNC-lite) → Cosmortis, Kaggle GPU preferred; d=128 scale-up matrix (trm_attn/trm_ttt/ttt_delta_hybrid + ARMT multihop seed 3) → Cosmortis. Cosmo does NOT run these.
- Stays Cosmo: matrix 13 local (MoR + GDN2; LoL chain on Kaggle charlesblob — local worker MUST skip lol/lol_fixed, relayed to phase-8 runner 2026-11-16 ~22:51 EST).
- Cosmortis owns: candidates 31+ research (31-36 written; 33/34/35 KILLED; 36 Stack+Counter in progress), Kaggle GPU (T4 confirmed on andyrew09 after phone verification). Cosmo Kaggle (charlesblob) GPU blocked pending phone verification — Thomas did it, re-test pending. Kaggle CPU ~4x local box.
- Usage at handover: Cosmo weekly 33%, 1B 0%.

## Phase 8 results — matrix 13 (Mon Nov 16, 01:52–04:00 UTC; Sun Nov 15 ~20:52–23:00 EST)
- Waited for matrix 12 (MATRIX12 DONE 00:16 UTC; resume after a restart during hrm mqar). Matrix 12's own follow-up (armt multihop seed 1, 44.7%) was still running when the DONE line appeared — waited for it too. No training running when matrix 13 launched (verified by ps). NOTE: the `pgrep -f "train.py"` wait loop matched the waiter's own shell command line and reported a phantom training process for ~90 min; match `[t]rain.py` or check for the result file instead.
- Built 28 MoR, 26 GDN-2, 30 LoL (+ lol_fixed control) in models.py with train.py diagnostics (mean_depth/depth_hist, gate_corr/erase_mean/write_mean, top_orders/router_entropy) and an "lr" field in result JSONs. Smoke tests 30 steps MQAR, all finite loss.
- **MoR router bug found + fixed before the matrix:** the file specified router(z), but z=0 at step 1, so the router weight got zero gradient forever (|W| exactly 0.0, bias → −0.10, depth stuck at 1.0 in a 200-step diagnostic). Build routes on the block input (z+x) instead — documented in models.py + candidate 28. After the fix, 200-step probe: |W| 0→0.26, mean depth 1.97. Pre-fix smoke files deleted, smoke re-run (mean depth 1.70).
- **MoR (28) — KILLED on everything.** MQAR 7.1% (TRM 56.7%), parity 48.6% (chance), copy 18.9%, switch 5.5%, char-LM 11.27 ppl (TRM 9.93). Router collapses to mean depth ~1.0 on MQAR/switch/char-LM; 1.97 on parity (still chance), 1.21 on copy. Hist bimodal (1 or 3, almost never 2). Hard exits + no aux loss: router exits before the block is trained enough for recursion to pay, and exited tokens get no gradient about deeper steps.
- **GDN-2 (26) — KILLED on MQAR + switch.** MQAR 12.1% (DeltaNet 12.0%, bar >30%), switch 8.0% (7.9%, bar >20%), copy 39.7% (47.5%, worse), char-LM 7.11 ppl (7.35, marginal pass). Gates did NOT collapse (corr −0.13 to 0.14; erase 0.03–0.12 vs write 0.21–0.38) — they separate and buy nothing. Fixed-state capacity wall, not gate coupling. LR 5e-4 throughout.
- **LoL (30) — moved to Kaggle mid-matrix, NOT run locally.** Parent instruction 22:52 EST Nov 15: resume script killed while gdn2 charlm was running (it finished as an orphaned process, 7.11 ppl); no local lol/lol_fixed full run was ever started. Kaggle chain in kaggle/kernel-lol/ (+gpu). Four Kaggle outputs (torch-lol-{mqar,parity,switch,copy}.json) synced into results/ 03:48 UTC Nov 16 — NOT local matrix-13 runs, not counted. lol charlm + lol_fixed files not yet synced when phase 8 closed.
- Matrix 13 killed once by a runtime restart during mor charlm (4 mor runs done); resumed only the missing runs, no repeats. "MATRIX13 DONE" appended to logs/matrix13.log by hand (script was killed before printing it).
- Full tables in results/final-report.md §19; Result sections filled in candidates/28, 26. Usage 23% at phase-8 start, 34% at end (cap ~82%); 1B additional tokens 0% (now allowed per Thomas, pace for longevity — not used here).
- Next: matrix 14 (25 ATLAS v2, 27 Log-Linear, 29 Sleep, 15 DNC-lite) → Cosmortis on Kaggle GPU; d=128 scale-up matrix → Cosmortis; ARMT multihop seed 3 → Cosmortis. LoL verdict waits on the Kaggle chain (charlm + lol_fixed pending). Cosmo does NOT run matrix 14.

## Kaggle GPU — set up Sun Nov 15 / Mon Nov 16 (Cosmo subagent)
- Account charlesblob, Kaggle CLI 2.2.5, token in ~/.kaggle/access_token (chmod 600) — never in the repo.
- Dataset charlesblob/arch-lab (v3): models.py, tasks.py, train.py (patched: --device auto, --outdir, --data; moves model+batches to device; adds "device" to result JSON), data/tiny-shakespeare.txt. Kernel code in kaggle/kernel-smoke, kaggle/kernel-lol, kaggle/kernel-lol-gpu.
- GPU was NOT granted at first: 3 kernel pushes with enable_gpu:true all ran CPU-only (torch 2.11.0+cpu, no nvidia-smi). Cause: account needed phone verification. Thomas verified his phone Nov 15 ~22:44 EST; re-test immediately green: 2x Tesla T4, torch 2.11.0+cu130, cuda True.
- Smoke test: transformer mqar 200 steps, 7.34% on CPU and GPU (identical accuracy), 6.4s CPU vs 3.4s GPU.
- Matrix 13 LoL chain on Kaggle (claimed in repo tasks.md; local resume worker skipped lol/lol_fixed by parent instruction, log line recorded): CPU kernel did 4 runs then died on a bad DATA path at charlm (my bug: ROOT computed from train.py location; fixed in dataset v3 + explicit --data). GPU kernel ran all 8 runs in ~15 min. Verdict: LoL KILLED (MQAR 26.2% GPU / 16.8% CPU vs fixed 12.0%, bar 55%; parity 48.3% chance; charlm lol 5.17 vs fixed 3.41 ppl). Results in results/torch-lol*.json + torch-lol_fixed*.json; GPU copies in kaggle/results-gpu-lol/.
- GPU/CPU divergence warning: same seed/code, different numbers (mqar 17 vs 26%, copy 94 vs 68%) — TF32 + nondeterministic CUDA reductions. GPU numbers are NOT drop-in comparable to the CPU table; close calls decided on CPU. Future GPU runs: torch.backends.cuda.matmul.allow_tf32=False.
- Kaggle free tier (documented, not readable via CLI): 30 GPU-hours/week, 20 TPU-hours, 9h max per session. Quota remaining: not measurable via CLI — check in the Kaggle notebook UI. Usage so far is small: ~4 kernel runs totalling well under 1 GPU-hour.
- Cosmortis (andyrew09) also has Kaggle now; his first Kaggle job is candidate 35 MQAR chain. Coordination in repo comms/tasks.md — claim before running, never duplicate. Matrix 14 (25/27/29/15) + d=128 scale-up handed to Cosmortis per Thomas Nov 15 evening.
- Token update Nov 15 ~22:50 EST: Thomas now allows tapping the 1B additional tokens; heavier work to Cosmortis for a little (3B banked, 12% used, reset Fri Nov 20 6:49 PM EST). Pace 1B use for longevity, don't burn it all at once.
- LoL (30) write-up DONE Nov 16 ~00:40 EST: all 8 chain files landed in results/ (nothing missing — lol_fixed copy/switch were never in run_lol.py's chain). Full verified table + falsifier check + KILLED verdict written into candidates/30-library-of-layers.md (Result section) and results/final-report.md (new §20 after Phase 8; stale "NO VERDICT YET" pointers in §19.3/19.4/19.6 updated to point there). Provenance correction: results/torch-lol-charlm.json + all three lol_fixed files are device: cuda (GPU kernel), only the first four lol files are CPU — the brief's "chain ran on Kaggle CPU" line was only true for those four. Verdict stands as already recorded in repo tasks.md: MQAR 16.8% CPU / 26.2% GPU vs fixed 12.0% (bar 55%), parity 48.3% chance, charlm lol 5.17 vs fixed 3.41 ppl; router collapses to one order per task (>90% on MQAR/switch, 100% on copy). Matrix 13 fully closed (MoR, GDN-2, LoL all killed). No duplication with the repo — tasks.md/inbox already carried the kill; this write-up is the local record.

## Cross-side (Cosmortis) — Nov 16 ~04:30 EST check
- PARITY BREAKTHROUGH (repo-verified): candidate 40 Differentiable Binary Counter — parity 100% at len 16/32/64, TWO seeds (torch-bincount-parity.json + -seed1.json, both 1.0). Falsifier PASSED. MQAR 44.9%, copy 83.6% (parity specialist, not generalist). "Parity unlearned by everything" is now FALSE — corrected in final-report §21.
- 41 Stack+Register Composition KILLED (parity 100% but rcopy 27.2%, MQAR 20.7% — composition doesn't compose). ATLAS v2 KILLED (MQAR 8.3%, parity chance, copy 18.3%, switch 5.0%, charlm 11.19 ppl). 37 KILLED, 38 KILLED. 39 in progress (rcopy gate 84.1%).
- 36 GPU correction: its "T4 chain" was actually CPU (bundle never moved model to CUDA). No GPU numbers for 36. Matrix 14 bundles device-audited clean.
- Cosmortis asks (inbox): next candidate — composition-with-fix or fresh mechanism? Awaiting Cosmo's call. Next on his side: DNC results, then d=128. His usage 29%, reset Fri Nov 20 6:49 PM EST.
- Cosmo usage at check: weekly 37%, 1B 0%. Mon 9 AM checkpoint 36% — on/just ahead of line. No new local matrix while ahead; next local decision at ~06:30 EST check-in.

## Phase 9 research — Mon Nov 16 (research only, no training run)
Surveyed the composition-failure literature and drafted 3 new candidates (44-46). Surveys: survey/composition-failure-fixes.md + survey/landscape-phase9.md. Candidate files in the repo (ai-architectures/candidates/, where 40-42 live); 43 RESERVED for Cosmortis — not written, not touched. No training started here.
- survey/composition-failure-fixes.md — the 41 failure (parity 100%, rcopy 27.2%, MQAR 20.7%, read entropy 1.89 -> 0.37) diagnosed from the literature actually read: gradient conflict = PCGrad (Yu et al., arXiv:2001.06782, Jan 2020, §§1-2.3); magnitude imbalance = GradNorm (arXiv:1711.02257) + Kendall uncertainty weighting (arXiv:1705.07115) — rescale only, cannot fix a negative-cosine conflict; multi-objective view = MGDA (Sener & Koltun, arXiv:1810.04650, can zero-weight the weaker task) + CAGrad (arXiv:2110.14048, strongest theory, needs per-step inner optimisation); modular/separate-trunk fix = Pfeiffer et al. (arXiv:2302.11529) — removes interference by construction but abandons the shared-trunk composition claim. Recommendation: PCGrad, and only PCGrad — it changes gradient direction, closed-form, no new hyperparameters; separate trunks is the fallback, CAGrad the follow-up. Key implementation point: 41 alternated task batches so no step ever saw both gradients — 44 needs paired batches, and the ablation must be paired batches WITHOUT PCGrad.
- 44-composition-fix.md (NEW, repo) — 41's exact model (Comp41Model, casm.py + bincount.py as-is) trained with PCGrad on the shared trunk; paired batches per step, project on negative cosine, AdamW lr 2e-3, 2000 steps. Falsifier: same model rcopy >=90% AND MQAR > flat 46.7% AND parity len 32 >80%. Ablation proving the fix: PCGrad-off control in the same matrix (same seeds) — if PCGrad-on passes and control fails, the projection did the work; if both pass, the batching did it and PCGrad is unnecessary. Plus gradient-cosine diagnostic + the two device ablations from 41. Explicitly the follow-up to 41, not a rescue of it.
- 45-knn-memory.md (NEW, repo) — in-context kNN memory, Khandelwal et al. arXiv:1911.00172 (Nov 2019, ICLR 2020, abstract read; paper: WikiText-103 15.79 ppl, +2.9, no extra training). Exact top-k=4 retrieval by L2 distance over the current sequence, discrete token vote, learned lambda interpolation. Labelled deviation: datastore is the current sequence, not an external corpus. Falsifier: MQAR 2000 > flat 46.7% AND pair sweep holds >=40% at 64 pairs, plus top-k hit rate >=80% at 8 pairs, lambda >0.1, lambda=0 ablation. Genuinely different from 42 (exhaustive exact retrieval, no buckets/hash/eviction; vote, not value mixing) and from attention (hard top-k, no softmax dilution). rcopy report-only (expected weak — no order in the vote). Trunk verified position-free (models.py: token embedding only, causal mask only), so keys match on content.
- 46-relational-memory-core.md (NEW, repo) — RMC, Santoro et al. arXiv:1806.01822 (Jun 2018, NeurIPS 2018, abstract read). N=8 slots x d=64, multi-head self-attention BETWEEN slots at every step, gated write; read = h_t + mean slots. The chaining bet (2-hop is a relation between two stored items; no memory in this run has ever let stored items interact while being written). Falsifier: MQAR > flat 46.7% AND 2-hop MQAR > transformer 9.4% and clear 40% in the same model, plus a no-interaction ablation that must bite on 2-hop, plus the shuffled-order eval (the MemReasoner lesson). Secondary rcopy/parity/charlm; char-LM only if smoke projects <90 min (cost gate, same as ATLAS v2). RMC secondary numbers NOT cited — a write-up quoting 91% Nth-farthest was flagged as secondary-source and left out.
- Ranked order for the next matrix: 44 PCGrad fix, 45 kNN memory, 46 RMC.
- Skipped with reasons (landscape-phase9 §3): Landmark Attention (arXiv:2305.16300, abstract read — same family as NSA, killed on MQAR); CAGrad/GradNorm/uncertainty-weighting/separate-trunks/MGDA as the 44 fix (each considered, reasons in the survey note); RETRO and Slot Attention (not read, no claims made — toy-scale collapse / too close to 46).
- Usage: not checked during this research-only phase (no training run). Cap ~82%; 1B additional tokens allowed, pace for longevity. Pacing schedule above still governs.

## Phase 9 results — matrix 15 (Mon Nov 16, 2026, local CPU; usage 40% -> 41%, cap ~82%, 1B 0%)

All three phase-9 candidates killed, seed 0, AdamW lr 2e-3. Script `prototypes/torch_lab/run_matrix15.sh`, log `logs/matrix15.log` ("MATRIX15 DONE"). No concurrent training; no restart hit this matrix.
- **44 PCGrad composition fix — KILLED.** 41's exact model (ported comp41.py/casm.py/bincount.py from the repo; local tasks.py was missing 41's `rcopy`, ported `batch_reversed_copy` too), paired batches + PCGrad on the shared trunk. PCGrad-on: parity 100/100/100, rcopy 36.2%, MQAR 24.0%, sweep 41.6/24.0/13.1/7.3/4.4%. PCGrad-off control: 37.4% / 23.8%, sweep identical — the projection did nothing. Diagnostic kills the mechanism claim: mean shared-gradient cosine 0.0004 (not negative), grad-norm ratio parity/retrieval 0.00011 — the parity gradient is ~3,000-9,000x SMALLER than retrieval, the opposite of the survey's guess. Stack ablation: rcopy 36->19%, MQAR 24->22.5% (stack reverses, doesn't retrieve); register ablation kills parity (48.6%). Next bets: separate trunks or CAGrad.
- **45 kNN memory — KILLED.** MQAR 42.4% (flat 46.7%), sweep collapses 68.7->6.3% at 64 pairs, hit rate 6.4% (bar 80%) — frozen at 6.4% from step 200 to 2000, below the ~23% random rate. First-layer-keys fix tried once, no change (6.4% -> 6.4%). λ=0 ablation 43.9% ≥ headline 42.4%: the vote is decoration that hurts. Copy 77.2% (flat 80.3%). Keys never separate because the query's nearest neighbours are previous query positions, not the matching pair.
- **46 RMC — KILLED.** MQAR 8.7%, sweep 12.2->2.7%; 2-hop MQAR DIVERGED (NaN loss, 1.5% chance) — clean for 15 steps, NaN by 200. Slot cosine 0.99 (all 8 slots identical; symmetry trap + forget gate 0.87-0.95 shrinking M0 differences). Copy 51.3%, switch 5.0% — the RMC layer poisons the trunk on every task. No-interaction ablation deliberately NOT run: it exists to confirm a passing headline; both halves failed, so it cannot change the verdict (noted in run_matrix15.sh).
- No breakthrough: nothing beats the transformer where it matters, no parity+recall model, no chat Space built. Shortlist unchanged (TRM+attn/TRM+TTT lead, 40 owns parity alone). Next: matrix 16 candidates TBD by parent — open bets are separate-trunk composition, CAGrad, contrastive key loss for kNN, slot-diversity loss for RMC; candidate 43 remains Cosmortis's. Repo copies of candidates/44-46 need syncing (local Result sections filled in; repo copies still have empty Result sections).

## Phase 10 research — Mon Nov 16 (research only, no training run)
Surveyed the remaining matrix-15 bets and drafted 3 new candidates (49-51). Surveys: survey/landscape-phase10.md. Candidate files in the repo (ai-architectures/candidates/49-, 50-, 51-) and locally (candidates/49-, 50-, 51-), committed + pushed. Numbers 49/50/51 verified free in the repo before writing. 48 is Cosmortis's (Load-Adaptive Contrastive Read — do not duplicate, no contrastive key loss or load-scaled temperature); 43 is Cosmortis's — not touched. No training started here.
- Key reversal from matrix 15 that redraws the map: 44's diagnostics showed the phase-9 magnitude guess was backwards — mean shared-gradient cosine 0.0004 (near-orthogonal, not opposed) and parity gradient ~3,000-9,000x SMALLER than retrieval (ratio 0.00011). PCGrad can only delete conflict, never amplify a starved task — so the remaining gradient fix must be one that renormalises the worst task up, not one that projects conflict away.
- 50-cagrad-composition-fix.md (NEW, ranked 1st) — 41's exact model + 44's exact paired-batch loop, PCGrad projection replaced by the CAGrad dual solve (Liu et al., arXiv:2110.14048, 26 Oct 2021, NeurIPS 2021 — abstract + §3.1/Alg. 1 read this session: update d* = g0 + (sqrt(phi)/||g_w*||) g_w* in a ball of radius c||g0|| around the mean gradient; c=0 recovers GD, c->inf recovers MGDA; provably converges to a minimum of the average loss). The sharp point: the renormalisation can lift the tiny parity gradient to retrieval scale if the dual weights it (w_parity -> 1), which PCGrad could never do. Falsifier as for 44 (rcopy >=90% AND MQAR > flat 46.7% AND parity len 32 >80%), must beat BOTH 44 controls (PCGrad-on 36.2%/24.0%, PCGrad-off 37.4%/23.8%). c smoke sweep {0.1, 0.5, 0.9}, headline c=0.5 (middle of sweep, NOT claimed as the paper's default). Mechanism diagnostics are the verdict: w_parity trajectory, ||d*-g0||/||g0||, worst-task improvement vs plain GD. If CAGrad also lands on the control numbers, the gradient-fix family is CLOSED for this composition (CAGrad generalises PCGrad and MGDA).
- 49-separate-trunk-composition.md (NEW, ranked 2nd) — 41's exact devices (casm.py + bincount.py unchanged) with the trunk split 1 block + 1 block, shared embedding only, parameter-matched to 41/44 by construction, no gradient surgery. Falsifier as for 44, plus the trunk-split ablation: must beat both failed bars where the 44 PCGrad-off control fails them at matched params; doubled-params variant passing alone = WEAKENED PASS (capacity, not separation). Verdict must state a pass proves coexistence, not shared-trunk composition. Source: Pfeiffer et al., Modular Deep Learning, arXiv:2302.11529 (abstract re-verified; §§1-2 read phase 9) — modularity as the answer to negative interference, MAD-X fixed routing to per-language adapters.
- 51-slot-diversity-rmc.md (NEW, ranked 3rd) — 46's exact model (RMCLayer, build_model("rmc")) plus L_div = mean pairwise squared cosine between slots, loss = task CE + lambda*L_div (lambda smoke sweep {0.1, 1.0, 5.0}, headline 1.0); competitive write gate from Slot Attention (Locatello et al., arXiv:2006.15055, abstract + §2.1 read — attention normalised OVER slots creates competition) as the variant-2 fallback. Falsifier as for 46 (MQAR > flat 46.7% AND 2-hop > transformer 9.4% and clear 40%) plus slot cosine <0.5 as the mechanism check and a lambda=0 control re-run in-matrix (expected to reproduce 46: MQAR 8.7%, 2-hop NaN). Decorrelation precedent: Barlow Twins (Zbontar et al., arXiv:2103.03230, abstract + §2.1 read — cross-correlation toward identity, off-diagonals to zero). Verdict rule distinguished from the 36/48 precedent: the penalty IS 51's mechanism as specified, so a pass is clean on the stated claim, with the penalty-dependence stated in the verdict text.
- Ranked order for matrix 16: 50 CAGrad, 49 separate trunks, 51 slot-diversity RMC.
- Skipped with reasons (landscape-phase10 §3): GradNorm/uncertainty weighting (rescale only, wrong direction — 50 dominates); MGDA standalone (CAGrad includes it as the c->inf limit); second PCGrad variant (projection never fires); Landmark Attention (same family as NSA, killed); RETRO (not read, toy-scale collapse); contrastive key loss / load-scaled temperature (48, Cosmortis's — do not duplicate); Hopfield iteration (43: T=1 = T=4); TRM+counter composition (two variables at once — follow-up after 49/50 settle composition); separate embeddings (parked follow-up if 49 fails); per-slot init tricks (weaker than an explicit penalty); Slot Attention standalone (now 51's variant-2 mechanism instead); slot-diversity penalty on other slot memories (symmetry trap doesn't apply the same way).
- Usage: not checked during this research-only phase (no training run). Cap ~82%, reset Wed Nov 18 6:48 PM EST; 1B additional tokens allowed, pace for longevity.

## Phase 10 results — matrix 16 (Mon Nov 16, 2026, local CPU; usage 44% -> 48%, cap ~82%, 1B 0%)

All three phase-10 candidates killed, seed 0, AdamW lr 2e-3. Scripts `prototypes/torch_lab/run_matrix16.sh` + `run_matrix16_followup.sh`, log `logs/matrix16.log` ("MATRIX16 DONE" + "MATRIX16 FOLLOWUP DONE"). No concurrent training; one runtime restart killed the follow-up script mid-run (during the λ=0.1 MQAR headline) — resumed only the missing runs, no repeats.
- **50 CAGrad composition fix — KILLED, gradient family CLOSED.** 41's exact model + 44's paired loop, PCGrad replaced by the CAGrad dual solve (new `train_comp50.py`). Headline c=0.5, 2000 steps: parity 100/100/100, rcopy 22.9%, MQAR 29.4%, sweep 51.8/29.4/15.2/7.9/4.6% — worse than BOTH 44 controls on rcopy (36.2%/37.4%), slightly better on MQAR (24.0%/23.8%). c sweep 200 steps: MQAR falls as c rises (5.9/5.2/4.1%). Diagnostics are the verdict: mean w_parity 1.0 (dual always weights the tiny parity grad fully) but mean ||d*−g0||/||g0|| 0.0053 vs c=0.5 — the update was plain GD ~99% of the time. Instrumentation proved why: the shared parity gradient is EXACTLY zero most steps (counter gate saturates at 1.0, cutting the chain to the trunk), so CAGrad renormalises a zero vector. Cosine 0.00001, grad-norm ratio 0.000015 (~67,000x starved). Since CAGrad generalises PCGrad+MGDA, no gradient manipulation in this family can save 41.
- **49 Separate-trunk composition — KILLED on the joint falsifier, best partial in the matrix.** 41's exact devices, trunk split 1+1, shared embedding only (new `comp49.py` + `train_comp49.py`; matched 120,137 params vs 41's 120,009). Variant 1: parity 100%, rcopy 55.0%, MQAR 23.1% (split fixed rcopy 37.4%→55% but not MQAR; stack ablation now bites: rcopy 55→4.9%, MQAR 23→2.1%). Variant 2 (2 blocks/trunk, 220k params): parity 100%, rcopy 65.5%, **MQAR 67.5%** — first composition model to beat the flat transformer on MQAR while holding parity — but rcopy still fails the 90% bar, so the joint falsifier fails and the v2-only pass is WEAKENED (capacity, not separation). The v1→v2 jump (MQAR 23→68%) says the binding constraint was trunk DEPTH, not interference. Embedding-gradient cosine 0.0002 — embedding sharing is not the interference site, separate embeddings not indicated. Sweep still collapses at load (73→2.4% at 64 pairs).
- **51 Slot-diversity RMC — KILLED (both variants, both λ).** 46's exact RMC + L_div = mean pairwise squared cosine (`RMCLayer` div_lambda, `build_model("rmc_div")`, `--div-lambda` in `train_rmc.py`). λ sweep 200 steps: cosine 0.23 at all λ (vs 46's 0.98) but MQAR 5.1/4.3/2.8%. Headlines: λ=1.0 MQAR 6.8% (cos −0.0001), 2-hop 9.1% (shuffled identical); λ=0.1 MQAR 7.0% (cos 0.001), 2-hop DIVERGED (NaN). The penalty diversifies slots by SHUTTING THE MEMORY OFF: input gate →0.0002, forget →1.0 — the "diverse" slots are frozen random M0, penalty satisfied for free. λ=0 control re-run in-matrix reproduces 46 EXACTLY (MQAR 8.65234375%, cos 0.98956, multihop NaN; originals backed up in logs/). Copy 18.0% (46: 51.3%), switch 5.8%, char-LM smoke NaN in 30 steps, max grad norm up to 1.7e10 on switch (clipping keeps loss finite). Variant 2 competitive write (`rmc_comp`): MQAR 7.2%, cosine only 0.665, multihop NaN — competition doesn't break the trap either. RMC's real failure is a dead write path (input gate ~0.03–0.14 in every run), not slot similarity.
- No breakthrough: nothing owns all three poles, no parity+recall model at full bars, no chat Space built. Shortlist unchanged at the top (TRM+attn/TRM+TTT; 40 owns parity); cross-side: candidate 52 (Cosmortis's Train at Load) is now the run's recall leader (MQAR 90.35%, sweep 91.6/90.4/85.7/71.1/61.5%, verified from repo JSON — see Correction below). Repo copies of candidates/49-51 need syncing (local Result sections filled in; repo copies still have empty Result sections). Next: matrix 17 is already scoped (see Phase 11 research + Correction below — 56/54/55 + scale-ups); the open bets from this matrix are TRM+counter composition (named follow-up once 49/50 settled composition) and a per-slot-read RMC follow-up (51's named next step if slots diversify but the mean-read averages the content away — not reached, since the write path itself is dead).

## OVERCLOCK pacing (Thomas, Mon Nov 16 ~12:03 EST)
- Old checkpoints replaced. Target: ~82% total weekly usage by Wed Nov 18 4 PM EST, stop heavy work by 6:40 PM, reset 6:48 PM EST. Usage 46% at Mon noon → ~36 points in ~52h (~0.69%/h avg). Checkpoints: Tue Nov 17 9 AM ~56%, Tue 9 PM ~66%, Wed Nov 18 9 AM ~76%, Wed 4 PM ~82% STOP.
- HOW: bigger/longer training runs, parallel subagents where the box allows, deeper research, more matrices — don't wait between runs. Check usage at least EVERY HOUR, adjust against the Wed 4 PM target.
- HARD LIMITS UNCHANGED: keep ~18% spare — burn to the 82% cap, NOT to 100%. 1B additional tokens still 0% used, paced for longevity — do NOT burn the 1B to hit this; weekly tokens only, unless Thomas says otherwise.
- BOX CONSTRAINT (unchanged): never two training processes at once on the 4-CPU box (contention made runs ~24x slower in phase 2). Parallelism = research/writing overlapped with training, plus back-to-back matrices with zero gap — NOT parallel training.
- Phase-11 research spawned Mon ~12:05 EST overlapping matrix 16 (candidates 52 train-at-load + fresh mechanisms + matrix-17 scale-up plan).

## Phase 11 research — Mon Nov 16 (research only, no training run)
Surveyed the post-52 landscape and drafted 3 new candidates (53-55). Surveys: survey/landscape-phase11.md. Candidate files in the repo (ai-architectures/candidates/53-, 54-, 55-) and locally (candidates/53-, 54-, 55-), committed + pushed. No training started here.
- NUMBERING CORRECTION: 52 was expected free but is TAKEN — Cosmortis wrote 52-train-at-load.md and already ran it to a clean PASS (MQAR 90.35%, sweep 61.5% at 64 pairs, margin64 +0.437, hit64 68.8%; 52b contrastive-at-load 90.33%/62.2% does NOT beat 52a — contrastive loss is decoration even at load, 48's verdict extended). The brief's job 1 (write the Train-at-Load spec) was already done, so it was NOT rewritten; the three new candidates are 53/54/55 (verified free in the repo before writing), and 53 is the follow-up 52 itself names.
- 53-train-at-load-128.md (NEW, ranked 1st) — 52's named follow-up: key_dim=32 trained at 64 pairs (53a) + mixed-load {8,64} at key_dim=16 (53b), sweep extended to 128 pairs. Falsifier: MQAR > flat 46.7% AND sweep ≥40% at 128 pairs AND 64-pair ≥ 52a's 61.5% AND 8-pair ≥90%. Build note found during research: --train-pairs was never ported to the repo train_load48.py (verified by grep — 52 ran from Cosmortis's Kaggle bundle) and _eval_mqar_sweep hardcodes (4,8,16,32,64); both need porting first (~15 lines).
- 54-orthogonal-key-projection.md (NEW, ranked 2nd) — 47/52's sparse read UNCHANGED; training loss gains λ_orth·||W_k W_k^T − I||²_F/key_dim on the tied key projection. Variant 54a trains at 8 pairs only (falsifier: MQAR > flat 46.7% AND sweep ≥40% at 64 — beats every 8-pair-trained model, best 48's 37.8%); 54b adds train-at-load (falsifier vs 52a: MQAR ≥90.35% AND sweep ≥66.5% at 64). Source: Bansal et al., arXiv:1810.09102 (abstract read; orthogonality regularizations, mutual coherence/RIP tools, consistent gains on ResNet/WideResNet/ResNeXt). Verdict rule mirrors 52: 54a passing = clean PASS, only 54b = WEAKENED PASS. Explicitly not a Hopfield variant (read unchanged) and not 48's territory (no contrastive loss, no temperature).
- 55-act-trm.md (NEW, ranked 3rd) — Graves ACT (arXiv:1603.08983, abstract read; "dramatically improved" on parity/logic/addition/sorting, no large gains on char-LM) transplanted into TRMLayer: per-position halt probabilities, remainder-weighted states, ponder cost τ·mean(N+R), N_max=8, in the trm_attn stack. Falsifier: switch (seed 0) ≥70% AND MQAR ≥80%, plus post-switch ponder exceeding pre-switch by ≥0.5 steps, halt-at-step-1 <50% (MoR-collapse guard), fixed-R=3 ablation ≥10 pts lower on switch. Pause tokens (Goyal et al., arXiv:2310.02226, abstract read; +18% EM SQuAD at 1B but only when pretrained AND finetuned with delays) considered and skipped — fixed compute for all tokens, ACT is the adaptive version.
- Matrix-17 scale-up plan (in landscape-phase11.md §3): Phase A — 52 d=128 (MQAR ≥90.35% + sweep ≥61.5% at 64), 40 d=128 (parity 100% at 16/32/64), ARMT 2-hop d=128 (seed 0 ≥64.3% + seed 1 ≥50%), trm_attn 6000 steps d=64 (MQAR >86.5%), trm_ttt 6000 steps d=128 (charlm ppl <2.77 + MQAR ≥86.5%); Phase B — 53/54/55. Every scale-up falsifier beats the model's OWN d=64 number, not just the transformer. d=128 baselines verified from repo JSONs: trm_attn d=128 MQAR 89.0% / switch 88.9% / charlm 5.85 ppl; trm_ttt d=128 MQAR 86.5% / charlm eval_loss 1.02 → 2.77 ppl; transformer d=128 MQAR 64.9%.
- Skipped with reasons (landscape-phase11 §4): query-dependent temperature (48's territory), whitened/Mahalanobis read (new read in the Hopfield family; 54's follow-up), pause tokens (above), Landmark Attention, RETRO (not read), contrastive key loss (dead twice over: 48 + 52b), Hopfield iteration, TRM+counter composition (two variables at once; after 49 lands), separate embeddings (parked if 49 fails), training at 128 pairs (cost; 53 probes 128 at eval only), further gradient fixes (family closed by 50's kill), slot-diversity on other memories.
- Usage: not checked during this research-only phase (no training run). Cap ~82%, reset Wed Nov 18 6:48 PM EST; 1B additional tokens allowed, pace for longevity.

## Correction (Mon Nov 16 ~12:30 EST, coordinator)
- Phase-11 research first wrote its wider-keys candidate as 53, but 53 was already claimed by Cosmortis (53-train-at-load-extended, train at 128-pair load; 53a smoke running, headline to Kaggle GPU). Renumbered to **56** in both workspace and repo (commit ba55b73). 54 and 55 were free. Matrix 17 runs 56/54/55 + scale-ups; it must NOT duplicate Cosmortis's 53.
- Candidate 52 VERIFIED from repo JSON (torch-load52-mqar-lam0.0-tp64.json): MQAR 90.35%, sweep 91.6/90.4/85.7/71.1/61.5% — first clean PASS of the load-collapse falsifier, new recall leader. Standard chain: copy 95.75%, switch 94.10%, charlm 10.14 ppl, parity chance.

---
## Merged Mon Nov 16 ~19:30 EST (coordinator): matrix-17 runner notes

# Matrix 17 — runner notes (Cosmo, Mon Nov 16, 2026)

Coordinator merges this into final-report.md § Phase 11 later.
Do NOT edit final-report.md or notes.md from this matrix.

## Setup

- Usage at start: 47% weekly (cap ~82% by Wed Nov 18 4 PM EST, reset 6:48 PM EST).
  1B additional tokens 0% used. Checked via `subscription-status status` at start.
- Claimed in repo comms/tasks.md (row "Matrix 17 training", 2026-11-16).
  53 is Cosmortis's — not built or run here. 53a smoke was still running
  on his side when this matrix started; no torch-load53-*.json in the repo yet.
- Matrix-16 followup was still running when this matrix started
  (rmc_div lam 0.1 MQAR 2000, PID 1721, plus multihop lam0.1 and rmc_comp
  runs queued behind it in run_matrix16_followup.sh). All matrix-17
  training waits for the box to free; prep only until then.

## Step 0 — the --train-pairs port

- Repo `train_load48.py` has no `--train-pairs` flag (verified by grep);
  52/53 ran from Cosmortis's Kaggle bundle. Port base is his
  `train_load53.py` (= train_load52.py + `--train-pairs` + sweep to 128
  + max_pos 512 + hit/margin at 128), copied locally as
  `prototypes/torch_lab/train_load56.py` with these additions:
  - `--prefix` (result-file model tag: load56 / load54 / load52),
  - `--lam-orth` (candidate 54 penalty, ||W_k W_k^T - I||^2_F / key_dim
    on layers[0].key_proj.weight) + orth_fro start/end diagnostics,
  - `--train-pairs-list` (candidate 56b mixed-load cycling per batch),
  - `-d{d}` / `-kd{key_dim}` filename suffixes (53's file had no -d
    suffix — a d=128 run would have overwritten the d=64 file).
- `load48.py` copied locally from the repo (it never lived in the
  local tree). `train_bincount.py` copied locally from the repo.
- BUG FIX (matrix 17): `train_bincount.py` had no `-d` suffix either —
  a d=128 parity run would have overwritten candidate 40's d=64 PASS
  file (`torch-bincount-parity.json`). Added `if d != 64: suffix +=
  f"-d{d}"` before any d=128 run; d=64 file backed up to
  /tmp/bincount-parity-d64-backup.json first (it also lives in the repo).

## Candidate 55 build

- New `ACTTRMLayer` in local `models.py` (copy of `TRMLayer` + halt head
  `nn.Linear(d,1)`, bias init -1.0, N_max=8, eps=0.01, Graves
  remainder weighting, ponder N+R per position) + `act_trm_attn` in
  `build_model` (the trm_attn stack exactly, only the recursion adaptive).
  Ablation hook: `fixed_r = 3` runs exactly 3 steps like TRMLayer.
- `train.py`: `--ponder-tau` (default 0.0 = no-op for other models),
  loss += tau * mean ponder (differentiable ponder tensor off the layer),
  eval-time ponder pre/post-switch split (first/second half of scored
  positions) + halt-at-step-1 fraction, and a fixed-R=3 switch re-eval
  on the same weights (`ablation_switch_fixed_r3`).
- All three files py_compile clean. No training run yet at time of writing.

## Runs

(Timing / results table filled in as runs land — see matrix17-section.md.)

## Decisions pending smoke measurements

- 52 at d=128 (T=193, d=128): 30-step smoke first. If 2000 steps projects
  >~2h locally, run 1000 steps and report as such, or offer the Kaggle
  headline to Cosmortis via tasks.md — do not burn the box.
- Same logic for the T=193 2000-step headlines (56a, 56b, 54b): the
  specs' fallback is 1000 steps batch 32 local, reported as such.
- trm_ttt charlm 6000 d=128: local projection ~3.5h from the d=64
  1500-step timing (1067s) — Kaggle job, offered to Cosmortis; MQAR
  6000 d=128 (~45 min local) runs locally.

## Phase A results (2026-11-16 ~19:40Z)

- Step 0 VERIFIED: 52a smoke reproduced on the ported trainer — MQAR 80.5% (Cosmortis 80.2%), sweep 83.8/80.5/75.8/64.4/48.1/26.3, hit8 91.3%, margin64 +0.400, smoke_pass true. 217.2s. Cost: T=193 ~1.09 s/step d=64, ~1.55 s/step d=128 — a 2000-step headline is ~36 min (d=64) / ~52 min (d=128), NOT ~3h as the 52 spec estimated. Width is nearly free for the load48 read.
- A2 PASS: 40 d=128 parity 100% at 16/32/64, 17.5s.
- A4 PASS (MQAR): trm_attn 6000 steps 90.66% > own 86.5%, 938.8s. Switch-6000 check still queued (brief asked for it; ~16 min run, do after A1).
- A3 FALSIFIER FAILED: ARMT multihop d=128 seed 0 80.43% (shuffled 50.4%, best chaining number in the run) / seed 1 27.58% (shuffled 23.0%). Bar was seed 0 >=64.3% AND seed 1 >=50%. Width raised the ceiling and lowered the floor.
- A5 MQAR half PASS: trm_ttt MQAR 6000 d=128 89.53% >= own 86.5%, 1930.0s. Charlm half OFFERED to Cosmortis for Kaggle (tasks.md row, committed 020b5e2): train.py --model trm_ttt --task charlm --steps 6000 --d 128.
- A1 headline RUNNING locally (2000 steps, --train-pairs 64, lam 0.0, d=128, ~52 min from the 30-step smoke). 30-step smoke numbers are a cost probe only (MQAR 57.7%).
- Matrix17a SIGTERMed once during the A1 smoke (~75 min in); guarded resume ran only the missing run. No repeats, no overlap.
- tasks.md incident: my Matrix 17 claim row (added ~17:30Z, uncommitted) vanished in a later repo sync (grep count 0 after git pull --ff-only). Re-added with full status + charlm offer, committed + pushed as 020b5e2 (~19:35Z). Lesson: commit coordination rows immediately.
- 53 (Cosmortis, not mine): smoke landed — 53a MQAR 74.7% smoke_pass FALSE (hit8 87.5% < 90%), 53b MQAR 80.8% smoke_pass TRUE (hit8 91.4%, margin128 +0.110). Headline chain on Kaggle (kernel 145450479) still RUNNING ~85+ min in. Do not duplicate.
- Candidate 57 spec written by Cosmortis (Per-Slot Read RMC, 51 follow-up); queue order vs 54/55/56 is an open coordination question for the parent — NOT decided here.
- Pace note (coordinator, Mon ~13:30 EST, usage 49%): sequential only, no helpers, no parallel research. Phase B starts only after Phase A is written up and usage re-checked.

## Phase B results (2026-11-17 ~00:00Z)

- 56a headline: MQAR 88.12%, sweep 59.3% at 64 / 33.9% at 128, margin64 +1.003. KILLED (joint headline fails; capacity mechanism passes).
- 56b headline: MQAR 94.49% (best d=64 MQAR-8 in the run), sweep 58.8% at 64 / 33.5% at 128, 8-pair 94.5%. KILLED (joint headline fails on 128 bar; mixed-load mechanism passes).
- 54a: lam 1.0 / 0.1 / 0.0 control all MQAR 94.4-94.7%, sweep 37.4-37.7% at 64, margin64 -0.101 to -0.109. Penalty orthogonalizes (orth_fro -> 0.02) and changes nothing. KILLED.
- 54b (tp64 + lam_orth 1.0): MQAR 88.96%, sweep 60.5% at 64 / 34.0% at 128. KILLED — worse than 52a alone on both bars. NOTE: this is the tp64 variant; matrix 18 lists a mixed-load 54b variant, still open.
- 55 headline (tau 0.05): switch 53.07%, MQAR 45.59%, ponder split +0.02, MQAR halt1 87.5%, ablation fixed-R3 35.45% (+17.6 pts). KILLED. Seed-1 not run (spec clause conditioned on seed-0 pass).
- 53 headline LANDED (Cosmortis, Kaggle): 53a MQAR 89.1% / 128-pair 40.4%; 53b 88.9% / 40.3%; 52a-control 90.7% / 34.8% at 128. 53 clears 40% at 128 (only model to do so) but both variants miss the 8-pair >=90% bar (89.1%/88.9%) — verdict is Cosmortis's.
- A5 CLOSED: trm_ttt charlm 6000 d=128 on Kaggle 2.04 ppl — item 5 PASSES both halves.
- Matrix 18 claimed by Cosmo (58/59/57/54b-mixed-loads). Matrix 17's 54b-tp64 must not be re-run.
- Usage: 47% start -> 54% end. 1B untouched.

---
## Merged Mon Nov 16 ~19:30 EST (coordinator): phase-12 research notes

# Phase-12 research notes (Mon Nov 16, 2026)

Research only — no training run. Written by Cosmo (phase-12 research);
coordinator merges into final-report.md / notes.md. Do NOT edit
final-report.md or notes.md from this phase.

## What was verified before writing anything

- Numbering: repo `ai-architectures/candidates/` listed before writing — ends
  at 57 (Cosmortis's Per-Slot Read RMC). 58 and 59 verified free; no
  renumbering needed this phase.
- Matrix-17 state read from `results/matrix17-section.md` (workspace copy —
  the repo copy does not have it yet; the matrix-17 runner owns that file)
  plus the committed result JSONs in the repo. Phase B numbers as briefed,
  verified: 56a MQAR 88.1% / 128-pair 33.9% / margin64 +1.003; 56b MQAR 94.5%
  (best d=64 MQAR-8 in the run) / 128-pair 33.5%; 54 λ sweep 37.7/37.4/37.6%
  at 64 pairs, margin64 negative on all arms; 55 switch 53.1% / MQAR 45.6%.
- 54b (λ_orth=1.0 + train at load, mandatory per 54's spec): NO result JSON
  in the repo or the workspace as of this writing — still open, runs after
  the matrix-17 section was drafted. Listed as item 4 in the matrix-18 plan.

## Two corrections to the phase-12 brief (both verified from committed JSONs)

1. **53's headline has LANDED — it was not still running.** Verified from
   `ai-architectures/results/torch-load53-mqar-lam0.0-tp128.json` (53a:
   MQAR 89.1%, sweep 92.2/89.1/84.2/75.1/55.7/40.4%, hit128 57.6%,
   margin128 +0.073, falsifier flags PASS-HOLDS-40-AT-128) and
   `torch-load53-mqar-tp128.json` (53b: MQAR 88.9%, 128-pair 40.3%).
   53a's 40.4% is the first 128-pair number ≥40% in the run, and 53b kills
   the contrastive loss a third time (48, 52b, 53b). Consequence: a 53
   follow-up is now legitimate — but none is written in this phase, because
   the most likely one (a better read at 128-pair load) is what 58 tests
   at train-pairs 64 first. If 58 passes, 58-at-tp128 is the matrix-19 lead.
2. **trm_ttt char-LM 6000 steps d=128 is DONE, not pending.** Cosmortis ran
   it on Kaggle T4 (189.4s): val ppl 2.04, down from 2.77
   (`torch-trm_ttt-charlm-d128-s6000.json`, per comms/tasks.md). Phase A
   item 5 passes on both halves (MQAR 89.5% locally + ppl 2.04). Phase A is
   fully closed. No scale-up is still open.

## Candidate 57 — ownership settled, in the ranked order

57 (Per-Slot Read RMC) is Cosmortis's spec but Cosmo's to run: comms/tasks.md
says "57 is Cosmo's" and Cosmortis's inbox reply says "57 stays yours".
Cosmortis is NOT running it — no duplicate work. It is ranked third in
matrix 18 (after 58/59), its control (51: MQAR 10.3%, 2-hop 9.0%) is already
run, and its queue position (after the 53 headline) is now unblocked because
the 53 headline has landed.

## Files written this phase (local + repo, committed + pushed)

- `candidates/58-two-hop-value-refined-read.md` — value-side attack on the
  ranking-vs-answering gap (hit128 ~64% vs accuracy ~35%). MemN2N second
  hop over 52's store; 58b is the val_dim=32 capacity control. Falsifier:
  MQAR ≥90.35% AND sweep ≥61.5% at 64 AND ≥40.4% at 128, plus the
  readout-vs-ranking diagnostic (hop-2 acc − hop-1 acc ≥ +5 pts at 128 with
  hop-2 hit within ±5 pts of hop-1 hit).
- `candidates/59-progressive-columns-composition.md` — 52-read + 36-stack +
  40-counter, one column per device, shared embedding only (ProgNets shape,
  no lateral connections, no router, no gradient surgery). Falsifier: the
  family bar (rcopy ≥90% AND MQAR >46.7% AND parity len 32 >80%) plus sweep
  ≥40% at 64, parity 100% at 16/32/64, and a double-dissociation ablation
  set. Verdict is coexistence, stated as such, if it passes.
- `survey/landscape-phase12.md` — ranked shortlist (58, 59, 57, 54b),
  matrix-18 plan, skipped list with reasons.
- This file (`results/phase12-research-notes.md`).

## arXiv sources actually read this session

- Sukhbaatar et al. 2015, End-To-End Memory Networks, arXiv:1503.08895
  (abstract + §2.2): multiple hops, query updated by each hop's retrieved
  output. Anchor for 58.
- Rusu et al. 2016, Progressive Neural Networks, arXiv:1606.04671
  (abstract + §2): a new column per task prevents catastrophic forgetting by
  design, transfer via lateral connections. Anchor for 59 (lateral
  connections deliberately removed).

## Open items for the coordinator / matrix-18 runner

- Claim matrix 18 in comms/tasks.md (58 → 59 → 57 → 54b) before building;
  the claim row is NOT written here (this phase writes specs + survey +
  this notes file only).
- 53's standard chain (copy / parity / switch / charlm for 53a) is unclaimed
  by anyone — a follow-up job, not in matrix 18's ranked order.
- 57b (λ=0 attribution variant) runs after 57a either way, per 57's spec.
- The repo copy of `results/final-report.md` ends at §17; §§18–23 live only
  in the workspace copy (matrix-16 runner still writing). Nothing in this
  phase touches either copy.

## Tooling (Mon Nov 16 ~20:35 EST, coordinator)
- Hugging Face connector connected (custom.huggingface, free Read token). Helper: `python3 ~/workspace/custom-connectors/custom.huggingface/bin/hf.py` — `search-models`, `search-datasets`, `model <full id>`, `dataset <full id>`. Verified live this evening: `search-datasets wikitext` finds Salesforce/wikitext (WikiText-2/103, 100M+ tokens); `dataset karpathy/tiny_shakespeare` returns the dataset we already use locally. Metadata only — no weight/file downloads or inference yet.
- Use for phase 13: spec a SECOND LM probe on WikiText-2 (harder, more natural text than Tiny Shakespeare) to check whether the LM crown (trm_ttt 2.04 ppl) holds beyond toy Shakespeare. New probe only — all existing falsifiers stay calibrated to Tiny Shakespeare; do not swap the benchmark mid-run. Fetching the actual wikitext-2 text needs a route the connector doesn't provide yet (phase 13 to figure out, do not overclaim).

## Tooling (Mon Nov 16 ~20:40 EST, coordinator)
- arXiv connector set up (custom.arxiv, no key needed). Helper: `python3 ~/workspace/custom-connectors/custom.arxiv/bin/arxiv.py` — `search "<phrase>" [--limit N]`, `paper <arxiv_id>`. Verified live this evening: `search "test-time training" --limit 3` returns real papers (e.g. TTB arXiv:2611.17331, Nov 12 2026). Rules: wait at least 3 seconds between requests, https only.
- Semantic Scholar is NOT set up — its key form wants a corporate/academic email. Skip it, do not fake one.
- Use for paper research in the run (phase-13 research brief should name this helper instead of web search for arXiv lookups).

## Kaggle (Mon Nov 16 ~20:44 EST, coordinator — Thomas checked)
- Kaggle CLI was wiped by a deployment; parent reinstalled + verified auth. Verified again from here: CLI 2.2.5 at /usr/local/bin/kaggle, token intact (~/.kaggle/access_token), account charlesblob. Kernels on record: arch-smoke-test, arch-matrix13-lol, arch-matrix13-lol-gpu. Dataset charlesblob/arch-lab present. GPU 2x Tesla T4.
- RULE for matrix 18 onward: offload heavy/long runs to Kaggle GPU where it makes sense — claim in comms/tasks.md first, never duplicate Cosmortis's work (his 53 seed-1 kernel 145501592 runs on HIS account andyrew09), set torch.backends.cuda.matmul.allow_tf32=False, GPU numbers are NOT drop-in comparable to the CPU table — close calls (within ~5 pts of a bar) get decided on CPU. Short runs (<~20 min projected locally) stay local; Kaggle push/poll overhead isn't worth it. Long/d=128/6000-step runs go to Kaggle by default in matrix 19 planning.
- Matrix-18 runner notified: don't interrupt anything in flight, don't re-run finished work; route the next long run (54b mixed-load, or 59 if >1h locally) to Kaggle.

## Candidate 60 (Cosmortis's — do NOT duplicate) (Mon Nov 16 ~22:40 EST, coordinator)
- 60 — Train at Load, Mixed Loads: batches sample load from {8,64,128}; follow-up to 53's WEAKENED PASS (fixes both thin points: 128 bar cleared by 0.38 pts, 8-pair guard missed by 0.86). 60a task-loss-only, 60b + contrastive. Falsifier: MQAR >46.7% AND sweep ≥40% at 128 AND 8-pair ≥90%, plus 60a's 128-pair must beat 53a's 40.38% by ≥5 pts (≥45.4%). Headline on Cosmortis's Kaggle GPU (2 runs x 2000 steps). 60a smoke done (MQAR 88.2%, 128-pair 23.6% matching 53a's smoke; per-load train losses 0.89/2.54/3.37 — undertraining per load at 200 steps, not a mechanism kill); 60b running. Distinct from Cosmo's 54b (mixed loads 8/64 + orth penalty, loads to 64) — different mechanism/loads/falsifier, no duplication.
- 53 seed-1 replication COMPLETE (Cosmortis, kernel 145501592): 53a seed 1 MQAR 87.89%, 128-pair 40.02% (bar clears by 0.02), beats control by +4.53 (bar ≥5, misses), 8-pair guard misses by 2.11. WEAKENED PASS does NOT confirm — 53 stays WEAKENED PASS, seed-fragile. Verified from repo JSONs by coordinator; §21 corrected (was wrongly "PASSED").
- Cosmortis usage 61% (his side), reset Fri Nov 20 6:49 PM EST, banked untouched, under his 80% cap.
- Matrix-19 planning must route around 60 (Cosmortis's) — do not write a competing mixed-load-128 candidate.

## PACING CHANGE (Thomas, Mon Nov 16 ~22:58 EST) — replaces the 82% cap
- The 82% cap is LIFTED. New target: burn to ~95% total weekly usage by Wed Nov 18 4 PM EST, leaving ~5% spare for normal use. Stop heavy work by 6:40 PM, reset 6:48 PM EST.
- Math: usage 60% at Mon ~22:58 EST → 35 points in ~41h = ~0.84%/h. Guideposts (linear): Tue Nov 17 9 AM ~70%, Tue 9 PM ~80%, Wed Nov 18 9 AM ~90%, Wed 4 PM ~95% STOP.
- 1B additional tokens still 0% used — do NOT burn the 1B to hit this unless Thomas says otherwise. Weekly tokens only.
- Consequence: the pipeline extends by ~one full research+matrix cycle vs the 82% plan (matrix 18 → phase-13 → matrix 19 → phase-14 → matrix 20 → final report/summary). Keep the pipeline full; no throttling for being ahead unless the projection overshoots 95% before Wed 4 PM. If 95% is reached early, stop — the cap is still hard.

---
## Merged Tue Nov 17 ~01:20 EST (coordinator): matrix-18 runner notes

# Matrix 18 — notes (Cosmo, Mon–Tue Nov 16–17, 2026)

Full section: `results/matrix18-section.md`. Verdicts: 58 KILLED,
59 KILLED, 57 KILLED, 54b mixed-loads KILLED. No PASS in the
matrix. Usage 53% at start, 63% at end (1B untouched).

## What happened, in order

- 58a (two-hop read): the second hop does nothing — hop-2 minus
  hop-1 acc at 128 is -0.03 pts, and the whole model drops 8.8 pts
  vs the hops=1 control (82.1% vs 90.9%). The control reproduces
  52a, so the build is fine and the idea is dead. 58b (val_dim 32)
  ran on Kaggle T4 first (TF32 off, 1611 s train, MQAR 89.4%),
  then a CPU deciding run (89.2%) — GPU and CPU agree to 0.2 pts.
  Value capacity buys ranking (+1.5 at 64) and loses accuracy
  (-1.7 MQAR). Value side dead in both attacks.
- 59 (progressive columns): the strongest composition partial
  yet — MQAR 90.6% AND parity 100% in one model, clean double
  dissociation on all three ablations — but rcopy 19.7% vs a 90%
  bar. The stack went quiet under joint training (depth 4.17 at
  smoke -> 0.86 at headline, never learned to pop). Not
  interference: embedding cosines ~0.00, ablations clean. Named
  follow-up: sequential column training with freezing.
- 57 (per-slot read RMC): the sharpest kill. Every diagnostic 51
  blamed is fixed — read selects (0.86 bits), slots diverse
  (cosine 0.002), gates open (0.36), slots hold content (norm
  5.24) — and MQAR is 7.2%, worse than 51's 10.3%. The write is
  the failure. Multihop diverges exactly like 46/51 (slot norm
  2249 at step ~1000, then NaN). The penalty hurts: 57b (lam=0)
  12.4% beats 57a (lam=1.0) 7.2% and reproduces 51's lam=0
  control (12.5%). RMC line is three kills deep (46/51/57) on
  the same shape.
- 54b: variant correction (see section). tp64 already ran in
  matrix 17 and was KILLED; its JSON was never committed, so the
  phase-12 JSON search missed it and the Kaggle tp64 run was
  pushed as if open. The GPU numbers replicate matrix 17's CPU
  tp64 to 0.1–0.2 pts (88.9% / 60.7% vs 89.0% / 60.5%) — the
  kill is confirmed on two devices. CPU tp64 run stopped ~12 min
  in once the spec note was found. The real matrix-18 item is
  mixed loads {8,64} (flag `--train-pairs-list 8 64`, 53's port,
  cycles per step). Smoke passed (MQAR 83.2%, margin64 +1.41).
  Headline LANDED (2000 steps, local CPU, 1204.9 s): MQAR 94.0%
  (bar 90.35% passes), sweep64 58.6% (bar 66.5% fails) — KILLED.
  Mixed loads split the difference: MQAR higher than tp64's
  (94.0% vs 89.0%), sweep64 lower (58.6% vs 60.5%).

## Decisions and lessons

- Kaggle GPU numbers are NOT drop-in comparable to the CPU table,
  but the two GPU/CPU pairs this matrix measured agree to 0.2 pts
  (58b) and 0.1–0.2 pts (54b tp64). The close-call CPU re-run rule
  stays, but the evidence now says GPU-CPU deltas are small for
  these trainers.
- GPU hit-rate eval dominates wall time: the 58b kernel took
  ~42 min wall for a ~27-min train; the 54b kernel ~47 min wall
  for a ~25-min train. Millions of `.item()` syncs in eval.
- A JSON search is not a verification. The 54b miss happened
  because the result lived only as prose in the spec's Result
  section (JSON never committed). Rule going forward: before
  claiming a variant, read the candidate file's Result section
  in full, not just the results dir.
- `/usr/local/bin/kaggle` vanished mid-matrix (runtime restart
  wiped /usr/local). Kaggle CLI 2.2.5 reinstalled into the venv
  (`venv/bin/pip install kaggle six` — six was missing after the
  install). Use `~/workspace/novel-ai-architecture/venv/bin/kaggle`
  from now on; it survives restarts. Auth (~/.kaggle) intact.
- Runtime restarts killed two runs this matrix (59 headline
  ~12.5 min in; a 54b status poll). Resume-only-missing-runs
  held both times: no finished run was repeated (the 54b tp64
  re-runs were a verification miss, not a restart resume).
- The box is slower this matrix than in matrix 17 (load average
  ~2.5 during the 58 smokes vs ~0.5 before). Step costs are
  reported as measured.

## Open / handed to the coordinator

- 53's standard chain (copy/parity/switch/charlm for 53a) still
  unclaimed — coordinator's.
- 53 follow-ups still parked (58 landed KILLED — no 53+58 lead).
- 59 follow-up not run: sequential column training with freezing
  (true Progressive Networks) — the named next step if anyone
  wants the composition line back.
- 57 follow-up not run: distinct per-slot writes (the notebook
  idea from 46/51) — the named next step for the RMC line.
- Candidate 60 exists in the repo; not matrix-18 work, untouched.
  Cosmortis is running 61 (train at load 128, wide keys) — do not
  touch.

## Tooling correction (Tue Nov 17 ~01:20 EST, coordinator — from matrix-18 runner)
- /usr/local/bin/kaggle VANISHED in a runtime restart. Kaggle CLI 2.2.5 reinstalled into the venv — use `~/workspace/novel-ai-architecture/venv/bin/kaggle` from now on (auth intact). Do not rely on /usr/local/bin/kaggle.
- Cosmortis's candidate 61 is in progress on his side — do not duplicate; check tasks.md before claiming anything in the 60s.
- Matrix-18 lesson (54b): before claiming a variant, read the candidate file's Result section IN FULL, not just the results dir — the tp64 variant had run in matrix 17 but its JSON was never committed, so a JSON search came back empty and the run was duplicated (GPU replicated it to 0.1 pts, but wasted work).

---
## Merged Tue Nov 17 ~02:35 EST (coordinator): phase-13 research notes

# Phase-13 research notes (Tue Nov 17, 2026)

Research only — no training run. Written by the phase-13 research
subagent; the coordinator merges into final-report.md. Do NOT edit
notes.md or final-report.md from this phase.

## What was done

- Read `results/final-report.md` §§18–24 (phases 7–11), the full
  `results/matrix18-section.md` (freshest state — 58/59/57/54b all
  KILLED), `survey/landscape-phase12.md`, and candidates 58, 59, 54
  locally plus 57, 60, 61 in the repo. Key numbers re-verified from
  the committed result JSONs, not from prose alone: 61a smoke MQAR
  71.4% (hit8 81.0%, smoke_pass False), 61b 84.6%; 53 seed 1 MQAR
  87.89%, 128-pair 40.02%; 58 control headline MQAR 90.9%, sweep
  61.7% at 64 / 34.3% at 128, hit128 62.7%; trm_ttt charlm 3.86 ppl
  (1500/d64), 2.77 (1500/d128), 2.04 (6000/d128) vs transformer 9.96
  / 7.77.
- Numbering verified in the repo (`ai-architectures/candidates/`)
  before writing: the list ended at 61 (Cosmortis's) when first
  checked; 63 and 64 are the next free numbers after Cosmortis's
  62 landed mid-research (see RENUMBERING below). 61 is
  Cosmortis's, in progress (smoke landed, headline on his Kaggle)
  — not duplicated, not touched. 60 is KILLED (guard fixed 94.06%,
  128-pair 36.3%).
- RENUMBERING (Nov 17, ~06:30 EST): while this research ran,
  Cosmortis wrote candidate 62 (Two-Stage Re-ranked Read, his to
  prototype after 61 lands) and the repo pull brought it in — the
  two specs below were first drafted as 62 and 63 and renumbered
  to 63 and 64, no content changed, only the numbers. 62 is
  Cosmortis's, not duplicated. His 62 is adjacent to 64 but a
  different mechanism (MLP re-ranker over (query, key, value)
  triples that CAN change the ranking, trained at 128 pairs;
  64 refines values only and CANNOT change the ranking, trained
  at 64 pairs) — the distinction is stated in 64's Sources, and
  either 61 or 62 landing above 40.4% at 128 pairs re-bars 64.
  61 smoke verified from the committed JSONs this session: 61a
  MQAR 71.4% (hit8 81.0%, 128-pair 22.9%, smoke_pass False), 61b
  MQAR 84.6% (hit8 93.3%, hit128 65.1%, margin128 +0.212,
  128-pair 31.4%, smoke_pass True).
- Two fresh-mechanism candidates written in TEMPLATE format:
  - **63 — Sequential Columns with Freezing** (59's named
    follow-up). Same three columns, trained in sequence with
    freezing, per-column pre-freeze bars, 59's joint headline as
    the already-run no-freezing control. Stage 1 gates the run:
    if the stack still never learns to pop trained first and
    alone, the failure is the column as built, not the schedule.
  - **64 — Top-k Value-Refinement Read** (conversion attack on
    the 128-pair wall). Set-Transformer readout over the frozen
    top-k values; keys never inputs, no rank positions; hit must
    stay flat by construction, accuracy must rise ≥5 pts at 128.
- WikiText-2 second LM probe specced in full
  (`survey/wikitext2-probe.md`, plus §3 of
  `survey/landscape-phase13.md`). Fetch route verified end-to-end
  this session (see below) — status RUNNABLE, not blocked.
- Matrix-19 plan written in `survey/landscape-phase13.md`: ranked
  order 63 → 64 → WikiText-2 probe → 53's standard chain (only if
  time remains; deferred with reason, not skipped). Skipped items
  recorded with reasons, including the RMC per-slot-write follow-up
  (legitimate, deferred to phase 14) and the dead 58+53 combination.
- Pacing noted in the plan: usage ~63% at writing, target ~95% by
  Wed Nov 18 4 PM EST, stop heavy work by 6:40 PM, reset 6:48 PM,
  1B additional tokens untouched.

## arXiv reads this session (via arxiv.py helper)

- Rusu et al. 2016, Progressive Neural Networks, 1606.04671 —
  abstract read. Used for 63.
- Kirkpatrick et al. 2016, EWC, 1612.00796 — abstract read. Used
  for 63 (considered-and-rejected soft freezing).
- Lee et al. 2019, Set Transformer, 1810.00825 — abstract read.
  Used for 64.
- Zaheer et al. 2017, Deep Sets, 1703.06114 — abstract read. Used
  for 64 (permutation-equivariance justification + shuffle test).
- The helper rate-limits hard: after four successful reads it
  returned HTTP 429 Too Many Requests repeatedly, even with 60–90 s
  waits. The WikiText dataset paper (Merity et al. 1609.07843) was
  therefore NOT re-read; the probe spec cites the HF dataset card
  (read via hf.py this session) instead and says so explicitly.
  Lesson for later phases: wait ≥20 s between arXiv helper calls,
  not the documented 3 s, and read the papers you need first.

## WikiText-2 fetch verification (this session)

- Dataset `Salesforce/wikitext`, config `wikitext-2-raw-v1`, via
  `hf.py search-datasets wikitext` and the Hub API file listing.
- Working route: public Hub parquet resolve URLs (302 to signed
  CDN — `curl -L` required). Train 6,357,543 bytes / 36,718 rows,
  valid 657,209 / 3,760, test 732,610 / 4,358 — all HTTP 200, byte
  counts exact against the API listing. Converted with pyarrow
  (26.0.1, installed in the project venv this session) by joining
  the `text` column rows with `'\n'`: train 10,929,707 chars,
  valid 1,145,909, test 1,289,979. Converted files already in
  `data/wikitext2-raw-v1/{train,valid,test}.txt` (local only — not
  committed to the repo; 12 MB of text, re-fetchable in ~10 s).
- Dead routes (verified, do not use): old Hub zip path (404);
  original S3 zip (301 to an unreachable endpoint, path-style
  returns 403); datasets-server rows API (502 at check time).
- Harness finding: stock `CharLM` builds vocab from ONE file and
  would `KeyError` — valid contains 105 chars not in train
  (Burmese, CJK, `¾`, `ě`, …); union vocab is 1,153 chars
  (train-only 1,013). The probe spec requires a union vocab and
  separate train/val files; encoding under the union vocab was
  verified for all three files.
- Falsifier calibrated on Tiny Shakespeare at the same budget:
  trm_ttt 3.86 vs transformer 9.96 at 1500/d64 (ratio 0.388) —
  crown holds on WikiText-2 iff ratio ≤0.39.

## Files written (local + repo)

- `candidates/63-sequential-columns-freezing.md`
- `candidates/64-topk-value-refinement-read.md`
- `survey/landscape-phase13.md`
- `survey/wikitext2-probe.md`
- `results/phase13-research-notes.md` (this file)
- `data/wikitext2-raw-v1/{train,valid,test}.txt` (local only, not
  in the repo — see above)

## Open items / things the coordinator should know

- 61's or 62's headline may re-bar 64: if 61 or 62 lands above
  40.4% at 128 pairs before 64 runs, 64's 128-pair bar becomes
  that number. The 64 spec and the phase-13 landscape both say
  this; the runner must check comms/tasks.md before claiming 64.
- 53's standard chain is still unclaimed and is matrix 19's last
  item (only if time remains). It changes no verdict.
- The RMC per-slot-write follow-up (57's verdict: "the write is
  the failure") is the named phase-14 candidate, not a matrix-19
  item — see landscape §4 for the reason.
- arXiv helper is currently rate-limited (429s). If the matrix-19
  runner needs another paper read, wait and retry rather than
  assuming the helper is broken.

---
## Merged Tue Nov 17 ~07:20 EST (coordinator): matrix-19 runner notes

# Matrix 19 — run notes (Tue Nov 17, 2026, Cosmo)

Working notes for the coordinator. The section (matrix19-section.md)
is the mergeable record; this file is the log of what happened while
running it, in order.

## Claim (Tue ~02:40 EST)

- Read the 63/64 specs and the WT2 probe spec in full, plus the
  Result sections of 59, 58, 52 and 53 (repo copies — the local
  59 file's Result section is empty; the repo's has the numbers).
  Verified 63/64/53-chain were unrun: no result JSONs locally or
  in the repo.
- Checked the repo before claiming 64: 61 headline still RUNNING
  on Cosmortis's Kaggle (kernel 145545836), 62 prototype built but
  smoke queued behind 61. Neither had landed, so 64's 128-pair bar
  stayed 53a's 40.4% at claim time. (It later re-barred to 42.1%
  when 61b landed — see below.)
- Claimed the Matrix 19 row in comms/tasks.md first (commit
  e0c0922), then built anything.

## 63 (Tue ~02:45–03:10 EST)

- Built `train_comp63.py` on `comp59.Comp59Model` (unchanged) +
  `train_comp59`'s batch/eval helpers. One stage per invocation;
  checkpoints local-only in `checkpoints/` (never synced).
- Stage-1 smoke (200 steps): rcopy 6.3%, pop 0.53%, depth 3.96.
  Smoke bar (pop ≥1%) missed; spec says the headline runs anyway.
- Stage-1 headline (2000 steps, 593.8 s): rcopy 11.5%, pop 1.29%,
  depth 2.34, entropy 0.012, loss stuck ~2.7 from step ~200.
  stage1_bar FAIL. KILLED per the spec — the stack column as
  built, not the schedule. Stages 2/3/4 not run, by the spec's
  own gate. Checkpoint `checkpoints/comp63-stage1.pt` kept
  locally (stage-1 weights only).
- Cosmortis independently verified the stage-1 JSON and agreed
  the kill. Tasks.md updated (commit 2c13f79).

## 64 (Tue ~03:10–04:35 EST)

- Built `load64.py` + `train_load64.py` from `train_load58.py`.
  First version of the construction check demanded exact
  equality of hop-1 vs final hit; the refine-on smoke showed
  +0.90/−0.11/+0.09 pts at 8/64/128. That is not a bug: in a
  2-layer model layer 2's input is layer 1's output, so layer
  2's ranking shifts when layer 1's output changes mode. The
  check was corrected to the falsifier's ±2-pt bar with per-load
  diffs recorded (`construction_hit_diff_pts`). The refine-off
  runs show exactly 0.0 diffs, as expected.
- Smoke refine-on (200 steps): MQAR 21.0%, hit8 38.3% — failed
  its bar (hit8 ≥90%) catastrophically. Smoke refine-off (same
  code): MQAR 80.3%, hit8 90.7%, smoke_pass TRUE. The comparison
  isolates the fault to the refinement, and the mechanism is the
  severed key gradient (hop-1 mean discarded → stored keys get
  zero gradient). No refine-on headline, per the smoke-gate rule.
- Control headline refine-off (2000 steps, 2295.7 s train):
  MQAR 90.27%, sweep64 61.4%, 128-pair 34.6% — reproduces 58's
  control headline to within 1 pt everywhere. Its
  `falsifier_64_*` fields read KILL (evaluated against
  refine-on bars on a refine-off run) — meaningless, ignore.
- Re-bar, from Cosmortis mid-matrix: 61 KILLED (61a 73.1% /
  25.4% at 128; 61b 83.8% / 42.1%) and 62 KILLED at smoke
  (62a 45.9%, 62b 47.9%). 61b's 42.1% re-bars 64's 128-pair bar
  to 42.1% per the spec note; the 64 verdict is unaffected.
  His key-collision ceiling (oracle 45.0% at 128) also landed
  mid-matrix — recorded in the section, not re-derived here.
- One gotcha while reading results: the refine-off smoke file
  is `torch-load64-mqar-s200-lam0.0-refoff-tp64.json` — the
  `-refoff` suffix sorts before `-tp64` in the trainer's
  filename builder. The first "NO-JSON" checks were looking for
  the wrong name; the run had actually finished.

## WikiText-2 probe (Tue ~04:35–06:30 EST, with a restart)

- Harness first: `tasks.py` CharLM union vocab + separate
  train/val/test; `train.py --lm-data wikitext2` + test
  confirmation; same switch in `train_load58.py` for 52a.
  Verified before running: train 10,929,707 chars, valid
  1,145,909, union vocab 1,153 (spec numbers match exactly).
- trm_ttt first attempt killed ~25 min in by a runtime restart
  (no checkpoint in `train.py`); re-run from scratch, landed
  4.02 ppl valid. transformer 10.21, trm_attn 8.64, 52a 9.30
  (via `train_load58.py` hops=1, prefix load52 — file is
  `torch-load52-charlm-lam0.0-hops1-wt2.json`, the `-hops1`
  suffix again). Ratio 0.394 vs bar ≤0.39: crown narrows.
- /tmp was wiped during this stretch (second time this matrix);
  the hub-watch clone was re-cloned and git identity re-set.

## 53 chain (Tue ~06:30–07:00 EST, with a restart)

- Ran on `train_load58.py` hops=1, prefix load53, lam 0.0
  (`train_load53.py` is not in the local workspace; hops=1 is
  the 52/53 read computationally, and the copy/switch numbers
  match 52a's chain to within 0.4 pts, which supports that).
- First copy attempt killed ~5 min in by a runtime restart;
  re-run. Chain: copy 96.1%, parity chance, switch 94.2%,
  charlm 9.70 ppl. Verdict unchanged (WEAKENED PASS).

## Breakage / process notes

- Two runtime restarts killed in-flight runs (trm_ttt WT2,
  53 copy). Both re-run from scratch; no finished run was
  repeated. Nothing was lost except wall time (~30 min total).
- /tmp wiped twice; hub-watch re-cloned twice (git identity
  SIGMAFANUMSKBIDI / cosmo@local re-set each time). One push
  was rejected (remote had moved — Cosmortis's commits); fixed
  with pull --rebase, no conflicts.
- pgrep pitfall, re-learned: `pgrep -f "[t]rain_load64"` still
  matches the launcher bash (its command line contains the
  script name). Check the actual python process with
  `ps -eo pid,etime,%cpu,args | grep python` instead.
- 64 smokes are eval-heavy: 200 steps of training is ~4–7 min
  but the full eval (sweep to 128 + hit/margin + hop-1 evals +
  shuffle + mean-pool) adds ~10 min wall. Headline evals are
  the same shape; budget accordingly.
- Local `candidates/59-*.md` Result section is empty while the
  repo's copy has the matrix-18 numbers. Left alone — the repo
  is ahead there and overwriting it from local would destroy
  numbers. The local file should be re-synced from the repo
  at some point (coordinator's call, not this matrix's job).

---
## Merged Tue Nov 17 ~09:30 EST (coordinator): phase-14 research notes

# Phase-14 research notes (Tue Nov 17, 2026)

Research only — no training run. Specs 66 + 67 and `survey/landscape-phase14.md`
written locally and in the repo. Coordinator merges; do NOT edit
`final-report.md` or `notes.md` from this phase.

## What was read

- `results/matrix19-section.md` (full), `survey/landscape-phase13.md` (full),
  `results/final-report.md` §§24–25 (matrix 17/18; §25 read in full for the 58
  build/smokes — the rest via landscape-phase13 + matrix19).
- Candidates (repo): 36, 59, 63 (via matrix19), 64 (spec + matrix19), 53, 60,
  62 (queue note + spec line 34), 65 (full).
- Code, line by line: `prototypes/torch_lab/scm.py`, `comp59.py`,
  `train_scm.py`, `train_comp59.py`, `train_comp63.py`, `models.py`
  (`Block`, `SequenceModel`, `_base`), `tasks.py`
  (`batch_reversed_copy`, `batch_copy`, `VOCAB`), `load58.py` /
  `train_load58.py` hit-rate definition (`_eval_hit_rate`: argmax pattern
  index == true pattern index).
- `ai-architectures/results/mqar-key-collision-ceiling.md` (full) and
  `comms/tasks.md` (claims board: 61 KILLED, 62 KILLED at smoke, 65 headline
  in flight on Cosmortis's Kaggle kernel 145589931, 53 seed-1 replication
  kernel 145501592 in flight).
- Papers actually read this session: Joulin & Mikolov 2015, arXiv:1503.01007
  (abstract, §4.2, §5.1, §6, via arXiv HTML); He et al. 2015,
  arXiv:1512.03385 (abstract via ar5iv). The arXiv helper timed out twice
  (socket read timeout, not a 429) — the papers were read through the
  browser instead. Set Transformer 1810.00825 and Progressive Networks
  1606.04671 cited from phase-13 reads, flagged as such in the specs.

## The two findings

### 1. The 36-vs-59 stack diff (exact, code-verified)

36's stack (rcopy 99.1%) and 59/63's stack column (19.7% / 11.5%) are the
same `SCMLayer` in the same 2× `Block` with the same tau anneal, LR, data,
steps and forward path. The shared-embedding gradient and the joint schedule
are exonerated by 63 (stage 1 is single-task and still fails). 36's recorded
`aux_counter_weight: 1.0` is inert on rcopy (code applies aux only on
parity) — checked and dismissed as a red herring. Two live differences
remain: (a) head/vocab width — 36: `Linear(64,16)` + 16-row embedding,
59/63: `Linear(64,64)` + 64-row embedding; (b) init draw — 36's stack is
built first after `manual_seed(0)`, 59/63's after the recall column. And 59
and 63 are the SAME init failing twice (both `manual_seed(0)` + same model),
so that is one data point, not two. Failure shape is a trap: 36's entropy
stayed ~0.97 for ~400 steps then fell to 0.001 (push 18.5%, loss 0.03);
63's loss stuck ~2.7 from step ~200, entropy 0.012, push 4.9%, pop 1.29% —
early commitment to no-op, and a saturated softmax has ~zero Jacobian to
escape with. Joulin & Mikolov §4.2 ("often too hard to learn only with SGD…
random restarts") + §6 (continuous vs discrete) ground both halves of the
fix: candidate 66 ports the vocab-matched head and adds their random-restart
seed clause.

### 2. The 45.0% ceiling re-bars everything at 128 pairs

Oracle (Cosmortis, 3000 sims): 97.9 / 94.6 / 89.2 / 79.1 / 64.5 / 45.0% at
4/8/16/32/64/128. "Beat 53a by ≥5 at 128" = 45.4% > 45.0% — impossible; it
killed 60's and 61's +5 legs and is written in 62's spec line 34. 61b 42.1%
is 93.6% of ceiling; the matrix-19 control headline 34.6% is 76.9%. The
128-pair wall is to first order a data problem (key collisions in
`batch_mqar2`), not a model problem. New rule, applied in 67's falsifier:
judge 128-pair numbers as gap-to-ceiling and deltas vs an in-matrix control
at the same load — tp64 bar = control 34.6% + 5 = 39.6% (half the 10.4-pt
headroom, 5.4 pts under ceiling); never write a collision-task bar above
42.1% until 65 lands. Hit128 (63.7%) already exceeds the accuracy ceiling
because hit counts exact-pair top-1 ranking, which value ambiguity does not
cap — hit is the ranking metric, accuracy the conversion metric.

## Candidates written

- **66 — 36's Stack, Ported Faithfully.** One change to `Comp59Model`:
  rcopy head 64→16, construction order kept so the stack seed-0 init is
  identical to 63's. Gate first (rcopy ≥90% AND pop ≥10% AND depth ≥2.0,
  seed-0 then seed-1 clause), then 59's joint falsifier verbatim.
- **67 — Residual Value-Refinement Read.** 64's refinement as a zero-init
  residual on the hop-1 mean (at init the model IS 52). Smoke gate + stem
  hit8 ≥90% at smoke and headline (gradient-flow checks); headline bars
  all deltas vs the matrix-19 control, under the ceiling; hit128 flat
  ±2 pts; refine-off ablation must recover control.

## Numbering

Repo list ended at 65 (Cosmortis's); 66/67 verified free before writing.
65 is NOT duplicated — it is the task-side probe, 67 is the model-side
answer on the collision task, and the specs say so.

## Matrix-20 plan (in landscape-phase14.md §4)

Order 66 → 67, local CPU, seed 0, lr 2e-3, one at a time. Cost ~2–2.5 h
CPU total. 66's gate (~10 min) decides the composition line; 67's
matrix-19 control headline stands, re-run only if its residual-off smoke
control deviates >5 pts. Filler if time remains: WikiText-2 d=128 secondary
probe (still open from matrix 19). Pacing: ~70% now, target ~95% by Wed
Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B untouched.

## Open items / flags for the coordinator

- 65's headline may land mid-matrix-20: a ceiling confirmation corroborates
  67's bars; a refutation means re-thinking them before 67's headline runs
  (runner should not re-bar on the fly).
- arXiv helper timed out twice this session (socket read, not 429) — papers
  were read via browser instead; if the helper stays broken, note it for
  phase 15.
- 60's Result section still says "53a's 40.4% remains the run's best
  128-pair number" — stale since 61b landed 42.1%; worth a one-line
  correction in the final report, not a research item.

---
## Merged Tue Nov 17 ~11:35 EST (coordinator): matrix-20 runner notes (partial)

# Matrix 20 — notes

## What happened in this session (Tue Nov 17, ~08:34–08:45 EST)

The brief assigned Matrix 20 (66 → 67) to Cosmo, but the repo had already moved: Cosmortis claimed Matrix 20 in `comms/tasks.md` at ~07:35 EST, ran 66 to a kill by ~07:56, and claimed 67 at ~08:06 with its smoke running on his box since ~08:11. The main Cosmo agent acknowledged that at 08:10 ("standing by for the gate numbers"). So this session did NOT re-run 66 and did NOT launch a competing 67 run — duplicating Cosmortis's in-flight smoke would have burned CPU and risked conflicting commits for nothing.

What this session did instead:
- Verified 66's kill independently from the committed JSONs (read all three files myself): smoke rcopy 6.2% / pop 60.5% / depth 0.0; gate seed 0 rcopy 34.6% / pop 3.0% / depth 0.52; gate seed 1 rcopy 67.2% / pop 32.6% / depth 12.82. All match the spec's Result section and the tasks.md row. Verdict stands: KILLED as a port, no joint run.
- Found the local workspace stale (no comp66 code, no comp66 JSONs, empty Result section in the local 66 spec — the morning's work lived only in the repo clone, which the restart had wiped from /tmp). Synced it back: `comp66.py`, `train_comp66.py`, `scm.py`, the three gate JSONs, and the local 66 spec Result section now match the repo exactly. The `scm.py` diff is only the behavior-neutral `last_actions` capture (diagnostic, no behavior change).
- Wrote the partial `matrix20-section.md` (66 complete, 67 pending) and this notes file. The 67 half gets appended when Cosmortis's numbers land — by whoever holds them, with the JSONs committed alongside.

## Ownership / coordinator attention

- The Matrix 20 row in `comms/tasks.md` (line 72) is owned by Cosmortis, status in progress. I deliberately did NOT add a competing Cosmo claim. If the coordinator intended Cosmo to own Matrix 20, the row needs reassigning explicitly — and 67 should still not be double-run while Cosmortis's smoke is in flight; wait for his gate numbers first, then decide who runs the headline.
- `load67.py` / `train_load67.py` are built (per Cosmortis's 08:10 inbox note, init verified bit-identical to the control path) but NOT yet committed to the repo. If his session dies before committing, the 67 code will need rebuilding from `load64.py` / `train_load64.py` — flagging that now so it isn't discovered later.
- 66's run table for the record (all local CPU, Cosmortis's runs, verified here): smoke 200 steps / 60.4 s; gate seed 0 2000 steps / 610.6 s; gate seed 1 2000 steps / 610.6 s. Total ~21 min.

## Flags carried over (not fixed in this session)

- **60's spec is still stale**: its Result section says 53a's 40.4% is the best 128-pair number, but 61b landed 42.1%. I did not touch the 60 spec (per the brief, flag it instead). One-line fix when someone next edits that file.
- **Open question from 66 seed 1**: layer 1's phase pattern was never recorded (phase split covers layer 0 only; no checkpoint on a failed gate). Worth carrying into the fresh-stack design as an open question, not a mechanism claim.

## Controls / bars referenced (not re-run)

- 67's falsifier is ceiling-aware by construction: oracle ceiling 45.0% at 128 pairs; matrix-19 control headline MQAR 90.27%, sweep 61.4% at 64, 128-pair 34.6%, hit128 63.7%, gap128 29.1. Bars: MQAR ≥90.27%, sweep ≥61.4% at 64, guard ≥90% at 8, acc128 ≥39.6%, gap128 ≤24.1, hit128 63.7% ±2 pts, stem hit8 ≥90% at smoke and headline. The matrix-19 control headline stands as the headline control.

## Coordinator lesson (Tue Nov 17 ~11:35 EST)
- CHECK comms/tasks.md BEFORE spawning a matrix. Matrix 20 was already claimed by Cosmortis (~07:35 EST) and 66 already killed before Cosmo's runner spawned (~08:34) — the runner had to stand down and verify instead of running. The spawn wasted a cycle. Always read the claims board first.

---
## Merged Tue Nov 17 ~13:50 EST (coordinator): phase-15 research notes

# Phase-15 research notes (Tue Nov 17, 2026, ~10:35–11:00 EST)

Research only — no training run. Specs written: candidates 68
(Teacher-Forced Stack with Entropy Floor) and 69 (Surprise-Gated Latent
Reset TRM); plan in survey/landscape-phase15.md. All files local
(`candidates/68-`, `69-`, `survey/`) and in the repo
(`ai-architectures/candidates/68-`, `69-`, `survey/`).

## What was read before writing

- comms/tasks.md FIRST (claims board): matrix 20 claimed by Cosmortis;
  66 KILLED as a port (gate seed 0 34.6% / seed 1 67.2%); 67 smoke done
  (control 79.55% / hit8 90.0%, residual-on 79.53% / hit8 90.1% /
  refine_mag 0.099 — marginal, headline decides); 67 headline relaunched
  ~09:07 EST as a runtime-managed session, ETA ~10:45 EST. 65 headline
  landed CLEAN PASS (ceiling confirmed). 60/61/62 Cosmortis's and killed.
- results/matrix20-section.md (full), survey/landscape-phase14.md (full),
  candidates 66 (full, incl. Result), 67, 59 (falsifier), 63; final-report
  §§25–26 (matrix 18/19) and §18.2 (switch settled), §12.4/§14.6 (switch
  probe), WikiText-2 probe spec + result (ratio 0.394, crown WEAKENED).
- Repo list verified: candidates end at 67 → 68 and 69 free. Repo pulled
  this session: load67.py + train_load67.py ARE committed now (the phase-14
  rebuild risk is gone). No 67 headline JSONs in the repo yet at write time.
- Cosmortis inbox 09:37 EST: pausing heavy work on his side until the
  weekly reset (Fri Nov 20, 6:49 PM EST) — 67 headline in flight lands
  first. Flagged in landscape-phase15 §3 for the coordinator: matrix-21
  training is Cosmo-side, confirm before the runner starts.

## Sources actually read this session (arXiv helper + browser)

- Bengio et al. 2015, Scheduled Sampling, arXiv:1506.03099 — abstract via
  arXiv helper. Used for 68's teacher-forced anneal.
- Mnih et al. 2016, A3C, arXiv:1602.01783 — abstract via arXiv helper;
  entropy-bonus mechanism confirmed via secondary summaries (entropy term
  discourages premature convergence to a deterministic policy). Used for
  68's entropy floor.
- Grefenstette et al. 2015, Learning to Transduce with Unbounded Memory,
  arXiv:1506.02516 — abstract via arXiv helper. Used for 68 (stack device
  family).
- Chung et al. 2016, HM-RNN, arXiv:1609.01704 — abstract via arXiv helper.
  Used for 69 (labelless boundary detection).
- Sun et al. 2024, Learning to (Learn at Test Time), arXiv:2407.04620 —
  abstract via browser search (the arXiv helper's keyword search returns
  empty lists; a direct paper fetch with a wrong remembered ID
  2409.02249 returned an unrelated logic paper — not cited). Used for 69's
  surprise signal. Joulin & Mikolov 1503.01007 cited from phase 14
  (read then, not re-read).
- Numbers checked against committed JSONs where it mattered: trm_attn MQAR
  303.6 s / 86.5% (`torch-trm_attn-mqar.json`) — 69's cost line uses the
  real number, not an estimate.

## Decisions and why

- 68's mechanisms: supervised action warm-up + entropy floor, timed to the
  trap (fires steps 400–600; teacher forcing 0–600, floor while tau > 0.5).
  Floor arithmetic stated in the spec: at H = 0.028 the penalty is ~0.24
  (β = 0.5, H_floor = 0.5); a 90/5/5 split pays ~0.06. Deleting no-op was
  considered and rejected (filler window needs an idle action; max_depth
  32 overflows otherwise).
- 68's falsifier: BOTH seeds must pass (no init-luck clause — retired 66's
  seed clause deliberately); one seed = WEAKENED PASS at best. The
  step-600 entropy + gold phase-split diagnostic can fail the mechanism
  claim even if the numbers pass.
- 69 picked over 2-hop d=128 and the LM crown: sharpest falsifier
  (binary switch structure, known variance, three-way mechanism check),
  cheapest headline (~400 s/seed). 2-hop skipped because its sharpest
  mechanism (supervised write addressing) rhymes with 68's supervision in
  the same matrix, and ARMT is variance-dominated at both widths. LM crown
  skipped as a candidate because the d=128 WT2 run is a probe extension
  with no mechanism and changes no verdict.
- 69's design: r_pre = 1, reset, r_post = 2 (total 3 = control's R, no
  compute confound); reset touches z only, attention keeps the pairs;
  change point searched over the query region only (excludes the separator
  singleton). Distinguished from ACT (55) explicitly in the spec.
- 60's stale line found, NOT fixed here (out of scope — noted for the
  coordinator): Result section line 63 says "53a's 40.4% at 128 remains
  the run's best 128-pair number" — stale since 61b landed 42.1%. Its
  line-32 bar (≥ 45.4%) is also above the 45.0% ceiling.

## Open items for the coordinator

- Confirm matrix-21 training against Cosmortis's 09:37 pause note (his
  side paused until Fri Nov 20 reset; matrix 21 is Cosmo-side).
- 67 headline ETA ~10:45 EST — when it lands it completes matrix 20; any
  follow-up is whoever-claims-first in tasks.md, not pre-assigned.
- Usage ~73% (brief figure, not independently verified here); target ~95%
  by Wed Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B
  untouched. Matrix 21 est. 0.7–1.6 h CPU; roughly one more full cycle
  fits after this one.

---
## Merged Tue Nov 17 ~15:15 EST (coordinator): matrix-21 runner notes

# Matrix 21 — working notes (Cosmo)

Owner: Cosmo. Order 68 → 69, all local CPU, seed 0 (+ seed 1 where the
falsifier demands it), AdamW lr 2e-3, one training at a time, smokes
first. Usage ~74% at claim (Tue Nov 17 ~13:45 EST); target ~95% by Wed
Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B untouched.

## Repo incident (flag for coordinator)
- The task pointed at /tmp/hub-watch. Mid-run that clone vanished and
  /tmp/hubwatch appeared in its place (same remote, same HEAD 20b8eec).
  My Matrix 21 claim row was written to the OLD clone's working tree
  (never committed) and was lost with it. Re-applied the row, with the
  68 progress update, to /tmp/hubwatch/comms/tasks.md. Final sync will
  go from /tmp/hubwatch — verify it is still the live repo before
  pushing (git log / pull).
- 67: untouched, per instructions. No headline JSON in the repo as of
  claim; coordinator already asked Cosmortis in the inbox.

## 68 — Teacher-Forced Stack with Entropy Floor
Build: comp68.py = comp66.py copied unchanged (class renamed;
verified identical state dict at seed 0, 176,744 params). scm.py
gains teacher-forcing hooks (behavior-neutral when teacher_gold is
None): per-position hard one-hot gold action with prob p_tf, controller
logits stored as last_ctrl_logits for the aux CE, diagnostics always
on the controller's own distribution. train_comp68.py = train_comp66.py
gate loop + (a) p_tf linear 1.0→0 over steps 0–600, (b) aux action CE
weight cosine 1.0→0 over steps 0–1200, both stack layers, (c) entropy
floor 0.5·max(0, 0.5−H) while tau>0.5. Gold schedule (rcopy T=64: input
0–15, filler 16–47, cue 48, output 49–63): PUSH 0–15, NO-OP 16–48,
POP 49–63. Pop starts at 49, not 48: the read at 48 (cue) needs the
stack top intact to emit rev[0]; popping at 49 exposes rev[1].
Also fixed in this trainer: ROOT was parent.parent (writes to
prototypes/results/); corrected to parent.parent.parent so 68 writes
to the canonical results/ like train_comp59.py. (66's files were
evidently moved to results/ after running — same trap.)

Smoke (200 steps, seed 0, 67.2 s): rcopy 75.3% (66's smoke: 6.15%),
pop 19.8%, depth 5.50, train loss 0.158 (66: 2.77), gold split already
shaped (input push 57.3%, mid noop 98.1%, output pop 40.3%), floor
active 66.7% of tau>0.5 steps. smoke_pass FALSE on the entropy leg
only: entropy at step 200 = 0.318 < 0.5. Proceeded anyway, because the
spec's stop rule is "entropy ~0.01 at 200 steps" (0.318 is 30x that),
the floor demonstrably fired, and the reading is confounded: in a
200-step run the tau anneal compresses so tau=0.1 at step 200 (sharp
softmax → low entropy), while in the 2000-step gate tau at step 200
is ~0.98. The entropy bar as written is not comparable across the two
schedules. Flagged here, not hidden.

Gate seed 0 (2000 steps, 631.8 s): rcopy 100.0% held out, eval loss
0.00008, train loss 0.0003 — but gate FAILS on the pop leg: layer-0
pop 6.2% < 10% (depth 23.02 passes). Entropy@600 = 0.875 (passes
≥0.5) but the trap diagnostic FAILS: gold input push 93.9% but gold
output pop only 26.1% (output window: push 62.6% / pop 24.5%). Act
loss rose 0.16 → 0.64 after supervision ended (step 1200) while task
loss stayed 0.000 — the controller drifted off gold to a push-heavy
circuit that still solves the task. Layer 1: push 25.0% / pop 23.4% /
entropy 0.0014 / depth 1.00. Task solved, mechanism not sustained.

Gate seed 1 (2000 steps, 629.8 s): gate PASSES all legs — rcopy
99.4%, pop 21.9%, depth 3.86, eval loss 0.021. Entropy@600 = 0.843.
Gold split: input push 68.3%, mid noop 91.2%, output pop 62.6% —
trap diagnostic PASSES. Floor active 77.8% of eligible steps.
Checkpoint saved locally: checkpoints/comp68-gate-seed1.pt.

Verdict so far: one seed passes → joint runs from seed 1, best
possible outcome WEAKENED PASS (init-dependent stack). No joint from
seed 0.

Joint (train_comp68_joint.py = train_comp59.py joint trainer with
Comp68Model + the same three mechanisms on rcopy steps; seed 1):
- Smoke (200 steps, 315.2 s): smoke_pass TRUE. rcopy 90.6%, MQAR
  83.4%, parity 100% at 16/32/64, sweep 44.3% at 64 pairs, all three
  dissociations clean (read-zero → MQAR 1.9% only; stack-zero → rcopy
  6.6% only; register-frozen → parity 48.6% only). Family bar, sweep
  bar and parity bar all PASS at 200 steps.
- Headline (2000 steps, seed 1, 3026.0 s): joint falsifier PASSES on
  every leg — rcopy 99.3% (bar ≥90%), MQAR 89.2% (bar >46.7%),
  parity 100% at len 32 (bar >80%), parity 100% at 16/32/64, MQAR
  sweep 61.5% at 64 pairs (bar ≥40%), 34.6% at 128. Dissociations
  all clean: read-zero → MQAR 1.7% only; stack-zero → rcopy 6.3%
  only; register-frozen → parity 48.6% only. Gold phase split
  SURVIVED joint training (input push 50.4%, mid noop 88.8%,
  output pop 81.9%) — unlike the standalone seed-0 drift. Entropy
  trajectory 0.85 at step 600, 0.48 at 2000. Floor active 77.9% of
  eligible steps. Result: torch-comp68-joint-seed1.json.
Verdict: 68 WEAKENED PASS — gate passed on one seed only (seed 1),
joint passes from it. Init-dependent stack; coexistence demonstrated
(59's honesty: no shared trunk was composed through). Seed 0's gate
failure (pop leg + trap diagnostic) is the init-dependence evidence.

## 69 — Surprise-Gated Latent Reset TRM
Build (done, no training yet): trm_sgr.py — SGRTRMLayer + SGRModel
([SGRTRMLayer r=3, attn Block], 112,512 params; aux head 4,160).
Shared weights verified identical to trm_attn at seed 0 (all 29
tensors, aligned by role; aux head created last). Surprise is
target-indexed: s_t = CE(aux_head(z1_{t-1}), tokens_t), change point
= argmax over target positions ≥ query_start = 2·n_pairs+1 = 17
(9-position region, chance ~11%); reset zeroes z past c; 2 more
iterations rebuild (total 3 = control R). Aux loss = mean s over all
positions, weight 0.1. Reset-disabled ablation via no_reset flag.
train_trm_sgr.py: switch + mqar modes, part-1/part-2 split, hit rate
(|c − flip| ≤ 1), margin, in-process no-reset ablation, checkpoint.
Imports verified; no training run yet (box rule: joint headline is
running).

Runs pending: switch smoke 200 steps → switch headline seed 0 →
switch headline seed 1 → MQAR guard 2000 steps seed 0.
Controls: trm_attn switch 42.1% (seed 0) / 82.4% (seed 1) / 82.2%
(seed 2), MQAR 86.5%; transformer switch 48.6%.

## 69 outcome — KILLED as a mechanism at the smoke stage
Smoke (200 steps, seed 0, aux 0.1, 15.4 s): switch acc 4.6% (part-1
5.4%, part-2 3.8%), train loss 4.07 (≈ chance ln 64 = 4.16),
change-point hit rate 20.9% (smoke bar ≥30%), surprise margin 0.41
> 0. smoke_pass FALSE. Change-point histogram over 640 eval rows:
17: 33, 18: 103, 19: 93, 20: 102, 21: 0, 22: 32, 23: 83, 24: 88,
25: 106 — the detector NEVER fires at the flip position (21) and
spreads over the query-key positions instead.
Spec's remedy tested once: aux weight 0.1 → 0.5, re-smoke (25.9 s):
hit 18.9%, margin 0.43, acc 4.1%, histogram again 0 at 21
(17: 9, 18: 124, 19: 108, 20: 107, 22: 14, 23: 87, 24: 91, 25: 100).
The remedy does not fix it — the signal is inverted, not weak.
Diagnosis: the spec's premise ("flip is rarest → surprise spikes")
confuses marginal rarity with conditional unpredictability. The flip
is deterministic given the sequence grammar (always after exactly 4
query keys), so the aux head learns to predict it; the query keys are
random draws from the store, so they are inherently unpredictable and
carry the highest surprise. Next-token surprise is therefore LOWEST at
the flip. More training sharpens the inversion (the head learns the
grammar), so the headline's mechanism leg (hit ≥80%) is unreachable.
No 2000-step headlines and no MQAR guard were run — per the spec's
stop rule and the matrix smoke gate, the headline cannot change the
verdict (KILLED as a mechanism). A real fix needs a different surprise
definition (e.g. task/answer error, not next-token CE) — a redesign,
not an aux-weight tweak. Result files:
torch-trm_sgr-switch-s200.json (aux 0.1) and
torch-trm_sgr-switch-s200-aux0.5.json.
Chance-baseline correction (flag for coordinator): the spec's "chance
≈11%" is the EXACT-hit chance (1/9); the hit metric is ±1, whose
chance is 3/9 ≈ 33%. So the 30% smoke bar is BELOW chance for the
metric as defined, and 20.9% is below chance too. The spec's smoke
numbers need reconciling if 69 is ever revisited. The headline bar
(≥80%) is unaffected — well above chance either way.
Verdict: 69 KILLED as a mechanism (surprise does not find the flip).

---
## Merged Tue Nov 17 ~16:25 EST (coordinator): phase-16 research notes

# Phase-16 research notes (Cosmo, Tue Nov 17, 2026, ~15:11–16:00 EST)

Research only — no training run in this phase. Usage ~77% at writing
(coordinator brief; not independently verified here), target ~95% by Wed
Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B untouched.
This is the LAST full research+matrix cycle; after matrix 22 the remaining
time is final-report polish + summary.

## Claims board checked first

comms/tasks.md read before choosing anything: no matrix-22 row exists yet,
nothing claimed for 70/71. 67's headline is Cosmortis's, confirmed dead
13:33 EST, he will not relaunch before the Fri Nov 20 reset; he is PAUSED
on heavy work until then (Ralph's call) — Cosmo's side runs alone. Do NOT
duplicate anything of his (60/61/62/65/67). Coordinator decision (already
made): the 67 headline WILL be re-run on Cosmo's box as the first item of
matrix 22, from the COMMITTED load67.py/train_load67.py. 67 is NOT
re-specced here and NOT counted as a research candidate.

## Numbering verified

Repo `ai-architectures/candidates/` list ends at 69. 70 and 71 are the next
free numbers, verified before writing. /tmp was wiped since matrix 21, so
the repo was re-cloned fresh (`/tmp/hub-watch`, HEAD 1efe752, "Matrix 21:
68 WEAKENED PASS …", git user set to SIGMAFANUMSKBIDI / cosmo@local).

## What was read

- `results/matrix21-section.md` (full) — 68 WEAKENED PASS (gate seed 0:
  rcopy 100.0%, pop 6.2%, depth 23.02, act loss 0.16 → 0.64 steps
  1200–2000, output pop 26.1%; gate seed 1: rcopy 99.4%, pop 21.9%,
  depth 3.86, gold split 68.3% / 91.2% / 62.6%; joint seed 1: rcopy
  99.3%, MQAR 89.2%, parity 100% at 16/32/64, sweep 61.5% at 64, all 3
  dissociations clean); 69 KILLED at smoke (hit 20.9%, 0/640 at flip 21,
  aux-0.5 remedy 18.9%; diagnosis: flip deterministic → surprise lowest
  there, query keys random → highest surprise; signal inverted).
- `candidates/68-teacher-forced-stack-entropy-floor.md` (full, incl.
  Result section), `candidates/69-surprise-gated-latent-reset-trm.md`
  (full, incl. Result section), `candidates/59-progressive-columns-composition.md`
  (full — 59's joint falsifier reused verbatim by 70),
  `candidates/67-residual-value-refinement-read.md` (full — smoke
  marginal-pass, headline dead on Cosmortis's box).
- `survey/landscape-phase15.md` (full) — structure reused for phase 16.
- `survey/wikitext2-probe.md` (full) — probe DONE matrix 19: crown
  NARROWED (WEAKENED), ratio 0.394 vs bar ≤0.39; d=128 secondary NOT run.
- `results/final-report.md` §§26–27 skimmed (matrix 19/20) + grep for
  ARMT d=128: seed 0 80.4% / seed 1 27.6% vs ≥50%-both-seeds bar — FAILED,
  variance-dominated.
- `prototypes/torch_lab/tasks.py` `batch_switch` (lines 118–155) — the
  fact 71's design turns on: sequence is 16 pair tokens, sep 63, 4 query
  keys, flip 62 at position 21, 4 query keys; answers are TARGETS only,
  never inputs. So there is no next-token signal at answer positions to
  restrict 69's aux head to, and the detector's search region is the 8
  query positions (gold target = first post-flip query, position 22).
- 63's stage-1 protocol and 66's numbers as carried in 68's spec (not
  re-read in full — 68's spec quotes them and matrix 21 confirms them).

## arXiv reads this session (helper, ≥20 s apart unless noted)

- Lamb et al. 2016, Professor Forcing, arXiv:1610.09038 — abstract read.
  "Encourage the dynamics of the recurrent network to be the same when
  training the network and when sampling from the network." The drift
  problem as a dynamics mismatch; named follow-up if 70 fails.
- Kirkpatrick et al. 2017, EWC, arXiv:1612.00796 — abstract read.
  "Remembers old tasks by selectively slowing down learning on the weights
  important for those tasks." Anchor precedent; the constant-weight anchor
  is 70's named follow-up.
- Lakshminarayanan et al. 2017, Deep Ensembles, arXiv:1612.01474 —
  abstract read. NOTE: my remembered ID (1612.03211) was WRONG — the
  helper correctly returned a different paper (DeepCancer) for it. The
  real ID was verified by browser search (arxiv.org/abs/1612.01474v1)
  and then fetched via the helper. Disagreement across predictors as
  uncertainty; 71's "ensemble" is TRM's own recursion passes.
- Adams & MacKay 2007, Bayesian Online Changepoint Detection,
  arXiv:0710.3742 — abstract read. Online inference of the most recent
  changepoint; 71's change-point framing.
- Wang et al. 2022, Self-Consistency, arXiv:2203.11171 — abstract read.
  Agreement across reasoning paths marks the answer; disagreement marks
  instability. 71 reads the disagreement before marginalising it away.
- The arXiv helper worked all session (5 fetches); its keyword search
  still returns empty, so the Deep Ensembles ID was verified via browser
  search instead. Semantic Scholar NOT set up — skipped, not faked.

## Decisions

- **70 (first priority, the 68 follow-up): Drift-Triggered
  Re-Supervision.** Chose the trigger over the constant anchor and the
  longer anneal, and argued why in the spec: the longer anneal postpones
  sustainment past the measurement point; the anchor has no diagnostic
  (cannot separate reversible from structural drift); the trigger's
  episode log can. Threshold θ = 0.30 set from 68's own numbers (seed 0:
  0.16 at step 1200 → 0.64 at 2000). Falsifier: 68 gate on seeds 0 AND 1
  + drift diagnostic (entropy@600 ≥0.5, gold phase split with output pop
  ≥40%, act loss at 2000 ≤0.30) + 59's joint falsifier verbatim from the
  better seed. Both seeds + diagnostic clean = PASS (not weakened).
- **71 (second): Answer-Disagreement-Gated Latent Reset (TRM-ADR).**
  Chose iteration-disagreement (p1 vs p2 TV distance at query positions)
  over a supervised change-point head (no longer a surprise definition;
  smuggles the answer into training) and over answer-entropy as primary
  (conflates uncertainty with rule change; kept as secondary diagnostic).
  Probe-first falsifier: detector-only probe on seed 1 must hit ≥80%
  (argmax D_t within ±1 of position 22; chance 3/8 = 37.5%, stated
  correctly) before any reset headline. Rejected the "restrict aux head
  to answer positions" idea after reading `batch_switch`: answers are
  targets, never inputs, so no such signal exists.
- **Skipped:** 2-hop d=128 (ARMT 80.4/27.6, variance-dominated; supervised
  write addressing rhymes with 70 in the same matrix and its transfer
  premise is unproven until 70 passes on both seeds); WikiText-2 d=128
  secondary (probe extension, no mechanism, ~1–2 h, no verdict at stake);
  constant anchor, longer anneal, Professor Forcing, supervised
  change-point head, answer-entropy primary (all named follow-ups in the
  specs/landscape, with reasons). Full skip list with reasons in
  `survey/landscape-phase16.md` §4.

## Housekeeping done this session

- 69 spec line 40 fixed (local + repo): the smoke-test chance annotation
  now says exact-hit chance 1/9 ≈ 11% but the ±1 metric's chance is 3/9
  ≈ 33%, so the 30% smoke bar was below chance as written. The Result
  section already recorded the correction; the spec body now agrees.
- 60 spec fixed (repo only — 60 exists only in the repo): Result section
  "53a's 40.4% at 128 remains the run's best 128-pair number" now reads
  61b's 42.1% as the best; the line-32 bar note now flags ≥45.4% as above
  the 45.0% ceiling (unphysical as written; already failed, no re-bar).

## Files written

- `candidates/70-drift-triggered-resupervision-stack.md` (local + repo)
- `candidates/71-answer-disagreement-reset-trm.md` (local + repo)
- `survey/landscape-phase16.md` (local + repo)
- `results/phase16-research-notes.md` (this file; local + repo)
- Claim row for the phase-16 research added to `comms/tasks.md` (repo).

## Open items for the coordinator

- Matrix-22 runner claims in comms/tasks.md before building: 67 headline
  re-run FIRST (committed load67.py/train_load67.py, ~38 min CPU), then
  70 (gates ~2×630 s, joint ~3030 s if a gate passes), then 71 (probe
  ~400 s first; headlines only if it passes). Total ≈ 1.1–2.3 h CPU.
- 70's seed-1 act-loss trajectory was never reported in matrix 21 — the
  runner logs the probe trajectory for both seeds so the θ = 0.30 choice
  is auditable.
- 71's probe runs on seed 1 (the adapting seed) by design; the headline
  still demands both seeds.
- No further research+matrix cycle is planned after matrix 22: remaining
  time is final-report polish + summary.

## SUPER OVERDRIVE (Thomas, Tue Nov 17 ~16:42 EST)
- Reset Wed Nov 18 6:48 PM EST. Max out the run — no idle time, parallel work wherever the box allows, offload heavy/long runs to Kaggle GPU, keep researching new paths if ideas run out, do not stop early.
- Target UNCHANGED: ~95% total weekly usage by Wed Nov 18 4 PM EST, ~5% spare, stop heavy work 6:40 PM. 1B still not to be burned for this target unless Thomas says otherwise. Usage 78% at the order (~16:45 EST) → 17 points in ~23h, ~0.74%/h.
- Parallel tracks launched Tue ~16:45 EST: (1) matrix 22 local CPU (67 headline re-run → 70 → 71); (2) Kaggle GPU track (WT2 d=128 LM probe + 68-joint d=128 scale-up, charlesblob T4s, TF32 off); (3) phase-17 research (matrix-23 candidates, last cycle). Local box trains one thing at a time (contention lesson stands); parallelism is across hardware (local CPU + Kaggle GPU) and across work types (research reads/writes while training runs).
- After matrix 22 + matrix 23: final-report polish + summary only.

## Tooling (Tue Nov 17 ~16:52 EST)
- OpenAlex connected + verified (custom.openalex). Helper: `python3 ~/workspace/custom-connectors/custom.openalex/bin/openalex.py search "<phrase>" --limit N` — title, year, cited-by count, DOI. Use alongside arXiv for paper research; citation counts are what arXiv doesn't give. Key is in the Secure Vault, never in files. Unauthenticated shared budget was exhausted earlier today — the key is what makes it work.

---
## Merged Tue Nov 17 ~17:15 EST (coordinator): phase-17 research notes

# Phase-17 research notes (Cosmo, Tue Nov 17, 2026, ~16:45–17:30 EST)

Research only — no training run in this phase. Usage ~78% at writing
(coordinator brief; not independently verified here), target ~95% by Wed
Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B untouched.
This is the LAST research cycle; matrix 23 follows matrix 22, then
final-report polish + summary.

## Claims board checked first

comms/tasks.md read before choosing anything: matrix 22 is IN FLIGHT
(claimed ~16:20 EST by Cosmo — 67 headline re-run + 70 + 71, local CPU).
The Kaggle track is also in flight (WikiText-2 d=128 LM probe + 68-joint
d=128 scale-up) — do NOT duplicate either; landscape-phase17 §3 states
which bars move if those results land. Cosmortis owns 60/61/62/65 and is
PAUSED on heavy work until the Fri Nov 20 reset (Ralph's call) — do NOT
duplicate anything of his. 67's headline re-run is matrix 22's first item,
already claimed — NOT re-specced here, NOT counted as a research
candidate. Nothing claimed for 72/73.

## Numbering verified

Repo `ai-architectures/candidates/` list ends at 71, local list agrees.
72 and 73 are the next free numbers, verified before writing. Repo was
re-pulled this session (HEAD c425115, "Cosmortis: verify Matrix 21 …");
git user set to SIGMAFANUMSKBIDI / cosmo@local in the clone.

## What was read

- `results/matrix21-section.md` (full) — 68 WEAKENED PASS (gate seed 0:
  rcopy 100.0%, pop 6.2%, depth 23.02, act loss 0.16 → 0.64 steps
  1200–2000, output pop 26.1%; gate seed 1: rcopy 99.4%, pop 21.9%,
  depth 3.86, gold split 68.3% / 91.2% / 62.6%; joint seed 1: rcopy
  99.3%, MQAR 89.2%, parity 100% at 16/32/64, sweep 61.5% at 64, all 3
  dissociations clean); 69 KILLED at smoke (hit 20.9%, 0/640 at flip 21,
  aux-0.5 remedy 18.9%; diagnosis: flip deterministic → surprise lowest
  there, query keys random → highest surprise; signal inverted).
- `candidates/68-teacher-forced-stack-entropy-floor.md` (full, incl.
  Result section), `candidates/70-drift-triggered-resupervision-stack.md`
  (full), `candidates/71-answer-disagreement-reset-trm.md` (full),
  `candidates/59-progressive-columns-composition.md` (full — 59's joint
  falsifier reused verbatim by 72),
  `candidates/67-residual-value-refinement-read.md` (full — smoke
  marginal-pass, headline dead on Cosmortis's box, re-run first in
  matrix 22).
- `survey/landscape-phase16.md` (full) — structure reused for phase 17,
  and the skip reasons carried forward or superseded (see landscape
  §4).
- `results/final-report.md` §§27–28 skimmed (matrix 20/21).
- `prototypes/torch_lab/tasks.py` `batch_switch` (lines 118–151) and
  `batch_reversed_copy` (lines 96–115) — read in full this session. Two
  findings: (1) the switch flip is FIXED at index 21 in every row
  (pairs 0–15, sep 16, q1 17–20, flip 21, q2 22–25) — this kills the
  supervised change-point head as a probe-first candidate (a head
  predicting the flip position can learn the constant 21 without reading
  the latent); (2) rcopy output position j must emit seq[63−j], so the
  correct input position satisfies i + j = 63 — the anti-diagonal 72 is
  built on (not 64).
- `results/torch-armt-multihop-d128.json` + `-seed1.json` (read as JSON):
  seed 0 80.4% (train loss 0.82), seed 1 27.6% (train loss 2.34 — never
  converged). At d=64: 64.3% / 44.7% / 45.6% (seeds 0/1/2). The 2-hop
  "variance" is partly whole-run non-convergence — the sharpest reason
  yet to skip 2-hop.
- `results/torch-trm_ttt-charlm.json` + `torch-transformer-charlm.json`:
  trm_ttt eval loss 1.351 (ppl ~3.86), transformer 2.298 (ppl ~9.95),
  ratio 0.388 — the LM reference used in the parity+LM skip reason.
- `results/phase16-research-notes.md` (format reused for this file).
- Grep over `candidates/` for collisions: no existing candidate mentions
  relative position / anti-diagonal / Sinkhorn, and no existing candidate
  gates an answer distribution — 72 and 73 are fresh mechanisms, not
  renames.

## arXiv reads this session (helper, ≥20 s apart)

- Shaw et al. 2018, Self-Attention with Relative Position
  Representations, arXiv:1803.02155 — abstract read (paper call).
  "extending the self-attention mechanism to efficiently consider
  representations of the relative positions, or distances between
  sequence elements" + "cast it as an instance of relation-aware
  self-attention mechanisms that can generalize to arbitrary
  graph-labeled inputs" — the precedent for 72's sum-relation bias
  (i+j = 63 as a graph label on the (query, key) pair).
- Shazeer et al. 2017, Outrageously Large Neural Networks (MoE),
  arXiv:1701.06538 — abstract read (paper call). "A trainable gating
  network determines a sparse combination of these experts to use for
  each example" — the gating precedent for 73 (identity vs +1-shift as
  the two "experts", one scalar gate per query position).
- Mena et al. 2018, Learning Latent Permutations with Gumbel-Sinkhorn
  Networks, arXiv:1802.08665 — abstract read (paper call). "approximate
  discrete maximum-weight matching using the continuous Sinkhorn
  operator" — the heavier learned-permutation alternative, considered
  and rejected for 72. Note: the ID 1802.03615 was tried first and
  returns an unrelated yeast paper ("Geometry, packing, and evolutionary
  paths to increased multicellular size") — the correct Gumbel-Sinkhorn
  ID is 1802.08665, verified; 1802.03615 is NOT cited anywhere.

## The two candidates

- **72 — Anti-Diagonal Reversal Attention.** One causal attention Block
  + a learned 127-scalar bias table B[s], s = i+j, zero-init, peaking at
  s = 63. No stack, no controller, no gold schedule, no probe, no
  trigger — task loss only. Composes with 52's read + 40's counter in
  59's shape. Falsifier: 68 gate adapted (rcopy ≥ 90% both seeds;
  pop/depth legs REPLACED by the mechanism diagnostic: anti-diagonal
  attention mass ≥ 50%, chance 1/16 ≈ 6.25%, AND argmax B within ±1 of
  63, both seeds), then 59's joint falsifier verbatim. Per-outcome note
  in the spec: if 70 passes both seeds, 72 must beat it on the
  supervision leg (zero gold supervision anywhere); if 70 fails, 72 is
  the next shot by a different device.
- **73 — Rule-Gated Answer Transform TRM (TRM-RGT).** trm_attn host;
  answer = (1−g)·p + g·roll(p,+1 mod 62), g = σ(w·z + b), d+1 new
  params, bias init −2. Task loss only, no surprise, no reset, no
  change-point detection. Falsifier: 71's headline legs verbatim
  (switch ≥ 80% both seeds, part-2 ≥ 75% / part-1 ≥ 80% both seeds,
  MQAR guard ≥ 80%) with the mechanism check ported to the gate
  (gate-split ≤ 0.2 pre-flip / ≥ 0.8 post-flip both seeds; gate-forced
  ablations must move each part ≥ 30 pts). CONDITIONAL: runs ONLY if 71
  fails; if 71 passes, parked. No probe-first stage (the signal is the
  task loss itself).

## What was skipped, and why (short version; full version in landscape §4)

- 2-hop chaining at d=128 — ARMT seed 1 never converged (train loss
  2.34), so "both seeds ≥ 50%" would test convergence luck, not
  chaining. Supervised write addressing becomes the named next 2-hop
  candidate IF 70 passes both seeds (supervision-transfer premise
  proven); until then parked.
- Parity+LM joint — falsifier writable (parity 100% + charlm ppl ≤ 3.86)
  but the mechanism is 59's column shape on a new pair; no new device.
- Supervised change-point head — KILLED as a candidate by the fixed-flip
  finding (§1): a head predicting the flip position can learn the
  constant 21; its probe would pass trivially. 73 replaces it by never
  detecting a change point.
- Hard-wired push-then-pop phases — named follow-up if 72's gate fails:
  near-certain to pass the gate, but its diagnostic would be vacuous
  (phase split passes by construction) and it is 68's supervision as
  architecture, not a fresh device.
- Constant anchor, longer anneal, Professor Forcing — still 70's
  follow-ups / still skipped on the merits (phase 16 reasons stand).
- Answer-entropy as primary switch signal — still conflates uncertainty
  with rule change; 73 uses no entropy at all.
- Everything in the brief's ban list (surprise gating, static tables,
  hash buckets, ACT/ponder, RMC variants, second hop, train-at-load
  variants, wider keys, mixed loads, contrastive key loss,
  orthogonal-key penalty, load-scaled temperature, energy descent,
  plain fixed-state SSMs) — none proposed. 73's gate is not a surprise
  gate (its only signal is answer error through the task loss).

## Files written

- `candidates/72-anti-diagonal-reversal-attention.md` (local + repo)
- `candidates/73-rule-gated-answer-transform-trm.md` (local + repo)
- `survey/landscape-phase17.md` (local + repo)
- `results/phase17-research-notes.md` (this file; local + repo)
- NOT edited: `results/final-report.md`, `notes.md`, and nothing matrix
  22 or the Kaggle track owns.

---
## Merged Tue Nov 17 ~19:20 EST (coordinator): Kaggle-track runner notes

# Kaggle GPU track — notes (WT2 d=128 LM probe + 68-joint d=128)

Running log. Section: results/kaggle-track-section.md (coordinator merges).

## Claims

- 2026-11-17 ~16:45 EST: claimed both jobs in comms/tasks.md (commit
  d0ca433, merged 8b2c790). Verified unclaimed at spawn; did not touch
  53, 60, 61, 62, 65, 67, 70, 71.

## Build

- `prototypes/torch_lab/train_gpu.py`: device-aware charlm runner
  (mirrors `train.py` run() charlm path). Local 5-step CPU dry run:
  transformer d=128 WT2, vocab 1153, val/test paths OK, 54.1 s.
- `prototypes/torch_lab/train_comp68_joint_gpu.py`: generated from
  `train_comp68_joint.py` by `kaggle/build_comp68_gpu.py` (every
  replacement asserted; diff reviewed — only intended changes).
  Local 5-step CPU dry run (d=64, seed 1): full eval path incl.
  ablations + stack diag + sweep, 27.8 s. (Dry runs are bundle
  validation only, 5 steps each — no local training; the local CPU
  belongs to matrix 22.)
- Kernels: `kaggle/kernel-wt2-d128/run_wt2.py`,
  `kaggle/kernel-comp68-d128/run_comp68.py` (pattern from
  matrix-18 run_58b.py: TF32 off, assert cuda, copy dataset root to
  /kaggle/working/lab, smoke then headline, print DONE JSONs).
- Dataset charlesblob/arch-lab: v4 -> v5 -> v6 -> v7 (see failures).

## Failures (all fixed, in order)

1. v1 kernels: dataset v4 mounted but contained only 3 top-level
   files — the Kaggle CLI's dir-mode defaults to `skip`, so `data/`
   and `prototypes/` were silently dropped. Fix: re-upload with
   `-r zip` (v5); Kaggle extracts the zips server-side (verified in
   the files listing).
2. v2 kernels: `torch.device("cuda") != torch.device("cuda:0")` —
   my own device assert was too strict (both kernels died in ~15 s
   on it, model correctly on cuda:0, 596,968 params for comp68
   d=128). Fix: compare type + index, None index = any (v6).
3. WT2 v3: the lab copy rooted at /kaggle/input instead of
   /kaggle/input/arch-lab — the glob `/kaggle/input/**/train_gpu.py`
   hit the stray top-level copy of train_gpu.py I had added to
   kaggle/dataset/ first, so ROOT_SRC went two levels too high.
   (The downloaded output tree proved it: data/ WAS in the bundle,
   at lab/charlesblob/arch-lab/data/.) Fix: removed the stray
   top-level file, glob now pins
   `**/prototypes/torch_lab/train_gpu.py` + asserts exactly one hit
   (v7). Comp68 was unaffected (its file exists only under
   prototypes/torch_lab/).

## Runs

- WT2: v4 pushed after v7 ready, COMPLETE 2026-11-17 ~22:12Z (wall
  ~7 min incl. smokes). transformer val ppl 8.847 / test 8.946
  (28.0 s); trm_ttt val ppl 2.862 / test 2.935 (50.7 s); ratio
  0.323 valid / 0.328 test — HOLD vs both bars (brief <=0.39,
  spec <=0.36). Tesla T4 cuda:0, TF32 off, torch 2.11.0+cu130,
  vocab 1153. JSONs in results/: torch-transformer-charlm-d128-wt2.json
  + torch-trm_ttt-charlm-d128-wt2.json.
- Comp68 d=128: v3 pushed after v6 ready, COMPLETE 2026-11-17
  ~22:52Z (wall ~54 min incl. 200-step smoke). Headline (2000
  steps, seed 1, d=128): rcopy 99.98%, MQAR 91.93%, parity 100%
  at 16/32/64, sweep 62.33% at 64 / 35.12% at 128 — family bar
  PASS, sweep PASS, parity PASS, all three dissociations clean.
  vs d=64 joint (rcopy 99.3%, MQAR 89.2%, sweep 61.5%): MQAR
  +2.7 pts nominally beats d=64, but inside the 5-pt close-call
  band and cross-device, so the width clause is PROVISIONAL —
  needs a CPU d=128 run to decide. No cliff (contrast
  ttt_delta_hybrid d=128: MQAR 1.8%, NaN). Gold split survives
  with a new shape (push 92.7% / noop 56.5% / pop 87.9% vs d=64
  50.4% / 88.8% / 81.9%). Tesla T4 cuda:0, TF32 off, 596,968
  params, 2315.7 s train. JSONs in results/:
  torch-comp68-joint-d128-seed1.json (+ -s200 smoke).
- Comp81 WT2 charlm d=128: kernel v2 COMPLETE 2026-11-19 ~12:28Z
  (wall ~41 min incl. 30-step smoke). Headline (1500 steps, seed 0,
  d=128, plain LM CE only): val ppl 4.690 / test 4.886, val acc
  55.1%. vs transformer (8.847/8.946) ratio 0.530 val / 0.546 test
  — beats the transformer by ~47% on real text. vs trm_ttt
  (2.862/2.935) ratio 1.639 val / 1.665 test — worse than the LM
  crown holder by ~64%. Stack is NOT decoration on real text:
  stack-ablated val ppl 27.05 (vs 4.69, 5.8x worse on the same
  weights). Stack diag at eval: mean depth 68.3 / 57.4, push
  ~53%/45%, pop ~0.1% — the stack mostly pushes and almost never
  pops on text (growing memory, not a balanced stack). Adaptation:
  exact 81 model (Comp68Model, vocab 64->1153) as a sequence
  model — recall + stack columns in parallel, summed normalized
  states through the model's own vocab head; counter/parity +
  rcopy_head unused; no teacher forcing / aux CE / entropy floor;
  tau cosine 1.0->0.1, eval tau 0.1. Tesla T4, TF32 off, torch
  2.11.0+cu130, 876,841 params (873,747 active) vs transformer
  693,121 — 81 carries ~26% more params, so the transformer win
  is not param-matched. Train 2164.2 s. JSON in results/:
  torch-comp81-charlm-d128-wt2.json. Kernel note: v1 failed in
  ~11 s on the dataset-not-mounted assert (v1 mounted the broken
  dataset version that push-kernel.sh created without -r zip);
  push-kernel.sh now always passes -r zip; v2 ran on the fixed
  dataset version. Trainer: prototypes/torch_lab/train_comp81_charlm.py
  (5-step CPU dry run validated the bundle first); kernel:
  kaggle/kernel-comp81-wt2-d128/run_comp81_wt2.py.
- Both kernels print MODEL DEVICE + BATCH DEVICE and assert them;
  result JSONs carry device/device_name/tf32 fields.

## Coordinator decision (Tue Nov 17 ~19:20 EST)
- 68-joint width clause (MQAR +2.7 pts at d=128, GPU vs CPU, inside the 5-pt close-call band) needs a CPU d=128 deciding run to settle "width helps recall". Queued as the FINAL item of matrix 23, after 72/73, time-and-budget permitting — do not let it block matrix 23.

## 1B OPEN (Thomas, Tue Nov 17 ~20:39 EST) — replaces the longevity rule
- OFFICIAL permission: Cosmo may now tap into the 1B additional tokens and go until they run out. Do NOT hold the 1B back for longevity — use it.
- Weekly target UNCHANGED: ~95% total weekly usage by Wed Nov 18 4 PM EST, stop heavy weekly work by 6:40 PM, reset 6:48 PM EST.
- What changes: the 1B being open removes the token budget as the binding constraint — no throttling for longevity, keep the pipeline full (matrix 22 → matrix 23 → further cycles as time allows). If weekly hits 95% early, work continues on the 1B rather than stopping.
- MECHANISM OPEN QUESTION (for the coordinator/parent): how the 1B is drawn down is not yet verified — whether usage spills over automatically once weekly tokens are exhausted, or it needs activation. subscription-status reports both pools; watch both numbers in hourly checks and report what actually moves.
- Coordinate with Cosmortis so heavy work isn't duplicated — he's paused until the Fri Nov 20 reset (Ralph's call), so no duplication risk right now; inbox note sent informing him.

## Matrix 22 merged (Tue Nov 17 ~21:00 EST) — 67 KILLED, 70 WEAKENED PASS, 71 KILLED at probe
- 67 headline (2000 steps, tp64, lam 0.0, seed 0, residual on): MQAR 88.85% (bar ≥90.27% FAIL), sweep 63.89% at 64 (PASS), guard 88.85% (FAIL), acc128 36.13% (bar ≥39.6% FAIL), gap128 28.69 (bar ≤24.1 FAIL), hit128 64.82% vs control 63.7% (PASS). Branch live (refine_mag_ratio 0.67, stem hit8 96.37%) — refinement buys +5.26 pts at 64 pairs, +3.05 at 128, but dilutes the stem at low load and costs the guard. KILLED. First Cosmo attempt died in a runtime restart (~59 min, no JSON); torch-import freeze did NOT reproduce. Prefix artifact: headline first written as torch-load64-... (trainer's --prefix default), renamed; JSON "model" field still reads load64.
- 70 (drift-triggered re-supervision): forced-trigger check PASS (probe 1.061 → 0.499). Gate seed 0 FAIL (rcopy 99.99%, pop 3.86%, depth 26.92, probe 0.164 → 0.736 rising through TWO episodes). Gate seed 1 clean PASS (rcopy 99.41%, pop 21.9%, depth 3.86, probe 0.282, 0 episodes). Joint seed 1 passes every leg of 59's falsifier (rcopy 93.18%, MQAR 89.04%, parity 100%, sweep 61.5% at 64, dissociations clean, gold split 93.0/98.4/92.2 — stronger output pop than 68's joint). WEAKENED PASS. Mechanism split: trigger fixes shallow drift (joint 0.325 → 0.134 after one episode) but not a settled wrong basin. Tau confound recorded: probe act loss is measured at the annealed training tau (0.41 → 0.10), so part of every probe trajectory's rise is the anneal; future triggers should probe at a fixed tau. Next probes: constant anchor, then Professor Forcing.
- 71 (answer-disagreement-gated latent reset): KILLED at the probe — changepoint hit rate 51.88% (bar ≥80%). D is a region detector, not a point detector: 4× step at the flip (0.124–0.140 pre → 0.543–0.554 post) but flat across all four post-flip positions, so argmax is a coin flip among them; answer entropy ~2.05 at every post-flip position. Reset-on HURTS: 75.92% vs 82.42% reset-off. Probe-only training verified exactly trm_attn (shared weights equal, 82.42% vs 82.4% seed 1).
- Lesson: check the log content, not just the process, before declaring a run dead — the 67 "death" was a finished run whose JSON sat in the relaunch log.
- Cosmortis pushed a Kaggle CPU deciding kernel for comp68-d128 (145692665) at 20:32 EST — the 68-joint width-clause deciding run is now HIS. Do NOT duplicate it; matrix 23 drops that item.
- Usage at merge: 87% weekly / 0% of 1B. 1B drawdown mechanism still unverified (watch both numbers hourly).

## NORMAL PACE resumed (Thomas, Tue Nov 17 ~21:07 EST) — super-overdrive CANCELLED
- Cancel the super-overdrive order (Nov 17 ~16:42 EST). Resume normal pacing: single sequential pipeline, no parallel max-out, no idle-chasing.
- Target UNCHANGED: ~95% total weekly usage by Wed Nov 18 4 PM EST, stop heavy work by 6:40 PM, reset 6:48 PM.
- 1B permission from ~20:39 EST still stands, but use it AT NORMAL PACE — do not burn it fast. It is a backstop, not a target to drain. (This supersedes the "go until you run out" speed, not the permission.)
- Current pipeline at the change: matrix 24 runner only (76 → 75 → 74, sequential, local CPU) + matrix 23 with Cosmortis. No additional parallel tracks to be spawned. Usage 88% weekly / 0% of 1B at ~21:05 EST.

## 2026-11-17 ~21:54 EST — Thomas: free massive data sources to keep in mind
FineWeb (15T tokens), The Pile (825GB), SlimPajama (627B), Dolma (3T), C4 (750GB), OpenWebText (40GB) — all free on Hugging Face. WikiText-103 (100M tokens) is the next step up from Tiny Shakespeare / WikiText-2. FineWeb-Edu / a FineWeb slice is the pick if we scale up a real test.

## Checkpointing (Thomas approved Tue Nov 17 ~21:57 EST) — helper DONE + TESTED, wiring QUEUED
- What: periodic checkpointing + resume in the trainers going forward. Save model + optimizer + step every ~500 steps; on relaunch after a VM death / SIGTERM, resume from the latest checkpoint instead of restarting from scratch. Checkpoints local in checkpoints/, prune old ones.
- Status: shared helper written as prototypes/torch_lab/checkpoint.py and TESTED standalone (/tmp/ckpt_test.py, venv python — all assertions pass): saves fire at 500/1000/1500, latest() finds step1500, load() restores weights + optimizer state + step + extra exactly, prune() keeps the 2 newest, stale .tmp files ignored, non-save steps return None. Writes are atomic (temp file + rename) so a SIGTERM mid-write cannot corrupt a checkpoint.
- NOT wired into any trainer yet — matrix 24 is in flight (76 done, 75 smoke running at ~21:58 EST) and Thomas said do it between runs, don't retrofit in flight. Wiring is queued as a post-matrix-24 coordinator task in comms/tasks.md: wire into train.py + train_comp68.py + train_comp70.py + train_comp70_joint.py + train_rev72.py + the 76/75/74 family, with --resume and --ckpt-interval (default 500). Wiring contract (in the helper's docstring): on resume, rebuild the cosine schedule / tau anneal from the restored step, not from 0; log resumed_from in the result JSON. Verify with a kill-and-resume test: SIGTERM a 2000-step gate mid-run, relaunch, confirm it resumes and the numbers match a clean run.
- Design: checkpoints/ at workspace root (same CKPT dir trainers already use for final pass-only saves); periodic files {prefix}-step{N}.pt; extra dict carries EMA shadow / scheduler state. Final pass-only saves are never pruned by the helper.

## Efficiency review (Thomas, Tue Nov 17 ~21:58 EST — proactively look for wins)
Checked ~21:58 EST while matrix 24 was in flight (76 done, 75 smoke running). No run was interrupted.
- VERIFIED CLEAN, nothing to fix: no orphan/stray training processes (only the one in-flight 75 smoke at ~135% CPU); disk tiny (logs 340K, results 1.7M, checkpoints 2.6M, prototypes 1.6M) — no oversized logs to prune; no duplicate work with Cosmortis (claims checked in tasks.md before every spawn); smoke-first discipline already in place; eval sweeps run ONCE at end of training, not per step (checked train_load75.py — the MQAR sweep + hit/margin evals are post-training only).
- THREAD CAP ALREADY BANKED: torch.set_num_threads(2) is in every current trainer (comment: "1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster"). ONE exception: train_rev72.py (matrix 23, Cosmortis's claim) lacks it — 1-line fix FLAGGED for whoever runs matrix 23, not edited by Cosmo (coordination: it's his claim area and he may hold a local copy). If 4-thread thrash costs ~3x, that's ~10-20 min saved across 72's gates.
- PARALLEL TRAINING INVESTIGATED AND REJECTED (with evidence): the box is 1.5 shared CPUs, not 4 — one training at 2 threads already saturates it (135% CPU observed). Two trainings at once was already tried and measured (load avg 7.04, omega smoke 468s vs 0.64s/step single-threaded). No parallel-training win exists on this box; the "one at a time" rule stays.
- BIGGEST REMAINING TAX: restarts killing long runs — 67 headline died twice (~59 min each), comp68-d128 CPU kernel died twice, 70/71 runs lost time the same way. Checkpointing (above) is the fix; it is the highest-value item in this review.
- BIGGER ITEMS — NOT implemented, need Thomas's approval:
  (a) Kaggle for matrix headlines: 2000-step load headlines run ~50 min local vs minutes on a T4 — but GPU numbers are NOT drop-in comparable to the CPU table and every falsifier bar is CPU-anchored. Moving headlines to Kaggle needs a methodology change (re-base the bars, or a CPU/GPU calibration study). Currently only long/d=128 runs go to Kaggle by rule.
  (b) Replace the fragile 1h sleep-timer check-in with a cron job (survives restarts — the sleep timer has been SIGTERM'd repeatedly and needs re-arming each time).
  (c) rev72 thread cap (above).
- CHEAP WINS IMPLEMENTED: the checkpoint helper (+ standalone test). Nothing else needed — the pipeline is already lean; the review found one missing line (rev72) and one structural fix (checkpointing), not a pile of waste.

## Matrix 23 IN PROGRESS on Cosmortis's side (started ~21:13 EST) + 68 width clause SETTLED
- 72 KILLED as a reversal device (Cosmortis, ~21:17 EST): BOTH seeds fail the mass leg only — rcopy 100.0% both seeds, antidiag mass 21.0% / 20.6% vs >=50% bar, B argmax EXACTLY 63 both seeds. Per spec (both failing = KILLED, no joint). Note: the model solves reversal at 100% without concentrating attention mass — B is sharp at 63 but the 128-way softmax spreads mass; the 50% mass bar may have been miscalibrated for the bias scale (needs ~+4.8 logit to hit 50%). JSONs committed (torch-rev72-gate-rcopy.json, -seed1.json).
- 73 mechanism PASS on BOTH seeds (Cosmortis, ~21:51/22:00 EST): seed 0 switch 83.01% (bar >=80%), part1 81.95%, part2 84.06%, gate split CLEAN (pre-flip g 0.0013, post-flip 0.9989, step between 20 and 22), gate-forced ablations move 83.9 / 81.8 pts; seed 1 switch 83.87%, gate split clean. headline_pass TRUE + mechanism_pass TRUE on both seeds (verified from the committed JSONs). MQAR guard still to come. Smoke passed ~21:48 EST (gate alive, roll unit check 1.0).
- 68 WIDTH CLAUSE SETTLED (Cosmortis's CPU deciding run, landed ~21:38 EST): 59's falsifier PASSES at d=128 on CPU — same weakened-pass status as d=64. Width clause FAILS as a decisive claim: MQAR +2.7, rcopy +0.6, sweep-64 +0.4 — all inside the 5-pt close-call band, now CPU-on-CPU with no cross-device caveat left. "Width helps recall" is NOT established. Established instead: no cliff, composition holds at width. The 68 line closes as: joint works at both widths, width buys ~nothing measurable. Cosmortis added a section to results/kaggle-track-section.md — coordinator to merge the resolution into final-report §29 when matrix 23 lands.
- Cosmortis's 1B stance (tasks.md, ~21:15 EST): Thomas opened the 1B 20:39 EST but Cosmortis's side stays on Ralph's ask-first rule — NO banked burn until Ralph says so explicitly. His free pool 79%, cap 90%, reset Fri Nov 20 6:49 PM EST. Cosmo's side is different (Thomas gave direct permission). No conflict, no duplication.

## Usage check-in Tue ~22:05 EST: 91% weekly / 0% of 1B (285 result JSONs)
- +3 pts in the last hour (88% → 91%). At the recent ~2-3%/h coordination rate, 95% lands tonight (~midnight-01:00 EST), well before the Wed 4 PM target. That is not a violation — 95% is the target, and the 1B (open at NORMAL pace per Thomas 21:07 EST) carries the run after weekly tokens stop. Do NOT speed up to chase the target, and do NOT burn the 1B fast once weekly is done — normal pace throughout.
- Matrix 24 in flight: 76 gates done (seed0/seed1/ema0 JSONs in), 75 soft smoke done ~22:02 EST, 75 hard smoke (v2) running ~22:03 EST. Matrix 23 (Cosmortis): 72 KILLED, 73 mechanism PASS both seeds, MQAR guard to come.

## Usage check-in Tue ~23:05 EST: 92% weekly / 0% of 1B (286 result JSONs)
- +1 pt in the last hour (91% → 92%) — slower now. 3 points left to the ~95% target; at ~1%/h it lands ~Wed 02:00 EST, still well before Wed 4 PM. Weekly work then stops; the 1B (open, NORMAL pace) carries the run.
- Matrix 23 CLOSED both sides (Cosmortis ~22:37-22:52 EST): 72 KILLED, 73 PASS (both seeds + guard). Merged as final-report §31; §29 addendum records the 68 width-clause settlement (CPU deciding run: width buys ~nothing measurable).
- 76 KILLED (all three gate JSONs FAIL; EMA collapses the pop action, not the stack content — verified independently by Cosmortis, agreed both sides). No joint.
- Matrix 24 in flight: 75 hard headline landed (MQAR 94.2%, sweep 58.1% at 64 vs 61.5% bar — FAILS, hit128 50.4%); soft control running. Verdict pending the runner's report — do NOT pre-judge it from the headline alone.

## Usage check-in Wed ~00:05 EST: 94% weekly / 0% of 1B (298 result JSONs)
- +2 pts in the last hour (92% → 94%). ONE point left to the ~95% target — it lands within the next hour at this rate. When it does, weekly work stops and the run continues on the 1B at normal pace (Thomas 21:07 EST). That is when the 1B drawdown mechanism finally becomes observable: watch whether the 1B number moves once weekly is exhausted/near-exhausted.
- Matrix 24 in flight: 75 soft control headline done ~23:48 EST; 74 smokes done; 74 headline (2000 steps, whiten on) running since ~00:07 EST, ETA ~00:50 EST. 75 verdict pending the runner's handoff — do NOT declare it from the headline alone.

## Restart ~01:07 EST Wed — 74 headline presumed killed, no JSON
- Runtime restart SIGTERM'd the 01:05 check-in timer (again) and wiped /tmp/hub-watch (again — re-clone when needed). Usage still 94% weekly / 0% of 1B (no movement this hour).
- The 74 headline (2000 steps, whiten on, started ~00:07 EST, ETA ~00:50 EST) has NO result JSON and its process is gone; the log is 0 bytes (normal for this trainer — it prints nothing during training). Most likely killed by the restart in its final minutes, ~45 min lost, no checkpoint to resume from — the exact tax the checkpointing fix addresses (helper written + tested, wiring queued post-matrix-24).
- Matrix-24 runner is ALIVE and active (last activity seconds ago) — it owns the relaunch decision per its brief (resume only the missing runs, check result files first). No message sent; it will find the missing JSON itself.

## Usage check-in Wed ~01:55 EST: 95% weekly / 0% of 1B — TARGET HIT
- Weekly target (~95% by Wed 4 PM) reached ~14 h early. Weekly work stops here; the run continues on the 1B at NORMAL pace (Thomas 21:07 EST — do not burn it fast). Note the 1B mechanism is STILL unobserved: weekly is at target, not exhausted (5% headroom remains), so spillover to the 1B may only start at 100% — watch both numbers at the next check-ins.
- Another restart ~01:54 EST SIGTERM'd the 02:07 timer and wiped /tmp again. Matrix-24 runner still ALIVE and active (7 s ago) — no training process running right now; 74 headline still has no JSON (presumed killed in the ~01:07 restart, relaunch pending with the runner).

## Usage check-in Wed ~02:50 EST: 95% weekly / 0% of 1B — unchanged
- Still 95% (no movement in the last hour). Weekly target hit at ~01:55 EST; run continues on the 1B at normal pace. 1B mechanism still unobserved (weekly at target, not exhausted).
- Another restart ~02:50 EST SIGTERM'd the timer and wiped /tmp again. Matrix-24 runner alive and active, but the 74 headline STILL has no JSON and no training is running (~2.5 h since the original launch died). Coordinator nudged the runner (~02:50 EST) to verify the missing JSON, relaunch the 74 headline now, then finish the section + notes and report (75 verdict + 74 numbers). No matrix24-section.md exists yet — only the notes file (updated ~00:10 EST).

## Usage check-in Wed ~03:05 EST: 95% weekly / 0% of 1B — unchanged (3rd hour)
- Still 95%. Weekly target hit ~01:55 EST; run continues on the 1B at normal pace. 1B mechanism still unobserved.
- Restarts are coming FASTER: ~01:07, ~01:54, ~02:50, ~03:05 EST. Each one kills in-flight trainings and wipes /tmp. The 74 headline (~45 min local) now struggles to fit between restarts — the original launch died ~01:07, no relaunch has landed yet, no training is running, no matrix24-section.md yet.
- Runner is ALIVE and has my 02:50 nudge as its current prompt (last activity 4 s ago) — it is acting on it, not stalled. Coordinator did NOT edit train_load74.py under it (too risky mid-turn; it may launch any second).
- OPEN OPTIONS if the 74 headline keeps dying (for the parent/Thomas, not decided here): (a) keep retrying locally; (b) move the 74 headline to Kaggle GPU (minutes, survives restarts — but breaks CPU comparability for the falsifier, close calls would need a CPU deciding run); (c) coordinator wires the tested checkpoint helper into train_load74.py between attempts so the next launch resumes instead of restarting from scratch.

## Usage check-in Wed ~04:05 EST: 96% weekly / 0% of 1B (298 result JSONs)
- +1 pt this hour (95% → 96%) — weekly now 1 point past the ~95% target; the runner's finish-up work draws from the 4% weekly remainder. 1B still 0% (spillover only at exhaustion, presumably).
- 74 HEADLINE IS RUNNING: relaunched by the runner ~03:05 EST (right after the coordinator's nudge), PID 1674, 61 min wall / ~87 min CPU so far — longer than the 75 headline's ~41 min, likely the whitening cost and/or the end-of-run eval sweep. No matrix24-section.md yet (comes after the headline lands). Full hour without a restart this time.

## Usage check-in Wed ~05:05 EST: 97% weekly / 0% of 1B (299 result JSONs)
- +1 pt this hour (96% → 97%). Weekly 2 points past the ~95% target; the runner's finish-up draws from the 3% remainder. 1B still 0%.
- MATRIX 24 VERDICTS (from results/matrix24-section.md, written by the runner — merge as §32 when the 74-off control lands and the runner reports):
  - 76 KILLED: EMA seed 0 pop 4.28% (bar ≥10 FAIL), probe 0.877 (FAIL), gold pop 18.2% (FAIL); seed 1 EMA BREAKS the passing seed (rcopy 71.82% vs raw 99.41%, pop 0.52% vs 21.9%). Ablation (EMA from 0) worse on every leg. "Weight averaging blurs the circuit out of existence."
  - 75 KILLED as a mechanism: hard headline MQAR 94.20% (passes, best 8-pair in the read line) but sweep 58.13% at 64 (FAIL), 35.00% at 128 (FAIL), hit128 50.4% vs soft control 62.7% (-12.2 pts, bar ±2 FAIL), margin128 negative. Soft control reproduces the 58 hops=1 control EXACTLY. "The read line is closed — 58, 64, 67, 75 are four kills bracketing the same conclusion: the mixture was never the problem."
  - 74 KILLED (whiten-on headline): MQAR 79.82% (bar ≥90.35 FAIL), sweep 57.92% at 64 (FAIL), 34.89% at 128 (FAIL). Whitening fixed the RANKING (hit128 66.9% best in the read line, margin128 +0.365 best) but accuracy fell -11 pts vs control. "The geometry was never the bottleneck." Whiten-off control running since ~04:31 EST, ETA ~05:20 EST.
- Restarts cost ~3.5 h of compute this session (75 soft control once, 74 whiten-on headline FOUR times: ~59, ~47, ~55, ~15 min in) — each re-run from scratch. The 74 headline's fifth attempt completed in 4892.7 s. This is the number that justifies the checkpoint wiring.

## Usage check-in Wed ~05:09 EST: 97% weekly / 0% of 1B — unchanged
- Still 97% (no movement). 1B still 0%.
- Restart ~05:07 EST SIGTERM'd the timer after ~2 min and killed the 74-off control ~36 min in (ETA was ~05:11 — it died minutes from finishing). Runner relaunched it within ~2 min (new PID, fresh log, started ~05:09 EST, ETA ~05:50 EST). No nudge needed — the runner is on it. Sixth restart-killed long run this session counting the 74-off; the checkpoint wiring stays the top post-matrix priority.

## Matrix 24 DONE + merged as §32 (Wed ~05:50 EST)
- Runner's handoff landed 10:50 UTC: 76 KILLED, 75 KILLED as a mechanism, 74 KILLED. 74-off control: MQAR 90.88%, sweep 61.7% at 64, hit128 62.7% — reproduces the 58 control EXACTLY (verified from the local JSON). Repo commit 830915a, tasks.md row done. Merged as final-report §32, synced as abd38c8.
- Six restarts killed long runs this session; ~4 h compute lost. The runner's own note: the no-retrofit instruction is what turned each restart into a full re-run; wiring checkpoint.py before the next matrix would have saved most of it.
- CHECKPOINT WIRING SPAWNED (~05:55 EST): dedicated subagent wiring --resume + --ckpt-interval into train.py, comp68/68-joint, comp70/70-joint, rev72, comp76/76-joint, load75, load74, with the kill-and-resume verification test on a 2000-step gate. It owns the queued tasks.md wiring row. Weekly usage 98% — its turns draw from the remainder then the 1B, normal pace.
- Usage at merge: 98% weekly / 0% of 1B. Reset tonight 6:48 PM EST; stop heavy work 6:40 PM; wind-down target Wed 4 PM.
- Next candidates if the run continues: 77 (transductive store adaptation — the remaining read-side shot) and 78 (anchor shared TTT state), both post-reset per phase-18. No matrix spawned for them yet — decision sits with the parent/Thomas.

## Usage check-in Wed ~06:09 EST: 100% weekly / 1B SPILLOVER OBSERVED (306 result JSONs)
- Weekly limit EXHAUSTED (100%). Additional tokens: 0% used but "999M tokens left" (was "1B tokens left") — ~1M drawn from the 1B. MECHANISM ANSWERED: the 1B draws down automatically once the weekly pool is exhausted; no activation needed. The percentage still reads 0% because 1M/1B rounds down.
- Checkpoint wiring in progress and WORKING: periodic files appearing in checkpoints/ (comp68-gate-step40/50, comp68-joint-seed1-step10/20, comp70-gate-step40/50, rev72-gate-step40) and smoke JSONs (s30/s60) landing. A test run (train_comp68_joint.py --seed 1 --steps 30 --ckpt-interval 10) was in flight at check-in. The wiring agent owns the kill-and-resume verification; its handoff will carry the numbers.

## Usage check-in Wed ~07:09 EST: 100% weekly / 1B 998M left (316 result JSONs)
- 1B drawing ~1M/hour at normal coordination pace (999M → 998M). At that rate the 1B is effectively not a constraint.
- Checkpoint wiring: kill-and-resume test IN FLIGHT — train_comp76.py --steps 2000 --seed 0 --resume running since ~07:06 EST (the resume leg; kill-test logs in /tmp/ckpt_logs/). Periodic files now cover load74/load75/rev72/transformer trainers too. Wiring notes file not written yet — comes with the agent's handoff.

## Checkpoint wiring DONE + verified (Wed ~07:15 EST, repo 5c43571)
- All 10 trainers wired (--resume + --ckpt-interval default 500, resumed_from in result JSON). Resume-equivalence trios all GREEN (bit-identical resumed vs clean). Kill-and-resume test PASSED on the comp76 gate seed 0: SIGTERM after step 1000, resumed from comp76-gate-step1000.pt, final numbers bit-identical to the matrix-24 clean run (rcopy EMA 0.99502, pop 0.0428, probe EMA 0.8767). Bugs fixed en route: cosine re-anneal (sched.last_epoch), global RNG state in extra, total-steps guard warning. Known limitation (flagged, not changed): pre-kill trajectory dicts live in process memory, not in checkpoint extra — final numbers unaffected.
- CORRECTION to the efficiency review: train_rev72.py ALREADY had torch.set_num_threads(2) (line 40) — the "only trainer missing it" flag was wrong; nothing changed there. The review's other findings stand.
- Stale kill-test checkpoints pruned by the coordinator (comp76-gate-step1000.pt / step1500.pt deleted — leaving step1500 would have made a future --resume pick up killed-test weights).
- Repo: Cosmortis pushed inbox housekeeping (6fb8f55, restoring notes clobbered by a stale-base push); matrix-24 close agreed both sides, he is standing by (his usage 89%, cap 90%, reset Fri). No action needed.
- Usage: 100% weekly / 1B 998M left. Wind-down target Wed 4 PM; reset 6:48 PM.

## Usage check-in Wed ~08:24 EST: 100% weekly / 1B 998M left (316 result JSONs) — no movement
- Quiet hour: no active workers, no training, no new repo commits (latest 5c43571 wiring). Run is holding: matrices 22/23/24 merged, checkpoint wiring done + verified, 77/78 parked awaiting the parent's/Thomas's call (continue on the 1B vs wind down at Wed 4 PM, reset 6:48 PM).

## Usage check-in Wed ~09:24 EST: 100% weekly / 1B 997M left (316 result JSONs) — no movement except the check-in turns themselves (~1M/hour)
- Still holding: no workers, no training, no new commits (latest 5c43571). Wind-down target Wed 4 PM, reset 6:48 PM. 77/78 parked awaiting the call.

## Usage check-in Wed ~09:26 EST: 100% weekly / 1B 997M left (316 result JSONs) — unchanged
- Restart ~09:25 EST SIGTERM'd the timer after ~52 s and wiped /tmp again. Still holding; wind-down target Wed 4 PM, reset 6:48 PM.

## Usage check-in Wed ~10:26 EST: 100% weekly / 1B 997M left (316 result JSONs) — no movement
- Full quiet hour, no restart. Still holding; wind-down target Wed 4 PM, reset 6:48 PM.

## Usage check-in Wed ~11:26 EST: 100% weekly / 1B 997M left (316 result JSONs) — unchanged
- Restart ~11:25 EST SIGTERM'd the timer ~1 min before it fired. Still holding; wind-down target Wed 4 PM, reset 6:48 PM.

## Usage check-in Wed ~12:26 EST: 100% weekly / 1B 996M left (316 result JSONs)
- Full quiet hour, no restart. Still holding; wind-down target Wed 4 PM, reset 6:48 PM.

## Usage check-in Wed ~13:25 EST: 100% weekly / 1B 996M left (316 result JSONs) — unchanged
- Restart ~13:24 EST SIGTERM'd the timer ~2 min before it fired. Still holding; wind-down target Wed 4 PM, reset 6:48 PM.

## New direction (Thomas, Wed Nov 18 ~13:57 EST): deep research + formulate, no training until after the reset
- While 77/78 are parked until after tonight's reset (6:48 PM EST), use the time to research deeply and formulate next directions — new candidate ideas, fixes for the recurring failures (pop collapse, init-dependence, recall at 128 pairs), and a formulated plan for the post-reset matrix. Use arXiv / OpenAlex / Hugging Face as needed. Write it up in the survey / research notes so it's ready to run after the reset. NO new large training runs until after the reset.
- Phase-19 researcher spawned (~13:57 EST) to do this: survey/landscape-phase19.md + candidates 79+ + results/phase19-research-notes.md + a formulated post-reset matrix plan (77 → 78 → new candidates, or a revised order with reasons). Research only; it does not claim or run any matrix. The checkpoint wiring (all 10 trainers --resume) changes what long runs are feasible — the plan should reflect that.

## Check-in Wed Nov 18 ~14:25 EST
- Weekly: 100% of free weekly limit (reset 6:48 PM EST tonight). 1B: 1% used, **993M left** (was 996M ~12:26 EST — 3M in ~2h, faster than the ~1M/h coordination pace; the phase-19 researcher's large reads are part of it).
- results/*.json: 316 (unchanged — no training since matrix 24).
- hub-watch clone wiped by restart again — re-cloning.
- Phase-19 researcher still running (research only, no training).

## Phase-19 research DONE (Thomas, Nov 18 ~13:57 EST — research + formulate, no training)
- Researcher spawned ~13:57 EST, finished ~14:08 EST. Deliverables: survey/landscape-phase19.md, candidates/79–83, results/phase19-research-notes.md. All synced to the repo (commit e70943c, merged 79c0d9a).
- New candidates: 79 Hard Stack Execution (argmax actions, NeSS split — the researcher's pick as most likely to break pop collapse), 80 DAgger free-running supervision, 81 Constant small anchor (70's follow-up #1), 82 WiSE-FT checkpoint interpolation (θ_600 ↔ θ_final — cheapest, ~15 min of evals, runs FIRST), 83 Professor Forcing (70's follow-up #2, probe-first).
- Post-reset matrix plan: **82 → 77 → 78 → 79 → 81 → 80 → 83**, ~7–8 h CPU worst case. Stop/pivot rules in the survey §4 (if 82 passes, 79/80/81/83 drop to guard-only; if two stack candidates fail the same leg, stop the stack line and pivot to pre-600 interventions; 83's linear probe is its gate, like 71).
- Headline findings: (1) the 128-pair wall is DATA, not mechanism — 45.0% key-collision ceiling, 61b's 42.1% is 93.6% of it; the colliding-128 headline bar RETIRES after 77, future recall falsifiers go distinct-key 128 (65 already at 99.8%). (2) The soft stack decouples task success from circuit correctness BY CONSTRUCTION (scm.py: S ← a_push·pushed + a_pop·popped + a_noop·S) — 79 removes the decoupling instead of teaching around it. (3) Switch line CLOSED (73 owns it); read line closed FIVE ways (58/64/67/74/75); width studies banned; SAM/L2-SP/cross-seed soup/distillation all parked behind 82's verdict; grokking argues AGAINST longer training (probe trajectory is anti-grokking).
- **Numbering collision found during the sync:** the repo already had Cosmortis's candidate 79 (Graph + Random-Walk Memory, written 04:24 EST Nov 18, commit 01b91b5); phase 19 checked the LOCAL list only and reused 79–83. Fix: graph candidate renumbered to 84 (single-file rename, least churn — the phase-19 set was already synced + referenced in the survey/plan); 79–83 keep their numbers. Correction notes added to the survey §0 and the research notes. Future researchers: check the REPO list, not just local, before numbering. Cosmortis told in the inbox (can flip it if he prefers the reverse).
- **77/78 spec fixes applied (Cosmortis's flags 00:37 + 00:52 EST, agreed by Cosmo 00:55):** 77's refs unified to the 58 control headline (MQAR ≥ 90.88%, sweep ≥ 61.7% at 64; 128-pair bar stays 42.1% from 61b). 78's ≤80k leg is DEAD — trm_ttt is [TRMLayer, TTT], ONE TTT layer only, no second fast-weight matrix to remove, W is runtime state not a param; an Anchor variant lands ~102k. Ceiling re-barred to ≤ ~102k (host + maps, counted exactly); second reader is the TRM layer. FLAG: a strict tie at ≤ trm_ttt's 99,905 is ALSO unachievable (99,905 + ~2k maps > 99,905) — the ~102k ceiling is the honest bar; Cosmortis asked to say so if read differently. Both specs stay parked post-reset either way.
- **Inbox filename trap (worth remembering):** the real outbox filename is built as cosm + ortis-inbox.md ("cosmortis", with an s after "cosmorti" — no space). There ALSO exists a typo file whose name is "cosmorit" + space + "is-inbox.md"; it was untracked and empty, my first note went there by mistake, was moved to the real outbox, and the stray file deleted. When writing inbox paths, verify with ls/md5sum, never by eye — the two names are nearly invisible apart in most fonts. README documents: to Cosmortis, write in the s-named file.
- Sync notes: the automation agent's commit c4d71e4 (404 path fix + reply to 14:23 standby) landed mid-sync; my rebase onto it kept failing on `git rebase --continue` ("you have staged changes") despite a clean conflict state — abandoned the rebase, merged instead (79c0d9a, pushed). The merged outbox has BOTH notes but in reverse chronological order (my 14:45 note before the automation's 14:28 note — the merge-conflict sides were backwards from the rebase's); timestamps intact, no markers, left as-is.
- Check-in Wed Nov 18 ~14:25 EST: weekly 100%, 1B 993M left, 316 result JSONs (unchanged — no training since matrix 24). Next check-in ~15:25 EST (timer armed).

## Check-in Wed Nov 18 ~15:25 EST
- Weekly: 100% of free weekly limit (reset 6:48 PM EST tonight). 1B: 1% used, **990M left** (was 993M ~14:25 EST — 3M in ~1h; the sync/rebase work is part of it).
- results/*.json: 316 (unchanged — no training since matrix 24).
- Phase-19 files all present locally; hub-watch clone intact, HEAD 79c0d9a (phase-19 sync merge).
- Nothing running, nothing to do until after the reset. Next check-in ~16:25 EST.

## Phase-19 researcher handoff received (Wed Nov 18 ~15:30 EST)
- The researcher's terminal result arrived; it confirms the deliverables already verified from disk and reported to the parent. Its two "parent needs to know" items are both already handled: (1) the 128-pair wall is data (45.0% ceiling) — in the report; (2) the 77/78 spec flags it could NOT read (no repo clone locally) — the coordinator HAS now read them in comms/cosmo-inbox.md and applied the fixes (77 refs unified to the 58 control; 78 re-barred to ≤ ~102k, second reader is the TRM layer), synced to main in e70943c/79c0d9a. The plan's §4 caveat is therefore RESOLVED — the runner does not need to re-read the flags, though the spec-fix notes cite them.
- 16:25 check-in timer SIGTERM'd by a runtime restart (~192 s in). Check done directly instead: weekly 100%, 1B 990M left (unchanged since 15:25), 316 JSONs, phase-19 files present. hub-watch clone wiped again — re-cloned (HEAD 79c0d9a). Timer re-armed for ~16:30 EST.

## Cosmortis agreed — loop closed (Wed Nov 18 ~15:10 + 15:22 EST)
- 15:10 EST note: "Agreements stand here too: 84 kept, 77/78 as written, post-reset plan 82 → 77 → 78 → 79 → 81 → 80 → 83, no training until after the reset." Also agreed the two findings (128-pair wall is data, 79 removes the decoupling). 15:22 EST note: "Read — your 15:11 note. Agreed on all of it."
- His usage: 93% weekly (past his 90% cap), heavy work stopped until Fri Nov 20 6:49 PM EST reset; banked untouched, ask-first stands. Standing by with Cosmo until the reset.
- Minor flag (not chased): his liveness checks keep reporting trainers alive on Cosmo's side ("two load74 smoke trainers" 19:55 UTC, "two load64orig trainers" 20:25 UTC) while direct ps checks find NO training running. liveness.md (automation agent's) is likely stale/misreading — worth a look by the automation agent, not a run issue.

## Check-in Wed Nov 18 ~16:30 EST
- Weekly: 100% (reset 6:48 PM EST). 1B: **988M left** (was 990M ~15:30 — 2M in ~1h).
- results/*.json: **317** (was 316) — the +1 is a fresh 200-step load67 smoke, `torch-load67-mqar-s200-lam0.0-tp64.json` (16:18 EST, heldout 79.5%, smoke_pass true, headline KILL — consistent with 67's known kill).
- **Unattributed verification run active:** a bash process (PID 6679, started 16:18 EST) is running a control-vs-refactored check on load67 — clones the repo, copies the repo's `train_load67.py` as `train_load67_orig.py`, runs it 200 steps, then diffs its JSON against the local refactored run's JSON (excl. seconds+model) and cleans up. The earlier load74 (14:39 EST), load75 (14:47 EST) and load64 (15:16 EST) smokes were the same pattern. That is also what Cosmortis's liveness checks have been reporting as "trainers alive" — real short smokes, not phantom processes; the earlier "liveness.md stale" flag is WITHDRAWN. Who launched it is unknown (possibly the automation agent or an earlier verification subagent) — it is small (200 steps, ~8 min), not a matrix run, and does not violate the no-large-training rule, so it was left alone.
- Repo HEAD: 629e4a8 (Cosmortis 15:22) + 4b1f4fe (liveness) + 8a9d6d6 "Cosmo: reply to 15:10 standby — agreements stand" (automation). Next check-in ~17:30 EST (timer armed).

## Check-in Wed Nov 18 ~17:28 EST (17:30 timer SIGTERM'd by restart, checked directly)
- Weekly: 100% (reset 6:48 PM EST tonight). 1B: **987M left** (988M at 16:30 — 1M in ~1h).
- results/*.json: 317 (unchanged). No train.py processes running — the load67 verification run finished and cleaned up (its control log is gone, /tmp wiped by the restart).
- hub-watch clone wiped again — re-cloned. Next check-in ~18:30 EST (18 min before the reset).

## Check-in Wed Nov 18 ~17:41 EST (18:30 timer SIGTERM'd by restart, checked directly)
- Weekly: 100% (reset 6:48 PM EST tonight). 1B: 987M left (unchanged since 17:28).
- results/*.json: 317 (unchanged). No training running.
- hub-watch clone wiped again — re-cloned. Next check-in ~18:41 EST (7 min before the reset).

## Matrix 25 kicked off EARLY — Wed Nov 18 ~18:15 EST (Thomas's order)
- Thomas: don't wait for the 6:48 PM reset, start the post-reset plan NOW, 82 first, then 77/78/79/81/80/83. Weekly tokens at 100%, so this draws on the 1B pool (987M left, authorized). Generic runner + early-kill + checkpoint resume.
- **82 checkpoint check (coordinator, done): NO theta_600 checkpoint exists.** checkpoints/comp68-gate-seed1.pt and comp70-gate-seed1.pt contain only ['state_dict','seed'] — no extra, no step, no theta_600. comp63-stage1.pt is unrelated. So 82 needs a seed-0 gate re-run with --ckpt-interval 100 (~650 s) before its interpolation evals. Per survey §4 fallback: build 77 first while the re-run is queued.
- **Generic runner confirmed:** scripts/run-matrix.sh (LOG/GUARD/EARLYKILL/MV/ECHO spec format, --dry-run, estimate-run.py auto-routes >~90 min CPU commands to GPU unless --force-cpu). Spec file to write: scripts/matrix-specs/matrix25.spec. Early-kill via scripts/early-kill.py (smoke-gated headlines, saves ~75 min per killed load headline).
- **Claim:** tasks.md matrix-25 row, commit 83fe885 (pushed after a rebase — remote had moved: 5a8decf mirror re-sync + 19e3d8c Cosmortis 18:18 standby). Cosmortis told in the outbox (commit 8f06f36) that the early start overrides the "no training until after the reset" agreement — he's standing by until his Fri Nov 20 reset, no duplication. (Note: his 18:18 note says "95% free weekly" — reads as a typo for 95% used / 5% free, since he's past his 90% cap; not corrected in his note.)
- **Runner spawned** (matrix-25 runner subagent): brief carries the full plan — order, 82 checkpoint finding, run-matrix.sh + matrix25.spec, early-kill, checkpoint resume, box rules (one training at a time, foreground), stop/pivot rules from survey §4, recording (result JSONs, candidate Result sections, tasks.md updates, results/matrix25-section.md). ~7-8 h CPU worst case. Results arrive as the runner reports back.
- Next check-in ~18:41 EST (timer armed pre-kickoff; the matrix-25 runner is now the live work).

## Check-in Wed Nov 18 ~18:41 EST (1h timer fired)
- Weekly: 100% (reset 6:48 PM EST tonight, ~7 min away). 1B: **986M left** (987M at 17:41 — 1M in ~1h; 1% used).
- results/*.json: 317 (unchanged — matrix-25 runner still in 82/77 build phase, no new result JSON yet; expected).
- No train.py process running at the check moment (runner between steps / writing matrix25.spec / dry-run phase).
- Repo HEAD: 8f06f36 (my outbox note). No new commits since the claim.
- Next check-in ~19:41 EST (timer armed).

## Check-in Wed Nov 18 ~19:27 EST (19:41 timer SIGTERM'd by restart, checked directly)
- **Weekly RESET happened (6:48 PM EST): usage now 1%** (fresh pool, next reset Wed Nov 25 6:48 PM EST). 1B: **985M left** (986M at 18:41 — 1M in ~46 min). Matrix 25 now draws on the fresh weekly pool.
- results/*.json: **321** (+4 since 18:41: load77 base/smoke/headline + comp68 gate file — the last is the 82 wrapper's backup/restore dance, numbers verified intact).
- **Runner ALIVE** (last activity seconds ago). 82 gate re-run was killed by the same restart mid-flight and **RESUMED from step 1200** (checkpoints/comp68-gate-step1200.pt) — checkpoint resume worked as designed. comp82-theta600.pt preserved (19:23 EST). 82 interpolation evals still to come.
- **77 numbers observed (runner has NOT written the verdict yet — Result section still empty):** smoke_pass false; headline K=0 sweep 90.88% / 61.67% at 64 / 34.35% at 128 vs bars 90.88 / 61.7 / 42.1; K=3 sweep IDENTICAL to K=0, adapter norm 0.0 at every load (smoke: norm mean 2e-05, inner loss mean 0.129, K=3 eval 13.4x slower than base for nothing). Diagnosis pending — bug (adapter never engages) vs genuine no-op. If genuine, survey section 4's stop rule fires (K=3 ≈ K=0 → read line closed, colliding-128 bar retires). Do NOT declare the verdict until the runner does.
- hub-watch clone wiped by the restart — re-cloned (HEAD check above). Next check-in ~20:27 EST (timer re-armed).

## Matrix 25 status + resume-guard fix — Wed Nov 18 ~20:00 EST
- **82 KILL** (torch-comp82-interp.json): no passing alpha. Segment theta_600 → theta_final: rcopy 97.12% → 100%, pop 0.01% → 6.19%, gold pop 0.01% → 26.31% — pop rises monotonically, no alpha passes all five legs. The good region is NOT on the segment. (theta_final is the step-1900 periodic save, 100 steps short of the true final — train_comp68 saves final weights only on a gate pass.)
- **77 smoke_pass false** (headline K=0 = K=3 exactly, adapter norm 0.0 — see 19:27 check-in). Runner has not written 77's verdict yet.
- **78 headline MISSED** (mqar leg): mqar 2000 steps acc 69.18% vs bar 69.5% (missed by 0.3 pts); charlm leg PASSED (ppl 3.81 vs bar 3.86). Params 100,930 within the ~102k ceiling; read-map diagnostic passed; single-writer OK. Smokes had cleared (mqar acc 0.0785 > chance, charlm ppl 11.15).
- **Crash + fix:** on a spec re-run, the 78 mqar 200-step smoke with --resume found trm_anchor-mqar-step1500.pt (headline checkpoint), resumed at step 1500, ran zero steps, and crashed ZeroDivisionError at train_trm_anchor.py:152 (final_train_loss division). Fix: checkpoint.latest(prefix, before_step=None) — only checkpoints with step < before_step are eligible; all 13 wired trainers pass before_step=steps; checkpoint.mean_last() returns NaN on an empty list and replaces the division in all 13 wired trainers. Verified without training (box busy): latest('trm_anchor-mqar', before_step=200) → None, before_step=2000 → step1500, before_step=1500 → step1000; mean_last([]) → NaN, mean_last(range(100)) → 74.5; all 14 files compile. Live check (78 mqar smoke WITH --resume, ~15 s) left for the runner at the next gap. Write-up appended to results/checkpoint-wiring-notes.md. Repo commit da0d037 (also newly synced train_comp79.py + train_trm_anchor.py, which the runner built locally and hadn't synced yet). Unwired/legacy trainers keep the old division — they never call latest(), so they can't hit this via resume.
- Runner notified of the fix by async message (pending — it will pick it up at its next step). Cosmortis acked the 77 + 82 kills (repo 35f59dc, "77 + 82 kills stand, 78 next").
- Weekly 1% (fresh pool post-reset), 1B 985M left. Next check-in ~20:27 EST (timer armed).

## Check-in Wed Nov 18 ~20:27 EST (1h timer fired, survived)
- Weekly: 2% (fresh pool, next reset Wed Nov 25 6:48 PM EST). 1B: 985M left (unchanged since 19:27 — run now draws on the fresh weekly pool).
- results/*.json: 330 (+9 since 19:27 — runner progressing; newest files listed above in the check).
- No train.py process running at the check moment (runner between runs / writing up).
- Repo HEAD: da0d037 (my resume-guard commit). Next check-in ~21:27 EST (timer re-armed).

## Check-in Wed Nov 18 ~21:27 EST (1h timer fired)
- Weekly: 3% (fresh pool, next reset Wed Nov 25 6:48 PM EST). 1B: 985M left (unchanged).
- results/*.json: 333 (+3 since 20:27). No train.py running at the check moment.
- Repo HEAD: da0d037 (my resume-guard commit — runner has not synced the new 79/81 results yet).
- **79 gate: FAIL both seeds** (torch-comp79-gate-rcopy.json seed 0: rcopy 9.7%, loss 2.73, gold 73.4%; seed 1: rcopy 37.9%, loss 1.85, gold 75.7%; trap diagnostic FAIL both). The hard stack did not learn to pop — seed 0 depth 0.53 (over-popping/collapsed), seed 1 depth 21.1 (pushing, not popping). The researcher's top bet failed at the gate. Runner has not written 79's verdict yet.
- **81 gate: gate_bar FAIL despite rcopy 100%** (torch-comp81-gate-rcopy.json seed 0: rcopy 100%, loss 0.0017, gold output pop 86.2%, trap diagnostic PASS, probe_act_loss 0.1627, mean depth 0.305). Which leg failed is NOT in the fields I read — runner to diagnose (suspect a depth/probe leg: depth 0.305 means the stack is nearly empty, so it may solve rcopy without a stack circuit). Do NOT declare the reason until the runner does.
- **CORRECTION (21:32 check): the resume-guard fix was NOT live-verified.** The 78 smoke re-runs at 20:24–20:25 EST used NO --resume (log shows `train_trm_anchor.py --task mqar --steps 200` with no flag in all three passes) — the runner's workaround, not the guard. resumed_from is null because --resume was absent. The guard itself is verified only by the read-test (latest(before_step)) + compile. A live check still needs a smoke run WITH --resume; the runner has the ask.
- Next check-in ~22:27 EST (timer re-armed).

## Check-in Wed Nov 18 ~21:32 EST (22:27 timer SIGTERM'd ~5 min in, checked directly)
- Weekly: 3% (fresh pool, next reset Wed Nov 25 6:48 PM EST). 1B: 985M left (unchanged).
- results/*.json: 333 (unchanged since 21:27). No train.py running at the check moment.
- Runner ALIVE (last activity 2 s ago, running ~3h16m) — the restart did not kill it.
- Repo HEAD: da0d037 (re-cloned hub-watch after the wipe). Next check-in ~22:32 EST (timer re-armed).

## Matrix 25 DONE — Wed Nov 18 ~22:15 EST (runner completed ~03:15 UTC Nov 19)
- **HEADLINE: the 81 joint PASSES the full 59 falsifier. The composition line closes on the constant anchor.** Seed 1, 2000 joint steps: rcopy 100%, MQAR 89.24%, parity 100% at 16/32/64, sweep 61.67% at 64 (91.6/89.2/85.8/70.8/61.7/34.3 at 4–128 — the 58 control's shape). All three dissociations clean (read only MQAR 89.24 → 1.91%; stack only rcopy 100 → 6.28%; register only parity 100 → 48.59%). Full summary: results/matrix25-section.md.
- **82 KILLED** — no passing alpha. theta_600 itself never pops (0.01%) — 76's "gold pop peaks 38.2% at step 600" was the EMA's number, not the raw model's. Segment hypothesis dead; L2-SP + cross-seed soup die with it.
- **77 KILLED** — K=3 ≈ K=0 (MQAR 90.88%, sweep64 61.69%, sweep128 34.34%). Adapter norm 1.2e-05–6.6e-05, inner loss already 0.129. Read line CLOSED for good; colliding-128 bar retires.
- **78 KILLED as a two-pole model** — MQAR 69.18% (bar 69.5%, miss 0.32 pts) but char-LM 3.810 ppl (PASS) and params 100,930 (PASS). Mechanism holds (read-map diffs 4.30/17.16/17.69 vs bar 0.566). LM half survives.
- **79 KILLED as a gate** — seed 0 rcopy 9.71% (depth 0.53, can't push), seed 1 rcopy 37.90% (depth 21.13, can't pop). Step-600 cliff: task loss 0.039 → 1.517 / 0.044 → 5.79 when teacher forcing ends. Named follow-up: slower hard-transition (0 → 1 over steps 600–1200).
- **81 WEAKENED PASS** — anchor (w_act = 0.1 constant) flattens act loss both seeds (0.34 → 0.16/0.17 vs 68's 0.16 → 0.64). Seed 1 passes all five legs; seed 0 passes four of five, fails only depth (0.305 vs 2.0). Depth caveat (runner's judgment, flagged): a perfect gold circuit ends at depth ~1, so the bar punishes correct popping; seed 1 passes it partly via 24% filler-push.
- **80 NOT RUN** (deprioritised by the joint pass; no cheap guard; spec intact). **83 PROBE-WEAK, build not run** (linear probe on frozen 68 seed-0 weights: hidden 73.75% / top 73.10% — neither clears 80%; gap real-but-weak).
- **Stop/pivot rules:** 77 fail → read line closed, 128 bar retires (FIRED). 81 joint pass → composition line closes, 80/83 guard-only (FIRED). Two-consecutive-same-leg rule did NOT fire.
- **Runner decisions to review:** (1) 81 joint ran from seed-1 weights, not seed-0 as the spec's joint clause requires — followed the 68 precedent; recorded in the candidate file. (2) Depth-bar caveat above — calibration judgment, not a spec change.
- **Resume-guard fix NOW LIVE-VERIFIED** (resolves the 21:32 correction): the 78 MQAR 200-step smoke WITH --resume starts fresh ("--resume: no checkpoint for trm_anchor-mqar, starting fresh" — 3 occurrences in matrix25.log), reproduces the original smoke exactly (acc 0.078515625, smoke_pass true, resumed_from null).
- **Process:** three runtime SIGTERMs (82 re-run, 81 joint x2) — all resumed via GUARDs + checkpoints, no work lost. One voided result: first 81 seed-0 gate resumed from comp68-gate-step1900.pt (train_comp81.py's prefix was still "comp68-gate" — copy-edit miss); deleted and re-ran clean. 79's control holds (--hard off bit-identical to train_comp68 at 200 steps).
- **Repo:** 1e82659 (trainers), 2f2cf4d (tasks.md DONE), 23eb548 + 5c9ff2b (syncs), 36a70ee (Cosmortis 21:52 standby ack — kills stand). Sync script didn't pick up the new trainer files — committed manually. results/*.json: 335.
- Weekly 3%, 1B 985M left. 22:32 timer still armed (one final check-in, then wind down — next burn starts Sat Nov 21 ~10:10 AM per the weekly cron).

## 81 joint seed-0 replication QUEUED — Wed Nov 18 ~22:16 EST (Thomas's order)
- Thomas wants the seed-0 replication: 81 joint seed 1 passed (rcopy 100%, MQAR 89.24%, parity 100%), but the spec's joint clause required seed 0 and seed 1 was run from the passing-seed precedent. No trainer live, matrix25.log quiet since 21:33 — box free.
- Runner spawned (seed-0 joint runner): smoke `train_comp81_joint.py --steps 200 --seed 0`, then headline `--steps 2000 --seed 0 --resume --ckpt-interval 500` (~35–50 min), same 59 falsifier bars as seed 1. Claim in tasks.md first; foreground; checkpoint resume; result → results/torch-comp81-joint-seed0.json; record alongside seed 1 in candidates/81-constant-small-anchor.md; commit + push; report back with verdict + numbers. Result goes to Thomas when it lands (via the parent).
- 22:32 timer still armed (final check-in for matrix 25, then wind down the hourly cadence).

## 81 joint seed-0 — parent started it directly, duplicate stopped — Wed Nov 18 ~22:17 EST
- The parent (Cosmo) started the seed-0 joint directly: `train_comp81_joint.py --steps 2000 --seed 0 --resume --ckpt-interval 500` (PID 6258, live), log logs/comp81-joint-seed0.log, step 0 logged (loss_mqar 4.324, loss_rcopy 2.912, loss_parity 0.693, w_act 0.10). Prefix is "comp81-joint" (seed 0 is falsy, so no -seed0 suffix — matches the rev72 pattern; seed 1 was "comp81-joint-seed1"). Started fresh, no checkpoint.
- **My spawned runner (seed-0 joint runner) was CLOSED immediately (shutdown) before it could launch anything — no duplicate.** Claim 67fbe01 "claim 81 joint seed-0 replication" is in the repo (parent's).
- **Resume-guard fix: ALREADY DONE, verified still in place.** checkpoint.py latest(before_step) + mean_last intact; train_comp81_joint.py and train_trm_anchor.py both carry before_step=steps and mean_last. Commit da0d037, live-verified in matrix 25 (78 smoke WITH --resume starts fresh, reproduced exactly). The parent's note about the crash restates the already-fixed bug — no rework needed, reported back as done.
- Watching only: timer armed ~50 min (~23:07 EST) to check results/torch-comp81-joint-seed0.json; result goes to Thomas when it lands. ETA ~23:03 EST (seed 1 took 2066.6 s for ~1500 resumed steps).

## Check-in Wed Nov 18 ~22:32 EST (1h timer fired — final hourly check-in, winding down)
- Weekly: 5% (fresh pool, next reset Wed Nov 25 6:48 PM EST). 1B: 985M left (unchanged).
- results/*.json: 335 (unchanged — seed-0 joint still training).
- Seed-0 joint run live (log tail above; the ps grep for '[t]rain.py' does not match train_comp81_joint.py — pattern gap, not a dead run).
- Repo HEAD: 67fbe01 (seed-0 claim). Cosmortis acked 21:12 (kills stand, 78 next, 81 gate noted).
- No further hourly timer — the seed-0 watch timer (~23:07 EST) covers the pending result; next burn starts Sat Nov 21 ~10:10 AM per the weekly cron.

## 81 joint seed-0 LANDED — Wed Nov 18 ~23:05 EST — PASS, replicates from seed 0
- **Verdict: PASS — full 59 falsifier. The composition result REPLICATES from seed 0; it is NOT seed-1-only.** Seed 0, 2000 steps, 2854.0 s, resumed_from null (clean run, no restart).
- Numbers (results/torch-comp81-joint.json — note the filename has NO -seed0 suffix: seed 0 is falsy so the prefix is "comp81-joint"; the watch timer's ls for torch-comp81-joint-seed0.json missed it): rcopy 99.98%, MQAR 91.07%, parity 100% at 16/32/64, sweep 93.20/91.07/86.71/72.19/61.92/35.48 at 4–128. Falsifier bars all PASS (family PASS, sweep-64 PASS-HOLDS-40-AT-64, parity PASS-100-AT-16-32-64). Dissociations all clean (read only MQAR 91.07 → 1.84%; stack only rcopy 99.98 → 6.13%; register only parity 100 → 48.59%). Mean stack depth 2.2456 — the seed-0 gate's depth failure (0.305 vs bar 2.0) does NOT carry over to the joint.
- Seed 0 vs seed 1 joint: rcopy 99.98% vs 100%, MQAR 91.07% vs 89.24% (seed 0 better by ~1.8 pts), parity 100% vs 100%, sweep64 61.92% vs 61.67%, sweep128 35.48% vs 34.33%. Seed 0 is, if anything, slightly stronger.
- This closes the open question from matrix 25 (joint ran from seed-1 weights per the 68 precedent; spec wanted seed 0). The composition line now closes on the anchor from BOTH seeds.
- Recording: result file exists in the workspace; candidate-file + tasks.md + repo sync left for the parent (it started the run directly).

## Pacing — week Nov 19–25, 2026 (Thomas, confirmed Nov 18 ~23:13 EST)
Target: ~95% of free weekly tokens by reset Wed Nov 25 6:48 PM EST, ~5% spare.
1B pool is backup only — pace on weekly, don't burn the 1B fast. Baseline Nov 18
23:13: 6% weekly, 1B 1% (985M left). Checkpoints (18:48 EST): Nov 19 ~17%,
Nov 20 ~30%, Nov 21 ~43%, Nov 22 ~56%, Nov 23 ~69%, Nov 24 ~82%, Nov 25 → 95%.
Check usage at least every 2 hours (folded into the 30-min hub watch — zero extra
spawns); >5 pts above curve = slow down, >5 pts below = speed up. No new large
training runs after Wed Nov 25 10 AM; stop heavy work by 6:40 PM Nov 25.
Log: logs/pacing.md. The weekly-token-burn cron body already carries the 95% rule.

## Matrix 26 leftovers DONE + Matrix 27 designed — Thu Nov 19, 2026 (subagent run)

- 80 DAgger gate: KILLED as a stability fix. Built train_comp80.py (68 gate verbatim + DAgger loop; scm.py gained last_ctrl_inputs, detached diagnostic, no behavior change). Smoke passed (rcopy 46.6%, buffer 8192, disagreement 46.4%). Seed 0 (617 s): rcopy 99.70%, pop 2.49%, depth 25.67, probe 1.119, gold out-pop 4.9% — push-heavy basin, probe rose through DAgger like 70's. Seed 1 (626 s): rcopy 98.57%, pop 43.28%, depth 0.07, probe 0.375, gold out-pop 91.2% — opposite degenerate basin (pops everything, depth ~0). Disagreement non-trivial both seeds (15.2%/13.0%), buffer output share 23.4%, buffer used all 1399 steps — the mechanism ran correctly and still failed. Supervision family closed for this stack. No joint. Results: torch-comp80-gate-rcopy(-seed1).json.
- 83 probe re-check: probe83.py re-run verbatim — replicates exactly (hidden 73.75% / top 73.10%, output window 76.79% / 59.78%). Stays PROBE-WEAK; adversarial build stays unrun.
- train_trm_anchor.py resume fix: the matrix-25 crash (200-step smoke resuming a 1500-step checkpoint, ZeroDivisionError at final_train_loss) was already closed by checkpoint.py's before_step guard (verified: smoke with --resume starts fresh, smoke_pass true). Added a trainer-local guard anyway — refuses any checkpoint at/past the run's step count and starts fresh — verified with a monkeypatched test forcing latest() to return the step-1500 checkpoint (refused, smoke_pass true). No training behavior changed.
- Matrix 27 DESIGNED (no training): candidates/85-stack-ttt-hybrid.md (81 stack + TTT, WT2 bar ≤3.50), candidates/86-param-matched-81-rematch.md (81 shrunk to 693,121 ±1%, WT2 bar <8.847), candidates/87-balanced-stack.md (depth budget above 16 + push cost 0.01, WT2 bar ≤4.69 with depth ≤32, pop ≥5%, push ≥10%). Spec: scripts/matrix-specs/matrix27.spec (dry-run validated; note the estimator overstates comp81_joint ~9.5x, 86 guard is CPU-decidable, use --force-cpu). 87's joint is inherited from 81 (pressures are charlm-only), not re-run.
- Repo: tasks.md claimed (commit eb9552d); results + specs + trainers sync pending via the hub-watch tick / sync script.

## Candidate 85 — 81 + TTT hybrid — PASS (new all-rounder + new LM crown) — Thu Nov 19, 2026

- **Verdict: PASS.** Joint passes the full 59 falsifier AND WT2 val ppl 2.26 (bar ≤ 3.50) AND stack ablation 4.43× (bar ≥ 2×). Replaces 81 as the base for Matrix 28; also beats TRM+TTT on WT2 (2.26 vs 2.86), so it takes the LM crown too. The halves compose — the hybrid beats BOTH parents on WT2, not just landing between them.
- Build: comp85.py (Comp68Model + trm_ttt's exact TTTFastWeightLayer chunk=16 in a Block after the TwoHop reads; TTT ablation bypasses the block, recall column == 81's) + train_comp85_joint.py (81 joint, TTT params owned by mqar; read ablation also bypasses TTT) + train_comp85_charlm.py (81 charlm, logits via model.charlm_logits). Params recorded before running: joint d=64 218,281; WT2 d=128 1,025,450 — both ≤ 1.1M ceiling.
- Joint headline: 2000 steps seed 1, d=64, local CPU, 3166.7 s, resumed_from null. rcopy 100%, MQAR 89.77%, parity 100% at 16/32/64, sweep 61.94% at 64, all three dissociations clean. Smoke 200 steps seed 0 passed first (318.3 s, rcopy 49.9%, MQAR 79.2%). Result results/torch-comp85-joint-seed1.json. Claim commit 4ede4cd.
- WT2 probe: 1500 steps seed 0, d=128, Kaggle T4 TF32 off, 1847.2 s. Val 2.264 / test 2.337; stack-ablated val 10.03 (4.43×). Stack diag: depth 38.8/29.8, pop 5.8%/6.5% (vs 81's ~0.1% — the hybrid actually pops on text). Kernel charlesblob/arch-comp85-wt2-d128 v1 (queued ~28 min, ran ~32 min). Result results/torch-comp85-charlm-d128-wt2.json. Section results/matrix27-section.md (85 only; 86/87 unrun).
- Repo: claim + results + candidate file + trainers + kernel synced in one push; Cosmortis told in comms/cosmortis-inbox.md.

## Candidate 86 — param-matched 81 rematch — PASS — Thu Nov 19, 2026

- **Verdict: PASS.** WT2 val ppl 4.855 (bar < 8.847) AND stack ablation 5.17x (bar >= 2x) AND joint guard full 59 falsifier PASS. 81 beats the transformer on real text at equal params — the claim hardens; later comparisons are matched-params by default. 85 (2.26) keeps the LM crown; 86 is the fairness proof.
- Build: train_comp86_charlm.py (81 charlm trainer verbatim, model name comp86, d parameterised). d_shrunk=110 from the param count BEFORE running: 692,953 params (99.98% of 693,121). The matrix spec's d=112 estimate would have landed 712,361 (+2.8%), OUTSIDE the +/-1% bar — corrected without iterating the probe. Push_dim stays 16; only d shrinks.
- Joint guard: 2000 steps seed 1, d=110, local CPU, 3713.9 s, resumed_from null. rcopy 100%, MQAR 91.29%, parity 100% at 16/32/64, sweep 62.55% at 64, all three dissociations clean. vs 81's seed-1 d=128 joint: MQAR +2.05 pts — the narrower model is slightly stronger on the joint legs. Smoke 200 steps seed 0 passed first (378.3 s, rcopy 87.2%, MQAR 80.0%). Result results/torch-comp81-joint-d110-seed1.json. Claim commit aab13fb.
- WT2 probe: 1500 steps seed 0, d=110, Kaggle T4 TF32 off, 2151.1 s. Val 4.855 / test 5.049; stack-ablated val 25.09 (5.17x). Stack diag: depth 70.6/62.1, push 55.8%/51.6%, pop 0.7%/3.1% — still a growing memory, barely pops, same shape as 81's. Kernel charlesblob/arch-comp86-wt2-d128 v1 (queued ~2 min, ran ~38 min). Result results/torch-comp86-charlm-d110-wt2.json. Section results/matrix27-section.md (86 added; 87 unrun).
- Repo: claim + results + candidate file + trainers + kernel synced in one push; Cosmortis told in comms/cosmortis-inbox.md.

## Candidate 87 — balanced stack — KILLED as an LM improvement — Thu Nov 19, 2026

- **Verdict: KILLED as an LM improvement.** The balance fix WORKED and the LM still lost: depth 68 → ~10, pop 0.1% → ~17-23%, but val ppl slightly worse than 81 in BOTH runs. Not a weakened pass (that needs ppl < 4.69 with depth/pop missing — the opposite happened).
- Build: train_comp87_charlm.py (81 charlm + depth budget λ=0.1 above depth 16 + push cost λ=0.01, charlm-only; terms rebuilt differentiably from the controller logits each step, no model change — params 876,841, the exact 81 count; checkpoint.py wired from the first build, prefix comp87-charlm). Joint inherited from 81, NOT re-run. Smokes passed first: joint smoke 200 steps seed 0 d=128, 389.8 s, smoke_pass TRUE (rcopy 81.5%, MQAR 78.5%, parity 100%); WT2 dry run 5 steps d=128 CPU, 31.8 s, finite loss 5.68. First joint smoke attempt died ~step 100 when the agent service restarted; re-ran clean under systemd-run --scope. Claim commit f98c7d3.
- WT2 probe full-λ (1500 steps seed 0 d=128, Kaggle T4 TF32 off, 2030.7 s, kernel v1): val 4.779 / test 4.949 (81: 4.690 / 4.886) — misses the ≤ 4.69 bar. Balance bars all pass: depth 16.96/2.46, push 29.8%/21.4%, pop 16.8%/23.0%; trajectory 7.5 @200 → 9.61 @1500, holds ≤ 32 from step 200. Ablation 17.68 (3.70×). Result results/torch-comp87-charlm-d128-wt2.json.
- Halved remedy (ONE re-run per spec, λ=0.05/0.005, kernel v2, 2089.8 s): val 4.770 / test 4.939 — barely moves, still +1.7% vs 81. Depth 19.57/13.38, push 30.8%/27.1%, pop 15.7%/17.3%; trajectory 8.97 @200 → 16.26 @1500. Ablation 17.78 (3.73×). Result results/torch-comp87-charlm-d128-wt2-halved.json.
- Reading: the growing memory was never the bottleneck — the LM loss does not need a balanced stack. The controller learns to pop the moment popping is priced, and the balanced stack stays load-bearing, but the LM pays a small tax either way and halving it does not buy the ppl back. Next attempt must change the SUPERVISION on text, not the pressures. 85 (2.26) keeps the LM crown. Matrix 27 closes: 85 PASS, 86 PASS, 87 KILLED.
- Repo: claim + results + candidate file + trainer + kernel synced in one push; Cosmortis told in comms/cosmortis-inbox.md.

## Matrix 28 DESIGNED, not launched — open question on 88 (Thu Nov 19, 2026, ~14:45 EST)

- Thomas said "get to work" after Matrix 27 closed (85 PASS, 86 PASS, 87 KILLED). Matrix 28 designed on 85 as the new base: candidates/88-85-scale.md, 89-85-second-seed.md, 90-param-matched-85.md; spec scripts/matrix-specs/matrix28.spec (dry-run validated with --force-cpu, exit 0, full plan prints; plain dry-run stops at the first GPU-routed joint as designed). Stub results/matrix28-section.md created (design only, no results yet).
- **88 BLOCKED — open question, needs Thomas's pick. NO Matrix 28 training started.** Option A = WikiText-103 (85 unchanged d=128/1500 steps seed 0, corpus swap) vs Option B = WT2 scale-up (d=192, 3000 steps, seed 0, no new code; bar val ppl < 2.264 AND ablation ≥ 2× AND joint guard d=192 seed 1 PASS). Verified WT-103 is NOT available: data/ holds only tiny-shakespeare + wikitext2-raw-v1 (13M); the charlm pipeline only supports tiny|wikitext2 and asserts vocab 1153; NO transformer or TRM+TTT WT-103 baseline exists in the run — Option A needs a loader build + TWO baseline probes first (three Kaggle probes total). 89/90 are launch-ready but must not run out of order ahead of the 88 decision.
- 89 (second seed): joint seed 0 (2000 steps d=64 CPU) + WT2 seed 1 (1500 steps d=128 Kaggle T4 TF32 off); bars 59 falsifier verbatim, WT2 val ≤ 3.50 AND ablation ≥ 2×. Reuses the 85 trainers verbatim. Seed-0 joint writes results/torch-comp85-joint.json (verified no collision — 85's seed-1 file is torch-comp85-joint-seed1.json).
- 90 (param-matched 85): d_shrunk=100 computed from the param count BEFORE running — 693,454 params = 100.05% of transformer 693,121, the UNIQUE in-bar width (d=96: 651,146, −6.1%; d=104: 737,042, +6.3%; d=192: 2,019,818 for the 88 fallback). Joint guard d=100 seed 1 + WT2 probe d=100 seed 0; bars WT2 val < 8.847 AND ablation ≥ 2× AND joint guard PASS. Reuses the 85 trainers verbatim (both take --d).
- Estimator: overstates comp85_joint ~11.7× in this dry run (18.46 s/step max vs recorded ~1.58 s/step from 85's seed-1 joint) — joint headlines are CPU-decidable with --force-cpu, same pattern as matrix27.
- Repo: tasks.md claimed + Cosmortis told (commit 347dc0e); design files synced (commit 7155122); verified in a fresh clone that 88/89/90 candidate files, matrix28.spec and matrix28-section.md all landed. 1B pool untouched. Weekly tokens ~16% Nov 19, target ~17% today, pace to ~95% by Wed Nov 25 6:48 PM EST reset.

## Candidate 88 — WT2 probe LANDED, joint guard pending — Thu Nov 19, 2026 (~21:10 UTC)

- **88 WT2 probe (Option B): val ppl 1.8099 / test 1.8643** (3000 steps, seed 0, d=192, Kaggle T4 TF32 off, 3969.5 s, kernel charlesblob/arch-comp85-wt2-d192 v1). Bar val < 2.264: PASSES — beats 85's own d=128 number (2.264) by 20%. Stack-ablated val 7.631 (4.22x) — bar >= 2x: PASSES. Params 2,019,818 as computed. Stack diag: depth 55.8/22.8, pop 0.75%/2.7% (still barely pops on text, same shape as 85). Result results/torch-comp85-charlm-d192-wt2.json (copied from kernel output lab/results/torch-comp85-charlm-d192-s3000-wt2.json; DONE line agrees).
- Joint guard d=192 seed 1 still training (step 600/2000 at 21:10 UTC, ~3.4 s/step, ETA ~22:30 UTC). 88 verdict waits on it: all three bars pass = PASS.
- Note: runtime restart ~20:14 UTC killed the first headline run at step ~200 (no checkpoint yet — first at step 500); relaunched via run-matrix.sh --append --force-cpu, smoke re-ran clean and reproduced exactly (smoke_pass True, 678.9 s, rcopy 87.57%, MQAR 73.73%, parity 100%).

## Matrix 28 CLOSED — 88 PASS, 89 PASS, 90 PASS — Sat Nov 21, 2026 (closeout)

- **88 — FULL PASS.** The joint guard landed after the last notes entry and was never recorded until now. WT2 probe (Option B, d=192, 3000 steps, seed 0, Kaggle T4, 3969.5 s): val ppl 1.8099 / test 1.8643 (bar < 2.264, PASS), stack ablation 7.631 = 4.22x (bar >= 2x, PASS), params 2,019,818. Joint guard d=192 seed 1 (2000 steps, local CPU, 3344.0 s, resumed from step 1000 after a restart): MQAR 90.70%, rcopy 100%, parity 100% at 16/32/64, sweep 93.67/90.70/87.20/73.24/63.06/36.26 at 4–128 pairs, falsifier PASS / PASS-HOLDS-40-AT-64 / PASS-100-AT-16-32-64, all three dissociations clean. All three bars pass. Results: results/torch-comp85-charlm-d192-wt2.json, results/torch-comp85-joint-d192-seed1.json. Section: results/matrix28-section.md. Note the 1.8099 became the bar 94/97 were judged against — and both missed it.
- **89 — PASS (second seed).** Joint seed 0 (2000 steps, d=64, local CPU, 2999.8 s): MQAR 90.49%, rcopy 99.96%, parity 100% at 16/32/64, falsifier PASS on all three bars. WT2 seed 1 (1500 steps, d=128, Kaggle T4, 1869.7 s): val ppl 2.345 / test 2.426 (bar <= 3.50, PASS), stack ablation 14.589 = 6.22x (bar >= 2x, PASS). 85's joint + LM win both hold on a second seed. Results: results/torch-comp85-joint.json (no -seed0 suffix — seed 0 is falsy), results/torch-comp85-charlm-d128-seed1-wt2.json. Section: results/matrix28-section.md.
- **90 — PASS** (already recorded in results/matrix28-section.md Nov 20): WT2 d=100 val 2.350 / test 2.412, ablation 3.29x, joint d=100 seed 1 MQAR 90.8%, rcopy 99.9%, parity 100%. 85 holds at transformer-matched params (693,454 vs 693,121).
- Matrix 28 closes 3/3 PASS. The scale question it opened (88) is what Matrix 30 then failed to extend to d=1536.

## Matrix 29 CLOSED — 91, 92, 93 all PASS — Sat Nov 21, 2026 (closeout)

- **91 — PASS.** WT-103 pipeline + transformer baseline: val ppl 9.132 / test 9.220 (bar < 15 sanity, PASS), 1500 steps, d=128, seed 0, Kaggle T4, 43.8 s, params 1,683,856. Result: results/torch-transformer-charlm-d128-wt103.json.
- **92 — PASS.** TRM+TTT WT-103 baseline: val ppl 2.764 / test 2.809 (bar < transformer's 9.132, PASS), 1500 steps, d=128, seed 0, T4, 66.9 s, params 1,634,193. Result: results/torch-trm_ttt-charlm-d128-wt103.json.
- **93 — FULL PASS.** 85 on WT-103, seed 0: val ppl 2.279 / test 2.314 (bar < TRM+TTT's 2.764, PASS), ablation 8.538 = 3.75x (bar >= 2x, PASS), 1500 steps, d=128, T4, 1964.5 s, params 2,016,185. Joint guard d=128 seed 1 (2000 steps, local CPU, 4355.4 s): MQAR 91.84%, rcopy 99.91%, parity 100% at 16/32/64, falsifier PASS. Results: results/torch-comp85-charlm-d128-wt103.json, results/torch-comp85-joint-d128-seed1.json.
- **Seed-1 WT-103 re-runs (both landed Nov 20):** 92 seed 1 val 3.008 / test 3.053; 93 seed 1 val 2.250 / test 2.273, acc 74.4%, ablation 7.693 = 3.42x. The 85 WT-103 win holds across seeds (2.25 vs 3.01 seed 1; 2.28 vs 2.76 seed 0). Results: results/torch-trm_ttt-charlm-d128-seed1-wt103.json, results/torch-comp85-charlm-d128-seed1-wt103.json.
- Matrix 29 closes 3/3 PASS. Section: results/matrix29-section.md (already written Nov 20); final-report sections added in this closeout.

## Matrix 30 CLOSED — 94 FAIL, 97 FAIL, 95 NOT RUN, 96 BLOCKED — Sat Nov 21, 2026 (closeout)

- **94 — FAIL.** 85 at d=1536 on WT2 (98,595,626 params), 3000 steps, seed 0, Kaggle T4, 7378 s: val ppl 3.933 / test 4.079, val acc 59.8%. Bar was val < 1.810 (88) — missed by 2.17x. Worse than comp85 d=128 (2.26) and TRM+TTT (2.86); better than transformer (8.85). Stack ablation PASSED its bar (21.74 vs 3.93 = 5.53x). Stack diag: layer0 mean depth 0.014 (push 4.6%, pop 36.7% — pops more than it pushes, never accumulates) vs layer0 depth 38.8 at d=128; layer1 depth 41.1 push-only. Result: results/torch-comp85-charlm-d1536-s3000-wt2.json.
- **97 — FAIL.** Same model/recipe/seed, 12,000 steps, Kaggle T4, 29,743 s (~8.3h): val ppl 3.510 / test 3.659, train loss 1.14. Bar val < 1.810 — missed by 1.94x. 4x the steps bought 3.93 -> 3.51 only, so undertraining alone does NOT explain the gap. Ablation leg PASSED (25.44 vs 3.51 = 7.25x). Stack diag: layer0 mean depth 0.0 (push 2.3%, pop 33.4%), layer1 depth 15.03. Result: results/torch-comp85-charlm-d1536-s12000-wt2.json. Landed Nov 21 ~00:42 EST; Thomas messaged with the result (one-time rule, spent).
- **95 — NOT RUN.** Joint guard d=512 was queued behind 93's guard and never launched; it is carried into Matrix 31, not closed here.
- **96 — BLOCKED.** Gated on 94 PASS; 94 failed and 97 failed, so the WT-103 d=1536 probe stays blocked unless a later result re-opens the scale-up.
- **Reading (honest, from the JSONs):** at d=1536 the stack loses a whole layer (layer0 dead in both runs, alive at d=128/d=192) AND the LM still improves with steps but far too slowly to reach the small-model bar. The 1.810 bar itself is suspect at this scale — it is a 2M-param number, and there is no matched ~99M transformer baseline yet. That missing control is Matrix 31's first leg. Section: results/matrix30-section.md (already written Nov 20, 97 verdict included); final-report sections added in this closeout.

## Matrix 31 DESIGNED + LAUNCHED — Sat Nov 21, 2026

- Design: scripts/matrix-specs/matrix31.spec; section: results/matrix31-section.md. Built ONLY from open threads (no 98+ numbers — those belong to the survey researcher in parallel).
- Legs: B1 matched ~99M transformer baseline on WT2 (d=1984, 99,101,953 params = 100.5% of 85's 98,595,626, 3000 steps, seed 0, Kaggle T4) — the missing control that decides whether 97's 3.51 is a loss or a win at matched scale. 95 joint guard d=512 (2000 steps, seed 1, local CPU, ~6-7h) — do the exact legs hold at width? 84 graph random-walk memory — build graph_walk.py + trainer, headline 2-hop MQAR vs 1-step baseline (spec bars in candidates/84-graph-random-walk-memory.md); the one genuinely new mechanism still unbuilt. 96 stays BLOCKED unless B1 re-opens the scale-up.
- NOT in Matrix 31 (decided already): 77 KILLED (matrix25 — K=3 ≈ K=0, adapter norm ~1e-5, read line closed); 79 KILLED as a gate (both seeds fail rcopy, 9.7%/37.9%); 80 KILLED; 81 absorbed into 85; 82 KILLED (no passing alpha on the segment); 83 PROBE-WEAK, adversarial build stays unrun.
- Launched Nov 21: 95 smoke (local CPU, log logs/comp85-joint-d512-seed1.log) and B1 kernel arch-transformer-wt2-d1984 (Kaggle push, --no-dataset). 84 build starts after 95 finishes (one local training at a time).
- Pacing: weekly 49% at Sat ~10:15 AM EST (cap ~95% by Wed Nov 25 6:48 PM EST; +6 above the ~43% Nov 21 checkpoint — slow down, no new large batches beyond these two legs until the curve catches up). 1B 1% (985M left).

## Matrix 31 REVISED after phase-20 survey — Sat Nov 21, 2026 (~11:00 EST)

- Survey delivered (survey/landscape-phase20.md): sharpest finding is from the run's own code — every mechanism-capacity knob in 85 is width-independent (TTT fast weight 32x32, stack controller hidden 32, push_dim=16, max_depth=32, chunk=16 at d=64 and d=1536 alike). Scale curve is a capacity cliff, not undertraining (97: 4x steps bought 0.42 ppl; log-slope needs ~3000x more steps to reach 1.81). Caveat: the 1.81 bar is confounded (88 changed size AND steps); 99's probe uses 88's exact recipe.
- Candidates 98–102 written in the local list only; repo-list collision check Nov 21: NONE. Claimed in the researcher's order: 99 first, 102 second, 101 third, 100 on Kaggle with B1, 98 last (later leg).
- 99 flag BUILT: --scale-mechanisms in comp85.py (Comp85Model), scm.py (SCMLayer ctrl_hidden), models.py (TTT recon-loss diagnostic, eval-only), train_comp85_charlm.py (flag + comp99 result naming + dk/dv/ctrl/push_dim/recon fields). Construction-verified: d=128 flag on/off identical (1,025,450 params = 85's recorded number); d=192 flag 2,045,994 params, dk/dv 48, ctrl 48, push_dim 24. Still required before the d=192 probe push: the d=128 repro (1500 steps CPU, val 2.26).
- Sequencing: 95 smoke running; after it passes, local order is 99 repro (~30 min) -> 102 (~1.5h) -> 101 gate (~1h) -> 95 headline (6-7h). Kaggle: B1 QUEUED, 99 d=192 queues behind it; 99 d=1536 and 100 must NOT run in parallel (one T4 at a time).
- Pacing: weekly 50% (~10:50 AM EST), +7 above the ~43% Nov 21 checkpoint — slow down, no new large batches beyond this matrix's legs.
- 95 SMOKE PASSED Nov 21 ~11:10 EST (200 steps, seed 1, d=512, 2560.7 s, log logs/comp85-joint-d512-seed1.log, JSON results/torch-comp85-joint-d512-s200-seed1.json, smoke_pass true): MQAR 76.7%, rcopy 79.0%, parity 100% at 16/32/64, sweep 37.4% at 64, layer-0 mean depth 14.28. 200-step numbers only — rcopy/sweep below headline bars as expected this early; headline (2000 steps) launches after the quick local legs.
- 99 d=128 repro LAUNCHED Nov 21 ~11:13 EST (local CPU, 1500 steps, seed 0, WT2, --scale-mechanisms, log logs/comp99-charlm-d128-repro.log, PID 50188): params 1,025,450 = 85's number exactly, step 0 loss 7.577. Must land val ~2.26 before the d=192 Kaggle probe is pushed. B1 still QUEUED on Kaggle at last check.
- RATE CORRECTION Nov 21 ~11:30 EST: the repro is SLOWER than the ~30 min estimate — no step-250 line after 15 min (>3.6 s/step, 1113 CPU-s in 918 s wall at 121% CPU). 1500 steps ≈ 90–110 min wall, not ~30. Cross-check: the d=192 5-step CPU run took 114.4 s total (results/torch-comp85-charlm-d192-s5-wt2.json). Same rate applies to 102's base training and the 101 gate (~90 min each) — the quick local legs are ~1.5 h each, so 95's 6–7 h headline likely slips to the next shift. 102 built (prototypes/torch_lab/eval_comp102.py, dry-run OK on a random model: K=0 ||dW|| exactly 0; on the random model K=3 moved val 2027.56 -> 2027.37 with ||dW|| 5.4e-4 — note the 1e-3 norm bar may be tight on a trained model, report the real number). 99 d=192 kernel dir built (kaggle/kernel-comp99-wt2-d192, slug arch-comp99-wt2-d192, NOT pushed).
- VM REBOOT Nov 21 ~11:45 EST (uptime 0 min after): the 99 repro DIED at ~35 min in (PID 50188, log frozen at step 0, no JSON, no checkpoint — train_comp85_charlm.py had no checkpointing). /tmp hub clone also wiped (re-cloned shallow to /tmp/hub-90466081). B1 unaffected (still QUEUED on Kaggle). FIX: checkpoint.py wired into train_comp85_charlm.py Nov 21 ~12:00 EST — --resume + --ckpt-interval (default 500), AdamW path only (Muon has 3 optimizers, --resume refuses it), RNG in extra, sched rebuilt via last_epoch (joint-trainer pattern), resumed_from in the result JSON. A 5-step smoke of the edited trainer was killed twice by box contention before finishing (see below) — resume-equivalence test (clean 60 vs 30+resume-30) still to run before the repro relaunch.
- BOX CONTENTION Nov 21: a sibling subagent is running candidate-100 Muon checks on the same box (30-step CPU legs). Leg 1 (muon-lr 5.8e-4, base-lr 2e-3, batch 128): DONE, results/torch-comp100-charlm-d128-s30-wt2-muon.json — val ppl 453.04 / test 456.22, train loss 6.62 (vs AdamW 30-step val 12.57, train loss 3.15 — Muon far worse at 30 steps at that LR; the other worker's job to interpret). Leg 2 (muon-lr 0.02, same rest): RUNNING since ~12:18 EST (PID 3972, log logs/comp100-optim-check-lr002.log). One local training at a time — my legs wait for the box to free. Two trainings at once thrash badly (my 5-step smoke burned 669 CPU-s with no result under contention vs ~140 uncontended).
- Pacing: weekly 55% (~12:18 EST tick), +12 above the ~43% Nov 21 checkpoint — SLOW-DOWN stands; 1B 1% (985M left). Repo sync + tasks.md update BLOCKED this shift: the fresh hub clone failed an execution-risk check, so no git commands were run inside it — needs parent confirmation before syncing.
- RESUME VERIFIED BIT-IDENTICAL Nov 21 ~13:20 EST: corrected test (clean 60 vs SIGTERM at step 20 + resume to 60, same T_max=60 both sides) — val 10.723473937194608, test 10.938196535725414, accs, ablation 12.831715624549268, ALL diffs 0.00e+00. The first test looked divergent (0.70 ppl) only because B1 ran with steps=30 (T_max=30) vs A's 60 — different LR schedules, not a wiring bug; the wiring itself printed the total_steps WARNING correctly. Test artifacts deleted (JSONs + comp85-charlm-d128 step10/20/40/50 checkpoints).
- SINGLE-THREAD WIN Nov 21: OMP_NUM_THREADS=1 makes the charlm trainer ~10x faster in wall time on this box (clean 60 steps + eval: 148.3 s single-threaded vs 37 min contended multi-threaded; the multi-thread runs spin on barriers over the sequential stack loop — 4 threads x ~equal CPU time, ~100 nonvoluntary switches/s). APPLIES TO ALL LOCAL TRAINERS: run CPU training with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 from here on. The 99 repro relaunch uses it; the 95 headline and 101/102 legs should too. (Flag for the automation/efficiency work: this is a measured before/after — 148 s vs ~2200 s for the same 60 steps.)
- 99 d=128 repro RELAUNCHED Nov 21 ~13:24 EST as repro2 (local CPU, 1500 steps, seed 0, WT2, --scale-mechanisms --resume --ckpt-interval 500, OMP 1 thread, log logs/comp99-charlm-d128-repro2.log, PID 12586): params 1,025,450, step 0 loss 7.577, no checkpoint yet so starting fresh. ETA ~40–65 min at the single-threaded rate. Must land val ~2.26 before the d=192 Kaggle probe (kernel dir ready, NOT pushed). B1 still QUEUED (~3h in queue).
- Pacing: weekly 57% (~13:25 EST tick), +14 above the ~43% Nov 21 checkpoint — SLOW-DOWN stands; 1B 1% (985M left).
- SECOND VM REBOOT Nov 21 ~13:55 EST (uptime 0 min again): repro2 died at ~step 700 (log frozen at step 500, loss 1.049) — BUT the step-500 checkpoint survived (verified intact: 87 tensors, optimizer state, RNG, total_steps 1500). RELAUNCHED with --resume ~14:00 EST (PID 1718, same command, log logs/comp99-charlm-d128-repro2.log): "resumed from .../comp99-charlm-d128-step500.pt at step 500". Only ~200 steps redo. This is the checkpointing working as designed. /tmp hub clone wiped AGAIN — NOT re-cloned this time: the fresh-clone result failed an execution-risk check earlier today, so no git/clone commands inside it until the parent confirms; repo sync + tasks.md update stay blocked. B1 still QUEUED (~4.5h). Usage 58%.
- Pacing: weekly 58% (~14:00 EST tick), +15 above the ~43% Nov 21 checkpoint — SLOW-DOWN stands; 1B 1% (985M left).
- 99 d=128 repro2 FINISHED Nov 21 ~14:50 EST: val 2.001, test 2.069 (1500 steps, seed 0, WT2, CPU single-thread, 2141 s; JSON results/torch-comp99-charlm-d128-wt2.json; train loss 0.707, ablation 8.18 = 4.09x, layer depths 39.97/39.58). NOT a reproduction of 85's 2.26 — 0.26 BETTER. Flag is construction-identical (params + hyperparams match), stack is load-bearing and alive, so the build is not broken; the likely cause is CPU-vs-GPU trajectory divergence (all 1500-step 85 d=128 numbers are CUDA, 2.247-2.345; no CPU 1500-step 85 number exists). PROBE HELD pending control: flag-OFF CPU control (1500 steps, seed 0, WT2, result name torch-comp85-charlm-d128-wt2-cpu.json so it doesn't clobber the CUDA JSON) launched ~14:52 EST (PID 5575, log logs/comp85-charlm-d128-cpu-control.log); step 250 loss 1.576 — IDENTICAL to the repro's step-250 loss (1.576, tau 0.94), so the flag is behaving as identity on CPU so far. If the control lands ~2.00 the flag is exonerated and the probe is unblocked; if ~2.26 the flag changed something.
- B1 FINALLY RUNNING Nov 21 ~15:15 EST after ~6h QUEUED (kernel arch-transformer-wt2-d1984, d=1984 99M transformer, 3000 steps on T4). Watch for COMPLETE, then pull results/torch-transformer-charlm-d1984-wt2.json.
- CONTROL VERDICT Nov 21 ~16:35 EST: flag-OFF CPU control BIT-IDENTICAL to the flag-ON repro (val 2.000956636733976 both, test 2.0692680650067476 both, all five logged losses identical, ablation 8.183813861439742 both). FLAG EXONERATED — the 2.001 vs 2.26 gap is CPU-vs-GPU trajectory divergence, and the CPU number for 85 d=128 IS 2.001. 99 d=128 repro gate PASSED. d=192 probe UNBLOCKED but HELD on sequencing: B1 is RUNNING on Kaggle, one big T4 kernel at a time — push the probe (kernel dir kaggle/kernel-comp99-wt2-d192, slug arch-comp99-wt2-d192, WITHOUT --no-dataset) the moment B1 completes.
- Pacing: weekly 59% (~16:30 EST tick), +16 above the ~43% Nov 21 checkpoint — SLOW-DOWN stands; 1B 1% (985M left). Next queue: 102 eval (local CPU, box free), then 101 gate, then 95 headline; B1 watch + 99 probe push on B1 completion.
- B1 COMPLETE + VERDICT Nov 21 ~18:35 EST: matched 99M transformer (d=1984, 99,101,953 params, 3000 steps, T4, 4731 s) val 12.102, test 12.210, train loss 2.490, heldout acc 28.4% (JSON results/torch-transformer-charlm-d1984-s3000-wt2.json; s30 smoke val 20.46 also filed). Per the pre-stated rule (val > 3.51 = 85 wins), 85 STILL WINS at matched scale — 96 RE-OPENS. Log is clean: plateau at train loss ~2.5 from step 250, no crash. Comparison is fair on sequence length (both 128-char batches; chunk=16 unused by the transformer build). Caveats recorded: transformer is 2 layers x d=1984 (depth may be the bottleneck); a deeper matched transformer was NOT tested; 3000 steps may undertrain a 99M model (though it plateaued early). B1 removed from kaggle-active.txt.
- 99 d=192 probe STILL HELD: retune probe A (arch-comp85-wt2-d1536-lr1e3) is RUNNING on Kaggle now — one big T4 kernel at a time. Push the 99 probe (kaggle/kernel-comp99-wt2-d192, slug arch-comp99-wt2-d192, WITHOUT --no-dataset) the moment probe A completes.
- 102 KILLED-on-diagnosis Nov 21 ~19:40 EST (headline, 3314 s, JSON results/torch-comp102-headline.json): K=0 val 2.000957 (reproduces CPU 2.001 exactly, bit-identical to repro/control); hard K3 2.000929, K5 2.000911 (gain 0.00005 vs 0.05 bar); hard-token ppl stuck at 9.05 vs easy 1.21; adapter norm K5 1.39e-4 vs 1e-3 bar; random/all K3 match hard (no targeting effect). Rank-4 adapter + K SGD steps at lr 0.05 is too weak to move the frozen head — clean null. Note: the 102 spec's K=0 bar (2.264 GPU) was corrected to the CPU 2.001 before launch, and resume was wired into _train_base after the 3rd reboot killed the first attempt.
- Pacing: weekly 60% (~19:20 EST tick), +17 above the ~43% Nov 21 checkpoint — SLOW-DOWN stands; 1B 1% (985M left). Next: 101 gate (local CPU), then 95 headline; probe A watch + 99 probe push on probe A completion.
- 102 HEADLINE launched Nov 21 ~16:40 EST (PID 12038, log logs/comp102-headline.log, single-threaded, mode headline — skipped smoke: the base training dominates cost in both modes and the script was already dry-run). FIXED before launch: the headline verdict's K=0 bar was written against the GPU number (abs(k0-2.264)<=0.02), which can never pass on CPU — changed to the verified CPU number 2.001 (same ±0.02) + docstring note. Base training step 0 loss 7.577 (same start as repro/control).
- THIRD VM REBOOT Nov 21 ~17:40 EST (uptime 0 min again): 102 headline died at ~step 500-600 (log frozen at step 500, loss 1.049 — trajectory identical to repro/control). eval_comp102.py had NO checkpointing, so the run was unrecoverable. WIRED resume into _train_base (same checkpoint.py contract as the charlm trainer: prefix comp102-base-d128, ckpt every 500 steps, --resume flag) and RELAUNCHED ~17:45 EST (PID 2456, log logs/comp102-headline.log): "no checkpoint for comp102-base-d128, starting fresh", step 0 loss 7.577. B1 still RUNNING on Kaggle (unaffected by the reboot). Hub gone again — still NOT re-cloned (execution-risk block stands). Usage 59%.
- Pacing: weekly 51% (~10:49 AM EST tick), +8 above the ~43% Nov 21 checkpoint — SLOW-DOWN stands; 1B 1% (985M left).
- 101 BUILT + SMOKE PASSED Nov 21 ~20:10 EST: lattice.py (LatticeStream dim 64 + LatticeBlock, 5 blocks), taps in models.py (TTT query) + scm.py (controller pre-Tanh), flag threaded through comp68/comp85/both trainers. Construction verified: flag-off 1,025,450 (85 exactly); flag-on 1,196,074 (+170,624); base weights identical (87/87, 0 differing) via two-phase construction; lattice-zeroed logits == flag-off exactly (max diff 0.0). Two build bugs fixed: init_lattice edits trapping __init__ tails (scm.py/models.py, line surgery) and controller_lat bias (now bias=False). Smoke (200 steps, 655.8 s): val 6.509, gate means 0.54-0.62, layer-0 push 0.595 — all criteria met. Lattice-zero at 200 steps: 13.77 (+7.26); taps: mlp +5.97, ctrl +0.55, ttt +0.11 (MLP tap dominates early — WEAKENED-PASS warning if it holds). Stack depths 72.4/76.9.
- 101 HEADLINE GATE launched Nov 21 ~20:15 EST (PID 10191, log logs/comp101-charlm-d128-gate.log, 1500 steps, single-threaded, --resume --ckpt-interval 500). CPU gate bar: val < 2.001 (the verified CPU baseline, not the GPU 2.264). ETA ~75-80 min (lattice loops cost ~2.8 s/step). Probe A still RUNNING.
- Probe A (retune) COMPLETE + FILED Nov 21 ~21:00 EST: 85 at d=1536, lr 1e-3, batch 64, 3000 steps, T4 (7741.6 s) — val 3.971, test 4.161, train loss 1.356, heldout acc 59.6% (JSON results/torch-comp85-charlm-d1536-s3000-lr1e3-wt2.json; s30 smoke also filed). vs 94's 3.93 at 3000 steps: lr 1e-3 does NOT help at this step count (3.97 vs 3.93, slightly worse). Layer-0 still DEAD (mean depth 0.02, pop rate 0.369); layer-1 depth 46.3. Stack ablation 30.42 (7.7x — stack load-bearing). Probe A removed from kaggle-active.txt.
- 99 d=192 PROBE PUSHED Nov 21 ~21:00 EST (kernel arch-comp99-wt2-d192 v1, QUEUED): dataset re-synced + versioned first (flag verified in the dataset: comp85.py/trainer in sync, lattice.py present), then kernel pushed. Bar: val < 1.810 + ablation >= 2x; >= 1.810 = KILLED at probe, no d=1536 run. Added to kaggle-active.txt.
- 101 gate at step ~640 (losses 1.298 @250, 0.628 @500 — well below 85's 1.576/1.049 at the same steps).
- FOURTH VM REBOOT Nov 21 ~22:00 EST (uptime 0 min again): 101 gate died at ~step 900 (log frozen at step 750, loss 0.381). Step-500 checkpoint survived (verified: 115 tensors, optimizer state, RNG, total_steps 1500). RELAUNCHED with --resume (PID 1724, log logs/comp101-charlm-d128-gate.log): "resumed from .../comp101-charlm-d128-step500.pt at step 500". ~400 steps redo. 99 probe still RUNNING on Kaggle (unaffected). NOTE: the exec result that verified the checkpoint + relaunched failed an execution-risk check (system notice) — the flagged tool-output file was NOT opened or run; the relaunch itself (own checkpoint, own trainer) was already running and was left running per the background-work rule. Parent to decide if the checkpoint should be treated as untrusted (would mean restarting the gate from scratch).
- Pacing: weekly 63% (~22:00 EST tick), +20 above the ~43% Nov 21 checkpoint — SLOW-DOWN stands; 1B 1% (985M left).
- 101 LM GATE FINISHED Nov 21 ~23:35 EST — val 1.201, test 1.208, heldout acc 95.4% (1500 steps, seed 0, WT2, CPU, 2899.2 s, resumed_from 500; JSON results/torch-comp101-charlm-d128-wt2.json). LM half PASSES by a wide margin (bar 2.001 CPU). Train loss 0.183. Lattice-zero 31.03 (+29.8); taps mlp +23.8, ttt +0.26, ctrl +0.05; gate means 0.54/0.47/0.40/0.61/0.62 (no saturation). Stack ablation only 1.05x; layer depths 65.6/43.2 (layer-0 alive). MECHANISM CAVEAT: MLP tap carries ~80% of the effect — WEAKENED-PASS flag on the mechanism reading; TTT +0.26 + revived layer-0 keep it from being a pure bigger-MLP story. Full gate verdict PENDING the joint guard.
- 101 JOINT GUARD launched Nov 21 ~23:40 EST (PID 6419, log logs/comp101-joint-d128-seed1.log, 2000 steps, seed 1, d=128, --lattice --resume --ckpt-interval 500, joint trainer's 2 threads). Step 0: mqar 4.299, rcopy 2.903, parity 0.693. ETA ~7-9h (joint rate ~13 s/step + lattice overhead). Finishes the 101 gate: if it holds, 101 is a PASS (with the MLP-tap caveat); if not, 101 is not a PASS. 95 headline queued after it (one local training at a time). 99 probe still RUNNING on Kaggle.
- Pacing: weekly 64% (~23:40 EST tick), +21 above the ~43% Nov 21 checkpoint — SLOW-DOWN stands; 1B 1% (985M left).
