# 434 MACRO-MUTATION STAGE1 (Sovereign Selection, whole-body children)
ASSIGNED Dec 26, 2026 ~21:18 EST at Thomas's direction: macro
pushed up on PC after 417, ahead of microvariants (431/432/433
stay on Kaggle queues). Design:
candidates/DESIGN-macro-mutation-sovereign-selection.md, engine
scripts/hyper_evolution/macro.py + test_macro.py ALL PASS.
Runner: kaggle/kernel-434-pc/run_434.py (clone of 417 ghost
lineage: BatchStream/coder/manifest; per-species builder).
Champion dynastyghost384 2.9416 (419) unchanged by this leg
either way; promote earns confirmation, never a crown. Next
candidate after this one is 435.

## Plain verdict / prediction
8 macro-mutant children, one per operator family, each a
whole-body change with a written hypothesis, vs champion-shape
control ghost384 at 3000 steps, one shared teach512, identical
batches. Predicted best gap +0.01, P(PROMOTE) ~15-20%
(mechanism base rate 0-for-many; priors per operator in
macro.py). Prices whether ANY massive purposeful change beats
the champion body fast, ~1.3 GPU-h PC. Novelty honest: organs
are published families (KDA gated delta, Engram n-gram,
episodic/program cache from 408, looped depth, ternary
embedding 326); ours is the macro-mutation grammar + viability
ledger + equal-byte/state/MAC screen composition.

## Arms (all batch32 seq256, 3000 steps, KD 0.5CE+0.5KL
shared teach512 discarded, identical BatchStream seeds
1000..3999, lr probe {0.625,1.25,2.5}e-3 x400 per species AND
control locked pre-headline, ship-raw val64 primary, tail64
secondary, seed0)
- Control ghost384: d384 H6 dk32 dv64 10blk ternary SwiGLU
  h528, est coded 3,443,486B, state 122,880, MAC ratio 1.000.
- gateddelta384 (swap_gated_delta_10, prior .18): per-channel
  KDA-style alpha all 10 blocks, Walpha ternary-coded and
  byte-charged, h476, est 3,430,273B, state 122,880, MAC 1.009.
  Ablation: alpha collapsed to head mean at eval.
- episodic384 (graft_episodic_cache, .25): 9 blocks + episodic
  slot organ after block5 (64 slots x128, chunk-delayed causal
  write, zero-gate ramp 0-1000), h620, est 3,438,532B, state
  118,784 incl slots, MAC 0.997. 9 blocks (not 10) so total
  state incl slots stays under cap, disclosed.
- program384 (graft_program_cache, .20): 512 stored ternary
  programs, hidden top1 router straight-through after block5,
  zero-gated, h488, est 3,433,104B, state 122,880, MAC 0.979.
- embreclaim384 (embedding_reclaim, .20): ternary embedding/
  head, mlp reinvested to h852, est 3,400,420B, MAC 1.299
  (MAC cap binds, 43,066B under cap disclosed).
- loop384 (loop_depth_2x, .15): 5 unique blocks looped 2x,
  h852, est 2,541,471B, state 122,880 (both passes), MAC
  1.299 (MAC cap binds hard, 902,015B byte-underfill disclosed;
  filling bytes would bust MAC 2.05x per macro.py solver).
  Ablation: single loop pass at eval.
- ngram384 (graft_ngram_lookup, .15): bigram+trigram hash
  tables 2x6144x64 ternary, input-level zero-gated graft,
  h440, est 3,431,546B, state 122,880, MAC 0.923.
- width512 (width_depth_inversion, .12): d512 H8 6blk h460,
  est 3,434,047B, state 98,304, MAC 0.896. (288x16 inversion
  stillborn: state 131,072 > cap; 512x6 is the viable one.)
- sleep384 (sleep_consolidation_birth, .15): champion body
  h524 + sleep phase every 500 steps (replay 20 hardest cached
  batches + EMA slow-weight merge, strength ramped), 120 extra
  replay steps compute-unmatched disclosed, est 3,434,196B,
  state 122,880, MAC 1.036 charged. No post-hoc ablation
  (learning rule); engagement via sleep log.
Sliding-attn child excluded per design: stillborn under
122,880-float state cap unless Thomas relaxes vessel rule.
Children solved to est cap-4096 (mlp_h mult4 shock absorber)
so ACTUAL coded <=3,443,486 is assertable post-hoc; ~5-13kB
underfill on byte-bound arms disclosed in ledger. No species
stubbed: all 8 implemented as real variants above.

## Bands (pre-registered, do not move)
Gap = control raw val64 - child raw val64, per child.
- PROMOTE: best gap > +0.0235 AND second-best gap > 0 AND
  gates pass (leak 0, packed roundtrip, actual coded <= cap,
  saving >=8%, best child engagement pass). Earns ONLY 12k
  fresh-seed + valH confirmation as new candidate, macro
  island at 15% cap inside 418 system.
- KILL: all gaps <= +0.01. Macro lane closed; species archive
  kept; no operator/ramp/lr rescue variants under this number.
- Otherwise KILLED-BY-BAND. No rescue.
- ENGAGEMENT-FAIL recorded alongside if any organ child
  ablation delta <0.01, gate never ramps, or byte/state
  assert fails post-hoc.

## Checkpoint / resume
Teacher latent checkpoint + per-arm resume checkpoint every
500 headline steps (model/opt/sched/tail/losses/sleep state)
+ completed-arm and probe JSON skip: a gaming pause resumes
the leg instead of restarting it. Breeding checkpoint (coded
JSON + latent bf16 pt) saved per organism. 416/417 untouched:
434 only reads/writes out434 + its own queue slot.

## Cost / queue
40,800 steps (teacher 3000 + probes 9x1200 + headlines
9x3000 + sleep replay 120) + packed/eval per arm, ~1.3 GPU-h
PC sequential, $0. Queued PC behind 417 (416 running > 417 >
434), ahead of microvariants per Thomas. VERIFY_ONLY asserts
viability ledger vs actual param classification, scan
equivalence (scalar + gated-channel vs naive), zero-gate
identity, leak/grad/eval smoke per species before any leg.

## Verdict Dec 27, 2026 ~03:59 EST — KILLED-BY-BAND (instant hook, PC)
Stage1 3000 steps/arm, 4662.6s, $0. ghost384 control val 3.2520 (tail64 3.2601).
Ranked gaps vs control: embreclaim384 +0.01135 (val 3.2407, tail64 3.2504, MAC ratio 1.2993),
ngram384 -0.00522, sleep384 -0.01053, program384 -0.01094, episodic384 -0.01568,
width512 -0.03004, loop384 -0.07113. gateddelta384 diverged-or-missing (engagement fail,
gate False, no mean); program384 ablation_delta 0.00065 engagement fail. Leak 0.0 all
finished arms. PROMOTE needed best >+0.0235 AND second >0; best +0.01135 is under half the
band and second is negative, so KILLED-BY-BAND per pre-set spec. Kill closes macro lane;
species archive kept; no operator/ramp/lr rescue. Champion 419 dynastyghost384 2.9416 stands.
Watchdog collected summary and launched 417 (verified live: teach512 heartbeat step 547/12000
~04:00 EST, GPU 99%, gaming false), ETA ~04:54 EST, queue [438, 439] behind it.
