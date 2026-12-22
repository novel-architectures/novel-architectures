# Candidate 315 — Transition-write delta (lag-1 key pairing)

Dec 19, 2026. Queued behind 314. 307/285/288 parked.

## Novelty, honest up front
DeltaNet core published; successor representations / predictive
associative memory published (Dayan line). Ours: matched-budget test of
changing the delta write pairing itself — state stores previous-context
-> current-value transitions instead of same-token context -> value
associations — on the pure 263 trunk. No aux loss (254/298/303 aux
objectives died; LM loss untouched, only what memory writes changes).
Not 306 self-keying (key source unchanged, only time pairing), not 299
latent writes. Prior-art audit required pre-paper.

## Mechanism / hypothesis
Plain 263 shape exactly (d255, 6blk, H4, dk32, dv64, FLA bf16, params
1,876,641, init bit-identical). One change per block: key tensor fed
to delta scan rolled by one, k'[t]=k[t-1], k'[0]=0 (no write t=0).
q/v/beta/alpha/gate/Wo unchanged; beta_t stays with v_t. Associations
become (context t-1) -> (value t): learned transition model in value
space. Block 1 plain memory is char->value recall; transition-write
block-1 is a bigram transition table in value space, and char-LM
entropy is dominated by local transition structure. Different memory
rule, not a gate/width add-on.

## Arms (seq256 batch32, 3000 steps, 2 seeds/arm, lr probes {1.25,2.5,5}e-3)
- (a) plain d255 6blk FLA vs 3.5083 decisive.
- (b) trans1: lag-1 key pairing, all blocks/heads.
- (c) lag8 control: k'[t]=k[t-8], identical params/init/compute;
  stale pairing isolates lag-1 predictive pairing.
- (d) halftrans diagnostic: heads 0-1 lag-1, heads 2-3 lag-0.
State/FLOPs/params identical. No early-kill@1500; divergence fallback.

## PASS pre-registered
trans1 val <=3.4583 AND >0.02 over lag8. KILL otherwise. No lag sweep.
Engagement: end mean cos(q_t,k_{t-1})-cos(q_t,k_{t-8}) > +0.05 in
>=4/6 blocks, else a val win is unlocated, not a mechanism pass.

## Gates / stability
VERIFY_ONLY: leak 0.0 all arms; leaky lag-1 (k'[t]=k[t+1]) must FAIL
(make-or-break); shifted-FLA vs naive recurrent equiv <1e-5/out_rel
<0.02; init identical; params asserted; Wk grad >0; dead holders
exact; RF lag7/100>0; timing <=14400s/$2.5. Lowest-risk in batch: k
distribution identical to plain, no new params/feedback. Clip 1.0,
non-finite skip + >2% fail-fast.

## Verdict
(pending — queued behind 314)
