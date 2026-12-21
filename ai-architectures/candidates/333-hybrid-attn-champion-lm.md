# Candidate 333 — HYBRID: gated sliding-window attention blocks inside the champion trunk

Designed Dec 21, 2026 ~09:25 EST by driver after 332 PHASE stage2 KILLED
(gap -0.0049). Third straight sub-band kill on the champion trunk
(330 DOUBLE RAID +0.0108, 331 MHC +0.0074, 332 PHASE -0.0049): allocation
is the chassis, easy money running out. 333 is NOT another allocation
tweak; it changes the mixing mechanism in 3 of 10 blocks.

## Mechanism

hybrid384: d384 H6 dk32 dv64 10blk ternary SwiGLU h527, bf16 tied
embedding, arithmetic-coded ternary codes — identical matrix shapes to
champion entdeep384 (h528 -> h527 only for coded-byte headroom, est coded
3,441,167B vs champion actual coded cap 3,442,470B). Blocks 2, 5, 8
(0-indexed) replace the gated delta-rule scan with gated causal
sliding-window attention: window 64, RoPE on q/k (dk32, base 10000),
softmax scores q.k/sqrt(32) in fp32, same Wq/Wk/Wv/Wgate/Wo ternary
matrices, same output gate. Other 7 blocks are the champion delta scan
unchanged. Wbeta/Walpha in attention blocks are dead shape-holders
(counted in bytes, grad asserted absent). Params 12,474,480.
MACs/tok 12,485,760 (+0.5% vs champion, disclosed). State floats 196,608
(7 delta states 86,016 + 3 window KV caches 110,592; window-bounded, not
seq-bounded) vs champion 122,880 — storage-matched claim only, same as
champion's own claim class.

## Why it could beat the champion (falsifiable)

Delta state is a lossy compressed memory; exact local recall is the thing
it cannot do. Evidence inside the run: 279 shortconv helped a little
(local exact mixing is missing), 287 phase (age encoding) was the only
positive add-on vs plain, and every pure-dynamics tweak on the champion
trunk (330/331/332) landed sub-band. Hybrid delta+attention is also the
published winning shape at larger scale (novelty stated up front: the
hybrid idea is published; ours is the ternary arithmetic-coded
storage-matched instantiation + matched-budget comparison). Prediction:
2-seed tail64 gap vs entdeep384 +0.03 (range +0.01..+0.06). Falsified if
gap <= 0.02 at stage2; no window/block-count rescue sweep either way.

## Breeding-checkpoint saving (mandatory this leg, Thomas Dec 21)

Audit Dec 21: breeding was never queued and no champion checkpoints exist
locally (kernels only hash codes). This leg saves, for BOTH arms
(hybrid384 candidate AND entdeep384 champion) at BOTH stages (seed0
stage1, seed1 stage2):
1. `ckpt-333-<arm>-seed<n>.json` in kernel output root: exact stored
   model — per-matrix arithmetic-coded ternary code streams (freq header
   included in doc) + fp16 row scales + fp16 nonquant params + bf16
   embedding, with packed_codes_sha256 verified in-kernel against the
   packed-eval hash and every stream decode-checked. ~4.6MB. Self-loop
   pulls every output *.json into results/, so this lands locally with no
   extra step.
2. `ckpt-333-<arm>-seed<n>-latent-bf16.pt`: full tail-averaged latent
   state_dict bf16 (~25MB) as kernel output file. Self-loop does NOT
   pull .pt; collect by hand at verdict time:
   `KAGGLE_API_TOKEN=$(cat ~/.kaggle-andrew/access_token) venv/bin/kaggle kernels output andyrew09/arch-333-hybrid-stage<1|2>-s3000 -p kaggle/kernel-333-stage<1|2>/output --file-pattern '.*\.pt$'`
   (never print the token).
Shapes are identical across arms except MLP h527 vs h528, so champion
seed0 x seed1 and candidate seed0 x seed1 are compatible breeding
parents; cross-arm breeding is shape-compatible everywhere except the
three MLP matrices. Queued follow-up once two compatible checkpoints
exist locally: breeding audit runs free before more allocation tweaks
(bands: child within 0.05 of worse parent viable, >0.25 worse
stillborn). Not run now — no parents yet.

## Protocol (LEG-STRUCTURE staged, bands pre-registered)

Stage1: probes {1.25, 2.5}e-3 x400 + extensions for hybrid384;
hybrid384 + entdeep384 champion seed0, 3000 steps WSD wd0.01, champion
lr1.25e-3 inherited, tail64 primary. Promote if gap0 > -0.02 AND leak +
packed (decoded from coded stream, round-trip exact) AND coded saving
>= 8% AND actual coded <= 3,442,470B AND <= in-leg champion actual. No
PASS before stage2.
Stage2: hybrid384/entdeep384 seed1 lr inherited (probe winner / champion
recipe, no re-probe) + plain both seeds lr2.5e-3 cosine, stage1 seed0
embedded exact. Final PASS: 2-seed tail64 gap vs entdeep384 > 0.02 AND
hybrid384 <= 3.3069 AND gap vs plain > 0.05 AND leak + packed (decoded
from coded stream) + coded gates both seeds. Separation > 0.0235 locked
control band; (0.02, 0.0235] PASS-by-band not separated, third seed owed
before separation claim. Close call gets second seed (staged design
satisfies it). No rescue sweep.
Fair testing: lr probe before proof, stability review — attention scores
fp32 softmax (no state blow-up path; window mask causal, leak gate
asserted in-kernel), grad clip 1.0, scaler-skip fail-fast >2%, timing
guard abort >7200s projected (42000s Kaggle limit).
