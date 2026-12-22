# Code probe — H-Net vs comp101 on Python code (char-LM)

Thomas's question, Dec 1 2026: if we trained our best architecture purely
on coding tasks, how good could we make it? This is the first real number
instead of a guess.

## Corpus

Python 3.12 stdlib `.py` files, file-level 90/5/5 train/valid/test split —
no file in more than one split, so no train/val leakage. Details and build
recipe: `data/code-py/README.md`.
- train 9,095,534 chars (463 files), valid 721,808 (28), test 411,323 (23)
- union vocab 224 chars (vs WT2's 1153)
- Registered as `--lm-data code` in `train.py` (+ both trainers).

## Recipe (identical to the WikiText baseline, for comparability)

- H-Net: `train_hnet_charlm.py --d 128 --steps 1500 --batch 32 --lr 5e-3
  --seq-len 256 --warmup-steps 100 --lm-data code --device cpu`
- Control: `train_comp85_charlm.py --d 176 --steps 1500 --batch 32
  --lr 5e-3 --seq-len 256 --warmup-steps 100 --lm-data code
  --lattice --causal-ttt --lattice-headread-perblock --device cpu`
- d=176 is the WT2 param-matched control for H-Net d=128. Note: on the
  code vocab (224 vs 1153) the embedding/LM head shrinks for both, and
  H-Net lands ~7% larger (1.81M vs 1.69M params) because its encoder/
  decoder blocks don't shrink with vocab. Small caveat, noted not hidden.
- Both run on the AWS CPU instance (i-0511f2c065378d532), 4 threads each,
  alongside the 118 and 84 headlines. No Kaggle, no new spend.

## Smoke (30 steps, both passed)

- H-Net: val 12.69, 3.69 s/step, router engaged (mean chunk 5.34,
  compression 0.286, boundary rate 0.466).
- comp101: val 11.36, 4.62 s/step. (Step 30 is far too early to judge —
  comp101 ahead at 30 steps means nothing yet.)

## Results (1500 steps)

- H-Net d=128: val (pending), test (pending)
- comp101 d=176: val (pending), test (pending)

WikiText-2 reference at the same recipe (d=128/1500, seq 256, batch 32,
lr 5e-3): H-Net val 3.7133, comp101 d=176 val 3.8478.

## Verdict

(pending — fill in when both 1500-step runs land)
