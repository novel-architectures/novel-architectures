# 358 SAME-INIT SOUP (eval-only: average ghost384 + entdeep384, same seed/init)
DESIGNED Dec 22, 2026 (pipeline lane, queue depth). NOT launched.
Design-queued behind the direction check after 357. Eval-only filler
for any slot (PC preferred, minutes not hours); never displaces a
training leg. Free only, AWS untouched ($150.4/$200).

Why this is not 334 again: 334 BREEDING souped INDEPENDENTLY-seeded
checkpoints and died catastrophically (soup 42.63 vs parents ~3.33 —
permuted basins). 358 soups the two 345 arms of the SAME seed:
ghost384 and entdeep384 started from identical init, saw identical
batches, and differ only in loss (soft+hard vs hard). Same-init
fine-tunes are exactly the regime where model souping is published
to work. Checkpoints already on disk, no training:
results/ckpt-345-ghost384-seed{0,1}.json +
results/ckpt-345-entdeep384-seed{0,1}.json (stored-model form).

Method fixed BEFORE eval: decode each parent's ternary codes x fp16
row scales to stored weights, soup = 0.5*ghost + 0.5*entdeep
elementwise (nonquant + bf16 embedding averaged likewise), then
re-quantize ternary per row with the standard quantizer and
re-code. Diagnostics alpha 0.25 / 0.75 (ghost weight) evaluated and
RECORDED ONLY — picking the best alpha after seeing numbers is a
sweep rescue and is forbidden; the verdict is alpha=0.5 alone.
If 355 passes and saves ghostmuon+ghost checkpoints, the same-init
pair becomes ghostmuon384+ghost384 (locked in launch note before
eval, same alpha/bands); 345 pair then recorded as diagnostic.

Gates before any soup number counts:
- RECONSTRUCTION: both parents re-evaluated from checkpoint must
  reproduce recorded tail64 within 0.001 (334 precedent), same eval
  batches/manifest as 345. Fail = leg void, fix loader, no verdict.
- Leak future-swap <1e-5 on soup; packed decoded-from-stream match;
  coder round-trip; soup coded saving >=8% and actual coded bytes
  disclosed vs cap 3,442,470B (soup must ship at champion bytes).

Bands locked BEFORE eval, never move (gap = ghost parent - soup,
2-seed mean, tail64):
- PASS gap > +0.0235 AND gates: soup crowns, zero training cost.
- POSITIVE-SUB-BAND +0.01 < gap <= +0.0235: recorded, no crown, no
  alpha rescue; direction check decides if soup-of-snapshots is next.
- KILL gap <= +0.01 (incl. soup between parents, the expected case):
  same-init soup closed at this scale, no fine-tune-the-soup rescue
  under this candidate number.

Predicted: soup lands between parents (~3.29-3.32), gap ~-0.02,
P(PASS) ~10%, but cost is ~minutes of eval vs ~1h training legs, so
expected value per slot-hour is competitive and it answers whether
the ghost basin and hard-target basin are linearly connected — real
information for the vessel (merge distilled + hard models for free).
Novelty honest: model soups published; ours is same-init soup across
loss functions on the exact entropy-coded ternary champion, priced
at identical stored bytes after requantization.
Champion ghost384 3.2801 stands until a PASS replaces it.
