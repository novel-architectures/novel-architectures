# Candidate 235 — Kernel-width (k3) bounded conv LM

> Design batch 234–235, Dec 14, 2026, during 231 screen.
> Design only — nothing launched. 232/233/234 ahead.
> Evidence: every 214-family trunk (214/219/226/230)
> uses k2 dil1 taps (t-1,t), RF lag6 over 6 blocks.
> RF axes located real but weak-trunk (215 multiscale,
> 221 adaptive dil8, 220 dynamic kernels); plain tap
> count at matched params on the strong bounded trunk
> has never been varied. 235 trades channel width for
> a third tap (t-2,t-1,t), RF lag12.

## Hypothesis (one line)

A 6L bounded gated k3 trunk narrowed to matched
params beats the k2 214 trunk widened to the same
params by >0.2 at seq256, because direct t-2 access
per block (RF lag12 vs lag6) buys more than the
channel width it costs.

## Why this is different

- Not 215 grouped multiscale (dilated groups, no
  dense k3) or 221 dual-branch dil8 (two k2 branches
  gated): single dense k3 conv, no dilation, no
  branching, bounded gate verbatim.
- Not 218 depth (9L d140 k2, killed): depth fixed 6L,
  tap count is the variable, width pays for it.
- Not 220 dynamic kernels: static kernel, extra tap
  is real params, not a mixture coefficient.

## Architecture sketch

Params near (e) 875,120, exact asserted ±20%, recorded
at impl: 6L bounded gated k3 dil1 trunk d~140
(conv d->2d kernel 3, taps t-2..t, pre-LN, cand=tanh(v),
gate=sigmoid(g) bias +1, residual x+gate*cand), no pos
emb, tied head. Trunk params Vd+36d^2+26d; d140 =
870,660 (record exact at impl, b <= c preferred).
Screen lr 5e-3, warmup 10, batch 8. Proof d=256.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) k3 primary d~140.
- (c) k2 widened DECISIVE: 214 shape d168, 875,448
  (expect 5.9895/6.5991 replication); DECISIVE
  (c)-(b) > 0.2 seq256 isolates tap count vs width.
- (d) k3 tap-shuffled: t-2 tap weights permuted across
  output channels in forward, identical params/init;
  (d) tying (b) means third-tap capacity, not aligned
  t-2 identity, is the lever (219 capacity lesson).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: per-tap weight norm share (t-2 vs t-1/t),
gate stats, cand saturation, buckets. t-2 tap norm
collapsing to ~0 recorded, not tuned.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (k2 width allocation stands, tap axis
closed). Leak gate: causal padding (2,0) asserted,
future-swap diff 0.0 b/c/d both seq, future-tap leaky
(taps t-1..t+1) must FAIL. Grad probe: gate+value grad
nonzero every block incl. t-2 tap slice, RF lag12 live
/ lag13 exactly 0 (perturbation diff, 228 lesson).
Proof only on PASS/near-miss, lr probe first, second
seed if within ~0.15, queued behind earlier proofs.

## Pre-train stability review (Dec 11 rule)

No state; risk is narrower trunk (d140 vs d168)
under-training like 218's d140 — that is the priced-in
trade the decisive arm measures, not a bug. Tap norm
share + first-batch finite assert logged, pre-norm +
residual + clip 1.0, fail-fast. Screen lr standing;
proof/16k lr probes as standing.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, width beats taps;
  k2 allocation stands.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
