# Candidate 318 — Ternwide LAL recipe: compensated head-LR + WSD (318-LAL)

Dec 19, 2026. Queued behind 317 (KILLED). 307/285/288 parked.
Next candidate after 318 is 319.

## Novelty, honest up front
Nothing here is ours as a mechanism. Ternary/STE is BitNet b1.58 line;
WSD schedule is published; the compensated output-head LR cut is
"Linger and Lose" (arXiv:2609.32902, verified at primary source by
Cosmo Dec 19: ternary knowledge collapse is LR-dwell instability,
WSD + 10% cooldown raises capacity, cutting output-head LR prevents
collapse — and the cut must be compensated, head LR /10 WITH wd x10
so eta*lambda stays fixed; an uncompensated cut also cuts decay and
fails). Scrap ranked 318-LAL #1 ahead of 318a (8k ternwide) in
q29-318-design; direction check Dec 19 kept that order. Ours is only
the test: does the published recipe move OUR byte-matched wide
ternary delta (314 PASS 3.3976 vs plain 3.5083, gap +0.1107,
storage-matched only — compute 2.6x, state 2.25x, latent fp) at
identical shape, bytes, and steps? Synthetic-biography caveat from
the LAL paper carries: their evidence is not char-LM at proof scale.

## Headline question (one)
At ternwide's exact 314 shape/bytes/3000 steps, does WSD + compensated
head-LR/10 (wd x10) beat (i) the exact 314 recipe and (ii) WSD alone?
(ii) is the mechanism isolation: if WSD alone matches it, head-LR is
dead weight and only the schedule is adoptable.

## Arms (seq256 batch32, 3000 steps, 2 seeds/arm, lr probes per arm)
All tern arms: d576 H9 6blk STE ternary Wq/Wk/Wv/Wgate/Wo per-row
absmean, params 8,697,240, stored 3,487,536B, init identical per seed
across tern arms (same shape/seed, asserted). Head = tied embedding
(emb.weight is both input embedding and output head; cutting its LR
slows both — declared, untying would break the byte match).
- (a) plain: d255 H4 6blk bf16, params 1,876,641, stored 3,753,282B,
  cosine (warmup 100, cosine to 10% peak), wd 0.01. Reference vs
  3.5083; replication drift reported.
- (b) ternbase: exact 314 recipe — cosine to 10% peak, head LR = base
  LR, wd 0.01 everywhere (except dead gamma holders wd 0).
  Replication target 3.3976, conditional on probe-chosen LR (314
  chose 1.25e-3; if probes pick otherwise, drift is declared, bands
  still vs in-leg ternbase).
- (c) ternwsd: WSD only — warmup 100, stable peak to step 2700,
  linear cooldown to 0 over last 300 steps (10%). Head LR = base.
- (d) ternlal: WSD as (c) + head group LR = base/10, head wd = 0.1
  (x10), so head eta*lambda = base eta*lambda exactly (asserted).
  Trunk wd 0.01, trunk LR = base.
LR probes: {1.25, 2.5, 5}e-3 per arm, 600 steps, schedule shape
compressed to 600 (warmup 100, WSD cooldown last 60, cosine to 10%)
so WSD arms are probed with their cooldown included — probing WSD
truncated at 600/3000 would never see the cooldown and bias LR
choice against it. Headline LR = probe-best per arm (run standard;
controls get their best LR too, which makes PASS harder, not easier).
Divergence fallback to next ranked LR, stubs written (310 lesson).
NO early-kill anywhere: mandatory OFF under WSD (cooldown gains land
at the end; a step-1500 gate would false-kill exactly the arms being
tested). Mid-val at 1500 recorded only.
Eval: 10 fixed batches as 314 (mega-2's 64-batch adoption NOT taken
here — it would break comparability with 3.5083/3.3976; that is a
319 recipe-leg decision, not a silent swap).

## PASS pre-registered (bands honored as written)
- PASS (LAL mechanism): ternlal mean val < ternbase - 0.02 AND
  ternlal < ternwsd - 0.02. (0.02 > 314 ternwide seed spread 0.0117;
  2 seeds/arm = close-call rule, no third seed owed.)
- WSD-ONLY (partial, not a LAL pass): ternlal < ternbase - 0.02 but
  ternlal >= ternwsd - 0.02 → adopt WSD, head-LR cut dead at this
  scale, no head-LR sweep.
- KILL: ternlal >= ternbase - 0.02 → recipe does not move ternwide at
  proof scale; no cooldown-fraction / head-LR-multiplier sweep.
Absolute val vs 3.4583 reported for context (314 already cleared it);
it is not the band. Engagement diagnostics reported, not banded:
emb_rms per arm (expect ternlal head norm smaller/stable), latent
RMS per block, clip fraction, skipped steps.

## Fold-ins (audits, not arms — adding shapes would confound the recipe isolation)
- TernMLP-6 byte audit (mega-2 mandatory pre-launch, 314 counter):
  d320 H5 6blk, ternary mixer 409,600/block + ternary SwiGLU h320
  307,200/block, emb bf16 counted = 1,895,280B stored, params
  4,697,400. That is ~50% of plain bytes (3,753,282B) — the mega-2
  hero shape does NOT fill the byte budget (lane accounting error).
  Verdict: TernMLP-6 must be resized up (~2x bytes to spend) before
  any launch; it is not launched as specced. ReLU2 variant (BitNet
  b1.58 2B4T arXiv:2504.12285, ReLU2 replaces SwiGLU in ternary FFN;
  Scrap packaging for 318c) at matched mixer params: FFN h480
  2-matrix = 1,893,360B, same underfill. Both go to 319+ design with
  the audit numbers; 317's lesson (mixer form only +0.015 over GELU)
  also argues against spending this leg on a mixer-form arm.
- 318a (8k ternwide) stays behind this leg per Scrap ranking.

## Gates / stability (before headline, VERIFY_ONLY in-kernel)
Leak future-swap 0.0 all arms + leaky ternlal reversed-scan must
FAIL; FLA equiv out_rel < 0.02; byte asserts exact (plain 3753282,
tern arms 3487536) + tern <= plain; ternary values exactly {-s,0,+s};
init identical across tern arms per seed; STE latent grad > 0 all
matrices, dead holders exact; schedule multipliers asserted at steps
0/100/2700/2850/3000 for cosine and WSD; head-group LR ratio exactly
0.1 and eta*lambda equality asserted for ternlal; plain eval-smoke
vs 1186.0202; RF lag7/100 > 0; timing guard projected total
<= 12,600s (3.5h Kaggle budget incl. probes/headline/verify).
Stability: WSD holds peak LR to step 2700 (longer at peak than
cosine — the known risk, and the LAL claim is precisely that head-LR
cut makes dwell safe); grad clip 1.0, non-finite skip + >2%
fail-fast, lr cap 5e-3 in probes, divergence fallback per arm.
Compute: Kaggle Thomas (charlesblob) — quota live-verified Dec 19
~15:50 EST 29.28h GPU remaining of 30, refresh Dec 26; projected
~2.3h fits session + quota with margin. AWS not used (free first).
