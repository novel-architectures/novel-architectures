# Candidate 301 — State self-deliberation delta (latent thinking space, Dec 17, 2026)

Research: research/latent-thinking-space-2026-12-17.md.
Thomas ask: always-on internal thinking space, no tokens, no prompting.

## Core mechanism (plain words)
The memory thinks between chunks. At each chunk boundary (every 16
tokens), K=4 deliberation iterations per head/layer: thought query
q* (first iteration: learned per-head seed query; later: W_q applied
to previous read) reads the state r = S^T q*; a small MLP transforms
r into a conclusion v*; (q*, v*) is delta-written back into S with
small capped beta (≤0.1, learned per head). No token emitted, no
sequence position consumed, no prompt. Thoughts persist in S and
every future read can retrieve them — unlike Coconut (124, killed:
thought evaporates, collapsed) or pause tokens (127, killed:
ignored). Distinct from 296 spectral consolidation (passive shrink
by spectrum) and 297 two-hop read (read-only, per-token): 301 is
iterative read→think→write-back inside the state itself.

## Novelty, honestly
Latent reasoning (Coconut arXiv:2412.06769, CODI arXiv:2502.21074,
Huginn arXiv:2502.05171, pause arXiv:2310.02226) is published;
iterative self-deliberation writes inside a delta-rule associative
state, always-on under pure LM loss, has no owner found in our
search. Claim tested is narrow: this mechanism at pure-263 shape vs
plain FLA 3.5083. Win = clean new-axis result, prior-art audit
before any paper claim.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32 chunk16, 3000 steps, 2 seeds:
- (b) deliberate: as above; MLP output projection zero-init (init ==
  plain exact), v* norm-clipped to running mean value norm, beta cap
  0.1. State-norm diagnostic logged per boundary.
- (c) plain: decisive plain 263 FLA bf16, must replicate ~3.5083.
- (d) shuffledthought control: identical iterations/MLP/writes/beta,
  read content r batch-rolled (different sequence) before transform
  and write — same self-write load on S, deliberation content
  destroyed. Isolates thinking content from extra writes/compute.
PASS (plain-deliberate) > 0.05 AND (shuffledthought-deliberate) > 0.02.
Per-arm lr probes 600 exact schedule (1.25e-3/2.5e-3/5e-3);
timing abort > 0.29 s/step (projected ~0.12-0.16, chunk-boundary
only); leak gate 0.0 (boundary state uses past chunks only);
equiv gate zero-init == plain <1e-5; grad gates MLP/beta nonzero.
Step-1500 early-kill T=0.00. Param-match MLP in all arms (dead in
plain, recorded). Divergence/state blow-up = kill, no rescue/sweep.

## Stability risks
Self-reinforcing write-what-you-read amplification (beta cap +
norm clip + zero-init mitigate); thought writes erasing real
associations (286/293 lesson — control matches write count so
verdict is clean); collapse to fixed point (log cos between
iteration reads; diagnostic only, val+control decide).

## Status
DESIGNED Dec 17, 2026. Recommended first of latent trio (299/300/301)
after 297. Driver owns queue insertion; do not edit STATE/QUEUE here.
