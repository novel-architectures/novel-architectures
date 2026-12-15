# Candidate 267 — Vector-quantized bottleneck bounded conv LM

> Design Dec 15, 2026 ~04:50 EST during 258 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 259-266; driver dispatches.
> Evidence: every proof leg so far re-allocates continuous
> trunk capacity and lands +0.01..+0.06 (251-257). No leg
> has forced the residual stream through a DISCRETE
> bottleneck. Char LM has obvious discrete structure
> (words, markup tokens, repeated substrings); a codebook
> the trunk must commit to is a representation change,
> not another width/shape re-allocation.

## Hypothesis (one line)

Exact-214-form trunk with a vector-quantization bottleneck
after block 3 (hidden projected to code dim 64, nearest of
512 codes, straight-through gradient, commitment loss
beta=0.25, projected back and added as a branch) beats the
same trunk continuous at matched params by >0.1 val ppl at
proof scale, because committing mid-trunk features to a
learned discrete vocabulary denoises the stream the way
tokenization does, which continuous branches cannot.

## Why different / closed axes avoided
Not 217 product-key (that read a memory INTO the trunk;
this quantizes the stream itself, no retrieval), not 219
tables (codes are learned from hidden states, not hashed
n-grams), not 239 factorization (discrete assignment, no
low-rank product to collapse), not 253/257 preservation
(this destroys information on purpose). Codebook 512x64 +
in/out projections, trunk width trimmed to match (c)
total; record exact per arm. EMA codebook update or
gradient update — pick one in pre-leg, record it; dead-code
revival if usage collapses (recorded, not tuned mid-leg).

## Expected proof-scale behaviour (not just screen gap)
Proof-scale screen per PROTOCOL-V3.md (v2 = negative
filter only; driver may send straight to proof as new
family). Judge only at proof budget. PASS = gap (c)-(b)
> 0.1 AND (d) shuffled-code does not tie (b) (>0.02
worse). Diagnostics make a kill interpretable: code usage
perplexity / dead-code fraction, commitment loss,
quantization error RMS vs stream RMS, branch ratio. If
usage perplexity < ~20 (codebook collapse) the mechanism
didn't engage — say so even if numbers pass; if usage is
broad and (d) ties, discreteness itself is worthless here.

## Arms
- (b) VQ bottleneck primary, width matched params.
- (c) DECISIVE continuous exact-214-form, width matched
  to (b) total params (in/out projections replaced by
  width, no bottleneck).
- (d) shuffled-code: (b) shape/init/params, codebook rows
  permuted by a fixed random permutation after assignment
  lookup (same quantization error distribution, wrong code
  identity) — isolates code identity from bottleneck
  regularization.
Leak: quantization is per-position, causal conv padding;
future-swap 0.0; leaky control (quantize pooled full-seq
hidden) must FAIL. Probe: codebook/projection grad
nonzero (straight-through path asserted), trunk branch
grad nonzero, RF lag6/lag7, init branch small so init fwd
near (c), recorded.
Protocol: proof-scale leg d256-class batch32 1500 lr
probe first, timing guard before probes (256 lesson),
PASS as above. Kill: proof gap <=0.1 or d-tie = KILLED,
no rescue.
Stability: bounded cand trunk, pre-LN, clip 1.0,
commitment loss bounded, fail-fast; lr probe past risk
point (Dec 11 rule). Watch codebook collapse in probe
diagnostics before headline.
