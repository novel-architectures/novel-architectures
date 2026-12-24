# DESIGN (unnumbered, driver assigns) — SIZE HUNT Dec 24 2026
Thomas order Dec 24 ~05:03 EST: by 10 AM find potentially
world-shattering model size improvement, full autonomy, training
385 focus, swarm cancelled. Sources: external scouting
(logs/size-hunt-external-2026-12-24.md), vessel trip 100 ideas
51 forbidden (logs/size-hunt-vessel-2026-12-24.md, appended
vessel-trips.md). Ledger audit child died in VM restart; ledger
below recomputed from DESIGN-neutrino2-steal-designs.md exact
champion reference. Nothing launched from this file; driver
numbers/queues behind 385 > 387 > 383.

## Plain verdict
No free 10x at LM quality exists in 2024-2026 literature.
Information bound is real: 3.44MB = 27.5Mbit is the capacity.
Seed/fractal/hypernetwork/PRANC wins are tiny classification;
authors concede the bound. Honest frontier: ~1.2-1.5x near-
guaranteed, ~2x measured at 7B (BTC-LLM codebook PTQ), 2-3x
looping paid in compute (Ouro; but 353 looped killed here
-0.015, deprioritized). World-shattering path = STACK the two
convergent finds both lanes independently ranked top:
codebook weights + embedding coding, reinvested into width/
depth, then prove it with a half-byte parity arm. If parity
lands, same mind at half the bytes = 2x size, and 0.5bpw
codebook next = 3-4x frontier. That is the claim to test,
not a claim made.

## Ledger (champion xlongghost384, cap 3,442,470B)
- Ternary trunk symbols 11,980,800 @ measured 1.5841 bits
  = ~2,372,348B (68.9%). Zero symbol = 31.7% of codes.
- bf16 tied embedding vocab1153xd384 = 885,504B (25.7%).
  CORRECTION: external lane said embedding <1% (BPE-scale
  intuition); at char scale it is a quarter of the model.
- Scales/norms/gates residual ~184,618B (5.4%).
- Binary 1bit trunk = 1,497,600B, saves ~874,748B.
- Codebook 0.85bpw trunk = ~1,272,960B.
- Ternary-coded embedding = ~87,670B, saves ~797,834B
  (326 tern-emb reinvested was real-but-sub-band +0.0177,
  embedding cost alone only ~0.0085: cheapest byte pile).
- Int8 embedding saves 442,752B, safer arm.

## Candidate A (primary): CODEBOOK GHOST + TERNARY EMB
Groups of 8 weights -> learned 8-dim codeword, 256-entry book
per matrix type, 1.0bpw indices first arm (0.85bpw if ledger
allows), native STE + commitment, ghost KD teach512, 12000
steps, ternary-coded tied embedding. Reinvest to ~2-2.3x
params same cap (audit point d512-544, 10-12blk; driver byte
audit exact incl codebooks/scales/emb/head). Predicted gap
median +0.005 range -0.06..+0.05, P(PASS) ~16-20%.
Evidence: BTC-LLM LLaMA-2-7B WT2 ppl 6.06 @1.11bpw, ~same
@0.9, 6.60 @0.8 vs FP16 5.47 (PTQ; native QAT should cost
less, small-model cliff is the named risk). AQLM/QuIP# hold
~2bpw near-lossless PTQ. Distinct from 304/267 (state/
activation VQ, never stored weights). Engagement gate:
codebook perplexity/dead-code fraction; collapsed book
(perplexity <32/256) voids build, not kill.

## Candidate B (cheap probe): BINARY-WIDE GHOST
Dense 1-bit signs per-row scale, zero deleted, ~2x params
same bytes (d544 audit), ghost KD 12000 steps. 321 quad
proved more levels lose per byte; curve untested below
ternary. Distinct from 368 fixed-mask binary sparsity
-0.059. Predicted median -0.005, P(PASS) ~18%. Cheapest
build (quantizer swap + resize). Run B first if build time
binds; A if one slot only (higher ceiling, external+vessel
converge on codebook).

## Candidate C (parity heresy): HALF-BYTE OVERTRAINED
~1.72MB ternary ghost model (d320 8blk audit), 48000 steps
vs in-leg 12000 champion. Horizon paid +0.115, +0.081 per
doubling; 12k->48k ~+0.08 vs plausible half-model penalty.
P(strict PASS) ~8%, P(parity abs<=3.1075 at half bytes)
~32%. Parity pre-registered as 2x size readout, never
relabeled PASS. Risk: WT2 epoch overfit; Ocean out until
386 diagnosed. Compounds with A/B, does not compete.
385 horizon-8x readout reprices this directly: if 385 gap
>=+0.05, C odds rise; if 385 saturates, C dies unlaunched.

## Bands (all, unchanged)
PROMOTE gap0 >+0.01, PASS 2-seed mean >+0.0235 and
abs <=3.1075, KILL gap0 <-0.01, no rescue sweeps. Note:
3.1075 = champion+0.0235 parity guard; true PASS lands
~3.0605 if control reproduces 3.0840. Leak0, packed/
materialized-match, coded <=cap, VERIFY_ONLY first.
Screen convention: 3000-step vs ghost384 first is cheaper
but codebook/binary shape change may need horizon to pay;
driver decides, disclose either way.

## Order
385 (running/held, focus) > 387 Fast-Weight > 383 Grid >
B binary-wide (cheap) > A codebook > C half-byte (repriced
by 385). Test 0 entropy audit: champion coded size already
entropy-based (1.5841 measured) so external lane's free
0.44MB is void; skip.
Novelty honest: codebook/binary/horizon all published
(BTC-LLM/AQLM/QuIP#, BitNet lineage, Ouro). Ours = native
QAT codebook DeltaNet char scale + embedding raid stack +
reinvestment scaling curve + half-byte parity proof.
