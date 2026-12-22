# Candidate 311 — MEGA-5 hybrid anchor: DeltaNet + sliding-window attention calibration

Dec 19, 2026. Advance-check fail-safe dispatched after 310 MEGA-4 SCIM
KILLED on stability (diverged at all probed lrs 1.25/2.5/5e-3, runner
assert-crash, no headline arms; 26th straight kill, plain 263 FLA
3.5083 stands). Next in mega order: MEGA-5 hybrid anchor calibration
(continuous-engine/logs/mega-design-run-2026-12-18.md). 307/285/288
parked, do not launch.

## Mechanism / purpose

Calibration ceiling, not a novelty claim. Every 4th mixer is exact
sliding-window attention (window 64), the rest plain 263 DeltaNet FLA.
In this 6-block trunk that is block 4 (idx 3) SWA64 + 5 delta blocks
(5:1, declared — more conservative than the memo's 3:1 pattern in a
deeper trunk; bands honored as written regardless). Measures how much
of plain 263's gap is exact local recall the dk32 matrix state cannot
represent, vs recurrent-core quality. Decides where next candidates go.

SWA block: same projections/shapes as a delta block (Wq/Wk HxDK=128,
Wv HxDV=256, Wgate, Wo, ln; Walpha/Wbeta/delta/gamma dead holders),
raw (unnormalized) q/k with RoPE (fixed, no params), scale 1/sqrt(32),
exact causal mask attend j in (i-64, i], fp32 softmax. Trunk init =
plain 263 d255 exact in every arm (same seed, all params identical
across arms at init, asserted in verify).

State/KV declared (not state-matched, calibration): delta state
2048 floats/head/layer; SWA KV window*(DK+DV)=6144 floats/head/layer
(w64) / 3072 (w32), bounded past window. Hybrid64 avg 2730.7
floats/head/layer; pure SWA64 6144.

## Arms (param-matched exact, 1,876,641 all arms)

- (a) plain d255 FLA control vs 3.5083 (SWA->delta validity arm).
- (b) hybrid64: block idx3 SWA window64, rest plain delta FLA.
- (c) swa64: pure SWA window64 all 6 layers (if it ties hybrid, the
  recurrent layers earn nothing at seq256 — that IS the finding).
- (d) hybrid32: block idx3 SWA window32 (timing easily allows; window
  sensitivity diagnostic, not part of PASS band).

3000 steps, 2 seeds/arm, per-arm 600-step lr probes on exact
3000-step schedule, grid 1.25e-3/2.5e-3/5e-3, best val. NO
early-kill@1500 as kill; mid eval only. Divergence fallback (310
lesson): an arm diverging at all probed lrs records diverged JSON
stubs + summary entry and other arms continue; headline divergence
falls back to next ranked lr, stubs if all fail. Summary always
written. Expected JSON 21 (12 probes + 8 headline + 1 summary),
diverged stubs included in that count.

## PASS pre-registered (higher calibration bar)

hybrid64 val <= 3.4283 (plain FLA 3.5083 - 0.08) AND > 0.02 over
pure swa64 control. KILL otherwise (including hybrid diverged).
2 seeds satisfy close-call rule. No sweep/rescue/stack on a kill;
window32/seq1024 extrapolation are diagnostics only.

## Fair-testing gates (VERIFY_ONLY on-instance before headline)

Leak future-swap 0.0 all arms (<1e-5) + leaky hybrid (bidirectional
SWA + reversed delta) must FAIL; SWA mask pattern exact (causal +
window) and block-level perturbation causality (positions <p and
>=p+window unchanged); SWA vs naive per-position loop reference
<1e-5; FLA equiv out_rel<0.02; init params identical across arms
same seed; grad probe all arms (declared dead paths exact: gamma/
delta all blocks, Walpha/Wbeta in SWA blocks); params asserted
1,876,641; RF lag7/100 >0. Timing guard: abort/redesign if projected
(7800 steps/arm) >14400s (~4h) or cost >$2.5 at $0.526/hr.

## Stability review

lr vs horizon: probes on exact 3000 schedule, grid capped 5e-3 as
308-310; plain/hybrid mostly plain-263 dynamics (stable at 2.5e-3
repeatedly), SWA softmax bounded, RoPE fixed. State blow-up: delta
state as plain; SWA KV bounded window, attention weights sum 1.
Grad clip 1.0, non-finite skip + >2% fail-fast per run, divergence
fallback across arms (no assert-crash). fp: delta FLA bf16 as 309/310
(T4 no bf16 tensor cores, FLA kernel path proven), SWA scores/softmax
fp32, no fp16 autocast needed (attn matrices tiny at seq256).

Novelty honest: none for recipe (Gated DeltaNet hybrids / Samba /
Hymba / Kimi Linear 3:1 published). Measurement/calibration only.
