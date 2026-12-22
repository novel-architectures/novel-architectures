# Candidate 317 — Multiplicative channel mixer at frozen narrow shape (SwiGLU form test)

Dec 19, 2026. Queued behind 316. 307/285/288 parked.

## Novelty, honest up front
SwiGLU published (Shazeer 2020); no component novelty claimed.
Allocation half already measured: 312 mlp6narrow diagnostic (d193,
6blk, GELU h195) +0.0489 over plain, diagnostic-only. This does not
sweep that diagnostic — width/depth/mixer budget frozen at 312 shape.
Untested question is mixer form: multiplicative gating vs additive
GELU at identical params on a delta trunk. 212 located GLU +0.36 at
screen scale; 236 SwiGLU-FFN never proof-tested. Honest attribution:
mechanism claim is only margin over GELU control.

## Mechanism / hypothesis
6 delta blocks d193 (H4, dk/dv as 312), each + pre-LN residual SwiGLU
W2(SiLU(W1x) * W3x) bias-free h130; mixer params/block 3*193*130=
75,270 = GELU h195 budget exactly. Total within +-0.2% of 1,876,641.
Plain 263's largest missing computation is per-token nonlinear channel
mixing (312: nonlinearity +0.344 over identity; narrow+GELU +0.0489).
Gated bilinear computes feature interactions directly. Needs >0.02
over GELU to clear both bands — smallest required mechanism gain in
batch because allocation gain underneath is measured, not hoped for.

## Arms (seq256 batch32, 3000 steps, 2 seeds/arm, lr probes {1.25,2.5,5}e-3)
- (a) plain d255 6blk FLA vs 3.5083.
- (b) swiglu6: d193 6blk SwiGLU h130.
- (c) gelu6 control: exact 312 mlp6narrow replica (params 1,876,647;
  replication vs measured 3.4594 reported, band vs in-leg value).
- (d) bilinear6 diagnostic: (W1x)*(W3x) through W2 h130.
No early-kill@1500; divergence fallback stubs.

## PASS pre-registered
swiglu6 val <=3.4583 AND >0.02 over gelu6. KILL otherwise incl.
beating plain tying gelu6. No hidden/width/depth sweep. Engagement:
SiLU saturation + product RMS per block; bilinear reading pre-reg.

## Gates / stability
VERIFY_ONLY: leak 0.0; leaky swiglu6 reversed scan must FAIL; FLA
equiv; trunk init identical (b)/(c)/(d); mixer init RMS matched to
gelu6 within 20% asserted; params asserted; W1/W2/W3 grad >0; RF
lag7/100>0; timing <=14400s/$2.5. Risk: product squares scale;
pre-LN, clip 1.0, lr cap 5e-3, fail-fast, fp32 mixer.

## Verdict
(pending — queued behind 316)
