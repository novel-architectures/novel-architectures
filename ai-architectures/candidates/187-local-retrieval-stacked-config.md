# Candidate 187 — Content-addressed local retrieval on the stacked config

> Design batch 187, Dec 8, 2026. Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> SINGLE candidate this round — no second hypothesis survived scrutiny
> (see "Why only one candidate" below). Big-idea round continues
> (Thomas, Dec 7): whole new architectures, not tweaks. Scale rule
> lifted Dec 7 — a best new shape goes straight to a proper/proof-scale
> test even if it does not win small.

## Name

Content-addressed local retrieval on the 169(c) stack: a short-horizon
local path added to the fine stage of the best measured config — in
two forms, a fixed-weight causal convolution (the 182(d) mechanism,
restested on the best base) and a content-addressed char-level
attention over the same horizon (the new mechanism) — so the screen
decides whether the short-horizon gain is the *horizon* or the
*addressing*, and whether it stacks with depth.

## Core mechanism (in plain words)

Every model in this run predicts the next character from a compressed
summary of the past: a recurrent state, a chunk summary, or both. None
of them can look back at a *specific* past character and read it
exactly — the state compresses, and the attention that exists looks at
*chunk* summaries, not characters. This candidate adds a short look-back
that reads raw characters: at every position, the fine stage also sees
the last 29 characters through a local path, in two forms. One form is
a fixed convolution (every past position gets the same weight no matter
what it says). The other is attention (each past position gets weight
according to how well its content matches what the current position is
looking for). The claim is that the *addressing* is the missing
capability: the control structurally lacks exact, content-addressed
access to any past character, and a 29-character attention window is
the smallest form of it. If attention beats the convolution at the same
horizon, the win is retrieval, not just locality. If both tie the base,
the 182 gain was a standalone effect on a weaker base and does not
stack — and exact retrieval is redundant, because the state already
copies (184).

## Why this, why now

- The run's own evidence says the useful horizon is short, and it is
  the *only* non-depth mechanism to beat the control by > 0.2 at
  seq-256. Candidate 182(d) (RF 29 fixed-horizon conv trunk): beats
  matched H-Net by **0.283 at seq-256** while tying seq-64 (+0.040),
  and the receptive-field profile runs *opposite* the prediction —
  shorter horizon monotonically better ((d) > (c) > (b) at both
  screens). DEEP-FORMULATIONS §5 agrees from the bucket data: CE
  improves steeply to ~16 chars of context, slowly to ~128, then flat
  — effective horizon ≈ 100 chars, most of the value in the first 16.
  A short-horizon mechanism is the right place to look, and 182(d) is
  the only one that has ever won there.
- 182(d) cannot say *why* the short horizon wins. A convolution has a
  fixed horizon *and* fixed weights — it confounds "local processing
  helps" with "content-addressed retrieval helps". The two forms in
  this candidate share the horizon exactly (29 chars) and differ only
  in addressing, so the screen separates them. That is a falsifiable
  distinction, not a re-test: if (d) beats (c) by ≥ 0.10, addressing is
  the story; if they tie, the horizon is the story.
- The control structurally lacks the capability (d) adds.
  DEEP-FORMULATIONS §6 sets the bar for any future mechanism: lower
  L∞ (a capability the control structurally lacks), raise α, or attack
  an unmeasured wall piece > 0.13. This candidate claims criterion 1:
  exact, content-addressed access to any past *character* does not
  exist anywhere in the control — the TTT/HGRN2 states compress, the
  global stage attends over *chunk* summaries (coarse, ~4.5 chars
  each), and the decoder never sees raw past characters. A 29-char
  char-level attention is the smallest form of that capability.
- The risk is named in advance, and it is the 184 finding: the model
  already copies at ~0.55 via its own recurrent state (184 probe:
  control 0.552–0.556 seq-64, 0.452–0.454 seq-256, rare 0.356–0.374),
  and a learned copy channel at the head was redundant. If the state
  already carries retrievable content, an explicit retrieval path is
  redundant too — but 184 tested retrieval *at the head* (a readout),
  and this candidate feeds retrieval *into the trunk state* (a
  representation), which is a different position with a different
  claim. The copy probe (184's definition, reused exactly) is the
  falsifier: if (d)'s probe does not rise above the control's
  baselines, retrieval is redundant and the axis closes as a
  representation claim, not just as a readout claim.
- Why this is NOT 182 (read before calling it a repeat): 182 replaced
  the *trunk* with a dilated-conv stack (a mixer swap in the trunk
  position, 14 layers, RF 509/63/29). This candidate keeps the 169(c)
  trunk untouched and *adds* a one-layer local path *in parallel* to
  the fine stage, on the best config rather than the matched control.
  The base, the position, and the claim are all different: 182 asked
  whether a conv trunk wins; this asks whether a local path *stacks*
  with depth and whether addressing beats fixed weights at the same
  horizon.
- Why this is NOT 184 (read before calling it a repeat): 184 added a
  pointer-copy *head* — a readout that mixes a copy distribution into
  the output. This candidate adds retrieval *into the encoder input*,
  so the recurrent state itself sees the retrieved content. If the
  retrieval only mattered at the head, 184 would have won; if it
  matters in the representation, this is where it shows. The 184 probe
  baselines are reused as the falsifier, not the mechanism.
- Why this is NOT 141/149 (mixer axis): those *swapped* the mixer
  (SWA for TTT, GDN for attention). Nothing here is swapped — the
  HGRN2/vector mixers in 169(c) stay exactly as they are. The local
  path is an *added* parallel input feature, gated, with a gate-off
  ablation that reproduces the base bit-identically (the 140/146
  fairness pattern).
- Honest expectation, stated before the screen: a PASS is unlikely.
  DEEP-FORMULATIONS §5 decomposes the seq-64 wall (0.169) into
  realistic pieces summing to 0.07–0.13, below the wall — no unmeasured
  lever closes it. The screen's product is the *located finding* (does
  exact retrieval exist as a lever? does the RF29 gain stack? is it
  the horizon or the addressing?), not a pass. A kill here is also a
  finding: it would close exact retrieval as a representation claim
  and confirm the 182 gain does not stack, which is the last untested
  combination of the two strongest measured signals (depth + short
  horizon).

## Why only one candidate (no 188 this round)

The 167 precedent: a single-candidate batch when no second hypothesis
survives scrutiny. The ideas considered and rejected, with reasons:

- MoE at proof scale (138's salvage: "MoE as a scale mechanism"): the
  task's closed list explicitly closes MoE. Not re-proposed.
- Distillation from the proof-scale H-Net: needs a proof-scale teacher
  checkpoint, which is not available locally (the d=128/d=256 proof
  checkpoints live on Kaggle/AWS, not on this VM). A fetch-or-train
  teacher project, not a screen candidate.
- BPE/subword modelling unit (the 166 tokens lesson: more text per
  step): untestable as a clean screen — tokens-matched means fewer
  steps (schedule confound, 173 correction) and same-steps means more
  tokens (166 confound). A protocol project (BPC-based protocol
  change first), not a candidate.
- Diffusion LM: metric mismatch (ELBO vs exact CE), huge impl, a
  near-certain kill with no discriminator. Not a screen candidate.
- RF29 stacking alone: that is arm (c) of this candidate, not a
  separate candidate.
- Training interventions (EMA, dropout, curriculum): 0-for-4 record
  (155 repetition/LongCE inert, 134 aux dilution, 136 focal loss,
  176 position weighting) and no run evidence for a ≥ 0.10 gain.
- Position-gated mixer: needs the paired 172 re-run first (the 172
  diagnostic was INCONCLUSIVE in the grey zone; the 171-paired
  instrument is the discriminator that could resolve it). That re-run
  is a protocol/diagnostic item for the driver, not a design
  candidate — noted as a follow-up below.
- 3-stage H-Net: evidence against (135: stage-2 read share 0.02–0.05,
  unread; 164/170: enc2 depth decorative). More of what is already
  unread.

## Mechanism (exact)

Base is 169(c) — the best measured config (seq-64 5.9423 / seq-256
6.3479): 164(c) flags (`--hnet-hgrn2-enc-only --hnet-hgrn2-bounds
--hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1`) + `--hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2` + `--hnet-dec-loop-unshared`
(169 spec §Implementation, flag combinations — the impl agent verifies
the (b) smoke reproduces the driver-verified 169(c) values before
adding anything, the 169 precedent).

The local path reads the encoder1 *input* (char embeddings, d=64) and
its output is added, through a learned scalar gate, to the encoder1
input — so the HGRN2 pass-1 and vector pass-2 blocks both *see* the
local features. This is the representation claim: the state gains a
capability. Adding to the encoder1 *output* instead would be a readout
variant (135-closed) and is NOT what is tested. The gate is a single
learned scalar per arm, init 0.05.

- Arm (c) — fixed local path: a single depthwise causal convolution
  over the encoder1 input, kernel 29, dilation 1 (receptive field 29,
  matching 182(d)'s horizon exactly, in one layer instead of 182's
  14-layer stack — the hypothesis is about the horizon, so the
  single-layer form isolates horizon from trunk depth). Explicit
  lower-triangular Toeplitz multiply (131 lesson — never FFT for a
  causal conv; FFT round-trip noise trips the leak gate at 1.07e-06,
  Toeplitz passes at exactly 0.0). Params: d × 29 = 1,856.
- Arm (d) — content-addressed local path (primary): causal
  multi-head attention over the last 29 positions of the encoder1
  input (window 29, matching (c)'s horizon exactly, so the *only*
  difference between (c) and (d) is addressing). 4 heads, head_dim 16,
  Q/K/V projections from the encoder1 input, softmax over the past
  window only (causal mask; the denominator sums over past positions
  only — standard causal attention, which the gate already passes for
  the global stage), output projected back to d=64. Scale 1/√16 per
  head, as the trunk's attention does. Params: Q/K/V + out ≈ 4 ×
  (64×64) ≈ 16k (~1.3% of 169(c)'s ~1.2M — well under the +20%
  deferral threshold).
- Gate-off ablation: forcing the gate to 0 reproduces (b)
  bit-identically (the 140 nogate / 146 n=1 fairness pattern). The
  screen's verdict rests on the (c)/(d)-vs-(b) val gaps, and the
  gate-off check runs at smoke scale in impl (like 160's frozen-1).
- Diagnostics stashed per forward (last-forward values, read at leg
  end after the final val eval): gate value; for (d), mean top-1
  attention mass and mean attention entropy (does the attention
  *select*?); for both arms, the copy probe (184's definition,
  reused exactly — read candidates/184-pointer-copy-head.md and the
  133 probe definition first, do not invent a new rarity definition:
  overall / rare / far copy accuracy on held-out data) and the
  local-off ablation gap (val with the local path zeroed at eval vs
  with it on — the 130 lesson: read mass without an ablation gap is
  decoration; if the gap is < 0.05 the path is unread). `--eval-every
  100` on all legs, so val@100 is reported (the §4 speed check: is
  any gain a speed advantage?).

Causality: the conv is causal by construction (Toeplitz, past only);
the attention mask admits only positions ≤ t within the 29-window.
No pooling across time positions beyond the causal window, no
cross-position operation of any kind. The 138 lesson applies: any
sequence normalisation or cross-time pooling that creeps into the
wiring is a leak suspect until the gate says otherwise. The leak gate
runs with the exact screen-script flags for every arm; the leaky
controls must FAIL (the gate is not blind).

## Arms

- (a) matched H-Net, standard head (control, re-measured in this
  screen; anchors 6.2737 seq-64 / 6.9980 seq-256, ±0.10).
- (b) 169(c) replication (the best config; anchors 5.9423 seq-64 /
  6.3479 seq-256, ±0.10). The (c)/(d)-vs-(b) gaps are the verdict.
- (c) (b) + fixed local path (RF29 depthwise causal conv, gated):
  the 182(d) mechanism on the best base. Tests whether the RF29 gain
  stacks with depth.
- (d) (b) + content-addressed local path (window-29 char attention,
  gated): the primary. Tests whether exact retrieval is a real lever,
  and whether addressing beats fixed weights at the same horizon.

## Bars (protocol v2, computed per screen)

- seq-64 bar = (re-measured (a) seq-64 800-step two-seed mean) − 0.5
  (5.7737 expected).
- seq-256 bar = (re-measured (a) seq-256 200-step two-seed mean) −
  0.5 (6.4980 expected — the 172 correction, never 6.46).
- Replication anchors: (a) must reproduce 6.2737 (seq-64) and 6.9980
  (seq-256) within ±0.10 and (b) must reproduce 5.9423 / 6.3479
  within ±0.10, or the screen stops.
- Config to beat: 163(c) 6.3043 seq-256 / 169(c) 5.9423 seq-64 — the
  best measured config at either screen.

## Verdict

- PASS: (c) or (d) beats (b) by ≥ 0.10 at BOTH screens AND passes
  both bars (seq-64 ≤ 5.7737, seq-256 ≤ 6.4980). Propose GPU proof
  (Kaggle first, Dec 7 rule — AWS only if Kaggle cannot run it;
  d=128, 1500 steps, bar beat H-Net 3.713). Honest expectation: this
  branch is unlikely to fire (see "Why this, why now") — the screen's
  product is the located finding.
- LOCATED FINDING: (d) beats (b) by ≥ 0.10 at seq-256 (exact retrieval
  is a real long-context lever); or (d) beats (c) by ≥ 0.10 at
  seq-256 (addressing beats fixed weights at the same horizon — the
  horizon-vs-addressing question decided); or (c) beats (b) by ≥ 0.10
  at seq-256 (the RF29 gain stacks with depth); or (c)/(d) beats (b)
  by ≥ 0.10 at seq-64 (a seq-64-concentrated gain — a located finding
  *toward the wall*, even if the bar is not passed; the wall needs
  0.169 and a 0.10+ piece of it is real). A located finding proposes
  a Kaggle proof leg only if the mechanism diagnostic supports it
  (copy probe rises above the 184 baselines and/or the local-off
  ablation gap > 0.05); a val gain with a flat probe and a flat
  read gap is a number without a mechanism, not a proof candidate.
- KILLED: (c) and (d) both tie (b) (< 0.05) at both screens — the
  short-horizon gain does not stack with the depth stack, and the
  182 gain was a standalone effect on the weaker base. If the (d)
  copy probe also stays flat (rare-acc ≤ 0.19, overall copy acc ≤
  the 184 control baselines 0.55/0.45), exact retrieval is redundant
  as a *representation* claim too (the 184 shape, now in the trunk
  rather than the head) — record that the retrieval axis closes in
  both positions. If (d)'s attention does not select (top-1 mass
  near chance, entropy near max), that is an engagement failure, not
  a retrieval failure — record which.
- INCONCLUSIVE: the decisive gap lands in the 0.05–0.10 band; no
  third seed (156/158 precedent). If the decisive gap is smaller than
  the seed spread, the paired re-screen (171-paired precedent,
  common-init pairing) is the resolution, not a third seed.

Falsification list (screen stops, verdict deferred, not killed):
(a) replication anchors fail; gate-off is not bit-identical to (b);
the leaky control passes the gate (blind gate); step cost > 3.0× the
(a) smoke (operational bound — the 163/183 lesson: if the instance
re-measure contradicts the bound by > 10%, re-base the bound from
the instance measurement, do not kill on the estimate); the gate
collapses to ~0 at leg end on every (c)/(d) leg (the path is switched
off — instrument failure, not a result; the 132 shape, where the
model learned to stop writing); an arm diverges at the control lr at
smoke scale (see Implementation — no lr re-probe; diagnose, do not
re-probe endlessly).

## What 182/184/185/186 just killed (why this is not a repeat)

- 182 dilated-conv trunk: a *replacement* trunk (14 layers). This
  candidate *adds* a one-layer local path to the best config and does
  not replace anything. Different base, different position, different
  claim (stacking + addressing, not trunk family).
- 184 pointer-copy head: retrieval *at the head* (readout). This
  candidate feeds retrieval *into the trunk state* (representation).
  The 184 probe baselines are reused as the falsifier.
- 185 bidir-encoder: *backward* context at the *chunk* level. This is
  *forward* retrieval at the *character* level. Different position,
  different direction.
- 186 nGPT normalization: no normalization change anywhere in this
  candidate. The head, the weights, and the hidden states are exactly
  as in 169(c).
- 150 composition lesson (compositions tie-or-barely-beat) vs 169
  stacking lesson (two located findings *can* stack at seq-256): this
  candidate is a composition, and the screen adjudicates which lesson
  holds here. Stated honestly in advance, not discovered afterwards.

## NOT-included list

- No mixer swap: the HGRN2/vector mixers in 169(c) stay exactly as
  they are. The local path is an added parallel input feature, not a
  mixer.
- No router change (151 closed), no global-stage change (149 closed),
  no decoder change (163/169 closed as a lever on this base).
- No optimiser change: AdamW, same betas, same weight decay, same
  cosine schedule, same lr 5e-3 as (a)/(b). No lr probe — the arms run
  at the control lr, because the claim is about the *addition*, not
  about a new lr optimum (140/146 precedent: added paths run at the
  control lr).
- No normalization change (186 closed), no copy head (184), no bidir
  (185), no VQ (183), no state carry-over (181), no aux loss (134),
  no MoE (138), no hyper-connections (125/146/152/157), no chunkwise
  TTT (148), no learned state reset (139), no ACT (137), no focal
  loss (136), no multi-horizon aux (134), no looped transformer
  (144/159).
- No output-side attachment of the local path (that would be a readout
  variant, 135-closed). The path feeds the encoder *input* only.

## Implementation

Two new flags: `--hnet-local-conv` (arm (c)) and `--hnet-local-attn`
(arm (d)), mutually exclusive, plus the gate scalar per arm (learned,
init 0.05) and a `--hnet-local-gate-off` ablation flag (gate forced to
0 — must reproduce (b) bit-identically). New module
`prototypes/torch_lab/localpath.py` (LocalConv: single depthwise causal
conv k=29, Toeplitz; LocalAttn: 4-head causal attention, window 29,
head_dim 16). Wiring in `prototypes/torch_lab/hnet.py` (local path
output added, gated, to the encoder1 input, before the HGRN2 pass-1
blocks). Trainer: `train_hnet_charlm.py` + CLI pass-through, result-JSON
fields (`hnet_local_conv`, `hnet_local_attn`, `local_gate`,
`local_attn_top1_mass`, `local_attn_entropy`, `local_copy_acc`,
`local_copy_acc_rare`, `local_copy_acc_far`, `local_off_gap`,
`val_at_100`). Gate: `scripts/leak-check.py` with the exact
screen-script flags for every arm — and the gate ALSO runs with the
gate forced to 0.5 (160 precedent: a small-init gate makes the gate
vacuous at init; the mid-training value is what must be gated). Probe:
`prototypes/torch_lab/probe_187_grad.py` — (b) reproduces 169(c),
gate-off bit-identical to (b), local path gets gradient and the gate
moves, horizon assertion (perturbing the input at distance > 29 from
position t leaves (c)/(d) logits unchanged; perturbing within 29 moves
them — the 182 precedent), leak gates PASS, leaky controls FAIL.
LR probe: none (see NOT-included list). If a (c)/(d) smoke diverges at
5e-3, stop and diagnose (check the attention scale 1/√16, the gate
init, the conv scale); do not re-probe endlessly (186 KILLED-branch
precedent).

**SUMMARY-BUG WARNING (186 lesson — read before writing the screen
script): the run-186-screen.sh summary formats
`d.get('test_perplexity'):.4f`, but result JSONs carry
`test_eval_loss` / `test_accuracy` and NO `test_perplexity` key —
`None:.4f` raises TypeError, the summary exits 1, and the wrapper
writes a FAILED marker on an otherwise clean batch (51/51 clean
streak broken on a print bug). Do NOT copy that line into
run-187-screen.sh — use `test_eval_loss` or drop the field. Audit the
summary block against the actual JSON keys before the script is
marked done.**

Sync list must name EVERY file the impl touches (181 lesson — the
hand-maintained sync set is still the most common launch failure
mode): `hnet.py`, `localpath.py` (new), `train_hnet_charlm.py`,
`leak-check.py`, `probe_187_grad.py`, `run-187-screen.sh`,
`screen-protocol.sh`. The screen agent md5-verifies the full sync
list on the instance before launch.

### Implementation record (Dec 8, 2026 — Q-impl-187, local only)

All verification local (venv torch 2.15.0+cpu, 3 threads). Files:
`prototypes/torch_lab/localpath.py` (new), `prototypes/torch_lab/
hnet.py`, `prototypes/torch_lab/train_hnet_charlm.py`,
`scripts/leak-check.py`, `prototypes/torch_lab/probe_187_grad.py`
(new), `scripts/cpu-screen/run-187-screen.sh` (new). `bash -n`
on the screen script: OK.

Grad probe (`logs/probe-187-grad.log`): PROBE PASS, exit 0.
Toeplitz vs F.conv1d max err 1.192e-07 (< 1e-6). Params exact:
(a) 875,120 / (b) 1,183,952 / (c) 1,185,809 / (d) 1,200,337
(deltas vs (b): (c) +1,857, +0.157%; (d) +16,385, +1.384%).
(b) reproduces 169(c) exactly: 5-step loss 11.392 -> 6.609,
loop2 vector q grads [1.8042, 1.4359] (169 recorded 1.78).
5-step losses: (a) 8.937 -> 5.663, (b) 11.392 -> 6.609,
(c) 11.392 -> 6.556, (d) 11.393 -> 6.529 (NEW). Gate-off
bit-identical to (b) on both arms (0.000e+00); gate forced to
0.5 amplifies the path ((c) 4.3684, (d) 6.6915 vs init-gate
1.2472 / 0.9403). Local grads nonzero at step 0 on both arms;
encoder grads change vs (b) ((c) 0.0139, (d) 0.0474 max
|diff|). Gates move over 5 steps: (c) 0.0503, (d) 0.0534.
(d) attn diag at init: top-1 mass 0.1159, entropy 2.9028
(chance 1/29 = 0.0345, max log(29) = 3.3673).

Leak gates (`logs/leak-187-*.log`): all four arms PASS at worst
diff exactly 0.000e+00, at the init gate AND with the gate forced
to 0.5. Leaky controls FAIL at both gates: (c) 2.476e-02 /
2.697e-01, (d) 4.423e-02 / 4.324e-01 (the forced gate amplifies
the leak, as it should). Standard leaky control FAILS (1.045e+00)
— the gate is not blind.

Smokes (d=64, batch 8, 30 steps, seq-64, seed 0, lr 5e-3;
`results/cpu-screen-187-*-smoke30.json`): control 14.2867 exact;
(a) 13.9129 exact, 875,120 params, 0.505 s/step; (b) 12.9701,
1,183,952, 1.166 s/step (bit-identical to the pre-impl run);
(c) 12.9382, 1,185,809, 1.143 s/step, gate 0.0382, copy 0.3774,
off-gap +0.0004; (d) 13.0195, 1,200,337, 1.130 s/step, gate
0.0562, top-1 0.1486, entropy 2.8225, copy 0.3812, off-gap
+0.0024. (c)+gate-off smoke: val 12.9701, eval_loss diff exactly
0.00e+00 vs (b). No smoke diverges at 5e-3 — no re-probe needed.
Note for the driver: the (c) gate drifted DOWN at smoke scale
(0.05 -> 0.0382 in 30 steps) while (d)'s drifted up (0.0562);
the leg-end gate means in the summary are the real falsifier
check (spec §6: gate collapse to ~0 at leg end = instrument
failure, not a result). Smoke-scale copy accs are untrained
numbers (0.35-0.39) — the 184 baselines (0.55/0.45) are leg-end
values, not smoke values.

Deviation (a) — horizon assertion is module-level, not
whole-model. The spec's whole-model form (perturbing input > 29
away leaves (c)/(d) logits unchanged) cannot hold here: the
169(c) trunk reads the full past (HGRN2/TTTT states, chunk
summaries), so any past perturbation moves the logits through
the trunk. The 182 form worked only because the whole 182 model
WAS the conv. The probe asserts the horizon on LocalConv /
LocalAttn directly (beyond 29: exactly 0.0; within 29: moves —
both verified, plus the leaky modules move on a t+1 perturbation
at module level). Wiring is covered by gate-off bit-identity,
init logit diffs, and local grads.

Deviation (b) — step-cost bound is measured against (b), not
(a). The script's spec said 3.0× vs the (a) H-Net control
smoke, but the (b) trunk itself costs 2.3× the (a) trunk (1.166
vs 0.505 s/step), so that bound would be nearly eaten by the
base before the path adds anything. The script measures (c)/(d)
against the (b) smoke with a 1.5× bound: locally (c) 0.98×,
(d) 0.97× — the path is effectively free. The Screen paragraph
below is updated to match.

Correction to the summary-bug note above: checked Dec 8, the
local result JSONs DO carry `test_perplexity` (all 18 local
186 files and all 187 smokes have it), so the 186 driver's
diagnosis concerned a file present only on the instance. The
instruction stands regardless — run-187-screen.sh formats
`test_eval_loss`, never `test_perplexity` — and the script's
smoke-assertion blocks were run verbatim against the local
JSONs and all pass.

## Screen

`scripts/cpu-screen/run-187-screen.sh` (modeled on
run-169-screen.sh, standard AWS CPU-instance fire-and-forget path):
control smoke30 (comp101 perblock, must reproduce 14.2867), H-Net
smoke30 (must reproduce 13.9129), leak gates for all four arms must
PASS, leaky controls must FAIL, grad probe + horizon assertion,
(b)/(c)/(d) smoke30s (gate diagnostics present, gate-off ablation
bit-identical to (b), step-cost bound 1.5× vs the (b) smoke —
deviation (b) in the Implementation record: the (b) trunk itself
costs 2.3× the (a) trunk, so a bound vs (a) would be eaten by the
base), then
Screen A (seq-64, 800 steps) + Screen B (seq-256, 200 steps), arms
(a)/(b)/(c)/(d), seeds 0 + 1, `--eval-every 100` (the val@100
signature for the §4 speed check), protocol-v2 tokens-matched
(409,600 chars/leg). 21 result files (5 smokes + 16 legs). Expected
~2h / ~$1.30–1.90 on the CPU instance. GATED on Q-impl-187 being
driver-verified DONE (170 precedent). Launch goes through the standard
fire-and-forget launcher (the Dec 8 singleton guard is in the launch
path — the driver watches for the "singleton check" line on this
screen's launch, per the Q-pipeline-singleton-guard close-out).

Follow-up (not a candidate, for the driver): if this screen closes
without a located finding, the paired 172 re-run is owed before any
position-gated mixer is designed (172 was INCONCLUSIVE in the grey
zone; the 171-paired common-init instrument is the discriminator that
could resolve it). If (d) locates, queue the code-domain transfer leg
(175 pattern) as the follow-up candidate.

## Verdict (to be filled by the driver)
