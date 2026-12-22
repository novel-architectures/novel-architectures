# Candidate 185 — bidirectional intra-chunk encoder (BICE) on the H-Net trunk

> Design batch 185–186, Dec 7, 2026. Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> Big-idea round continues (Thomas, Dec 7): whole new architectures,
> not tweaks. Scale rule lifted Dec 7 — a best new shape goes straight
> to a proper/proof-scale test even if it does not win small.

## Name

Bidirectional intra-chunk encoder: H-Net's stage-1 encoder reads each
chunk forwards AND backwards, so the chunk rep summarises the whole
chunk instead of only its prefix.

## Core mechanism (in plain words)

H-Net compresses characters into chunks, then reads the chunk reps back
to predict the next character. Today the encoder that builds a chunk
rep is causal: it scans the chunk left to right, so the rep it hands
the decoder is dominated by the chunk's *end* — the early characters
of the chunk are the most forgotten part of the summary, exactly the
part the decoder needs when it has just crossed a boundary and has
almost no local context yet. This candidate runs the *same* encoder
backwards over the chunk as well and adds the two summaries together:
the chunk rep now carries the chunk's beginning as well as its end.
Nothing else changes — same mixer, same router, same chunking, same
decoder, same number of parameters. The decoder still reads only the
*previous* chunk's rep, so the model stays causal; the only thing that
moves is what a chunk rep contains.

## Why this, why now

- The run has measured that the chunk rep is where H-Net's usable
  information lives, and that the chunking itself is maxed out.
  Candidate 135: stage0 read share 0.66–0.72, stage1 0.26–0.30,
  stage2 0.02–0.05, and the stage0 ablation gap is 0.29–0.30 —
  "at 200 steps H-Net's usable information lives in stage0, not
  stage2". Candidate 151: the router can be steered (mean chunk
  length 4.54 vs 5.09, bigram agreement 0.869) and the val goes the
  wrong way anyway — "the router is at its ceiling". If the chunking
  cannot be improved, the next thing to try is what the chunks
  *contain*.
- The best configs in the run are the ones that changed the *encoder*,
  not the mixer or the head: 168(d) mixed-pass fine encoder (LOCATED
  FINDING), 169(c) mixed-pass + deep decoder (LOCATED FINDING,
  6.3479 seq-256 / 5.9423 seq-64), 163(c) deep encoder + deep decoder
  (best measured config, 6.3043 / 5.9436). The encoder is the live
  axis; the mixer (closed in trunk, global stage, and enc/dec),
  the head (184: copy head ties), and the router (151) are all dead.
- The wall decomposition (DEEP-FORMULATIONS §5, from the 172 bucket
  data) says the effective horizon is ~100 chars with most of the
  value in the first 16, and that the cold-start piece (bucket 1
  worst, excess +0.092–0.109 nats) is capped at ~0.14 ppl total.
  This candidate does NOT claim to close the wall on cold start
  alone — it claims the chunk *summary* is lossy in a specific,
  measurable way (recency bias), and that fixing the summary moves
  the post-boundary positions, where the decoder leans hardest on
  the previous chunk. The pre-registered diagnostic (post-boundary
  CE) is what separates this from a generic "better encoder" claim.
- Nothing in the run has ever tried a non-causal component. Every
  model so far is causal by construction and leak-gated. The
  directionality of the encoder is an untried axis — not a mixer
  swap, not a router change, not a new state.

## Mechanism (exact)

Base is the matched H-Net trunk (a) — NOT 169(c), same deviation as
184: the claim is cleanest on the trunk itself, and a pass here
queues 169(c)+bidir as the follow-up candidate.

Let a chunk be the character span [s, e] produced by the router
(router unchanged, causal, trained as today). Let Enc be the
stage-1 encoder stack (causal S4D blocks, as in matched H-Net).
Only when --hnet-bidir-enc is on:

- Forward pass: run Enc over the chunk left to right; take the
  encoder state at the chunk's last position, fwd = Enc(x_s..x_e)
  at e.
- Backward pass: run the *same* Enc (shared weights, no new
  parameters) over the reversed chunk right to left; take the
  encoder state at the chunk's first position, bwd = Enc(x_e..x_s)
  at s.
- Chunk rep: rep = fwd + bwd (plain sum — no added parameters, so
  (b) is param-matched to (a) by construction; if the impl finds
  the sum degenerate, concat + linear projection is the recorded
  alternative, with the added params stated).
- The decoder, global stage, router, and upsampling are untouched.
  The decoder still reads only the *previous* chunk's rep
  (one-chunk lag, as today) — so every char the rep was built from
  is strictly before the predicted position. Causality is preserved
  by the lag, not by the encoder's direction.

Stage-2 (arm (d) only): the same construction over super-chunks —
the stage-2 encoder runs forwards and backwards within each
super-chunk, super-chunk rep = fwd-end + bwd-start, one-super-chunk
lag at upsample. Stage 2 stays causal in arms (a)–(c).

Diagnostics stashed per forward (last-forward values, read at leg
end after the final val eval): fwd rep norm, bwd rep norm (and their
ratio — is the backward summary actually present in the rep, or does
the sum drown it?), mean chunk length and router stats (expected
unchanged — the router is untouched; if they move by > 0.5 chars,
record it, it is part of the mechanism, not a stop), post-boundary
CE (mean CE on the first 4 positions after each chunk boundary, vs
the CE on all other positions — the pre-registered effect site).

Causality: the backward pass reads only chars inside its own chunk,
and the decoder reads only the previous chunk's rep. The leaky
control (--hnet-bidir-enc-leaky) removes the one-chunk lag — the
decoder reads the *current* chunk's rep, which was built from chars
after the predicted position — and must FAIL the leak gate. A second
leaky control (bidirectional encoder with the lag kept but the
router reading a future pair) is NOT needed: the router is unchanged.

## Arms

- (a) matched H-Net, standard head, 875,120 params (control,
  re-measured in this screen).
- (b) (a) + bidirectional stage-1 encoder (primary), 875,120
  params (param-matched by construction — sum combination, shared
  weights).
- (c) (a) + *reversed* stage-1 encoder (direction control): the
  encoder runs backwards only, chunk rep = bwd state at the chunk's
  first position, 875,120 params. (b)-vs-(c) is the balance-vs-
  completeness separation — if (b) ≈ (c), any full-chunk summary
  helps and balance specifically does not; if (c) beats (b), the
  start-bias story wins and the mechanism's story is wrong; if (c)
  ties (a), only the balanced summary helps.
- (d) (a) + bidirectional stage-1 AND stage-2 encoders
  (hierarchy extension), 875,120 params. (d)-vs-(b) tests whether
  the idea scales up the hierarchy.

Ablation (run at eval on the trained (b) legs, no extra training):
zero the bwd term in the rep and re-eval — the gap vs full (b)
measures the backward contribution. A (b)-vs-(a) win with a
backward-ablation gap < 0.05 is NOT attributable to
bidirectionality (see Verdict).

## Bars (protocol v2, computed per screen)

- seq-64 bar = (re-measured (a) seq-64 800-step two-seed mean)
  - 0.5 (5.7737 expected).
- seq-256 bar = (re-measured (a) seq-256 200-step two-seed mean)
  - 0.5 (6.4980 expected — the 172 correction, never 6.46).
- Replication anchors: (a) must reproduce 6.2737 (seq-64) and
  6.9980 (seq-256) within +/-0.10 or the screen stops.
- Config to beat: 163(c) 6.3043 seq-256 / 5.9436 seq-64 — the
  best measured config at either screen. (b) beating 163(c)
  would make it the new best config, not just a pass.

## Verdict

- PASS: (b) passes BOTH bars AND (b) beats (c) by >= 0.10 at
  seq-256 AND the backward-ablation gap is >= 0.05 at seq-256
  AND post-boundary CE improves by >= 0.05 nats vs (a) at
  seq-256. Propose GPU proof (Kaggle first, Dec 7 rule — AWS
  only if Kaggle cannot run it; d=128, 1500 steps, bar beat
  H-Net 3.713) and queue 169(c)+bidir as the follow-up candidate.
- LOCATED FINDING: (b) beats (a) by >= 0.10 at a screen but
  fails a bar (record which screen); or (b) beats (a) by >=
  0.10 with (b) ≈ (c) (gap < 0.05) — completeness helps,
  balance does not (completeness finding); or (b) beats 163(c)
  at a screen without passing a bar; or (d) beats (b) by >=
  0.10 at seq-256 (the idea scales up the hierarchy).
- KILLED: (b) ties/loses to (a) (gap < 0.05) at both screens;
  or (c) beats (b) by >= 0.10 at a screen (start-bias beats
  balance — the mechanism's story is wrong); or (b) beats (a)
  by >= 0.10 but the backward-ablation gap is < 0.05 at
  seq-256 (the win is not from the backward pass).
- INCONCLUSIVE: the decisive gap lands in the 0.05–0.10 band;
  no third seed (156/158 precedent).

Falsification list (screen stops, verdict deferred, not
killed): (a) replication anchor fails; flags-off is not
bit-identical to (a); the leaky control passes the gate (blind
gate); step cost > 3.0x the (a) smoke (operational bound — the
183 lesson: if the instance re-measure contradicts the bound
by > 10%, re-base the bound from the instance measurement,
do not kill on the estimate); bwd rep norm is 0.0 at leg end
on every (b) leg (the backward pass never engages — instrument
failure, not a result).

## What 181–184 just killed (why this is not a repeat)

- 181 cross-window state carry-over (code domain): carrying the
  raw recurrent state across windows actively hurts at seq-64.
  This candidate carries nothing across windows — it improves
  the summary the decoder already reads, inside one chunk.
- 182 dilated-conv trunk: every arm worse than (a) at both
  screens; pure conv trunk is not a new trunk family. This
  candidate keeps the S4D trunk and changes only the encoder's
  direction.
- 183 VQ chunk bottleneck: quantization hurts vs the same shape
  without it; the continuous bottleneck is inert. This candidate
  does not quantize or bottleneck the chunk rep — it adds
  information to it.
- 184 pointer-copy head: the head engages and buys nothing; the
  model already copies at ~0.55 via its own state. This
  candidate does not touch the head — it changes what the trunk
  hands the head.

## NOT-included list

- No mixer change: the encoder primitive stays S4D, same blocks,
  same widths, same depths. Swapping S4D for a bidirectional SSM
  primitive would be a mixer swap and is NOT this candidate.
- No router change: boundaries, ratio loss, and tau are untouched.
- No third stage, no new hierarchy level.
- No bidirectional *decoder*: the decoder stays causal; only the
  encoder's within-chunk direction changes.
- No state carry-over (181), no chunk rep quantization (183), no
  copy channel (184), no aux loss, no optimiser change.

## Implementation

**Implementation.** (Q-impl-185, Dec 7, 2026 — local CPU only, no
AWS touched, no Kaggle push, no screen launched, no STATE.md /
QUEUE.md / LESSONS.md / METRICS.md / DRIVER-LOG.md touched —
those are driver-owned.) Four new flags: --hnet-bidir-enc,
--hnet-bidir-enc-both (stage 1 + stage 2; needs
--hnet-bidir-enc), --hnet-bidir-enc-reversed (stage-1 reversed
only; mutually exclusive with --hnet-bidir-enc),
--hnet-bidir-enc-leaky (needs --hnet-bidir-enc; removes the
one-chunk lag). Model: HNet2StageModel, `prototypes/torch_lab/
hnet.py` — the backward pass is `HNet2StageModel._bidir_reps`
(a fresh batched call of the same encoder blocks over the
reversed-within-chunk sequence, state fresh per chunk — see
deviation (c)); chunk rep = fwd-end + bwd-start on (b), bwd
alone on (c), both stages on (d). No new module, no new
parameters — the (b)/(c)/(d) arms are param-matched to (a) by
construction. Trainer: `run_hnet` + CLI pass-through in
`prototypes/torch_lab/train_hnet_charlm.py`, result-JSON fields
(hnet_bidir_enc, hnet_bidir_enc_both,
hnet_bidir_enc_reversed, hnet_bidir_enc_leaky, bidir_fwd_norm,
bidir_bwd_norm, bidir_bwd_fwd_ratio, bidir_fwd_norm2,
bidir_bwd_norm2, bidir_post_boundary_ce, bidir_rest_ce,
bidir_post_boundary_n, bidir_rest_n, bidir_ablate_bwd_val,
bidir_ablate_bwd_gap), diag capture from the val eval (the
post-boundary CE instrument runs in `_eval_lm` on every arm).
Gate: `scripts/leak-check.py --hnet2 --hnet-bidir-enc` must
PASS; `--hnet-bidir-enc-leaky` must FAIL. Probe:
`prototypes/torch_lab/probe_185_grad.py` — see below. No
changes to `models.py` or `lattice.py` (the backward run uses
the existing block calls; the reset is by construction).

**Flag combinations.** Arm (b) is `--hnet-bidir-enc`. Arm (c)
is `--hnet-bidir-enc-reversed`. Arm (d) is `--hnet-bidir-enc
--hnet-bidir-enc-both`. Verified in
`scripts/cpu-screen/run-185-screen.sh` (BFLAGS / CFLAGS /
DFLAGS). The leaky control is (b) +
`--hnet-bidir-enc-leaky` (see deviation (a)).

**Grad probe.** `probe_185_grad.py` — PROBE PASS, exit 0
(`logs/probe-185-grad.log`). Params 875,120 on all four arms.
Init logit diffs: (a)-vs-(b) 1.4662, (a)-vs-(c) 1.5056,
(b)-vs-(c) 1.3176, (b)-vs-(d) 0.4451 — all > 0 (the backward
summary moves the rep; the backward rep is not the forward
rep, else (c) would BE (a); the stage-2 backward pass
engages). Flags-off bit-identical to (a) on all three arms
(0.000e+00). Engagement at init: (b)/(c)/(d) fwd 8.6932, bwd
8.6984, ratio 1.0006; (d) stage-2 fwd 17.7170, bwd 17.6084 —
every bwd norm > 0 (the spec's falsifier does not fire).
`_bidir_reps` isolation: changing a char in a later chunk
moves that chunk's bwd rep (diff 0.0680) and not an earlier
chunk's (diff 0.000e+00). Backward-path grad contribution:
same batch/seed, one backward each — encoder grads (a) 0.5245
vs (b) 0.5766, max |diff| 0.0151 > 0, all trunk grads nonzero.
ablate_bwd restores (a) exactly (0.000e+00). 5-step losses
decrease on all four arms: (a) 8.937 → 5.663, (b) 9.155 →
5.790, (c) 8.930 → 5.648, (d) 9.159 → 5.795; super-chunks (a)
2.38, (b) 15.88, (c) 2.38, (d) 16.00 — all > 1.5 (see
deviation (g)). Flag validation raises on all four undefined
combinations (both without bidir, reversed + bidir, reversed
+ both, leaky without bidir). Regression re-run:
`probe_184_grad.py` still PASSES with identical numbers
(7.237 → 5.142, λ 0.1192; `logs/probe-184-rerun-185.log`) —
the shared edits did not touch the 184 build.

**Leak gate.** All four arms PASS at worst diff exactly
**0.000e+00** — (a) `--hnet2`, (b) `--hnet-bidir-enc`, (c)
`--hnet-bidir-enc-reversed`, (d) `--hnet-bidir-enc
--hnet-bidir-enc-both` (`logs/leak-185-{a,b,c,d}.log`).
Leaky controls FAIL: (b)+leaky **1.571e+00**,
(d)+leaky **1.617e+00** (`logs/leak-185-leaky-{b,d}.log`).
Gate not blind.

**Smoke30s** (d=64, batch 8, 30 steps, seq-64, seed 0;
`results/verify-185-*.json`): ctrl **14.2867** exact (488,426
params); (a) **13.9129** exact (875,120, 1.345 s/step); (b)
**14.1839** (875,120, 1.220 s/step = 0.91×, fwd 10.054, bwd
11.553, ratio 1.149, post_ce 2.6711, rest_ce 2.5960,
ablate-bwd val 14.0925, gap −0.0913 ppl); (c) **14.2100**
(875,120, 0.889 s/step = 0.66×, fwd 10.713, bwd 12.319,
ratio 1.150, post_ce 2.6889, rest_ce 2.5758, no ablation —
correct, it runs on (b) legs only); (d) **14.0902** (875,120,
1.190 s/step = 0.88×, fwd 10.106, bwd 11.624, ratio 1.150,
stage-2 fwd 22.961, bwd 21.113, post_ce 2.6635, rest_ce
2.5924). All inside the 3.0× bound (see deviation (f)). The
post/rest CE instrument identity holds exactly on all four
arms (|weighted mean − val CE| = 0.0000, bar < 0.05). Mean
chunk lengths at smoke: (a) 2.82, (b) 2.72, (c) 3.30, (d) 2.74
— the router is untouched and nothing moves by > 0.5 chars
(the spec's watch threshold does not fire). The (a) post
CE (2.6513) sits above its rest CE (2.5803) as expected —
post-boundary positions ARE harder on the control, so the
instrument measures something real.

**Screen script.** `scripts/cpu-screen/run-185-screen.sh`
(26,428 bytes, `bash -n` clean, summary heredoc compiles),
modeled on `run-184-screen.sh` (5 smokes + 16 legs = 21 result
files: arms (a)/(b)/(c)/(d) × seq-64 (800 steps) / seq-256
(200 steps) × seeds 0/1, with the protocol-v2 source +
`screen_protocol_assert` at the top; `$SCREEN_SEQ64_STEPS`
(800) / `$SCREEN_SEQ256_STEPS` (200) / `$SCREEN_BATCH` (8) —
no hardcoded step counts or batch; the smoke-assertion blocks
(incl. the bidir instrument identity, the param-match and the
3.0× cost checks) were run against the local verify JSONs and
pass; the summary block prints the per-screen bars, the
replication-anchor diffs ((a) vs 6.2737 / 6.9980, ±0.10,
print-only as in `run-169-screen.sh` — the driver adjudicates
them), the (b)-vs-(a) / (b)-vs-(c) / (c)-vs-(a) / (d)-vs-(b)
gaps, the 163(c) config-to-beat lines, the per-arm
post-boundary CE means with the (b)-vs-(a) post-boundary gap
at both screens, the ablation-gap means, and the step costs).
Launch-spec requirement: `scripts/cpu-screen/screen-protocol.sh`
must be in `sync_files` (plus `prototypes/torch_lab/hnet.py`,
`prototypes/torch_lab/train_hnet_charlm.py`,
`prototypes/torch_lab/probe_185_grad.py`,
`scripts/leak-check.py`, `scripts/cpu-screen/
run-185-screen.sh` — the 181 lesson: the sync set must list
EVERY file the impl touches). No full screen run locally — the
screen is dispatched next by the driver. No screen launched by
this impl.

**Params.** (a) 875,120; (b) 875,120; (c) 875,120; (d) 875,120
— param-matched by construction on all four arms, as the spec
predicted.

**Spec deviations.**
- (a) The leaky control reuses the model's existing `leaky`
path (both stages read the chunk AFTER the one containing t)
rather than a new containing-chunk read. At init the router
chunks at ~every position, so a containing-chunk read is not a
leak at init — that chunk ends at t and the gate would pass on
it (the Dec 2 lesson documented in `_downsample`). The
implemented control is strictly stronger than the spec's
"decoder reads the current chunk's rep" and must FAIL the gate
(measured 1.571 on (b), 1.617 on (d)). The spec's stated
purpose — the gate must see a leak through the bidir path —
is satisfied by the stronger control.
- (b) Arm (c) "runs backwards only" refers to the REP, not
the router input: the forward encoder still runs to produce
the router boundaries (boundaries identical across arms, so
(b)-vs-(c) separates balance from completeness with nothing
else moving). The alternative — the router reading the
backward states — would confound boundaries with reps and
break the separation the arm exists for. The forward run's
output is not used as a rep on (c).
- (c) The backward pass runs as a fresh batched call of the
same encoder blocks over the reversed-within-chunk sequence
(one padded (B, T, d) tensor; positions outside any chunk map
to themselves), NOT via per-position state-reset plumbing in
the shared mixer code. The reset is by construction: the S4D
state h and the lattice z are zero-init per call, so every
chunk's backward summary depends only on that chunk's chars
(probe-verified directly: later-chunk char moves its own
chunk's rep, 0.0680, and not an earlier chunk's, 0.000e+00).
No changes to `models.py` or `lattice.py`. The spec's
mechanism ("run the same Enc over the reversed chunk") is
exactly this; the batched form is the implementation, recorded
so the driver knows no shared code was touched.
- (d) The screen script is modeled on `run-184-screen.sh`
(local runner, `./venv/bin/python`) per the task, not
`run-183-screen.sh` AWS fire-and-forget as the spec's Screen
section says. The script is machine-agnostic (repo-relative
paths); only the python path differs on the instance
(`$HOME/venv/bin/python`, as in run-183). Launch location is
the driver's call.
- (e) The post-boundary CE instrument runs in `_eval_lm` on
every arm including (a) — the verdict compares (b) against
(a) on it, so the fields are present on all legs, not just
bidir legs. Extra result-JSON fields beyond the spec's list:
bidir_bwd_fwd_ratio, bidir_fwd_norm2 / bidir_bwd_norm2 (the
stage-2 norms on (d)), bidir_post_boundary_n / bidir_rest_n
(the counts, so the screen can verify the instrument identity).
- (f) The local step-cost ratios are contention-distorted and
NOT trustworthy as measurements: (b) 0.91×, (c) 0.66×, (d)
0.88× vs the (a) smoke — faster than the control despite the
added backward pass, which is impossible for real extra work.
The (a) smoke ran at 1.345 s/step vs 184's 0.779 s/step on the
same VM, i.e. the VM was heavily contended during these
smokes. The ratios are inside the 3.0× bound, so the screen
proceeds; the bound is re-checked on the screen machine (183
lesson: the instance re-measure is ground truth — if it
contradicts the bound by > 10%, re-base the bound from the
instance measurement, do not kill on the estimate).
- (g) Smoke-scale observations, not adjudicable: (b) trails
(a) by 0.27 at 30 steps (14.1839 vs 13.9129) and the (b)
ablation gap is −0.0913 ppl (zero-bwd beats full (b) at 30
steps); post-boundary CE is slightly worse on (b) than (a) at
smoke (2.6711 vs 2.6513). Same caveat as 170's deviation (e):
30-step observations; the screen's legs adjudicate.
Super-chunks at 5 steps split (b)/(d) 15.88/16.00 vs (a)/(c)
2.38 — the bidir rep moves the stage-2 chunking early in
training; by 30 steps the mean chunk lengths have settled
near (a)'s (2.72/2.74 vs 2.82), so it reads as a transient,
not a router break.
- (h) Composition notes for undefined combinations (no 185
arm uses them): the bidir replacement is applied BEFORE the
VQ block, so VQ — if ever combined — would quantize the
combined rep; the backward run passes state_decay /
content_class through the reversal gather when the 177/178
flags are live, and passes the same kwargs to the loop2
blocks as to the pass-1 blocks (the forward applies the decay
only in the first pass); init_state is deliberately NOT passed
to the backward run (a carried cross-window state would seed
the first chunk's backward summary with the previous window);
the forward run's mixer last_state stashes are saved and
restored around the backward run so get_recurrent_state still
returns the forward run's states.

## Screen

scripts/cpu-screen/run-185-screen.sh (modeled on
run-184-screen.sh — local runner, ./venv/bin/python, per the
task; the spec's earlier AWS fire-and-forget wording is
superseded by deviation (d) — the script is machine-agnostic,
so the same file runs on the CPU instance if the driver
launches it there): control smoke30 (comp101 perblock, must
reproduce 14.2867), H-Net smoke30 (must reproduce 13.9129),
leak gates (a), (b), (c), (d) must PASS, leaky (b) must FAIL,
grad probe, (b)/(c)/(d) smoke30s (bidirectional diagnostics
present, params 875,120, step-cost bound 3.0x vs the (a)
smoke), then Screen A (seq-64, 800 steps) + Screen B (seq-256,
200 steps), arms (a)/(b)/(c)/(d), seeds 0 + 1, --eval-every
100, protocol-v2 tokens-matched (409,600 chars/leg). 21 result
files (5 smokes + 16 legs). Expected ~2–2.5h local. Sync set
must list EVERY file the impl touches (181 lesson — the
launch spec's sync list is hand-maintained and still the most
common launch failure mode): prototypes/torch_lab/hnet.py,
prototypes/torch_lab/train_hnet_charlm.py,
prototypes/torch_lab/probe_185_grad.py, scripts/leak-check.py,
scripts/cpu-screen/run-185-screen.sh, and
scripts/cpu-screen/screen-protocol.sh. The screen agent must
md5-verify the full sync list on the instance before launch.

## Verdict (to be filled by the driver)
