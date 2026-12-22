# Candidate 175 — code-domain ordering screen

> Theory-first candidate (deep formulations, Dec 6, 2026). Direction-174
> option (b) made concrete. **HOLD: do NOT dispatch impl/screen until
> Thomas picks direction (b)** — see "Status" below.
> No AWS touched by this spec. No model change. This is a domain screen:
> the same models, a different corpus.

## Name

Code-domain ordering: does the WikiText ordering flip on code?

## Core mechanism (in plain words)

H-Net beats comp101 on WikiText and loses to comp101 on code. Either the
ordering is a property of the architecture (H-Net is better at prose,
comp101 is better at code — domain-dependent ordering), or the code numbers
are an artifact (999/1500 steps, d=128, a single proof-scale run). This
screen re-measures the ordering at screen scale, on the same code corpus,
with the same protocol-v2 discipline as every WikiText screen. It tests a
fact about the run, not a mechanism in a model.

## Why it matters

- It is the run's largest unexplained fact (direction-174): comp101 **2.4695**
  vs H-Net **2.6910** on code at d=128, 999/1500 steps — do NOT cite as a
  1500-step result — while H-Net wins on WikiText (3.3109 vs comp101's
  code-proof control; WikiText screens put matched H-Net at 6.9980 seq-256
  vs perblock control 6.2737 seq-64, and comp101 loses to H-Net on WikiText
  at proof scale).
- Every mechanism axis is measured (DESIGN-174-scrutiny.md). The data
  domain is the only axis with unmeasured ground under it.
- A domain-dependent ordering changes what the run should optimise for: if
  H-Net's advantage is WikiText-specific, the seq-64 wall may be a property
  of the domain, not of the architecture, and the run's target moves.

## What it would fail at

- The code numbers do not replicate at screen scale: comp101 ties or loses
  to H-Net on code at 800/200 steps → the proof-scale ordering is a
  step-count artifact or a scale effect, and the code puzzle closes as a
  proof-scale-only fact.
- The WikiText-best configs (163(c)/169(c)) close none of the code gap →
  the WikiText stack does not transfer across domains; the code gap is a
  base-architecture difference, not a stack difference.

## Falsifiable prediction

- (b) comp101 beats (a) matched H-Net on code by **~0.15–0.25 at both
  screens** (the 0.22 proof-scale gap, shrunk by screen-scale noise).
- (c) 163(c) and (d) 169(c) land between (a) and (b), or below (a) — the
  open question is whether the WikiText-best configs close *any* of the
  code gap, not whether they beat comp101.

## Arms (protocol v2, tokens-matched, on the code corpus)

- (a) Matched H-Net on code — control, re-measured in this screen. Sets
  the code bars (see below). Expected to reproduce the proof-scale H-Net
  code level only loosely (different steps/scale); the screen's verdict
  uses the re-measured (a), not the cited 2.6910.
- (b) comp101 on code — replication of the proof-scale ordering at screen
  scale. Same trainer/corpus path as the proof-scale code run.
- (c) 163(c) on code — best WikiText seq-256 config (6.3043).
- (d) 169(c) on code — best WikiText seq-64 config (5.9423).

Steps/seeds: seq-64 legs 800 steps, seq-256 legs 200 steps, batch 8,
409,600 chars/leg, seeds 0/1 — protocol v2 exactly, on the code corpus.
21 result files (5 smokes + 16 legs), filenames `cpu-screen-175-*`.

## Bars (computed per screen from the re-measured control — the WikiText bars do NOT apply on code)

- Code seq-64 bar = (a) seq-64 mean − 0.5.
- Code seq-256 bar = (a) seq-256 mean − 0.5.
- The WikiText bars (5.7737 / 6.46) are not used anywhere in this screen.

## Verdict rule

- **LOCATED FINDING** if (b) beats (a) by ≥ 0.10 at BOTH screens
  (ordering flips by domain, confirmed at screen scale). No GPU proof
  follows — this is a direction screen, and its product is the direction
  decision, not a candidate to scale.
- **KILLED as a direction** if (b) ties (within 0.05) or loses to (a) at
  either screen — the proof-scale ordering does not replicate at screen
  scale.
- **INCONCLUSIVE** if the (b)-vs-(a) gap lands in the 0.05–0.10 band at
  either screen. No third seed owed (156/158 precedent) — the question is
  the direction, and a band-sized gap does not decide it.
- Secondary (recorded, not verdict-bearing): whether (c)/(d) close any of
  the (b)-vs-(a) gap, and by how much at each screen. If (c) or (d) beats
  (b), that is a located finding about cross-domain transfer of the
  WikiText stack and is recorded as such.

## Caveat (read before claiming anything)

Next-char code val is **not** code generation. A (b) win means the
*ordering* is domain-dependent — it does not mean comp101 is a better
coding model. The screen's product is "the WikiText ordering does not
generalise across domains", which is itself worth knowing before betting
the run on one domain.

## Protocol-v2 requirements (mandatory)

- `scripts/cpu-screen/screen-protocol.sh` sourced + `screen_protocol_assert`
  at the top of `run-175-screen.sh`; seq-64 legs use `$SCREEN_SEQ64_STEPS`
  (800), seq-256 legs `$SCREEN_SEQ256_STEPS` (200), `$SCREEN_BATCH` (8).
- Leak gates PASS 0.000e+00 for every arm with its actual flags; leaky
  controls must FAIL (gate not blind). Grad probe PASS.
- Smoke30s: control smoke must reproduce the code-control value the impl
  agent measures locally (record it — there is no 14.2867 on code); H-Net
  smoke likewise. Step-cost bound 3.0× vs the code control.
- Replication anchors: (a) is re-measured, so there is no fixed anchor —
  instead the screen reports (a) seq-64/seq-256 means and the driver checks
  they are sane against the proof-scale code levels (2.4695 / 2.6910 at
  d=128, 999 steps — different scale, so a loose check only: same ordering
  of magnitude, not a ±0.10 band).

## Implementation (Q-impl-175, local only)

- Find and verify the existing code-training path — the trainer/corpus that
  produced `results/comp101-code-d128-s1500.json` (999/1500 steps, do not
  cite as 1500-step). Record the exact corpus path, tokenizer/char handling,
  and trainer flags in this file. Do NOT invent a new code corpus: if the
  existing path cannot be found or verified, STOP and report back before
  any screen (167 precedent — an instrument that cannot be validated is
  worse than no instrument).
- Wire the four arms (H-Net, comp101, 163(c), 169(c)) to train on code with
  the same flags as their WikiText screens, changing only the corpus.
  163(c)/169(c) arm flags are those of their WikiText screens.
- `run-175-screen.sh` modeled on `run-171-screen.sh` (21 files). The
  launch spec's `sync_files` must include `screen-protocol.sh` and any
  changed trainer/corpus file.
- Record parameter counts for all four arms, and spec deviations (a)–(h)
  as needed. Local verification only, no AWS touched.

## NOT included (with reasons)

- Code *generation* evaluation (pass@k, HumanEval-style) — out of scope;
  this screen is next-char val on code, the run's existing metric. A
  generation eval would need a new bar and a new harness.
- Training on code then testing on WikiText (or vice versa) — transfer
  across domains is 166's question in a new coat (37% efficiency); this
  screen is within-domain ordering, not transfer.
- Any new architecture — no model change in this candidate by design.

## Status

- **HOLD — pending Thomas's direction call (direction-174 option (b)).**
  Driver: do NOT dispatch Q-impl-175 or Q-screen-175 until Thomas picks
  (b) (or the main agent directs it). Queued as a theory-first candidate so
  the formulation is not lost.
- Cost if run: ~$1.30–1.90, ~2.0–2.3h, 21 files. Budget check at dispatch:
  spent ~$52.23, projected total ~$54.13 — well under the $200 cap.

## Result (fill in only after running it)
