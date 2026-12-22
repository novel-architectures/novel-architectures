# Candidate 145 — HGRN2: gated linear RNN with state expansion + hierarchical forget bounds (hgrn2)

> Numbering note: numbers verified free before writing — the list ends at 144. 145 is the next free number. HGRN2 was held back from the 141–144 batch as the first alternate (Q-design-141 note); this is that alternate, promoted now.

## Name
HGRN2 — a gated linear RNN whose forget gate has a learnable lower bound that rises monotonically with depth (lower layers forget fast, upper layers remember long), and whose input gate is an outer product that expands the recurrent state from a vector to a matrix with no extra parameters

## Core mechanism (in plain words)
Per layer, a gated linear recurrence h_t = λ_t ⊙ h_{t−1} + (1 − λ_t) ⊙ (input term), where the forget gate λ_t = lower_bound_layer + (1 − lower_bound_layer) · σ(f_proj(x_t)). The lower bound is a per-layer constant that increases with depth: the bottom block is forced to forget fast (character/morpheme scale), the top block is allowed to remember long (discourse scale). HGRN2's change over HGRN1: the input gate's element-wise product becomes an **outer product** of the gated input with a key-like projection, expanding the recurrent state from d to a d×expansion matrix *without adding parameters* — the model becomes a form of gated linear attention, trainable with a chunkwise scan. A short causal convolution (kernel 4) sits before the projections, as in the FLA implementation.

At this scale the mechanism is a mixer swap in the 143 position: the HGRN2 cell replaces the TwoHop read mixer in BOTH recall blocks (the TTT layer, the lattice, the stack column and the perblock readout are untouched, so the screen isolates the mixer). With 2 recall blocks the hierarchy maps directly: block 0 lower bound 0.0, block 1 lower bound 0.9. Heads 4 (head_dim 16 at d=64), expansion 32 per head (state 16×32 per head — kilobytes). Sequential scan in pure PyTorch; at T ≤ 256 and d=64 no chunkwise kernel is needed. Real arithmetic only — never call torch.exp (or other transcendentals) on a complex tensor in a hot loop (141 lesson).

## Why it could beat a transformer
- It bakes a hierarchy of timescales into the architecture with no chunker and no extra parameters — the same intuition as H-Net's multi-resolution hierarchy, but as a smooth, per-layer decay schedule instead of a discrete chunking decision. At 44M it is the strongest small-scale WikiText-103 result in the deep-research set (HGRN2 23.10 vs Transformer 24.40; primary table gives 23.81 for the 2d-state variant, so quote 23.8–23.1 as a range).
- It attacks an axis no passing candidate has attacked: *per-layer timescale assignment*. Every candidate so far gives every layer the same memory behaviour; this one says the bottom layer should forget and the top layer should remember, by construction rather than by learning.
- The state expansion is exactly the kind of free capacity that matters when d=128: a matrix state at the parameter cost of a vector state.

## What it would fail at
- **The 143 overlap, stated honestly.** Candidate 143 killed matrix memory as a screen-scale claim: its 16×16 matrix state collapsed toward rank-1 (end-of-training rank 2.33–2.81, down from 7.96 at init) and the vector-state ablation *beat* the full matrix at both screens. HGRN2's state is also an outer-product matrix state. If HGRN2's rank collapses the same way and the vector ablation wins again, this candidate dies the same death and the matrix-state line stays closed — the spec's verdict rule is written so that outcome kills it, not so that it can be waved away. What is *different* from 143, and the only reason this is a candidate at all: 143's matrix had a flat, learned forget gate with no depth structure; HGRN2's claim is the *hierarchy* (lower bounds rising with depth), testable independently of the matrix via the flat-hierarchy ablation below. If the hierarchy ablation loses by > 0.2 while the vector ablation wins, the hierarchy is real and the matrix is not — a narrowed claim, recorded as such.
- The second failure mode is the hierarchy being decorative: the learned σ(f_proj) term can override the lower bound (λ_t ranges over [lower_bound, 1)), so the model can learn to forget fast at the top anyway. The per-block mean-λ diagnostic is the test: if block-1 mean λ is not clearly above block-0 mean λ at end of training, the hierarchy never engaged.
- The third failure is the 131 lesson applied to a new mixer: the mixer is not the bottleneck, and the TTT state already covers the long range. A gated linear RNN that ties the control is a kill, not a near-miss.

## What would falsify it (a test that could kill it)
- Protocol: char-LM CPU screen only — MQAR cannot separate comp101 variants (control saturated at 99.96% held-out at 64 distinct pairs), so no MQAR bar is set.
- Leak gate (mandatory, first): run `scripts/leak-check.py` with the new flag and verify PASS (worst diff exactly 0.0, never loosened). The leak suspects are the short conv (kernel 4, must be causal — a conv that reads x_{t+1} leaks exactly like 143's) and the scan (causal by construction, but the gate verifies it, it does not assume it). The leaky control must actually leak: a variant whose conv reads x_{t+1} must FAIL the gate, or the control is blind (see the --hnet2 lesson in LESSONS.md). If the gate fails with the flag on, the implementation touched something it shouldn't have.
- Screen A (mandatory, seq-64, 200 steps, seed 0 + seed 1): `bash scripts/cpu-screen/run_cpu_screen.sh hgrn2 --mixer-hgrn2 --hgrn2-heads 4 --hgrn2-expansion 32 --hgrn2-conv 4`. Bar: two-seed mean val ≤ 7.76, i.e. beat the perblock seq-64 control mean 8.265 by > 0.5. A tie is a kill.
- Screen B (mandatory, seq-256, 200 steps, seed 0 + seed 1): same flags via the seq-256 wrapper. Bar: two-seed mean val ≤ 6.46, i.e. beat the perblock seq-256 control mean 6.956 by > 0.5.
- Flat-hierarchy ablation (mandatory, 4 legs — seeds 0 + 1 at both seqs; both blocks lower bound 0.5, same build, same params): the hierarchical version must beat the flat version by > 0.2 val ppl at both screens. If it does not, the hierarchy is decoration — kill as a hierarchy claim even if a screen passes.
- Vector-expansion diagnostic (mandatory, 2 legs — seeds 0 + 1, seq-64 only; expansion 1, i.e. the outer product collapses to the diagonal / vector state, same gates and projections): report the gap either way. If the vector version beats the full matrix (the 143 outcome), the matrix is not the mechanism — kill as a state-expansion claim even if a screen passes, and record the hierarchy result separately. If the full matrix beats the vector by > 0.2, the expansion is doing work.
- Per-block decay diagnostic (mandatory, report at both screens): mean λ per block at end of training. Block 1 (lower bound 0.9) must sit clearly above block 0 (lower bound 0.0) — if the two means are within 0.05 of each other, the hierarchy never engaged and the claim is narrowed to WEAKENED PASS even if the screens pass. State-rank diagnostic (mandatory, report): end-of-training state rank per head — must hold > 1 and not fall from init the way 143's did (7.96 → 2.33–2.81). If rank collapses toward 1, the matrix is a vector in disguise (the 143 failure mode, recorded as such).
- Step-cost diagnostic (mandatory, report): step cost relative to control. The sequential scan at this size should be ~1×; if it exceeds ~2×, record it — a pass at 2× cost is a different claim than a pass at 1×.
- Verdict rule: passes both bars and beats the flat-hierarchy ablation by > 0.2 at both screens and beats the vector diagnostic by > 0.2 at seq-64 and the hierarchy engaged (block-1 λ clearly above block-0 λ, rank holds) = PASS, propose GPU proof (d=128, 1500 steps, seq 128, bar beat H-Net 3.713). Passes the bars but the hierarchy ablation is flat = WEAKENED PASS (HGRN2 helps as a mixer, hierarchy unproven), GPU proof still proposed but the claim is narrowed. Any screen ties = KILLED. Vector beats full matrix = KILLED as a state-expansion claim (hierarchy result recorded separately). Ablation flat = KILLED as a hierarchy claim even if a screen passes.

## Prototype plan
- New module (e.g. `prototypes/torch_lab/hgrn2.py`): `HGRN2Cell` (per-head gated linear recurrence with lower-bounded forget gate, outer-product state update, causal conv-4 before projections) + `HGRN2Mixer` (the mixer-swap wrapper in the 143 position). Flags `--mixer-hgrn2`, `--hgrn2-heads 4`, `--hgrn2-expansion 32`, `--hgrn2-conv 4`, `--hgrn2-flat` (flat-hierarchy ablation: both blocks lower bound 0.5), `--hgrn2-vector` (expansion 1), `--hgrn2-leaky` (Stage 1 control: conv reads x_{t+1}).
- Screen script `scripts/cpu-screen/run-145-screen.sh` modeled on `run-143-screen.sh` (smoke30 + seq-64 seed0/1 + seq-256 seed0/1 + 4 flat-hierarchy legs + 2 vector legs = 12 result files). Stash diagnostics (`last_hgrn2_lambda_block0`, `last_hgrn2_lambda_block1`, `last_hgrn2_state_rank`, `last_hgrn2_gate_range`) on the trainer for the result JSON.
- Cost: local CPU for impl; AWS CPU instance for the screen. Step cost ~1× control expected (sequential scan, d=64, T ≤ 256). No Kaggle.
- Param budget: expansion adds no parameters (the outer product reuses the existing projections); the two mixers replace TwoHop, so the count should land near the control's 488,426 — report the count from the result JSON. If it lands > 10% above the control, the verdict rests on the ablations (same build, same count), not the perblock bar.

## Sources
- HGRN2: Qin et al., "HGRN2: Gated Linear RNNs with State Expansion", arXiv:2404.07904, https://arxiv.org/html/2404.07904v1 .
- Deep-research report §6 (ranked #6): ~/workspace/research_notes/novel-architectures-deep-research-20261203-0115/report.md.
- Nearest neighbours in this run — and why this is different from each: 143 (xLSTM mLSTM — also an outer-product matrix state, killed when its rank collapsed and its vector ablation won; HGRN2 differs in the hierarchical forget-gate lower bounds, which 143 did not have, and the verdict rule tests that difference directly); 131 (Hyena — a mixer swap, closed; HGRN2 is a stateful recurrence, not a convolution); 132 (two-level fast-weight memory — a second state at a second timescale; HGRN2 is one state with a depth-graded decay, not two states); 26 (Gated DeltaNet, killed — a delta-rule associative write; HGRN2's write is a gated outer product with no delta/error term).

## Honest expectations
Low-moderate prior, and the lowest in this batch on the matrix half of the claim — 143 is a fresh, direct negative on outer-product matrix states at exactly this scale, and the honest expectation is that HGRN2's rank collapses the same way. The hierarchy half is the live part: no candidate has graded memory timescales by depth before, and the flat-hierarchy ablation will say within one screen whether that idea is real. If the hierarchy wins and the matrix loses, that is still a useful narrowed result — it tells the next design to put the hierarchy on a vector state.

## Implementation notes (Dec 3 2026, Q-impl-145 — local CPU only)

Code (all in the local repo; the screen runs from
`scripts/cpu-screen/run-145-screen.sh` on the AWS CPU instance):
- `prototypes/torch_lab/hgrn2.py` — `HGRN2Cell` +
  `HGRN2Mixer` (the module; full design + deviation record in
  its docstring).
- `prototypes/torch_lab/comp68.py` — `mixer_hgrn2` /
  `hgrn2_heads` / `hgrn2_expansion` / `hgrn2_conv` /
  `hgrn2_flat` / `hgrn2_vector` / `hgrn2_leaky` kwargs, the
  HGRN2 mixer in BOTH recall blocks, per-block lower bound
  (block 0 lb 0.0, block 1 lb 0.9; flat 0.5 / 0.5).
- `prototypes/torch_lab/comp85.py` — the same kwargs threaded
  through, exclusivity (no TTT swap, no mixer_hyena, no
  mixer_mlstm), `hgrn2_diag()` (per-block mean lambda, mean
  gate range, mean state rank).
- `prototypes/torch_lab/train_comp85_charlm.py` — the seven
  flags, checkpoint namespace (`-mixerhgrn2`, `-flat`,
  `-vector`, `-leaky`), result-JSON diagnostics
  (`last_hgrn2_lambda_block0` / `last_hgrn2_lambda_block1` /
  `last_hgrn2_gate_range` / `last_hgrn2_state_rank`).
- `scripts/leak-check.py` — the seven flags on the comp101
  path, docstring + printout.
- `prototypes/torch_lab/probe_145_grad.py` — grad probe.
- `scripts/cpu-screen/run-145-screen.sh` — the screen (12
  files; see below).

Spec decisions the spec left open / deviations from the spec:
(a) POSITION. `--mixer-hgrn2` replaces the TwoHop read mixer
    in BOTH recall blocks and KEEPS the TTT layer — the 131
    Hyena / 143 mLSTM precedent, and the meaning the
    `--mixer-` flag prefix already has in this codebase. The
    lattice, the TTT block, the stack column and the
    perblock readout are untouched, so the screen isolates
    the mixer. This is a DIFFERENT position from any
    HGRN-as-TTT-swap (none exists in this run); if the
    screen passes, the GPU proof it proposes is a genuinely
    new test.
(b) RECURRENCE FORM. The spec's formula is implemented
    literally: lam_t = lb + (1 - lb) * sigmoid(fgate(x_t))
    per-head scalar, S_t = lam_t * S_{t-1} + (1 - lam_t) *
    outer(k_t / sqrt(E), v_t), o_t = q_t^T S_t. The (1 - lam)
    factor IS the input gate — there is no separate input
    gate, exactly as the spec's h_t formula has it. The
    q/k projections live in the expansion dim E per head
    (q_t, k_t in R^E, v_t in R^DH, S in R^(E x DH)), which
    is the paper's form (gated linear attention). The state
    is scaled by 1/sqrt(E) on the k side (the q.k geometry
    is E-dimensional); the paper's chunkwise form is NOT
    implemented — the sequential scan is the reference form
    and at screen scale (T <= 256) it measures ~0.9-1.0x
    the control step cost, so chunkwise would buy speed,
    not correctness. It stays a scale optimisation. All
    arithmetic is real (the 141 lesson — no complex tensors
    anywhere).
(c) NORMALIZER. The paper has no mLSTM-style normalizer
    state n; the implementation follows the paper — no
    denominator. The readout goes through a per-head
    LayerNorm over DH (the mLSTM mixer's outnorm), which
    bounds the output instead. Documented as a design
    decision, not a deviation: the spec names no
    normalizer.
(d) FORGET GATE INPUT. The spec writes sigma(f_proj(x_t))
    — the gate is a Linear(d, nh) on the conv'd block
    input, NOT on concat[q, k, v] (the mLSTM pattern). The
    gate therefore sees the same input the projections see.
    Default init, bias 0: at step 0 lam ~= lb + (1 - lb) *
    0.5, alive in both blocks, and every gate weight gets
    gradient (verified in the probe) — no double-zero trap.
(e) VECTOR ABLATION PARAM COUNT. Unlike 143's vector
    ablation, this one does NOT share the full model's
    parameter count: the q/k projections resize with E
    (d -> nh*E), so the vector arm (E=1) is 32,240 params
    LIGHTER than the full model at d=64 (475,838 vs
    508,078; -2.6% vs control). The alternative — keep
    full-size q/k projections and use only one component —
    would leave dead parameters in the vector arm, which is
    worse. The confound runs AGAINST the vector arm: a
    vector win is a win at fewer params, and a full-matrix
    win over the vector by > 0.2 must be read with the
    +6.8% param advantage in mind. The probe asserts the
    two counts separately (it does NOT assert equality,
    unlike 143's probe).
(f) LAMBDA DIAGNOSTIC SCOPE. The per-block mean lambda is
    the mean over batch, time AND heads on each forward
    (the mLSTM gate mean was last-step only). The hierarchy
    test compares the two per-block means at end of
    training, so averaging over time is the right scope —
    a last-step-only mean would be noisier and would miss
    the gate's behaviour across the sequence. State rank is
    still last-step (the state at end of training, as the
    spec requires).
(g) SCREEN FILE COUNT. The script produces exactly the
    spec's 12 files: ctrl smoke + hgrn2 smoke + 4 primary
    + 4 flat (2 seeds x 2 seqs — the two-seed mean is
    needed for the > 0.2 gap at both screens) + 2 vector
    (seq-64, 2 seeds). The spec's "4 legs" for the flat
    ablation is read as one run per seed per screen,
    matching the spec's own count of 12.
(h) COST. The spec estimates ~1x control step cost. The
    measured grad-probe step is 1.26-1.40 s/step vs control
    ~1.4-1.5 s/step — the estimate is right. The screen's
    cost bound is 2.0x (the 143/144 script's bound): it
    catches a pathological build, not the estimate.

Local verification (all Dec 3 2026, local CPU, before the screen):
- Leak gate: PASS worst diff 0.0 on the full config, the
  flat arm, and the vector arm. Leaky control
  (`--hgrn2-leaky`, the conv reads x_{t+1}): FAIL — worst
  diff 2.889 (cut t=8: 2.889, t=24: 2.283). Gate not blind.
  (The bare no-flags leak-check FAIL at ~1e-04–3e-04 is the
  known pre-existing baseline artifact — see the 142/143
  driver notes — not a 145 leak; the gate is run with the
  model's actual flags.)
- Grad probe (`probe_145_grad.py`): PASS. Params 508,078
  (full / flat / leaky), vector 475,838. Per-block lambdas
  separate at init (block 0 0.4623, block 1 0.9486 — the
  hierarchy is in the forward pass) and the flat arm is
  flat (0.7311 / 0.7430, both ~0.75). q/k/v, the
  forget-gate weights AND biases in BOTH blocks, every conv
  tap (all nonzero), and the head all get gradient at step
  0; loss 7.598 -> 2.996 in 5 steps (same batch); lambda
  block0 0.4623 -> 0.4635, block1 0.9486 -> 0.9474, state
  rank 6.1199 -> 4.7359 over the 5 steps; flat / vector /
  leaky arms all move the logits at init and diverge from
  the trained full model after 5 steps. Zeroing the
  recurrent state (via the k write, S identically zero)
  moves the logits by 3.161 — the state carries signal.
  The leaky arm's trained same-batch loss is 1.191 vs the
  full model's 2.996 — it trains far better on the same
  batch because the conv hands it x_{t+1}, which IS the
  target: independent confirmation the leaky control
  genuinely leaks (the 143 pattern, where the leaky arm
  reached 1.528 vs 3.317).
- Smoke30: control 14.2867 (reproduces exactly); HGRN2
  13.7860 at 0.86x step cost (1.287 vs 1.493 s/step — the
  spec's ~1x estimate is right, slightly cheap); flat
  14.1662 (between control and full at 30 steps — noise at
  this length, no signal); vector 13.9762 (also between —
  noise). Diagnostics flow into the result JSON: full smoke
  lambda_block0 0.4405, lambda_block1 0.9447 (separated by
  0.50 — the hierarchy is in the forward pass after 30
  steps), gate range 0.3804, state rank 3.6790 (down from
  6.12 at init — falling early, still > 1; the screen's
  end-of-training rank is the real test of the spec's
  rank-collapse failure mode). Flat smoke lambdas 0.7196 /
  0.7197 — flat to 0.0001, as designed. Vector smoke rank
  12.6312 (the |s| effective rank, scale up to 16 — the
  vector state holds its rank; the full matrix at 3.68 is
  the one to watch).
- Preview leg (one 200-step seq-64 seed0 leg, NOT a verdict):
  val 8.1193 / test 8.1718, val@100 9.563, 0.894 s/step.
  For context the perblock seq-64 control mean is 8.265 and
  the bar is 7.76 — one seed beats the control mean by 0.146,
  far short of the 0.5 bar (and better than 143's preview,
  8.2132 / +0.052). End-of-preview diagnostics: lambda_block0
  0.4254, lambda_block1 0.9404 — separation 0.515, far above
  the spec's 0.05 engagement bar: the hierarchy engaged and
  HELD through 200 steps (block 0 drifted down from 0.46 at
  init toward faster forgetting, block 1 stayed at ~0.94).
  Gate range 0.423 (wide). State rank 3.6519 — down from 6.12
  at init, but FLAT from smoke30 (3.6790 at 30 steps) to 200
  steps, unlike 143's continued fall (7.96 -> 5.44 in the
  probe -> 2.71 at 200 steps): HGRN2's rank stabilises early
  rather than collapsing through training, and 3.65 sits
  above 143's end-of-training 2.33–2.81. The screen's
  end-of-training rank across all four primary legs is still
  the real test. Result:
  `results/verify-145-preview-seq64-seed0.json`.
- The full screen (Q-screen-145) is NOT run here — the driver
  dispatches it from `run-145-screen.sh`.

## If it fails
Salvageable piece: if the hierarchy ablation wins by > 0.2 at both screens while the full model ties or loses (i.e. the hierarchy is real but the matrix state drags it down), record **hierarchical forget-gate lower bounds as a component** — a per-layer decay schedule that can be bolted onto the vector-state mLSTM mixer (143's salvageable piece) or onto H-Net's global stage, with no extra parameters. If the hierarchy ablation is flat, there is nothing to salvage — depth-graded decay does not help LM at this scale, and the matrix-state line stays closed with 143.
