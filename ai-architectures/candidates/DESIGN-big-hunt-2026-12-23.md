# DESIGN (unnumbered, driver assigns) — BIG HUNT, Dec 23 2026
Thomas order: "find something big, it needs to be huge."
Design only. Do not launch/number from this file; driver owns
numbering, STATE, QUEUE. Nothing here preempts 379 verdict.

Champion reference: longghost384 3.1650 (6000-step ghost KD,
d384 H6 dk32 dv64 10blk, ternary SwiGLU h528, bf16 tied emb
vocab1153, cap 3,442,470B actual coded, state 122,880 floats).
379 HORIZON-4X (12000 steps) running, predicted +0.045, P~70%.
Mechanism screens 374-377 washed/killed at 3000 steps. Horizon
recipe is where the gains are: 3000->6000 bought +0.119.
Bands standard: PROMOTE seed0 >+0.01, PASS 2-seed mean
>+0.0235 + abs gate (champ+0.0235), KILL seed0 <-0.01.
Noise SD 0.01177. Gates: leak0, packed-match, coder roundtrip,
actual coded <=cap+disclosed entropy noise, VERIFY_ONLY first.

## TOP PICK — OCEAN GHOST (data scaling, the untested axis)

### The arithmetic nobody has priced
Batch 32 x seq256 = 8,192 chars/step. 6000 steps = 49.2M chars
seen. WikiText-2 train is ~10.9M chars. The champion has
already read its entire training set ~4.5 times. 379 at 12000
steps reads it ~9 times. Horizon gains (+0.119 per doubling)
are being bought by re-reading the same 10.9M chars harder.
Every mechanism screen since 330 was judged inside that
data-starved regime. The one axis never scaled in the champion
line is DATA ITSELF. Scaling laws say loss is jointly bound by
params, compute, and data; we have scaled compute 4x, bytes are
capped, data has never moved. If data is now the binding
constraint, fresh data is the largest ceiling left in the run,
bigger than any mechanism: it changes what every future
candidate trains on.

### Design
oceanghost384: exact champion shape/ledger/recipe. Treatment
is training data only.
- Ocean corpus: ~100-200M chars of fresh English text (FineWeb
  or OpenWebText slice, license-clean), char-level, same
  vocab1153 mapping (unseen chars -> unk exactly as WT2 path).
- DECONTAMINATION IS THE WHOLE GAME: WikiText-103 contains
  WikiText-2 articles and is BANNED as ocean source. Ocean
  must be n-gram decontaminated against WT2 valid+test
  (13-gram char overlap removal, report removed fraction,
  hash manifest). Any leak-gate failure = void, not kill.
- Arm A (PRIMARY, compute-matched, crownable): total student
  steps = then-champion horizon H (12000 if 379 passes, else
  6000). Split 75% ocean pretrain (CE+KD from teach512 trained
  on ocean, discarded) then 25% WT2 ghost finetune, single
  WSD schedule across both phases (no restart spike), same
  peak lr, same batch/seq. Control: then-champion recipe
  in-leg, H steps WT2 only, shared seed/batches for WT2 phase.
  This is fully compute-matched: same steps, same bytes, only
  data freshness differs. No disclosure asterisk needed.
- Arm B (diagnostic seed0, compute-unmatched disclosed):
  H ocean steps + H WT2 steps (2H total). Prices the vessel
  version: train on an ocean offline, ship identical bytes.
  Never crownable off Arm B alone; if B >> A, data+compute
  stack is the vessel bake recipe.
- Diagnostic C seed0: ocean-only, zero WT2 finetune, eval WT2
  val. Prices pure transfer; if C alone beats control, WT2
  training data is actively the bottleneck and every past
  verdict was measured in a data cage.

### Prediction, honest
Arm A gap +0.06, range +0.02..+0.12. P(PASS >+0.0235) ~55%.
Reasoning: 4.5-9 epochs on 10.9M chars at 12.5M params is
deep into diminishing/overfit territory for char LM; fresh
data at equal steps typically buys a large fraction of a
compute doubling. Horizon doubling bought +0.119 with stale
data; fresh data should buy at least half that. Risk: domain
shift (web text vs Wikipedia) eats the gain in 25% finetune;
char-level transfer is usually robust, but WT2 val is
Wikipedia-formatted and format learning is real at char scale.
Arm B predicted +0.10, range +0.04..+0.16.
If Arm A lands at prediction vs a 379 champ ~3.12: ~3.06,
inside 0.06 of under 3.0. Arm B at prediction: ~3.02.
Stacked with embedding-coding depth (alternate 2) this is
the first credible path under 3.0 without a new architecture.

### Fairness protocol
Identical stored shape/ledger/bytes, identical total student
steps (Arm A), identical teacher size/recipe (teach512,
ocean-trained for treatment, WT2 for control — teacher data
matches student phase, disclosed; teacher discarded both),
identical init seed, WT2-phase batches identical across arms,
same lr/schedule shape, same eval (WT2 val tail64, test
reported never gated). Decontamination manifest + leak0 gate
mandatory. Ocean corpus frozen and hashed before leg; no
corpus shopping after seeing results. One split ratio (75/25)
pre-registered; no ratio rescue. If Arm A kills, data axis
closes at this scale and horizon saturation becomes the
story; that negative is itself direction-changing information.

### Cost / ETA
Corpus prep + decontamination: CPU, ~1-2h script work, $0.
Leg at H=12000: seed0 ~55-70min PC (treatment+control+
teachers), full 2-seed ~1.8-2.3h. At H=6000: half that.
Kaggle Dec26 refresh makes 2-seed parallel trivial.
Queue: immediately after 379 verdict + FABRIC slot decision;
this outranks mechanism screens on expected value by ~3x.

### Kill criteria
Arm A seed0 gap <-0.01 clean gates = KILL, data axis closed,
no split/corpus/lr rescue. Gap +0.01..+0.0235 = real but
sub-band: ocean becomes final-bake recipe only, screens stay
WT2. Leak/decontamination failure = VOID, rebuild corpus,
never a verdict. Arm C > control = escalate to direction
check before any further mechanism screening.

## RANKED ALTERNATES

### 2. EMBEDDING CODING + DEPTH AT HORIZON (neutrino steal 1, upgraded)
Int8/five-value coded embedding frees 443-783kB (26% of cap
is bf16 embedding), reinvest +2-3 blocks (12-13blk), run at
then-champion horizon vs then-champion control, not 3000
screen. Depth is proven (325), horizon is proven (373);
untested is depth x horizon interaction. Predicted gap
+0.03..+0.07, P(PASS) ~40%. Collision: 348 factorized emb
killed (structure, not coding), 326 precedent check owed.
Cost: standard leg at horizon. This stacks with Ocean Ghost;
combined ceiling is the under-3.0 path.

### 3. DYNASTY GHOST (iterated born-again distillation)
Student already beats teacher (longghost 3.1650 < teach512
~3.191). Next generation: fresh student, KD from frozen
then-champion itself (same shape) + CE, H steps, vs control
KD from teach512. Repeat generations while each pays.
Born-again networks gain without new data/bytes; here the
teacher improves every generation for free. Predicted
+0.02..+0.05/gen, P(PASS) ~35%, compounding ceiling if
generation 2 also pays. Ghost-tweak cap: this is a recipe
axis like horizon, not a KD schedule tweak; driver must
explicitly exempt or it violates the cap. Cost: one leg/gen,
teacher already trained (cheaper than standard leg).

### 4. MUON-STE + EMA STACK AT HORIZON
349 Muon-STE +0.02171 at 3000 was the closest zero-byte
near-pass in 330-373 history; killed by band, never retested
at horizon where optimizer quality compounds over 4x steps.
Add EMA weight averaging (untested in champion line, free,
typically +0.01-0.03 in char LM) as second arm, factorial
seed0: Muon / EMA / both / control. Predicted best arm
+0.025..+0.05, P(PASS) ~40%. Zero bytes, zero shape change.
Collision: Muon closed at screen scale (147/154, old trunk);
349 reopened it at champion scale with data. EMA collision:
358 soup killed (cross-init interpolation barrier; EMA is
within-run averaging, different object, disclosed).

### 5. FABRIC HOLONOMY AT HORIZON (existing design, re-baselined)
Phase-capacity mechanism, predicted +0.02 P~25% at 3000.
At H=12000 the model has 4x steps to learn reading through
rotation, its stated main risk. Predicted +0.02..+0.04,
P(PASS) ~30% at horizon. Only mechanism alternate with a
scaling story (interference grows with state load). Run
after Ocean verdict; if Ocean passes, FABRIC screens on
ocean recipe.

### 6. SEQUENCE CURRICULUM / STATE LOAD (256 -> 1024)
Train seq1024 (state must hold 4x context), eval seq256
standard + seq1024 diagnostic. Tests whether state capacity
or training context binds; vessel needs long context anyway.
Predicted WT2-val gap +0.00..+0.03, P(PASS) ~20%, but
information value high: a pass redefines training shape,
a kill proves seq256 training is not the cage. Cost ~2-3x
step time at seq1024, use 50% steps token-matched arm +
full arm diagnostic. Collision: 166 transfer lesson
(long-context pretrain poor token spend at screen scale,
disclosed; champion scale untested).

## What was NOT picked and why
- 8x horizon (24000 steps): already the pre-registered 379
  follow-up if 4x pays; not new, and data cage (above) caps it.
- Bigger teacher: 361 killed, student beats teacher now.
- MoE / five-value / looped: neutrino designs, P~12-15%,
  ceilings below alternates 2-4 at proof scale.
- Transformer decider: prices the crown, does not move it.
- New mixer/state mechanisms: 374-377 wash pattern, base
  rate now ~0/20 outside recipe/allocation axes. Mechanism
  lane needs a capacity argument (FABRIC has one; most don't).

## Bottom line for Thomas
Biggest ceiling = OCEAN GHOST. We have scaled compute 4x on
the same 10.9M chars; data is the one axis never touched,
predicted +0.06 compute-matched at 55% pass odds, +0.10
vessel version. Stacked with embedding-depth it is the first
real path under 3.0. Everything else is a smaller bet on a
lane that has been washing for twenty candidates.
