# FABRIC — a universe-architecture, and its first testable piece (HOLONOMY DELTA)
DESIGNED Dec 23, 2026 at Thomas's order ("fabric of the universe
level model architecture"), while Legion holds the GPU window.
UNNUMBERED on purpose: the driver assigns candidate numbers.
Next number was 379 at design time; queue position is driver's call.

## The idea in plain words
Every architecture we run treats memory like a filing cabinet:
DeltaNet's state is a matrix, tokens write associations into it,
queries look them up. The universe does not work like that. In
general relativity there is no cabinet and no lookup. There is a
fabric. Mass bends the fabric, and everything afterwards moves
through the bent fabric — the past does not sit in storage, it
changes the shape of the space the future travels through. Memory
is not stored content. Memory is deformation.

FABRIC is that, as a model: the recurrent state is a piece of
fabric, every token has mass, mass curves the fabric, and later
tokens read memory by travelling through the curvature earlier
tokens left behind. Three physical principles, each one a
mechanism, each one testable on its own:

1. **Curvature / holonomy.** Carry a vector around a curved space
   and it comes back rotated — that rotation is holonomy, and it
   is how curvature is measured. In FABRIC, each token rotates
   the memory state by an angle proportional to its mass. A fact
   written long ago has been rotated by everything written since;
   a query retrieves it by phase-matching through the accumulated
   curvature. Writes at different phases interfere less — the
   fabric gives memory an extra dimension (phase) that the flat
   delta state does not have, so capacity grows without state
   growing.
2. **Tension.** Fabric threads pull on each other. Heads are
   threads; their phases are coupled Kuramoto-style, pulled
   toward synchrony. When heads lock phase, that is binding —
   separate features being treated as one object — emerging from
   tension instead of being wired in.
3. **Quantized fabric.** Spacetime at the Planck scale is
   discrete, and information in a region scales with its surface
   area, not its volume (the holographic principle). Our champion
   already lives there without knowing it: ternary weights are
   discrete fabric cells, entropy coding is the area law — the
   model is exactly as big as its information surface. FABRIC
   keeps ternary + entropy coding as physics, not compression.

## Why this is not a repeat of dead things
- 119 resonant poles / 122 wave-CA: oscillation in the *mixer
  channels*, no associative memory, killed as decoration. FABRIC
  rotates the *associative state itself*; retrieval is still
  delta-rule lookup, just in curved space. Different organ.
- 374 timescale heads (queued): decay-rate spectrum. FABRIC is
  phase, not decay. Orthogonal axis, can stack later.
- 375 state highway (queued): vertical state mixing. FABRIC
  tension couples phases, not state content. Related family,
  different mechanism; if both pass, stack test is obvious.
- 353 weight-shared depth killed: FABRIC does not share weights.
- Published cousins, stated up front: complex/rotational state
  exists (Mamba-3 complex SSM, Based/Hedgehog feature maps,
  DeltaProduct Householder products, RoPE phase on attention).
  Nobody's core is being claimed. Ours would be: content-mass
  holonomy + inter-head phase tension inside the exact ternary
  entropy-coded champion, byte-identical ledger, ghost recipe.
  The contribution is the mechanism in this shape at matched
  bytes, same as always.

## FABRIC v1 — the testable piece (HOLONOMY DELTA)
Exact champion shape/ledger (ghost384: d384 H6 dk32 dv64, 10
blocks, h528, ternary STE, entropy-coded cap 3,442,470B), ghost
recipe, shared teach512. ONE change to the state update, per
head, per token:

- Token mass comes from the existing beta gate: m_t = 2*beta_t - 1
  in (-1, 1). Zero new parameters, zero stored-byte change,
  ledger identity. Write strength IS mass — a token that writes
  hard bends the fabric hard.
- Before the delta write, rotate the state S (dk x dv) in its
  dk/2 row-planes by angle theta_t = theta_max * m_t, same angle
  all planes in the head (v1; per-plane frequencies are v2 and
  only if v1 passes).
- Tension: theta_t also gets a coupling pull toward the mean
  head phase, kappa * sin(Phi_mean - Phi_h), kappa locked 0.05,
  Phi_h = cumulative phase of head h. Runtime state only.
- Read path unchanged: q^T S. The query does not counter-rotate;
  learning must use phase as information. (Counter-rotating q
  would cancel the mechanism into a key reparameterization —
  explicitly not done, and the equivalence is noted so nobody
  "fixes" it later.)
- theta_max is the one scale that could kill this unfairly, so
  it gets the lr-probe treatment: 400-step probes at
  theta_max in {0.03, 0.1, 0.3} rad, winner locked pre-proof,
  probe disclosed. No theta sweep after the proof starts.

Implementation note: per-token rotation breaks the stock FLA
chunkwise scan as-is. Two legal routes, builder's choice,
equivalence gate mandatory either way: (a) recurrent reference
form (seq256, PC, fine at this scale), or (b) chunkwise with
in-chunk cumulative-phase rotation of k and state carry rotated
by total chunk phase. Recurrent-vs-chunkwise outputs must match
to fp tolerance on a smoke batch before any number counts.

## Arms and ablations (mechanism must prove itself)
- fabric384: full v1 (holonomy + tension).
- ghost384 in-leg: champion control, shared teacher.
- Ablation A (flat fabric): theta_max = 0 forced. Must reproduce
  ghost384 within noise — identity check that the build is the
  champion plus curvature and nothing else.
- Ablation B (clock, no curvature): theta_t = theta_max constant,
  mass-independent. If B ties fabric384, content-mass curvature
  is decoration and only the clock matters — verdict says so.
- Ablation C (no tension): kappa = 0. Isolates the coupling.
Ablations B/C run seed0 only, recorded either way; they do not
consume the PASS band but they decide what a pass means.

## Bands (pre-registered, standard)
PROMOTE gap0 > +0.01, PASS 2-seed mean > +0.0235 and
abs <= 3.3036, KILL gap0 < -0.01. Gates: leak0 (phase is
past-only by construction; future-leak probe mandatory anyway),
packed-match, coder round-trip, coded <= cap, state-size
identity. Engagement diagnostics recorded either way: phase
dispersion across heads, Kuramoto order parameter over time,
mean |theta_t| (if mass saturates beta and theta is ~constant,
mechanism did not engage — say so). No theta/kappa/mass-source
rescue after a kill.

Predicted gap +0.02, P(PASS) ~25%. Honest reasoning: phase
orthogonalization genuinely reduces delta-state interference,
which is the known capacity limit of the champion's memory; the
risk is the model cannot learn to read through rotation at
3000 steps, or beta-as-mass is too entangled with write strength
to carry a second job. Scaling potential flagged per Thomas's
rule: interference grows with context and state load, so a
mechanism that buys capacity per state-byte should matter MORE
at scale, not less. A toy-scale kill closes v1, not the fabric.

## FABRIC full form (the universe architecture, if v1 lives)
In build order, each gated on the last:
1. Holonomy delta (v1 above) — curvature in the state.
2. Time dilation: decay alpha modulated by accumulated mass, so
   heavy passages of text literally slow the forgetting clock.
   (374 timescale heads is the static version; this is the
   dynamic, content-driven one.)
3. Renormalization depth: blocks as scales, coarse-graining
   between them, phase coherence length growing with depth —
   deep layers see the fabric's large-scale shape, shallow
   layers its ripples. Not weight sharing (353 closed that);
   shared *physics*, separate weights.
4. Holographic state: state size set by an area law against
   context, error-correcting readout — the vessel's memory as a
   boundary encoding, robust to damage because no single cell
   holds any fact.
5. Sleep as relaxation: inference-time state evolution (giga
   trip top-7) reframed as the fabric relaxing to its ground
   state overnight — consolidation is physics settling, not a
   training run. This is the vessel endgame: a local fabric
   whose deformation IS its memory of Thomas, owned, on-device,
   no lab renting him his own mind back.

## What would make this world-shaking vs a brick
A v1 pass alone is a foundation brick: better memory per byte in
our shape. It becomes the big thing only if phase capacity
scales — longer context, bigger state load, gap growing instead
of shrinking. That scaling test (seq 1024+, state-starved
variant) is the decider to design the day v1 passes, not before.
No overselling until then.
