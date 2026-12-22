# Candidate G201 — Hebbian fast-weight key-value memory (REJECTED at port, not queued)

> Ported by Cosmo, Dec 9, 2026, from the Gemini agent's design #201
> (Google Drive, "Cosmo-Gemini Comms", candidate-201-hebbian-fast-weights).
> Local number G201; the agent's number is 201. The driver's own candidate
> 201 is the char-LM attachment for 200, so agent numbers are G-prefixed
> locally to avoid collision.
>
> **REJECTED at port time — repeats a closed axis. No impl row, no screen
> row, no screen launched, no AWS touched. This file exists so the
> rejection is on the record and the design is not re-proposed.**

## The agent's design (summary, kept for the record)

Give the model a lightweight per-sequence "scratchpad" of fast-changing
associative weights: at each fine-stage or post-chunk layer, project
hidden state h_t into normalized keys k_t, values v_t, and queries q_t
(d_m = 32); maintain an episodic fast-weight matrix M_t ∈ R^{32×32},
init 0; read r_t = M_{t-1} q_t; Oja-normalized Hebbian write
M_t = λ_t M_{t-1} + η_t (v_t − M_{t-1} k_t) k_tᵀ with sigmoid gates
λ_t, η_t from h_t; project r_t back to R^d via a zero-init W_o and add
to the residual stream. Base 169(c), ~12k extra params. Arms: (a)
matched H-Net, (b) 169(c) anchor, (c) 169(c) + Hebbian memory,
(d) write-rate η_t = 0 ablation. Win: (c) beats (a) by ≥ 0.50 at both
screens and (b) by ≥ 0.10 at both, with (c) beating (d) by ≥ 0.08.

## Why it was rejected

This is a Titans-style fast-weight write, and that line is closed —
from both directions (LESSONS.md, line 202):

> "Chunkwise test-time training closed at screen scale, and the
> fast-weight-write-discipline line closes with it — from both
> directions. 132 died because the model learned to stop writing
> (gate shut, update norm → 0); 148 dies with the write alive, the
> gate spanning, the local effect real, and the val tied. There is
> no third form of this failure left to test at screen scale. Do
> not re-propose chunkwise TTT / LaCT / Titans-style fast-weight
> writes as a screen-scale candidate."

- 132 (two-level fast-weight memory: fast token-level TTT state +
  slow chunk-level state): exact tie at both screens (8.2666 /
  6.9415 vs control 8.265 / 6.956); slow gate shut (|gate| < 0.011);
  the model learned to stop writing.
- 148 (LaCT chunkwise TTT: SwiGLU fast-weight memory + Muon + L2Norm
  update, surprise-gated): exact tie at both screens (8.2473 /
  6.9547 vs control 8.265 / 6.956) with the write alive and the
  gate spanning; the SwiGLU fast-weight MLP is linear attention in
  disguise at d=64 / 200 steps, and the neural-memory claim dies
  with it.

G201 writes an associative key-value matrix at every position and
reads it via query — that is the same shape as 148's fast-weight
memory (write-then-read online memory), with a different update rule
(Oja-normalized Hebbian instead of delta-rule / Muon). The agent's
stated differences do not address the closure: it distinguishes
G201 from 143 (mLSTM matrix decay), 181 (cross-window carry-over),
184 (pointer-copy head), and 187 (local attention retrieval) — but
none of those is the kill that closes this line. The kills are 132
and 148, and G201 is their shape.

The Oja rule does not discriminate between the two measured failure
modes: either the gates learn to shut the write (132 shape — the
write norm → 0 and the memory is inert) or the write stays live and
val ties (148 shape — the write is real and buys nothing). A new
update rule is not a new discriminator; per the design rule
(LESSONS.md, "the next design must find a new mechanism"), a re-test
of a closed axis must say what new discriminator it carries, and
"a bounded write" does not separate the two failures already
measured. The zero-init W_o (exact control identity at init) is the
same safeguard 199 used for its branch and does not change the
failure analysis.

## What would reopen the line

A discriminator that separates the two failure modes — e.g. a probe
showing a fast-weight write carrying val at a scale or position
where 132/148's writes demonstrably did not, with the probe
pre-registered before the screen. A new update rule alone does not
reopen it. The narrow salvageable piece stays as recorded: surprise-
gated chunk writes as a diagnostic probe (a measurable write that
helps locally but not globally) — not a component — and any future
combo that wants this shape should use the linear reduction, which
beat the full LaCT model.

## Verdict

REJECTED at port, Dec 9, 2026 — repeats the closed fast-weight-write
/ chunkwise TTT line (132 + 148). Not queued. Do not re-propose
without the discriminator above.

## Result

(none — never screened)
