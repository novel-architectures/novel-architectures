# Candidate 19 — TRM + Attention Stack

## Name
TRM + Attention Stack

## Core mechanism (in plain words)
A TRM recursion layer first, then one full attention layer.
TRM owns recall (56.7% MQAR) but is weak on the switch probe
(31.5% vs transformer 48.6%): it cannot adapt when the rule
changes mid-sequence. Attention on top of the refined latent
is the bet that the transformer pole (adaptation) can be
bolted onto the TRM pole (recall) — the attention layer reads
the refined latent and re-derives the answer under the new
rule instead of trusting the recursion's settled state.

## Why it could beat a transformer
- It is the only stack that pairs the run's best recall
  mechanism with the one mechanism proven to adapt
  (attention). If the switch gap is about re-derivation
  rather than memory, attention on top should close it
  while keeping TRM's recall.
- Same parameter count as the plain transformer (~108k),
  so a win here is a clean win, not a size win.

## What it would fail at
- If TRM's latent is already settled on the old rule by
  the time attention sees it, attention cannot un-settle
  it — the switch score stays at TRM's level and the
  attention layer is decoration.
- If the attention layer's gradients fight the recursion
  (the recursion never converges, z_delta ~1.0+), training
  could be unstable or slower than either alone.

## What would falsify it (a test that could kill it)
- Switch probe: if it does not beat plain TRM (31.5%) by
  a wide margin, attention on top does not add adaptivity.
  Kill it.
- MQAR: if it is worse than plain TRM (56.7%), the
  attention layer hurts the recall it was meant to keep.
  Kill it.

## Prototype plan
- prototypes/torch_lab/models.py: build_model "trm_attn" —
  [TRMLayer(r=3), Block(CausalAttention)], d=64, ~108k params.
- Tasks: MQAR (2000), copy (1500), char-LM (1500), switch
  (2000). Running in matrix9.

## Result (matrix9, Sun Nov 15, 2026 — seed 0, d=64)

| Task | trm_attn | Plain TRM | Transformer |
|------|----------|-----------|-------------|
| MQAR 2000 | **86.5%** (loss 0.56, 304s, 108k params) | 56.7% | 46.7% |
| Copy 1500 | **96.6%** (loss 0.09, 550s, 102k) | 84.0% | 80.3% |
| Char-LM 1500 | 7.73 ppl (39.7% next-char, 1111s, 108k) | 9.93 | 9.96 |
| Switch 2000 | **42.1%** (loss 1.45, 321s) | 31.5% | 48.6% |

Source files: `results/torch-trm_attn-{mqar,copy,charlm,switch}.json`.
z_delta 0.86–1.07.

**Verdict: SURVIVED — the strongest recall stack in the whole run,
promoted to the top of the shortlist.** Both falsifiers pass by wide
margins: switch 42.1% beats plain TRM (31.5%) by 10.6 points, so
attention on top DOES add adaptivity; MQAR 86.5% beats plain TRM
(56.7%) by 30 points, so the attention layer did not hurt recall —
it massively helped it. MQAR 86.5% and copy 96.6% are the best
d=64 scores in the entire run on both tasks, at the same parameter
count as the plain transformer (~108k), so this is a clean win, not
a size win. The feared failure (attention unable to un-settle TRM's
latent) did not happen — the two mechanisms compose instead of
fighting.

Honest caveats: switch 42.1% still loses to the transformer (48.6%),
so the adaptation pole is narrowed, not taken. Char-LM 7.73 ppl is
better than TRM and the transformer but far behind the TTT hybrids
(3.27–3.86) — this is a recall stack, not an LM stack. Single seed
(0), one run each, so the 86.5% needs a second seed before it counts
as fully confirmed, same as TRM did. The obvious next stack, if the
run continues, is all three poles: TTT + TRM + attention.

## Result (matrix11, Sun Nov 15, 2026 — seed 1 confirmation, d=64)

| Task | Seed 1 | Seed 0 | Transformer |
|------|--------|--------|-------------|
| MQAR 2000 | **85.3%** (loss 0.59, 323s, 108k) | 86.5% | 46.7% |
| Copy 1500 | **98.0%** (loss 0.05, 544s, 102k) | 96.6% | 80.3% |
| Switch 2000 | **82.4%** (loss 0.82, 331s, 108k) | 42.1% | 48.6% |

Source files: `results/torch-trm_attn-{mqar,copy,switch}-seed1.json`.
z_delta 0.99–1.06.

**Verdict: CONFIRMED on MQAR and copy; switch is NOT confirmed —
it is bimodal.** MQAR 85.3% vs 86.5% and copy 98.0% vs 96.6%
reproduce the phase-4 wins at a second seed: trm_attn is now a
confirmed result, the best recall stack in the run at two seeds.
Switch is a different story: seed 1 scored 82.4% (loss 0.82)
against seed 0's 42.1% (loss 1.45) — a 40-point gap on identical
data. train.py seeds training batches `1000 + step` and eval
batches `90000 + i` regardless of `--seed`, so the two runs saw
the same data and differ only in initialisation: one init learns
the rule change, the other does not. That cuts both ways. It
means the transformer's switch pole (48.6%, seed 0 only) is no
longer secure — trm_attn beats it by 34 points at one seed. It
also means trm_attn cannot be said to own switch — it loses by
6.5 points at the other seed. The honest statement is that
switch is unsettled: no model owns it at two seeds, and the
probe may be measuring whether an init lands in the right basin
rather than whether the architecture adapts. A third seed would
settle which side of 48.6% trm_attn usually lands on; it was
not run here. Char-LM was not re-run at seed 1 (7.73 ppl stays
single-seed).
