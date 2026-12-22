# Candidate 128 — frozen n-gram tables + Engram feedback (wtable-distilled)

> Spec written Dec 1, 2026 from `research/weights-as-code-assessment.md` (the 128 spec file did not exist; this file is the record). Source paper: weights-as-code / wtable-lm, preprints.org manuscript 202611.3172, repo Kim-Ai-gpu/wtable-lm. Paper published 2026-11-30, not peer-reviewed.

## Name
Frozen char n-gram tables + Engram feedback — distilled version of the weights-as-code paper

## Core mechanism (in plain words)
A frozen bank of sparse count tables is compiled from corpus statistics *before* any gradient step, and a small transformer is trained on top of it. At every position each table channel looks up the recent context and returns its top candidate next tokens with counts. The tables touch the network in two places: (1) an **Engram block** mid-depth — the top-2 candidate tokens of each channel stream are embedded with the token embedding, weighted by their table scores, projected, cosine-gated against the hidden state and added as a residual, followed by a short causal conv; (2) **late logit fusion** — a gate MLP over [final hidden state, channel scores] mixes the table-derived distributions into the output logits. The genuinely new piece vs the run's existing retrieval work (kNN-LM variant B hit val 3.39 at a 40M datastore; 8-gram retrieval variant A hit 3.854) is the Engram path: table hits fed back into the hidden stream mid-depth as features, so the network can compute with them, instead of only interpolating at the output logits the way kNN-LM does.

## Design (distilled to our scale)
- Backbone: comp101 d=128, 1500 steps, WT2 char-LM, causal, same protocol as the other proof tests. Use comp101, not H-Net, so the read is clean — H-Net already has its own hierarchy mechanism and mixing two novel things muddies the verdict.
- Tables: char-level n-gram channels orders 2–6 + skip-2/skip-3 + dynamic cache/repetition/induction channels, compiled from WT2 **train only** (val/test excluded, enforced by leak-check). Hashed lookup, top-k=4 candidates per channel with normalized counts. Expected size a few MB. Deliberately skip the synset/concept channels (need PPMI/SVD geometry over a large corpus, meaningless at WT2 scale) and the WSP rule channels (belong to the edit layer).
- Engram block: one block at mid-depth. Top-2 candidates per stream, embedded with the token embedding, score-weighted, projected, cosine-gated against the hidden state, added as a residual plus a short causal conv — mirroring the paper's block, scaled down.
- Logit fusion: small gate MLP over [final hidden, channel scores] mixing the table distribution into the output logits.
- Ablation required: run a no-Engram variant (logit fusion only). If the full model wins and the no-Engram variant ties the control, the Engram path is the mechanism. If both tie, the tables are decoration — same failure mode as candidate 121 (chunk retrieval).

## What would falsify it
- Protocol: char-LM CPU screen first (200 steps, d=64, seq-64/seq-256, both seeds, leak-check.py Stage 1 gate). The screen tells us whether the Engram mechanism engages at all. Bars: two-seed mean val ≤ 7.76 at seq-64 (beat perblock control mean 8.265 by > 0.5) and ≤ 6.46 at seq-256 (beat control 6.956 by > 0.5). A tie is a kill.
- Leak gate (mandatory, first): add the `--wtable` flag to `scripts/leak-check.py` and verify PASS. Tables must be compiled from WT2 train only — any val/test n-gram in a table is a leak and kills the implementation.
- Engram-engagement diagnostic (mandatory, report at both screens): mean cosine gate value and the fraction of positions where at least one table channel has a hit. If the gates learn to ~0 or hit rate is ~0, the tables are decoration — kill regardless of val.
- No-Engram ablation (mandatory, one extra Screen A run): logit fusion only, Engram block disabled. The full model must beat this ablation by > 0.2 val ppl. If it does not, the Engram path is decoration — kill as an Engram claim even if a screen passes.
- Verdict rule: Screens A + B pass and the ablation gap holds and the gates engage = PASS, propose GPU proof (d=128, 1500 steps, seq 128). Any screen ties = KILLED. Ablation flat or gates dead = KILLED as an Engram claim even if a screen passes.
- GPU proof bar (if the screen passes): beat H-Net d=128/1500 val **3.713** to matter. At minimum beat the 3.828 scale bar *and* the matched comp101 no-table control (3.942 at 1500 steps) by more than the ±0.08 noise band. Tie with the control = kill. Beat H-Net clearly = scale.

## What is NOT part of the test
- The edit layer (training-free knowledge editing). Separate capability, does not move char-LM perplexity, no editing benchmark in the protocol. Possible later side test, not this candidate.
- The LLM-designed compiler. Hand-design the channels. If the distilled test passes, *then* "let a frontier model design the channels" becomes interesting as a follow-up, not before.

## Honest expectations
Small-gain candidate, not a breakthrough candidate. At our scale the tables are compiled from WT2 train (~10M chars), four orders of magnitude less data than the paper's 31.8B tokens, so n-gram coverage is thin and mostly bigram/trigram. The paper's own gain is ~8% at 100M scale. If it works here it likely lands near or just under H-Net's 3.713, not near 3.0. Main risk: the gates learn to ignore the tables (decoration), or the tables are too thin on WT2 train to add anything over a model that already sees the same data in training.

## If the distilled test fails
Salvageable piece: the dynamic cache/repetition channel alone is nearly free (in-context token frequencies, no compile step) and could be a tiny add-on to a later candidate. The static n-gram tables would be closed along with it — the run would then have three independent negatives on the external-memory axis (kNN-A, chunk retrieval, wtable-distilled), which is itself a useful result.

## Result (fill in only after running it)
