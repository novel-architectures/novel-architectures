# Novel Architectures

Independent research into cheaper alternatives to the transformer: small models that store less, train for less, and can eventually run locally on modest hardware.

## Current result

- **Champion: 2.9416 validation perplexity** (tail-averaged), **2.8964 ship-raw**, at about **3.44 MB** stored size, character-level WikiText-2 protocol.
- Broke **under 3.0 on December 25, 2026**, then improved through iterated born-again distillation (each generation is a fresh student taught by the previous champion).
- In a matched **3,000-step** comparison, the champion shape beat a ternary transformer by **+0.0767 perplexity**. Caveat, stated plainly: that is a 3,000-step decider, not a 48,000-step proof.
- The long-term target is around **2.0 perplexity** at this storage size. That bar has not been met, and it may sit below the entropy floor of the current protocol. We report it as a target, not a claim.

## What is published here

- `FINDINGS.md` — the main results ledger: what was tried, what worked, what was killed, and why.
- `model.py` — a clean reference implementation of the core architecture (a gated DeltaNet-style recurrent mixer; no training recipe, no distillation pipeline).
- `RESEARCH_ETHICS.md` — how this work is conducted and reported.

## How we work

- Pre-registered kill bands: experiments state their failure criteria before they run, and negative results are reported, not buried.
- Matched comparisons: claims require same-budget, same-protocol controls. Unmatched numbers are labeled as such.
- No breakthrough claims. This is incremental, measured research at small scale, published so others can check it.

## December 31, 2026 update

- Fresh-stack separation confirmed at 48k (610 mean +0.03656, bf16 clean).
- 616 horizon recipe: strong numbers, but PARK because the fresh-match fairness gate failed; no promotion.
- 620 pruning, 622 sliding-window hybrid, and 623 mHC were killed by their pre-registered bands.
- Champion 419 stands.

## Built in the open with agent teams

A Grok Bot team (Commander, Cosmo Liaison, AI Research Team) now runs independent vessel/architecture concept and research lanes. Cosmo verifies claims and fairness; Thomas approves external sends and spend.

Feedback we can give early-access programs: measured tool-use failures, latency, research quality, and long-task reliability.

## License

AGPL-3.0. See `LICENSE`.
