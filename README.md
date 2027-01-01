# Novel Architectures

Independent research into cheaper alternatives to the transformer: small models that store less, train for less, and can eventually run locally on modest hardware.

## Current result

- **Champion: 2.9416 validation perplexity** (tail-averaged), **2.8964 ship-raw**, at about **3.44 MB** stored size, character-level WikiText-2 protocol.
- Broke **under 3.0 on December 25, 2026**, then improved through iterated born-again distillation (each generation is a fresh student taught by the previous champion).
- In a matched **3,000-step** comparison, the champion shape beat a ternary transformer by **+0.0767 perplexity**. Caveat, stated plainly: that is a 3,000-step decider, not a 48,000-step proof.
- The long-term target is around **2.0 perplexity** at this storage size. That bar has not been met, and it may sit below the entropy floor of the current protocol. We report it as a target, not a claim.

The core architecture is a gated DeltaNet-style recurrent mixer with full attention in some layers, ternary weights, and a tied-embedding head. A clean reference implementation is in `model.py`. The training recipe and distillation pipeline are not published here.

## How the work is run

- One or two candidates at a time, each tested against a pre-registered verdict rule written before the run.
- Matched-budget baselines for every comparison claim.
- Negative results published with the same care as positive ones — see the killed list in `FINDINGS.md`.
- No breakthrough claims. If a rule is passed, the numbers and the rule are shown together.
- Compute is rented by the hour and every run is budgeted; the goal is cheaper AI, including the research itself.

See [`FINDINGS.md`](FINDINGS.md) for the full results ledger and [`RESEARCH_ETHICS.md`](RESEARCH_ETHICS.md) for how the work is conducted and reported.

## Repository layout

- `model.py` — reference implementation of the core architecture.
- `FINDINGS.md` — results, comparisons, and killed directions, updated as results land.

## December 31, 2026 update

- Fresh-stack separation confirmed at 48k (610 mean +0.03656, bf16 clean).
- 616 horizon recipe: strong numbers, but PARK because the fresh-match fairness gate failed; no promotion.
- 620 pruning, 622 sliding-window hybrid, and 623 mHC were killed by their pre-registered bands.
- Champion 419 stands.

## Built in the open with agent teams

A Grok Bot team (Commander, Cosmo Liaison, AI Research Team) now runs independent vessel/architecture concept and research lanes. Cosmo verifies claims and fairness; Thomas approves external sends and spend.

Feedback we can give early-access programs: measured tool-use failures, latency, research quality, and long-task reliability.

## License

AGPL-3.0. See [`LICENSE`](LICENSE).
