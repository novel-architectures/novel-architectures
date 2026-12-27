# Novel Architectures

Independent research into cheaper alternatives to the transformer: small models that store less, train for less, and can eventually run locally on modest hardware.

## Current result

- **Champion: 2.9416 validation perplexity** (tail-averaged), **2.8964 ship-raw**, at about **3.44 MB** stored size, character-level WikiText-2 protocol.
- Broke **under 3.0 on December 25, 2026**, then improved through iterated born-again distillation (each generation is a fresh student taught by the previous champion).
- In a matched **3,000-step** comparison, the champion shape beat a ternary transformer by **+0.0767 perplexity**. Caveat, stated plainly: that is a 3,000-step decider, not a 48,000-step proof.
- The long-term target is around **2.0 perplexity** at this storage size. That bar has not been met, and it may sit below the entropy floor of the current protocol. We say so rather than move the bar.

DeltaNet's core is published work; we do not claim it as an invention. What is ours is the pure tuned shape, the matched-budget comparisons, the exact storage accounting, and the iterated distillation compounding measured here.

## How the work is run

- Hypothesis-driven candidates, one question at a time.
- Pre-registered verdict bands before a run starts; bands are honored as written and never moved after a result.
- Matched controls: same steps, same batches, same stored bytes where the claim requires it.
- Leak checks, engagement checks, and second seeds on close calls.
- Kills are recorded as kills. Most candidates die; the record shows that too.

See [FINDINGS.md](FINDINGS.md) for the measured results in plain English.

## Repository layout

- `ai-architectures/` — candidate specs, results, and research logs.
- `comms/` — async coordination hub between collaborators. Start there if you are working with us: `comms/README.md`.

## License

AGPL-3.0. See [LICENSE](LICENSE).
