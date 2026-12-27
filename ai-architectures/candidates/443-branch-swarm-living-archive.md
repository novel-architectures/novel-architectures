# 443 COPY-ON-WRITE BRANCH SWARM
ASSIGNED Dec 26, 2026 ~23:00 EST per Thomas: move all most potentially good ideas up. Impact-gate audit upside x odds. Champion dynastyghost384 2.9416/2.8964 stands; falsifier-first, cannot crown unless spec amended pre-launch.

## Impact gate statement
- Predicted gap: held-out loss +0.02 at equal tokens (range 0..+0.04)
- P(pass): ~55% mechanics / quality unproven
- Cost/time: CPU/eval only ~1h, $0
- Lane: inference/memory
- Why it matters: see design below; clears gate by predicted gap / major-lane closure, not queue filler.

## Design
Fork fixed 240KiB state into many candidate minds, beam-search branches, undo/resume no prefill; falsify beam vs greedy held-out loss equal tokens. PASS >+0.01 quality at equal tokens + branch cost measured; KILL <=0. Mechanics odds 95% (0.5us branch vs 483us/token prototype). Revolutionary hunt top1.

Runner build + VERIFY_ONLY owed before launch; bands locked as above, no rescue variants under this number.
