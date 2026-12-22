# Candidate 39 — Content-Addressed Stack Memory (CAS)

## Name
Content-Addressed Stack Memory (the stack from candidate 36, but reads are by content match instead of top-only — can the stack that reverses become a stack that retrieves?)

## Core mechanism (in plain words)
Candidate 36 proved exactly one real thing about the stack: it reverses. Reversed copy hit 99.1% vs the flat transformer's 71.1% — the stack earns its keep on LIFO. But it cannot retrieve by content: MQAR was 10.5%, because the stack's only read is the top item, and the answer to a key-value query is almost never sitting on top. This candidate keeps 36's stack exactly as it is for writes (push / pop / no-op controller, same depth, same cost) and changes only the read: each pushed item now carries a key alongside its value, and at read time the controller emits a query. The read is a soft match over the stack — attention over the stored items, scored by query-key similarity, restricted to what is actually in the stack. Push and pop still discipline what is stored and in what order; content addressing decides what comes back out.

Two read variants, in order: (1) soft read — weighted sum of stack values by query-key softmax, nothing is removed, fully differentiable, the minimal change; (2) pop-matching — the best-matching item is removed from the stack after being read (a destructive read, like popping the answer out of the pile). Variant 1 first; variant 2 only if variant 1 shows the addressing works but the stack clogs with stale items.

Counters are dropped for this candidate. 36 showed the counter and the stack are separable mechanisms (counter ablation kills parity, stack ablation does nothing there); 38 showed the counter does not emerge without supervision. This candidate tests the stack alone: can content addressing turn a LIFO device into a retrieval memory?

## Why it could beat a transformer
- MQAR is a key-value retrieval task, and the flat transformer only manages 46.7% because its attention is diffuse over the whole sequence. A stack that can pull the matching pair directly — with the push/pop discipline keeping the store small and ordered — is a retrieval mechanism the transformer does not have, and it is exactly the kind of memory the run's recall candidates (33, 34, 35, 37) have all failed to build.
- It builds on the run's only confirmed stack win instead of starting over: 36's rcopy 99.1% is the strongest evidence any candidate has produced that an explicit structure helps at all. If content addressing preserves that win and adds retrieval, the stack becomes a real memory, not a reversal trick — and a stack a model can both write in order and read by content is a reusable internal tool, the kind of building block the recursive-intelligence goal is about.
- The failure mode is informative either way: if MQAR stays at chance with content addressing on, the stack is reversal-only and the addressing was decoration — that closes the stack line cleanly and says retrieval needs a different store entirely.

## What it would fail at
- The addressing may never switch on: the query is learned from the same controller that learned push/pop in 36, and the gradient signal for "match this key" is only as good as the keys the model writes. If the model pushes near-identical keys for every item (the same collapse 35's sorted keys suffered late in training), the softmax is uniform and the read is a blur — MQAR stays at chance and the diagnostic (key spread over the stack) tells you why.
- The stack may be the wrong store for retrieval even with addressing: MQAR pairs arrive interleaved and the answer may be deep in the stack, under items pushed later. A soft read can reach it, but the push/pop discipline may evict or bury it first — if the controller pops aggressively to keep the stack shallow, the very item being queried for gets thrown away. The pop-rate diagnostic separates this failure from a key-collapse failure.
- Content addressing may break the reversal win: a read that attends over the whole stack instead of taking the top could smear the LIFO order that made rcopy 99.1%. If rcopy collapses while MQAR improves, the two capabilities trade off and the stack is not one memory doing two jobs — it is two different reads fighting over one store.
- Variant 2 (pop-matching) may be untrainable: a hard removal is non-differentiable, so it needs a straight-through estimator or a REINFORCE-style gradient, both of which are noisy at this scale. If variant 1 works and variant 2 does not train, report variant 1 and drop variant 2 — do not let the hard version block the claim.

## What would falsify it (a test that could kill it)
- MQAR length generalisation (headline, mandatory): standard 8-pair protocol, 2000 steps, same LR/optimizer as the flat transformer baseline. Bar: MQAR > flat transformer 46.7%. If it is at chance (or at 36's 10.5%), content addressing did not turn the stack into retrieval — kill it.
- Reversed copy (mandatory, must preserve): rcopy 1500, bar ≥90%. 36's stack hit 99.1% and the flat transformer 71.1%. If rcopy falls below 90% while MQAR passes, the addressing broke the LIFO win — weakened pass at best, and the verdict must say the two capabilities trade off.
- Pair sweep (mandatory): MQAR at 4/8/16/32/64 pairs with the same weights. If 8 pairs pass but 64 collapse like DeltaNet's, the addressing does not scale — note it as a capacity limit, not a full kill, but the headline claim is weakened.
- Content-addressing ablation (mandatory): same model, read forced to top-only (36's read). If MQAR stays above 46.7%, the addressing was not doing the retrieving — kill the mechanism claim, whatever the headline number says.
- Stack ablation (mandatory): stack read replaced by zeros. If MQAR stays solved, the stack was decoration and the answer came from elsewhere — kill it.
- Key-spread diagnostic (mandatory, report it): mean pairwise cosine similarity of keys stored in the stack at eval time. If keys collapse (similarity >0.9), the addressing cannot work and the failure is diagnosed, not mysterious.
- Copy / parity / switch / charlm (secondary, standard chain if MQAR passes): copy 1500 (expect ≥36's 23.2%, the stack is LIFO-biased), parity 1000 (expect chance — no counter in this candidate, do not kill on it), switch 2000, charlm 1500. Do not kill on MQAR-adjacent tasks that are not the claim.

## Prototype plan
- Reuse prototypes/torch_lab/scm.py (candidate 36) with a CAS read head — no new architecture file unless the reuse proves impossible:
  - Each push stores (key, value): key = linear projection of the input token embedding, value = the token embedding itself (or the stack item as in 36). Same stack depth and controller as 36.
  - Read: query = linear projection of the controller state; scores = softmax(q·k_i / sqrt(d_k)) over items currently in the stack; read = weighted sum of values. A recency bonus (small, learned scalar per depth-from-top) is allowed if the pure content score underperforms — report it as a variant, not the default.
  - Variant 2 (pop-matching, only after variant 1): after the read, remove the argmax-matching item with a straight-through estimator on the removal gate.
- Tasks, steps, LR: MQAR is the headline (2000 steps, 8-pair, AdamW, same LR as the flat transformer baseline — the only change is the read, so the comparison is clean). If MQAR passes: rcopy 1500, copy 1500, parity 1000, switch 2000, charlm 1500 (standard chain) + the pair sweep + the two ablations.
- Smoke test: copy 200 steps, same as 36/37 smoke protocol. Criteria: finite loss, accuracy above chance (6.25%), and — the new diagnostic — key spread in the stack visibly above collapse (mean pairwise cosine <0.9). If loss is finite but keys collapse immediately, the addressing has nothing to work with and the prototype needs a key-diversity nudge (e.g. a small aux loss on key spread — report it, it weakens the clean claim).
- Diagnostics: log key spread and pop rate per task, the MQAR pair sweep, rcopy accuracy, and the ablation numbers in the result JSON. A model that retrieves at 8 pairs and collapses at 64 is a different result from one that never retrieves at all, and the numbers tell them apart.
- Cost control: same order as a 36 headline run — same model size, one extra linear layer for keys and one for the query. Cheap enough for local CPU; Kaggle if the queue is free.

## Sources
- Candidate 36 (Stack + Counter Machine), ai-architectures/candidates/36-stack-counter-machine.md: rcopy 99.1% vs flat transformer 71.1% (the stack's real win), MQAR 10.5% (top-only read cannot retrieve), copy 23.2%, switch 5.9%, charlm 5.97 ppl. VERDICT: WEAKENED PASS — LIFO reversal only.
- Candidate 38 (Emergent Counter), ai-architectures/candidates/38-emergent-counter-curriculum.md: KILLED 2026-11-16 — counters do not emerge without supervision; the short-length solves came through a c2+stack circuit, not a counter. Counters are dropped from this candidate on purpose.
- Candidate 35 (Sorted-Key Memory), ai-architectures/candidates/35-sorted-key-memory.md: KILLED — MQAR 5.9%, keys collapsed late (std 0.338). The key-collapse diagnostic here is borrowed from 35's failure: if CAS keys collapse the same way, the addressing is dead on arrival.
- Candidate 37 (Holographic Phase Memory) is the live recall shot; 39 attacks recall from the stack side, a different mechanism at the same unsolved task.
- TRM+attn (candidate 19) and the flat transformer are the baselines — MQAR 85.3–86.5% vs 46.7%, ai-architectures/results/.

## Result (fill in only after running it)
