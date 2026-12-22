# Candidate 35 — Sorted-Key Memory (SKM)

## Name
Sorted-Key Memory (ordered, binary-searchable memory — retrieval is a walk down a sorted structure, not a scan)

## Core mechanism (in plain words)
Every candidate so far retrieves by comparing the query to everything — attention scores over the whole past, or a matrix that smears all keys together. This one stops scanning. Each token gets a learned scalar sort key (a single number from a learned projection). New tokens are inserted into a sorted buffer in key order, like inserting a card into a sorted hand. To recall, the model does not compare the query to every stored item — it does a differentiable binary search: compare the query key to the middle item's key, go left or right, repeat for ~log2(N) steps. Retrieval is a walk down an ordered structure. After the search lands, it reads a soft window around the found slot (the slot plus its immediate neighbours) — neighbours matter for copy and for "next token after X" tasks.

## Why it could beat a transformer
- Lookup cost grows with log of context, not linearly, and the comparison is exact-ish, not a soft average that blurs similar keys. That is the exact failure mode of linear attention on MQAR: many similar keys smear together in a fixed-size matrix. Sorting is a structure transformers have to simulate with attention; here it is the memory itself.
- Memory size is the buffer, not a fixed d×d matrix, so adding context adds slots, not crosstalk — at the cost of the buffer growing. The pigeonhole argument that kills DeltaNet (fixed-size state vs arbitrarily many random pairs) does not apply the same way: the store grows with the sequence, and retrieval stays logarithmic.
- Copy-with-delay becomes "find the key, read its neighbour" — a local read after a logarithmic search, instead of attending over the whole delay.
- It is a genuinely different storage/retrieval primitive from everything in the batch: not attention, not an outer-product matrix, not recursion, not diffusion, not self-modification. If it works on MQAR at all, it is evidence the space is wider than attention vs SSM — and it is the cheapest idea in the brainstorm list to falsify, which is why it goes first.

## What it would fail at
- The learned sort key can collapse: if all tokens get near-identical keys, the buffer is effectively unsorted and the search is meaningless — SKM becomes a queue with extra steps. The key distribution is the first diagnostic; a collapsed key is a kill.
- Insertion is not free: a hard sorted insert is non-differentiable, so the prototype uses a soft insert (a learned insertion position as a weighted blend over slots) or a straight-through trick. If the soft insert leaks — values landing in the wrong slot — retrieval reads the wrong neighbour and MQAR dies. The insert fidelity diagnostic separates "the idea is wrong" from "the insert is lossy".
- Eviction policy is a real design choice, not a detail: when the buffer is full, dropping the slot farthest from recent queries vs dropping the oldest changes what survives. The wrong policy silently kills long-delay recall. Both policies must be tested and the winner recorded.
- It probably does nothing for parity: sorting and searching is a retrieval mechanism, not a state machine. Parity needs a running XOR carried perfectly; SKM has no counter and no recurrence over the buffer. Do not expect a parity win — if it happens, that is a surprise, not the claim. Its headline is MQAR and copy.

## What would falsify it (a test that could kill it)
- MQAR (2000 steps, matched params): bar is 86.5% (TRM+attn). If SKM beats it, ordered retrieval is a real mechanism at toy scale — promote it. If it is below the flat transformer (46.7%), kill it — a sorted memory that loses to plain attention on retrieval is not worth the machinery.
- MQAR scaling (mandatory): sweep the number of distinct key-value pairs (4, 8, 16, 32, 64). The claim is that SKM degrades slower than DeltaNet/TRM+attn as pairs grow, because slots do not crosstalk. If accuracy collapses at the same rate as (or faster than) the baselines as pairs grow, the sorted structure is not buying exactness — kill it. Report the pair count where it breaks; that number is the finding.
- Copy-with-delay: if it cannot retrieve a token inserted many steps ago at a delay where a plain transformer still can, insertion is destroying order or the search is not learning to bisect — kill it.
- Key-collapse diagnostic (mandatory): log the variance / spread of learned sort keys over a held-out sequence. If keys collapse to near-identical values, kill it — the search is decoration.
- Ablation (mandatory): same architecture with the binary search replaced by a flat softmax over the buffer (same slots, no ordering). If the flat version matches SKM, the sorting added nothing — kill it.

## Prototype plan
- New file prototypes/torch_lab/skm.py:
  `SKMLayer(nn.Module)` — state is a buffer B of up to N slots, each slot = (key: scalar, value: vector d=64), kept sorted by key. Plus a small search state, no d×d matrix.
  - Update (per token x_t): k_t = w_k · x_t (learned projection to 1 scalar; a 4-dim key with lexicographic order is the variant if the scalar collapses). v_t = W_v x_t. Insert (k_t, v_t) into B at the sorted position (soft insert during training: a differentiable weighted placement over slots; harden at test). If |B| > N, drop the slot whose key is farthest from recent queries (variant: oldest) — test both, record which.
  - Read (per query q): k_q = w_k · q. Differentiable binary search: at each of ~log2(N) steps, take the middle slot's key, compute go_right = sigmoid((k_q − k_mid)/tau), take a soft mixture of the left-half and right-half summaries. After the search, return a soft window (found slot ± 1 neighbour). Tau annealed from soft to hard over training.
  - Test at N = 32, 64, 128 slots.
- Training: standard backprop, same tasks and steps as the rest of the run. Same LR schedule as the flat transformer baseline (AdamW, same LR) — the only change is the layer, so the comparison is clean.
- Tasks, steps, LR: mqar 2000 (headline), copy 1500, parity 1000 (expect chance — record it, do not hide it), switch 2000, charlm 1500 (secondary).
- Smoke test: copy, 200 steps. Criteria: finite loss, sort keys show real spread (std of keys over a batch well above 0), retrieval lands on the right slot more often than chance on a tiny MQAR probe. If keys collapse or loss diverges, do not run the full matrix — fix the key projection / tau annealing first.
- Diagnostics: log per-run key spread (std of k_t), insert fidelity (fraction of inserts landing within 1 slot of the correct sorted position, on a probe), eviction policy used, and the MQAR pair-count sweep in the result JSON — a sorted memory that never sorts is a different failure from one that sorts and still loses, and the numbers tell them apart.
- Cost control: O(log N) comparisons per read, O(N) per soft insert at toy scale — cheaper than attention over the sequence. Training cost is the same order as the flat transformer. This is among the cheapest candidates in the batch to train and to run.

## Sources
- The brainstorm note this candidate comes from: ai-architectures/candidates/brainstorm-divergent.md, idea 1 (Sorted-Key Memory) — ranked first there as the cheapest to falsify with the clearest win condition on MQAR.
- H-Net / dynamic chunking (candidate 31) is the closest relative in the batch — both replace flat scanning with structure, but 31 chunks by content boundaries while 35 orders by a learned key and searches.
- TRM+attn (candidate 19) and the flat transformer are the baselines this must beat — their numbers live in ai-architectures/results/ (MQAR 85.3–86.5% vs 46.7%). Parity (len 32) is unsolved by everything in the run — see ai-architectures/results/final-report.md. Candidate 34 (SRWM) is the other live parity shot, by self-modification; 35 attacks recall, not parity.

## Result (fill in only after running it)
