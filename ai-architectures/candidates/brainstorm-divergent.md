# Divergent architecture brainstorm — working notes
Date: 2026-11-14. Scale for all prototypes: d=64, 2 layers, tiny CPU.
Toy tasks: MQAR, copy-with-delay, parity, tiny char-LM.
Baselines to beat, not numbers to claim: Gated DeltaNet, Log-Linear Attention, Qwen3-Next-style hybrid, Titans, Mamba-2, plain softmax transformer at same d/layers.

Rule used throughout: no plain hybrid, no plain TTT, no plain SSM, no renamed DeltaNet/Mamba. Each idea below has a different storage / retrieval primitive from outer-product associative matrices and from dot-product attention.

## Ranked list

1. **Sorted-Key Memory (SKM)** — ordered, binary-searchable memory. Most direct attack on the recall limit; most falsifiable.
2. **Stack + Counter Machine (SCM)** — explicit LIFO stack + scalar counters. Best shot at parity / nested / length-generalisation reasoning.
3. **Holographic Phase Memory (HPM)** — complex phasors, retrieval by interference. Tests whether a non-matrix associative store can dodge the fixed-size pigeonhole limit differently.
4. **Graph + Random-Walk Memory (GRWM)** — tokens as nodes, retrieval as a walk, not a scan. Best shot at multi-hop reasoning without attending to everything.
5. **Surprise-Only Memory (SOM)** — writes only on prediction error. Tests whether most tokens need storing at all.
6. **Iterative Energy Retrieval (IER)** — read is a fixed-point / denoising iteration, not one dot product. Tests whether retrieval compute can trade for state size.
7. **Wave / Cellular-Automaton Memory (WCA)** — local rules propagate information as waves. Longest shot, cheapest state, most different.

---

## 1. Sorted-Key Memory (SKM)

### Core mechanism in plain words
Don't scan memory and don't hash it. Keep it sorted. Each token gets a learned scalar (or short vector) sort key. New tokens are inserted into a sorted buffer in key order, like inserting a card into a sorted hand. To recall, don't compare the query to everything — do a differentiable binary search: repeatedly compare the query key to the middle item and go left/right. Retrieval is a walk down an ordered structure, not a weighted average over the whole past.

### Why it could beat transformers on long context / efficiency / reasoning
- Lookup cost grows with log of context, not linearly, and the comparison is exact-ish, not a soft average that blurs similar keys. That is the exact failure mode of linear attention on MQAR: many similar keys smear together.
- Sorting is a structure transformers have to simulate with attention; here it is the memory itself. Copy-with-delay becomes "find the key, read its neighbour".
- Memory size is the buffer, not a fixed d×d matrix, so adding context adds slots, not crosstalk — at the cost of the buffer growing.

### What would falsify it on a toy task
- MQAR: if SKM does not beat the DeltaNet baseline at the same d when the number of distinct key-value pairs grows, and especially if it collapses when keys are close together / adversarially ordered, the sorted structure is not buying exactness.
- Copy-with-delay: if it cannot retrieve a token inserted many steps ago at a delay where a plain transformer still can, insertion is destroying order or the search is not learning to bisect.
- If the learned sort key collapses (all tokens get near-identical keys, so the buffer is effectively unsorted), it is just a queue with extra steps — kill it.

### Tiny prototype sketch
- State: buffer `B` of up to N slots, each slot = `(key: scalar, value: vector d=64)`, kept sorted by key. Plus a small pointer / search state, no d×d matrix.
- Update (per token x_t): `k_t = w_k · x_t` (learned projection to 1 scalar, or 4-dim key with lexicographic order), `v_t = W_v x_t`. Insert `(k_t, v_t)` into `B` at the sorted position. If `|B| > N`, drop the slot whose key is farthest from recent queries, or the oldest — test both, record which.
- Read (per query q): `k_q = w_k · q`. Binary search, differentiable version: at each of ~log2(N) steps, take the middle slot's key, compute `go_right = sigmoid((k_q - k_mid)/tau)`, and take a soft mixture of the left-half and right-half summaries. After the search, return a soft window (the found slot ± 1 neighbour) — neighbours matter for copy and for "next token after X" tasks.
- Test at N = 32, 64, 128 slots, tau annealed from soft to hard. Compare against a fixed-size DeltaNet state at the same d.

---

## 2. Stack + Counter Machine (SCM)

### Core mechanism in plain words
Give the model an explicit stack and a few explicit counters — the things a pushdown automaton has and a transformer has to fake. The network does not just produce a vector; at each step it also decides push / pop / no-op, and what to push, and whether to increment / decrement / reset each counter. Reading is popping or peeking at the top of the stack, not attending to the past. The stack holds vectors; the counters hold scalars that can track parity, depth, and counts exactly.

### Why it could beat transformers on long context / efficiency / reasoning
- Parity, Dyck / nested brackets, reversal, and copy are stack/counter problems. Transformers learn them approximately and fail when the sequence gets longer than training. A real stack generalises by construction if the push/pop controller generalises.
- State is tiny and interpretable: depth of stack + 2–4 scalars, vs a d×d matrix that has to encode the same bookkeeping implicitly.
- Reasoning becomes state transitions, not pattern matching over a long context window.

### What would falsify it on a toy task
- Parity: train on lengths up to, say, 16, test on 32–64. If SCM does not generalise to longer lengths better than the transformer baseline, the controller did not learn a real counter — it memorised length-specific behaviour. Kill it.
- Copy-with-delay / reversed copy: if push/pop accuracy collapses once the stack is deeper than a few items, or if the model learns to ignore the stack and use the residual stream instead (ablate the stack — if performance does not drop, the stack is decoration), kill it.
- Nested-bracket / Dyck task: if it cannot beat the baseline on depth generalisation, same verdict.

### Tiny prototype sketch
- State: stack `S` = list of vectors (max depth 32, each d=64, or d=16 for the pushed item to keep it cheap), top pointer; counters `c = [c1, c2]` scalars, initialised 0.
- Update (per token x_t): controller (tiny MLP on x_t + top-of-stack) outputs: `a_push, a_pop, a_noop` (softmax), `push_vec = W_p x_t` (d=16 or 64), `dc = tanh(...)` per counter in {−1, 0, +1} (use a soft gate during training, harden at test). Apply the chosen op. Counters: `c_i ← c_i + dc_i`, with a learned reset gate.
- Read: `top = S[-1]` if stack non-empty else zero vector; `read = concat(top, c1, c2, x_t)` fed to the next layer / output head. Also allow a "peek-2" read (top two items) in a variant.
- Training trick to test: supervise push/pop only indirectly via the task loss first; if that fails, add a small auxiliary loss on push/pop on synthetic stack tasks, and report that it needed supervision — that weakens the claim.

---

## 3. Holographic Phase Memory (HPM)

### Core mechanism in plain words
Store tokens as waves, not as matrix rows. Each token is encoded as a pattern of phases (angles) across a set of complex numbers. The memory is the sum of those waves. To recall, send in a query wave; matching stored waves line up and add up (constructive interference), non-matching ones cancel out. Overwriting / forgetting is phase cancellation: add the same wave with opposite phase. No key-value matrix, no attention scores over stored items.

### Why it could beat transformers on long context / efficiency / reasoning
- It is a different capacity trade-off from a d×d outer-product state. Interference lets many items share the same state with crosstalk that grows differently — in principle, items that are orthogonal in phase space do not interfere at all, where DeltaNet's matrix would still smear them.
- Update and read are both O(d) elementwise operations, no quadratic attention and no matrix multiply per step.
- Forgetting is exact cancellation rather than learned decay: if you know what to erase, you can erase it cleanly.

### What would falsify it on a toy task
- MQAR with many pairs: if recall accuracy falls off with number of stored pairs at the same rate as (or faster than) the DeltaNet baseline, interference crosstalk is no better than matrix smearing. Kill it.
- Copy-with-delay: if a single exact copy cannot be retrieved cleanly after many intervening tokens, the phase code is not stable enough.
- If the model has to fall back to using the residual stream / a large real-valued side channel to pass the task (ablate the complex state — if performance barely drops, the hologram is not doing the work), kill it.

### Tiny prototype sketch
- State: `M` = complex vector, 32 complex dims (= 64 real numbers, so same budget as d=64). Represent as pairs `(real, imag)` or magnitude/phase.
- Update: encode token `x_t` as phases `phi_t = W_phi x_t` (32 angles in [−π, π]), unit phasor `p_t = exp(i·phi_t)`. Write: `M ← λ·M + p_t` (λ a learned decay close to 1, or 1.0 in a variant with explicit erase). Erase variant: `M ← M − p_old` when a token is repeated / superseded.
- Read: query phases `phi_q = W_phi q`, query phasor `p_q`. Score = `Re( conj(p_q) · M )` per dim, summed — high when the query's wave matches a stored wave. Retrieved vector = decode from the phase-aligned part of `M`: take `M * conj(p_q)`, keep its real part / angle, project back with `W_out` to d=64. Test both a scalar-score + weighted decode and a direct decode.
- Key question to log: does accuracy depend on the number of distinct phases used, and does phase crowding (many tokens mapping to similar phases) cause the collapse?

---

## 4. Graph + Random-Walk Memory (GRWM)

### Core mechanism in plain words
Turn the past into a graph, not a list or a matrix. Each token (or chunk) is a node. When a new node arrives, connect it to a few others: its immediate predecessor, and the k nodes it is most similar to (learned similarity). Old, weak edges are pruned. To answer a query, don't score every node — start at the node most similar to the query and walk: follow edges for 2–3 steps, collecting the nodes you visit. Multi-hop facts are paths in the graph; the walk is the reasoning.

### Why it could beat transformers on long context / efficiency / reasoning
- Retrieval cost is walk length × degree, not context length. Long context only adds nodes and sparse edges.
- Multi-hop MQAR / "A→B, B→C, so A→C" is a path, not a soft average over all tokens — the structure matches the task.
- Pruning is a natural forgetting mechanism: unvisited, weak edges die; important hubs survive. That is different from DeltaNet's learned decay, which forgets by time, not by usefulness.

### What would falsify it on a toy task
- Multi-hop MQAR (2-hop): if GRWM does not beat a 1-step attention/DeltaNet baseline on 2-hop recall, the walk is not finding paths — it is just noisy nearest-neighbour retrieval. Kill it.
- Single-hop MQAR: if it is worse than the baseline even on 1-hop, the graph overhead is hurting basic recall.
- If the learned edges collapse to "only connect to the previous token" (a chain), it is a recurrent model with extra steps — check the edge distribution; if degree and hop usage are degenerate, kill it.

### Tiny prototype sketch
- State: node list (up to N=128 nodes, each a d=64 vector + a scalar age/use-count), sparse adjacency: each node keeps up to k=4 outgoing edges with weights.
- Update (per token x_t): new node `v_t = W_v x_t`. Edges: always to `v_{t−1}` (weight 1); plus to the top-2 most similar existing nodes by cosine of a learned key projection (weight = similarity). Prune: each step, decay all edge weights slightly; drop edges below a threshold; if a node loses all edges and is old, drop the node.
- Read: query node `q`. Start node = most similar existing node (by key cosine). Walk 3 steps: at each step, move to a neighbour sampled / soft-chosen by edge weight × similarity to q. Retrieved vector = weighted sum of visited nodes (weights = walk probabilities), plus the start node. Feed that to the output head.
- Test variants: walk length 1 vs 2 vs 3; k=2 vs 4; with and without the temporal edge. Log hop usage: how often does the correct answer node lie 2 hops away and get visited?

---

## 5. Surprise-Only Memory (SOM)

### Core mechanism in plain words
Most tokens are predictable from context, so don't store them. Store only the surprise. At each step the model predicts the next token from its current state; if the prediction is good, write nothing (or almost nothing). If the prediction is wrong — high prediction error — write the error, i.e. what was unpredicted about this token, into memory. Memory is a log of surprises, not a log of tokens. Reading reconstructs the past as "what I expected, plus the surprises I recorded".

### Why it could beat transformers on long context / efficiency / reasoning
- Efficiency: on repetitive / structured text, writes are rare, so a small memory covers a very long context. DeltaNet and Titans write (or update) at every step; this writes at a fraction of steps.
- It directly addresses the pigeonhole limit: the limit binds on bits stored, and predictable bits need not be stored — they can be regenerated from the predictor.
- For reasoning, the surprises are exactly the informative events (a new key-value binding, a twist, a number that breaks a pattern), which is what later recall actually needs.

### What would falsify it on a toy task
- MQAR where every pair is novel (high surprise throughout): if SOM does no better than a baseline that stores everything, and it also fails on the easy repetitive case where it should win on efficiency (same accuracy with far fewer writes), there is no win in either regime. Kill it.
- Copy-with-delay on random strings (everything is surprise): if it cannot store a random string — because the write gate saturates or the error code is lossy — the surprise code is not a faithful store.
- If the write gate learns to stay open all the time (write rate ≈ 100%), it is just DeltaNet with a gate that does nothing — log write rate; if it does not drop well below 100% on structured text while keeping accuracy, kill it.

### Tiny prototype sketch
- State: small predictor state + surprise buffer. Predictor: a tiny linear / 1-layer model that predicts `x_{t+1}` from the current read-out. Surprise `s_t = || x_t − pred_{t−1} ||` (or cross-entropy on char-LM).
- Update: write gate `g_t = sigmoid((s_t − threshold)/temp)`, threshold learned. If `g_t` high, write the error vector `e_t = x_t − pred_{t−1}` (d=64, or a compressed d=16 projection) into a small associative store — use the simplest store for the prototype (a short buffer of the last M surprises, M=32), so the test isolates the surprise gate, not the store. Read: reconstruct `x̂ = pred + retrieved_error`.
- Log: write rate on (a) repetitive char-LM text, (b) random MQAR pairs, (c) copy task. The claim is: write rate drops a lot on (a) with no accuracy loss, and stays high on (b)/(c) where it must.
- Note the circularity risk: the predictor needs the memory to predict well. Start with the predictor conditioned only on the recent window, and report if the loop fails to bootstrap.

---

## 6. Iterative Energy Retrieval (IER)

### Core mechanism in plain words
Retrieval is not one shot. It is a short iterative clean-up. The query starts noisy / partial, and the memory pulls it toward the stored item it most resembles, step by step — like recognising a half-remembered word by turning it over in your mind. Formally, the stored items are attractors of an energy function; reading is gradient descent on that energy for a few steps, starting from the query. A corrupted or partial cue can still converge to the right stored item, where a single dot product would return a blurry average of several near-matches.

### Why it could beat transformers on long context / efficiency / reasoning
- It trades retrieval compute (a few extra steps at read time) for state size: a small state can hold more items if reading is allowed to iterate and disambiguate, instead of needing a large state so that one dot product is already clean.
- It handles noisy / partial cues — the realistic case in reasoning, where the query is not an exact key — better than single-step attention, which averages near-matches.
- It is a different axis from Titans' test-time weight update: the weights / stored items do not change during reading; the query state does.

### What would falsify it on a toy task
- MQAR with noisy or partial queries (e.g. query key with some dims masked): if 3–5 iteration steps do not beat 1-step retrieval at the same state size, iteration is not cleaning anything up. Kill it.
- If iteration diverges or collapses to the same attractor for different queries (mode collapse — check: distinct queries retrieving the same item more often than the baseline), kill it.
- Copy-with-delay with exact queries: if iteration hurts exact recall vs 1-step, it is adding noise, not removing it.

### Tiny prototype sketch
- State: a set of stored patterns `P` (up to 32 patterns, each d=64) — for the prototype, store raw projected tokens, not a matrix. Energy: `E(y) = − Σ_i exp(−||y − p_i||² / τ)` (soft-min distance to stored patterns) or a Hopfield-style `−yᵀ W y` with `W` built from stored patterns; test the distance version first, it is easier to debug.
- Update: append the projected token to `P` (drop oldest / least-used when full). No per-step matrix update.
- Read: initialise `y_0 = W_q q`. Iterate 3–5 steps: `y_{k+1} = y_k − η·∇E(y_k)` (gradient step toward the nearest stored pattern), with η learned / tuned. Return `y_final` (and optionally the nearest stored pattern itself) to the output head.
- Log: distance to the correct pattern vs distance to the nearest wrong pattern, before vs after iteration. The claim is that the gap widens with iteration.

---

## 7. Wave / Cellular-Automaton Memory (WCA)

### Core mechanism in plain words
Memory is a 1-D strip of cells, and information moves by local rules, like a wave. A token writes a pattern into a few cells. At each step, every cell updates from its neighbours by a small learned local rule (a tiny MLP on [left, self, right]). Information therefore propagates at a finite speed across the strip — a fact written at position 0 reaches position 10 after ~10 steps, as a travelling wave, not by attending back to position 0. Reading is looking at a local window of cells.

### Why it could beat transformers on long context / efficiency / reasoning
- State is tiny and update cost is O(strip length × tiny rule), independent of context length once the strip size is fixed. No attention, no matrix state, no scan over history.
- Local propagation is a genuinely different inductive bias: order and distance are built into the physics (how far a wave has travelled = how long ago it was written), which may suit parity / counting / delay tasks where distance matters.
- It is the most different mechanism in this list, so if it works at all on a toy task, it is evidence the space is wider than attention vs SSM.

### What would falsify it on a toy task
- Copy-with-delay: if the wave disperses / decays before it reaches the read window at the required delay, and lengthening the delay kills accuracy faster than the baselines, propagation is too lossy. Kill it.
- Parity: if the local rule cannot carry a single bit across the strip (test: inject a bit at one end, read it at the other after N steps — if it does not survive, the channel is broken), the mechanism is dead at the primitive level, before any language task.
- If the learned rule collapses to "copy self, ignore neighbours" (no propagation — check by ablating neighbour inputs; if performance does not drop, there is no wave), kill it.

### Tiny prototype sketch
- State: strip of L=32 cells, each a vector of d=8 (total 256 numbers, comparable to d=64 × a few). Or L=16 × d=16. Pick one, keep total state budget comparable to the baselines.
- Update (per token): inject `x_t` (projected to d=8) into cell 0 (or a rotating injection cell). Then apply the local rule once (or twice) to all cells: `cell_i ← f([cell_{i−1}, cell_i, cell_{i+1}])`, where `f` is a small shared MLP (input 24 → hidden 16 → output 8), with a residual connection. Boundary cells wrap or clamp — test wrap first.
- Read: read a fixed window (e.g. cells 0–7, or the cell where the wave should have arrived given the delay) and project to d=64. For copy-with-delay, the read window should be chosen by a learned pointer based on the delay cue, not fixed — test fixed first, pointer second.
- Diagnostic first: before any LM task, run the bit-propagation test above. If the bit does not survive, do not proceed to MQAR.

---

## Ideas I rejected and why

1. **"3:1 DeltaNet : attention hybrid, but with different ratios / layer orders"** — Rejected: this is the Qwen3-Next recipe with the numbers changed. It does not change the storage primitive, so it cannot beat the pigeonhole limit; it just trades where the smearing happens. Any win would be a tuning win, not an architecture win.
2. **TTT with a bigger inner model / higher inner learning rate / more inner steps** — Rejected: Titans already does test-time weight updates with a surprise gate. Scaling the inner loop is a hyperparameter change to a known mechanism. It also makes the toy prototype slower without a new falsifiable claim — "more inner steps helps" is true of almost anything.
3. **Mamba / DeltaNet with a larger state (bigger d, more heads, wider expansion)** — Rejected: Jelassi et al.'s pigeonhole argument is about fixed-size state vs arbitrarily long random strings. Making the state bigger pushes the cliff further out; it does not remove it. At d=64 toy scale a bigger state would just win by budget, not by idea.
4. **"Attention with better positional encoding / longer RoPE / sliding window + persistent tokens"** — Rejected: positional tweaks and extra memory tokens are refinements of softmax attention, not a new retrieval primitive. Persistent tokens are already in Titans. Nothing here would be expected to change MQAR scaling behaviour.
5. **Mixture-of-SSMs / mixture-of-experts over DeltaNet layers** — Rejected: routing between copies of the same mechanism does not create a new mechanism. It adds capacity and routing noise, and at d=64 / 2 layers the router would have almost nothing to route on. The falsification would be muddy: any win could be capacity, not routing.
6. **"Just add a retrieval database / RAG over the context"** — Rejected: external retrieval over the raw context is an engineering workaround, not an architecture. At toy scale it is also cheating the test: the task is to find a better *internal* state, and a database that stores every token verbatim trivially passes MQAR while teaching nothing about compressible memory.

---

## What to test first, and in what order

1. SKM first — cheapest to falsify, clearest win condition on MQAR.
2. SCM second — parity / length generalisation is the cleanest reasoning test in the set, and the stack-ablation check is unambiguous.
3. HPM and GRWM next, in parallel if possible — both attack recall, from opposite directions (dense interference vs sparse graph).
4. SOM, IER, WCA last — SOM needs a working predictor loop, IER needs stable iteration, WCA needs the bit-propagation diagnostic to pass first. Do not spend prototype time on WCA's LM task until its bit test passes.
