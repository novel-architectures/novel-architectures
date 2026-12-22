# Gemini code review of scm.py, comp85.py, train_comp85_charlm.py — reviewer: Gemini 3.6 Flash (custom.gemini), 2026-11-20 ~22:45 EST

### CRITICAL SEVERITY

#### 1. Stack Soft Leaks in "Hard" Mode and Undefined Gradient Dynamics
* **File & Line:** `scm.py`, lines 162–181
* **Code:**
```python
pushed = torch.cat([push_vec.unsqueeze(1), S[:, :-1]], dim=1)
popped = torch.cat([S[:, 1:], torch.zeros_like(S[:, :1])], dim=1)
S = (a_push.unsqueeze(-1).unsqueeze(-1) * pushed
     + a_pop.unsqueeze(-1).unsqueeze(-1) * popped
     + a_noop.unsqueeze(-1).unsqueeze(-1) * S)
```
* **Why it matters:** 
  1. The stack implementation **never executes discrete push/pop operations during standard training**. `S` is calculated as a continuous convex combination of shifted tensors across the sequence. Unless `hard_stack=True` (which is disabled by default in LM training: `train_comp85_charlm.py` does not set `hard_stack`), `S` is a soft, continuous buffer where information decays exponentially rather than obeying LIFO semantics.
  2. When `hard_stack=True` is set, `acts_eff` uses `F.one_hot(acts.argmax(dim=-1))` with **no Straight-Through Estimator (STE)** or Gumbel-Softmax estimator. As a result, the controller receiving signals from `S` gets **zero gradients** through `acts_eff` to `ctrl`. In language modeling (`train_comp85_charlm.py`), where auxiliary classification loss is explicitly disabled ("NO aux action CE"), enabling `hard_stack` would completely freeze learning in the controller.
  3. The paper/claim describes a "hard/discrete push/pop" stack mechanism, but the evaluated model relies on a continuous interpolation across linear transformations.

#### 2. False Attribution of Gains to Stack/Counter Mechanism
* **File & Line:** `comp85.py`, lines 38–62; `train_comp85_charlm.py`, lines 36–42
* **Code:**
```python
# comp85.py
def charlm_logits(self, x):
    h = self.emb(x)
    hr = self.recall_column(h)
    hs = h
    for blk in self.stack_layers:
        hs = blk(hs)
    return self.mqar_head(self.ln_recall(hr) + self.ln_stack(hs))
```
* **Why it matters:**
  `Comp85Model` integrates a **TTT (Test-Time Training) fast-weight memory layer** (`TTTFastWeightLayer`) directly into `self.recall_column(h)`. TTT fast-weight layers dynamically adapt weights step-by-step during inference, providing substantial capacity to boost language modeling perplexity. 
  
  Attributing performance improvements on WikiText over a standard Transformer baseline to the "stack-augmented architecture" is invalid. The architecture combines a soft stack with a fast-weight TTT layer. There is no controlled baseline proving the stack itself improves performance over the TTT mechanism alone on language modeling tasks.

---

### MAJOR SEVERITY

#### 3. Loss Multi-Counting in Counter Update State
* **File & Line:** `scm.py`, line 185
* **Code:**
```python
counters = (1 - reset) * counters + dc
```
* **Why it matters:** 
  `dc` is derived via `torch.tanh(ctrl[:, 3:3 + self.n_counters])`. Since `counters` are passed continuously step-to-step without gradient detachment (`ctrl_in = torch.cat([xt, top, counters], dim=-1)`), Backpropagation Through Time (BPTT) accumulates gradients across long sequence horizons without scale normalization. This causes counter activations to drift and destabilizes training dynamics over longer contexts.

#### 4. Stack Depth Tracking Disconnect
* **File & Line:** `scm.py`, line 182
* **Code:**
```python
depth = (depth + a_push - a_pop).clamp(min=0.0)
```
* **Why it matters:** 
  `depth` is tracked purely as an unattached scalar metric for logging (`self.last_mean_depth`). It has zero functional interaction with stack truncation, overflow prevention, or `S` indexing. If the soft stack pushes content past `max_depth` (32), data at index `31` is silently dropped without impacting `depth`. `depth` can read `< 32` while deep stack values are being systematically discarded by `S[:, :-1]`.

#### 5. Evaluation Data Loader Determinism Bug
* **File & Line:** `train_comp85_charlm.py`, line 49
* **Code:**
```python
x, y, mask = lm.batch(batch, seed=90000 + i, split=split)
```
* **Why it matters:**
  Validation/Test metrics are evaluated over a hardcoded sample of only **10 fixed batches** (`range(10)`). Evaluating language models on just 10 fixed batches (batch size 64) yields a non-standard evaluation protocol that under-samples validation/test splits and artificially lowers the variance of the reported validation perplexity.

---

### MINOR SEVERITY

#### 6. Ineffective Ablation Guard in SCM Read Projection
* **File & Line:** `scm.py`, lines 188–193
* **Code:**
```python
top_read = torch.zeros_like(S[:, 0]) if self.ablate_stack else S[:, 0]
c1 = counters[:, 0]
feats = torch.cat([
    top_read,
    torch.sin(math.pi * c1).unsqueeze(-1),
    torch.cos(math.pi * c1).unsqueeze(-1),
    counters[:, 1].unsqueeze(-1),
], dim=-1)
```
* **Why it matters:** 
  Setting `ablate_stack=True` zeroes `top_read`, but `c1` and `counters[:, 1]` remain active in `feats`. However, in `train_comp85_charlm.py`, the module description claims: "The counter/parity column is a parity specialist and has no role in LM, so it is unused". While counter projections in `read_proj` are non-zero, they receive no training signal targeted at counters during LM training, rendering the ablation logic partially redundant for LM evaluation paths.

---

### VERDICT

**The claimed results cannot be trusted.**

The benchmark claims that candidate 85 is a "stack-augmented language model that beats a small transformer on WikiText." However, the codebase reveals two fundamental invalidations:
1. The model architecture embeds a **TTT fast-weight layer** (`TTTFastWeightLayer`) inside the recall path, which accounts for the language modeling capabilities rather than the stack architecture.
2. The stack layer (`SCMLayer`) is **not discrete** during training; it acts as a continuous interpolation layer. When configured to be hard/discrete via `hard_stack=True`, gradient flow breaks completely due to the lack of a straight-through estimator or auxiliary objective.
