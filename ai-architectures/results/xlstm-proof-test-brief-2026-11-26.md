# xLSTM proof test — brief (Nov 26, 2026)

## The pick

**xLSTM** (Beck et al., arXiv:2405.04517, NeurIPS 2024; code:
github.com/NX-AI/xlstm) — the first genuinely NEW architecture family
tried here after comp101 hit a local optimum. CPU screening killed 21
candidates across 7 batches, zero wins, covering every TTT inner-loop
variation, every surround-the-lattice variant, the lattice recurrence,
the stack action set, three mixing families, a different objective,
more test-time compute, and a different memory. The scaling law
predicts the d=512 rung-1 lands ~3.3, not sub-3.0. Thomas asked Nov 26
~02:11 for a new family, not another comp101 variation.

What is different: xLSTM is an LSTM, not a fast-weight / attention /
SSM variant. Two new cells with exponential gating (input gate is
exp, so a strong write can exceed 1 before stabilization — the cell
can *revise* storage decisions, unlike sigmoid gates that saturate):

- **mLSTM** — a DH x DH matrix memory per head with a **covariance
  (outer-product) update** `C <- f*C + i*outer(k,v)`, plus a normalizer
  state `n` that makes retrieval a ratio `h = (q^T C)/max(|q^T n|,
  exp(-m))` (like attention's softmax denominator). Fully
  parallelizable. This is the component that carries the LM
  performance.
- **sLSTM** — a scalar memory with **memory mixing** (recurrent
  connections from the hidden state into the gates), the
  state-tracking half: parity 1.0 vs mLSTM's 0.04.

Why it could beat comp101: the write is a covariance outer product,
not a gradient step (TTT) and not an error correction (DeltaNet's
delta rule) — a genuinely different memory mechanism, and the only
one of the three that is *not* trying to approximate gradient
descent. The normalizer makes retrieval scale-free. Paper results:
1.3B xLSTM[7:1] on 300B SlimPajama, val ppl 8.92 at 16k context vs
Mamba 14.00; competitive/superior to Transformers and SSMs at
125M-1.3B. The exponential gating + normalization is the one axis
the program has not varied (every TTT variant used sigmoid/bounded
gates and a learned inner lr).

Key risk: every paper number is 125M+ params / billions of tokens.
At 1.2M params / 1500 steps the advantage may not show (same risk
as Focus). The mLSTM is a matrix fast weight in spirit, so it
shares the fixed-state ceiling question with DeltaNet/TTT — and the
sLSTM state-tracking half is absent from this first test.

## Runner-up and others checked

- **Latent Lattice LMs** (Duggal et al., arXiv:2611.21608, Nov 16
  2026, MIT CSAIL + Adobe) — per-layer horizontal recurrent latent
  streams conditioning attention/KV/MLP; 406M improves Transformer
  15.41 -> 14.40 (FineWeb-Edu, 20B tokens) and improves GDN/Mamba-2
  at every state size. Runner-up, but an add-on, not a standalone
  family, and the gain is modest (~6.5%). Note for later: it could
  compose with comp101 or xLSTM.
- **HGRN2** (arXiv:2404.07904) — gated linear RNN, but the paper
  calls it "an improved parameterization of GLA", too close to
  killed DeltaNet/GDN-2.
- **Hymba** (arXiv:2411.13676) — hybrid attention+SSM heads, but
  Griffin hybrid was killed and batch 6 showed the mixer is
  interchangeable.
- **Mamba-2 / GLA / RWKV-7 / Titans** — already killed or too close
  to killed families. **RetNet, HGRN, gated linear attention** —
  same linear-recurrence family as DeltaNet, excluded.

## Implementation (this test = mLSTM cell only, xLSTM[1:0])

`XLSTMLayer` in `prototypes/torch_lab/models.py`, wired as
`--ttt-xlstm` through `comp85.py` and `train_comp85_charlm.py`
(same pattern as the other TTT swaps; mutually exclusive with all
of them). Faithful to the official
`recurrent_step_stabilized_simple` backend (NX-AI/xlstm), verified
against the repo source:

- q/k/v projections d -> NH*DH (NH = d//32 heads, DH = 32, so inner
  dim = d); per-head SCALAR gates from concat[q,k,v]
  (Linear(3*inner, NH)).
- Forget gate is effectively sigmoid (`logsigmoid`), input gate is
  exp — the stabilizer `m = max(log_f + m_prev, log_i)` keeps every
  exp() argument <= 0, so no overflow by construction (the
  Toaster-style blowup cannot happen here).
- k scaled by 1/sqrt(DH) before the outer product and the normalizer
  update; retrieval denominator `max(|q^T n|, exp(-m)) + eps`.
- Init (official): fgate weight zero, bias linspace(3, 6) across
  heads (forget starts ~0.95-0.9975, long memory); igate weight
  zero, bias ~N(0, 0.1). Per-head LayerNorm on the output.
- The sLSTM cell and the official layer's causal conv /
  up-projection / output gate are NOT included — the Block already
  provides LayerNorm + residual + MLP, and the mLSTM cell is the
  component that carries the LM performance. Full xLSTM[7:1]
  (mLSTM + sLSTM) is the follow-up if this beats the bar.
- Params: d=128 model is 1,230,321 (+2.9% vs the plain comp101
  d=128's 1,196,074 — the mLSTM q/k/v are d->d per head; noted, not
  hidden). Note: 1,194,026 is the *Toaster* config's count (Toaster
  has no lattice tap, so it is 2,048 fewer than plain comp101 — the
  TTT layer's lattice-z projection is 64x32). d=64 screen model is
  471,021 vs 467,946 (+0.66%).
- Diagnostics: `xlstm_gate_mean` / `xlstm_denom_mean` in the result
  dict (trainer reads them like `toaster_hidden_mean`).

## Stage 1 gate: leak-check PASS

`scripts/leak-check.py --ttt-xlstm --d 64`: worst diff 0.000e+00
on both cuts (t=8, t=24). Causal by construction — the recurrence
is strictly per-token sequential.

## CPU screen: TIE, not a win (Nov 26 ~07:30 EST)

Protocol v1 (d=64, seq 64, batch 8, 200 steps, lr 5e-3, warmup 10,
seed 0, WT2, --lattice --causal-ttt --ttt-xlstm), 425.5 s:

| run | val | test | params |
|---|---|---|---|
| xLSTM | **8.655** | 8.630 | 471,021 |
| comp101 baseline (c1) | 8.647 | 8.565 | 467,946 |
| comp101 seed1 | 8.726 | — | 467,946 |

Val +0.008, test +0.065 — both inside seed noise (comp101 seed1
was 0.08 worse than seed0). A statistical tie. The mechanism is
healthy: no NaN at lr 5e-3, finite loss (2.171), and the xLSTM
column carries the model (lattice ttt_val 8.655 vs zero_val 14.08;
ablation stack val 9.021). But the screen is too small to
distinguish xLSTM from TTT — the paper's advantage is at 125M+
params / billions of tokens, and at d=64 the matrix memory is 2
heads x 32x32. So the screen does NOT kill it (unlike the 21
screen deaths, which were clearly worse), and does NOT promote it
either. The d=128 proof test is a genuine test, not a
confirmation.

## GPU proof test: QUEUED, not yet run

Kernel dir `kaggle/kernel-comp101-wt2-d128-causal-xlstm/`
(run script + metadata, compiles clean). Recipe: d=128, 1500
steps, WT2, AdamW lr 5e-3 (the comp101 proof-test recipe — matches
the 3.828 bar exactly), warmup 100, seed 0, batch 64,
--lattice --causal-ttt --ttt-xlstm. Result file:
`torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-xlstm.json`.
30-step smoke asserts finite loss, flags, ttt_layer == "xlstm",
params == 1,230,321.

Queued via `bash scripts/queue-push.sh
kaggle/kernel-comp101-wt2-d128-causal-xlstm --eta-seconds 2700`
(0.75h). **Status: HELD by the quota guard** — the queue
processor confirms "needs 2700s, only 1.66h left (2h reserve) —
holding". It pushes automatically after the **Nov 28 00:00 UTC
Kaggle refresh** (30h/week), when quota recovers, provided no
kernel is running. ETA for the number: after the refresh, ~0.75h
of GPU + pull time — realistically Nov 28 daytime, after Toaster
v2 if that is queued first (it was claimed first in tasks.md).

Do NOT push manually before the refresh (quota guard), do NOT use
Thomas's PC for it.

## What the proof test decides

- **Beats 3.828 clearly** (and ideally the d=128 proofs:
  DeltaNet 3.938, Longhorn 3.9372, MoE proof 3.7816): xLSTM is a
  live family. Next step is the full xLSTM[7:1] (add the sLSTM
  cell) and, per the extremely-promising-only rule, a scaling-law
  check before any d=512 run.
- **Lands ~3.8-3.9 (tie with the other d=128 proofs):** the mLSTM
  mechanism is no better than TTT/DeltaNet at this scale. Close
  the leg; the sLSTM half is unlikely to rescue it at 1.2M params
  (its value is state tracking, not LM perplexity at this size).
- **Diverges / NaN:** investigate the stabilizer at d=128 (the
  smoke test fails fast; retry at lr 2e-3 like Toaster v2). A
  divergence would be surprising given the stabilizer bounds every
  exp() argument.
- **Sub-3.0:** breakthrough — report immediately, do not wait for
  the morning window.

## Files

- `prototypes/torch_lab/models.py` — `XLSTMLayer`
- `prototypes/torch_lab/comp85.py` — `ttt_xlstm` flag + mixer swap
- `prototypes/torch_lab/train_comp85_charlm.py` — `--ttt-xlstm`,
  `xlstm_gate_mean` / `xlstm_denom_mean` diagnostics
- `scripts/leak-check.py` — `--ttt-xlstm` (PASS, 0.000e+00)
- `results/cpu-screen-xlstm.json` — screen result
- `kaggle/kernel-comp101-wt2-d128-causal-xlstm/` — GPU proof-test
  kernel (queued, held by quota guard to Nov 28 refresh)
- `logs/pending-pushes.txt` — queue entry (eta 2700s)
