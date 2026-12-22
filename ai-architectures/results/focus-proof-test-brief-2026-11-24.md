# Focus proof test — brief (Nov 24, 2026)

## Verdict: FAIL — kill outright

comp101 + Focus, d=128, 1500 steps, WT2: **val 3.9735 / test 4.1201**.
Bar is 3.828 (best clean). DeltaNet's proof was 3.938. Focus is worse
than both, so per the proof-test rules the leg is closed. Program
stays scale-only.

## The number in context

| run (d=128, 1500 steps, WT2, causal) | val ppl | test ppl |
|---|---|---|
| best clean (recipe) | 3.828 | — |
| DeltaNet proof | 3.938 | 4.100 |
| Griffin proof | 3.935 | 4.099 |
| MARCH proof | 3.947 | 4.094 |
| **Focus proof** | **3.9735** | **4.1201** |

Focus is the worst of the four mechanism proofs, by a clear margin
(0.035 behind DeltaNet, 0.146 behind the bar). Not noise: the loss
curve had flattened by the end (train loss 1.393 at step 1250,
1.372 at step 1500), so more steps at this scale would not have
closed the gap.

## The mechanism did engage

This is not a MARCH-style non-result. The hypernetwork's Θ moved:
mean 0.119 at init → 0.114 at 30 steps → **0.241 at 1500**;
std 0.0 at init → 0.0013 at 30 steps → **0.0429 at 1500**.
The adaptive filters differentiated across bins and drifted away
from pass-through. They just did not buy perplexity at this scale.

Supporting numbers from the result JSON
(`results/torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-focus.json`):
- final train loss 1.3725, eval loss 1.3796, heldout acc 0.5973
- loss trajectory: 7.586 → 1.720 (250) → 1.528 (500) → 1.505 (750)
  → 1.436 (1000) → 1.393 (1250) → 1.372 (1500)
- lattice diag: TTT col 3.973 vs zero col 27.78, mlp col 26.95,
  ctrl col 4.396 — Focus beats its own control (4.396 → 3.973),
  just not the bar
- stack ablation 4.788 (the stack still matters: 3.97 → 4.79
  without it)
- params 1,314,059 (+119,776 vs DeltaNet comp101)

## What the proof does and doesn't establish

It establishes: at d=128 / 1500 steps, adaptive IIR filtering in
place of the DeltaNet TTT block does not beat the best clean score,
even with the hypernetwork engaged. It does not establish that
Focus could never help — the paper's claim is a 22M-param model on
enwik8, a much bigger regime than this proof, and adaptivity's value
may grow with scale and sequence length. But the proof-test bar is
what it is, and Focus missed it by more than the other three
mechanisms did. No scale leg for Focus is planned; the scale ladder
(rung-1 headline, chunk 1 queued for the Nov 28 Kaggle refresh)
is the remaining route to ~2.0.

## Design (as implemented)

Paper: Lutati et al., arXiv:2305.14952. Focus replaces the DeltaNet
TTT block in comp101 (recall column: TwoHop, TwoHop, Focus); stack
column untouched; LatticeBlock wrap under `--lattice`. Flag
`--ttt-focus`, mutually exclusive with `--ttt-deltanet` /
`--ttt-gdn2` / `--ttt-march`. Default build bit-identical (verified:
DeltaNet comp101 still 1,194,283 params).

- Hypernetwork H: causal depthwise conv (kernel 32, left padding
  only) → per-bin adaptive max-pool to O=4 → shared 2-layer MLP
  (O→32→2F) with sigmoid → Θ ∈ (0,1)² per (channel, bin). Last MLP
  layer zero-weight, bias −2.0, so Θ starts ~0.12 (near pass-through).
- Filtering: causal 2nd-order IIR recurrence
  y[t] = x[t] − θ0·y[t−1] − θ1·y[t−2], state reset at bin
  boundaries, Θ shifted right one bin (bin 0 = pass-through).
- **Deviation from the paper, deliberate:** the paper filters by
  chunked FFT (Eq. 4–8), but an FFT mixes positions within a bin,
  so x_f[t] would depend on future tokens in the same bin — a leak.
  The recurrence is the same transfer function (Eq. 5 / Eq. 32, the
  paper's own §7 note), exactly causal. The conjugate in Eq. 6 is a
  sign convention; §4's causal impulse response is what's implemented.
- H's global conv is the causal depthwise conv above, not the Fu et
  al. long conv (fixed-size, works at any length, causal by
  construction).
- Chunk/bin sizes: M=32 (4 attention chunks), R=L//4 (4 time bins),
  F=1. The paper states C=32 and NFFT=L/4 only for the synthetic
  task (L≥1K); at L=128 that would give a 4-token local window.
- Local attention: Q from raw x, K/V from filtered x_f, 4 heads via
  nn.MultiheadAttention, block-diagonal causal mask (within chunk,
  j≤i). MEGA gates per Eq. 11–14.
- Diagnostics on the layer: `last_theta_mean`, `last_theta_std`
  (std of Θ across bins — ~0 means the hypernetwork never adapted;
  the MARCH null_rate analogue).

## Gates (all passed before training)

- Construction check: DeltaNet comp101 1,194,283 params (shared
  code intact); Focus comp101 1,314,059; TTT ablation moves logits
  by 0.487 max (layer is live); mutual exclusion raises correctly.
- Leak gate: `scripts/leak-check.py --lattice --causal-ttt
  --ttt-focus --d 128` → PASS, worst diff 0.000e+00 (both cuts).
  Extra T=128 probe (cuts t=40 mid-bin-1, t=100 mid-bin-3,
  exercising the shifted-Θ path) → PASS, 0.000e+00.
- 30-step CPU smoke: finite losses, final train loss 4.681,
  val 14.439, theta_std 0.0013.
- 30-step GPU smoke on the Colab T4: val 14.433 — matches the CPU
  smoke, params 1,314,059, TF32 off, ttt_layer "focus".

## How the run was done (Colab T4)

Runner: `kaggle/run_focus_colab.py` (modelled on the Griffin Kaggle
runner). TF32 off, asserts CUDA, hash-verifies WT2 files, 30-step
GPU smoke with asserts (finite loss, flags on, `ttt_layer ==
"focus"`, params == 1,314,059, vocab 1153, device cuda), applies
`kernel_time_guard.assert_kernel_time` (setup_s=180), then the
1500-step headline. Proof spec: d=128, 1500 steps, WT2, seed 0,
batch 64, AdamW lr 5e-3, warmup 100, `--lattice --causal-ttt
--ttt-focus`.

Getting code onto the ephemeral runtime (no upload tool): the 12
needed modules + runner tarred (71KB), base64'd (95,304 chars),
sent in 2 chunks of 48,000 chars via `colab.py execute` (each
appended to `/tmp/focus/bundle.b64`), decoded and extracted on the
runtime to `/tmp/focus/focus/`. Verified present before running.
Limits found: a single CLI argument caps at 128KB (a 1MB chunk
fails with "argument list too long"); a 1MB `execute-file` call
503s; the execute_code per-minute quota trips at ~10 calls in
~2 minutes — pace calls, one every few seconds at most.

Getting the data on was the hard part. The trainer's S3 URL
(`s3.amazonaws.com/research.metamind.io/.../wikitext-2-raw-v1.zip`)
is dead: 301 → PermanentRedirect (use the bucket endpoint) →
AccessDenied on the endpoint; `curl -k` doesn't help, the bucket
now denies the request. The HuggingFace zip path is gone too — the
`wikitext` repo now ships parquet only. What worked: download the
three parquet files
(`wikitext-2-raw-v1/{train,validation,test}-00000-of-00001.parquet`)
from `huggingface.co/datasets/wikitext/resolve/main/` and
reconstruct the raw files as `"\n".join(texts)` — verified
byte-identical to the lab copy by sha256 on all three splits
(train c58d555a…, valid 714a24a5…, test aca2f467…). The runner's
hash check then passed. The local copy is the same data; nothing
about the eval protocol changed.

The ~2-hour headline exceeds the 600s execute_code hold, so it ran
backgrounded on the runtime (detached subprocess, `start_new_session`,
stdio to `run.log`) and was polled.

## Runtime incident (worth knowing for the next Colab run)

The first runtime (`r-5a1e09c8…`, T4) was reclaimed by Colab ~30
minutes in — `get_runtime` returned "not found", runtimes list
empty — killing the run at roughly step 130. No checkpoint exists
(the charlm trainer cannot save progress), so ~18 minutes of
training was lost outright. `create_runtime` then 503'd twice over
~15 minutes before a third attempt succeeded (new runtime
`r-9994e61b…`). The API itself stayed up throughout (`specs` and
`subscription` answered fine), so this was creation-side capacity,
not an outage. Mitigation that worked: a heartbeat poll every 5
minutes (reads `run.log` tail + checks the PID) — the replacement
runtime held for the full ~2h11m. Lesson: for a multi-hour Colab
run, keep the kernel busy with frequent light polls, and expect a
reclaim to cost the whole run — there is no resume.

Cost: Focus runs 4.4 s/step on the T4 — 2.4× slower than Griffin
(2.08 s/step), because the IIR recurrence is a Python loop over 128
positions. Wall clock launch→DONE ~2h11m (smoke + guard + headline
+ eval). Trainer-reported seconds 3505.8 (training loop only).
