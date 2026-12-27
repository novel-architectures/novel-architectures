# Trainer defaults — ADOPTED Dec 19, 2026 (fp16 autocast + compile stack)

Thomas approved Dec 19 19:28 EST. Measured 1.42x e2e, 1.44x with
sync-removal, replicated v1/v2 Kaggle T4, numerics clean, sanity val
-0.019 at 600 paired steps. Full bench: logs/kernel-fp16-2026-12-19.md.
Every new leg (320 onward) uses this stack for ALL arms unless its spec
says otherwise in writing. Plain 3.5083 is the OLD-stack (bf16 scan,
fp32 projections, uncompiled) reference; Q-kernel-rebaseline measures
plain drift under this stack. Record "stack":"autocast_fp16_compile"
in every result JSON from now on.

## Config
- Model weights/optimizer state stay fp32. Forward under
  torch.autocast("cuda", dtype=torch.float16) (projections/head on T4
  fp16 tensor cores; bf16 has NO tensor cores on T4, never autocast bf16).
- FLA scan inputs cast float16 (not bfloat16), beta passed RAW with
  use_beta_sigmoid_in_kernel=True, disable_recompute=True.
- torch.compile(model) default mode; AdamW fused=True.
- torch.amp.GradScaler("cuda") dynamic, default init scale.
- Sync-removal: single clip_grad_norm_(params, 1.0) after
  scaler.unscale_(opt); NO per-step float(gn)/ce.item()/isfinite syncs
  (check finite + log scaler scale every 50 steps, deferred); batches
  pre-generated (same seeds 1000+step, same data order) and preloaded,
  or pinned-memory H2D. Count GradScaler skips (scale drop = skipped
  step), log them, abort if skips >2% of schedule (same rule as
  non-finite). LR scheduler advances on skipped steps, as before.
- Eval under the same autocast fp16 (arm vs common bf16 eval differed
  0.0002 ppl); CE computed on float() logits.
- Timing guard stays mandatory; expect ~0.076 s/step plain shape Kaggle
  T4 (was 0.109-0.116). First compile/JIT in a fresh process can cost
  ~400s; budget it in the guard projection, later arms reuse cache.
- If candidate code graph-breaks compile into a slowdown (timing guard
  shows it), fall back to uncompiled autocast fp16 (1.035x) for that
  arm, never silently back to bf16, and declare it in the summary.

## Code (drop into run_<cand>.py, replaces scan_fla + train step)
```python
SCAN_DTYPE = torch.float16
def scan_fla(q, k, v, beta_raw, logalpha):
    dt = SCAN_DTYPE
    o, _ = FLA_FN(q.transpose(1,2).to(dt), k.transpose(1,2).to(dt),
                  v.transpose(1,2).to(dt),
                  g=logalpha.transpose(1,2).to(dt),
                  beta=beta_raw.transpose(1,2).to(dt),  # RAW, sigmoid in kernel
                  scale=1.0, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False,
                  use_beta_sigmoid_in_kernel=True,
                  disable_recompute=True)
    return o.transpose(1,2).float()
# Block.forward: beta_raw = self.Wbeta(u).transpose(1,2)  # no sigmoid here

# build: model = torch.compile(make_model(arm).to(DEV))
# opt = make_opt(model, arm, lr) with fused=True in AdamW
# scaler = torch.amp.GradScaler("cuda")
# step:
opt.zero_grad(set_to_none=True)
with torch.autocast("cuda", dtype=torch.float16):
    loss, ce, aux = model.loss(x, y)
scaler.scale(loss).backward()
scaler.unscale_(opt)
gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scale_before = scaler.get_scale()
scaler.step(opt); scaler.update()
skipped += int(scaler.get_scale() < scale_before)
sched.step()
# every 50 steps only: finite check on loss/gn, log scaler scale + skips
```
Verify block in each leg must re-run: leak future-swap (0.0), scan equiv
vs fp32 ref (fp16 out_rel ~0.0006), init-identical across arms,
batch-identity if preloaded batches replace batch(seed) calls.

## Kaggle additions — Dec 25 2026 audit (Thomas: apply all efficiencies)
Full audit: logs/kaggle-efficiency-2026-12-25.md. Checker:
`python3 scripts/kaggle_efficiency.py <runner.py>` (required rows must
not read MISSING before push; tests scripts/test_kaggle_efficiency.py).
- PAIRED_INTERLEAVE default True for shared-teacher student pairs on
  identical batches: teacher forward once per step, complete-step
  order, bench-gated with sequential fallback disclosed. Projected
  ~1.14x whole-leg (PC teacher-fwd share), unmeasured on Kaggle until
  first paired leg benches. Sequential only with written reason.
- SHIP_RAW_PRIMARY default True (397), tail64 recorded; tail bands
  only if pre-registered in writing before push. Never move bands on
  a running/queued leg.
- Seed1-in-leg elapsed-time guard (never gap-dependent), timing guard
  includes fresh compile cost (no persistent inductor cache on Kaggle).
- Not on Kaggle: ARM_CACHE (gated/ephemeral FS), full teacher-logits
  cache (~57GB/seed infeasible; pairing replaces it), data-parallel
  (changes batch semantics).


## Checkpoint/resume (Thomas Dec 26 2026)
PC legs: scripts/checkpoint_resume.py mandatory. Full resume
checkpoint every CKPT_INTERVAL=1000 steps (weights+optimizer+
scheduler+tail-avg+histories+RNG+config hash incl runner sha),
force-save + exit 75 on gaming SIGTERM/flag, exact frozen teacher
persisted to disk, leg_state.json persists probe winners/finished
arms. Local queue relaunches after gaming; arm resumes same run
(batches deterministic by step), max loss 1000 steps. Attempts cap
50 when resume ckpt/leg-state exists (2 crash-loop cap otherwise).
Resume events disclosed in headline JSON + summary. Reference glue
416/417 runners. Config-hash mismatch = stale ckpt renamed, fresh
start loudly, never silent resume under changed code.

## KD temperature T=1 (Thomas Dec 27 2026, 430 PASS)
430 KD-TEMP1 PASS: T=1 tail64 3.1190 vs T=2 3.1510, mean gap
+0.03200 (seeds +0.02886/+0.03514) > PASS +0.0235, 6000 steps,
frozen 414 teacher. PERMANENT DEFAULT for every new/queued KD leg:
temperature T=1, alpha0.5, loss 0.5*CE + 0.5*1^2*KL(student ||
teacher) = 0.5CE+0.5KL, ALL arms incl. control. No T=2 inheritance,
no temperature sweep/rescue. Running legs untouched (fairness);
queued-not-started legs re-lock to T=1 pre-start with abs gates
re-based on 430 temp1 3.1190 where applicable, disclosed in spec.
Record distill temperature=1.0 in arm recipes/summary.
STALE-ASSERT GUARD (Dec27, after 417 verify death 02:38 + 435 ERROR
~03:35, both zero-step stale T=2-era asserts): before pushing or
launching any KD leg, run
`python3 scripts/audit_stale_kd_asserts.py <runner> <spec>` — must
exit 0. It fails on DISTILL_T/KD_TEMPERATURE/T_BY_ARM != 1.0,
kd_coeff assert != 0.5, arm-recipe temperature != 1.0, or prose
locking T=2. Also confirm the kernel slug is in
logs/kaggle-active.txt at push time (435's ERROR sat unnoticed
because its slug was missing and self-loop never polled it).
