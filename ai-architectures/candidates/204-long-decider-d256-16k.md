# Candidate 204 — the long decider: best config at d=256/16k vs H-Net 3.3109

> Designed Dec 11, 2026 (~12:20 EST) at Thomas's go-ahead ("do what's
> happening now"), while candidate 203 seed 1 runs on Andrew's Kaggle
> account. Launch is GATED on the 203 two-seed verdict — this spec is
> written now so 204 fires the moment 203 closes, with no design delay.
> Claimed in QUEUE.md / STATE.md Dec 11 ~12:05 EST; driver do not
> duplicate.

## Why this, why now

Thomas's decision, Dec 11 ~09:03 EST: finish 203, then ONE decisive
long-training test. Beat H-Net's d=256/16k val **3.3109** and the
architecture line continues/scales; miss and it stops or pivots. No
more screen-scale grind — the search has converged (~200 candidates,
one proof-scale pass against a stale anchor).

The evidence that makes this the right decider:

- 202 PASS: 163(c) d=128/1500 two-seed mean val 3.5817. The deep
  config trains properly at proof scale; the Dec 7 failure was lr.
- 203 seed 0: 163(c) 3.5853 vs 169(c) 3.5887 at d=256/1500 — dead
  tie (gap 0.0034). Width bought nothing at 1500 steps for either
  config (both ~3.59 at d=256 vs ~3.58 at d=128). At proof budget
  the binding constraint is training length, not width or mixer.
- H-Net reached 3.3109 only by training 16k steps (10.7x the proof
  token budget). Nobody has ever run the 163(c)/169(c) config long.
  Whether it scales with training like H-Net did is the one
  untested question, and it is exactly the continue-or-stop question.

## Config (with swap rule)

Default: **169(c)** — tied at d=128 (3.5742 vs 3.5817) and tied on
203 seed 0 at d=256, with ~12% fewer params (11,063,504 vs
12,357,328). Cheaper config carries a tie.

Swap rule, read off the 203 two-seed verdict (G = mean(169c) −
mean(163c), val seq-256):

- 203 PASS for 163(c) (G ≥ +0.10, per-seed same sign): run
  **163(c)** flags instead. Everything else in this spec unchanged;
  params 12,357,328; T4 step time 5.347 s/step (arm A measured).
- 203 LOCATED (169c wins, G ≤ −0.10), KILLED/tie (|G| < 0.05), or
  INCONCLUSIVE: run **169(c)** as specced. Params 11,063,504; T4
  step time 5.651 s/step (arm B measured — slower per step despite
  fewer params; the vector mLSTM second pass costs more than HGRN2).

Flags: exactly the 203 arm flags for the chosen config (203 spec,
Design section). No other architecture change. This is a scaling
test of a known config, not a new candidate.

## Budget match vs H-Net 16k (verified from the result JSON)

H-Net run `torch-hnet-charlm-d256-wt2-causal-lr5e3-warmup100-s16000-seq256.json`:
d=256, seq-256, batch 32, 16000 steps, lr 0.005, warmup 100,
seed 0, WikiText-2, params 6,614,701, val 3.3109 (eval_loss
1.1972), test 3.3992, ran on AWS A10G in 34,795s.

204 matches: d=256, seq-256, batch 32, **16000 steps**
(131,072,000 chars — same token budget), lr pinned 5e-3, warmup
100, one cosine T_max 15900 eta_min 0.1x, WikiText-2 only, TF32
off, seed 0 first.

Stated plainly so the verdict cannot be misread: this matches
training budget (steps/tokens/lr), NOT params or wall-clock. The
204 config carries 1.67x H-Net's params (169c) and ~2.6x its T4
step cost. Beating 3.3109 under those terms means the architecture
converts a matched training budget into a better model; it does
not by itself prove efficiency. Params and wall-clock are reported
alongside the verdict either way.

Why lr pinned 5e-3, no probe: the 200-step probe picked the
too-hot 1e-2 twice and cost 0.19–0.24 val ppl (201/202 lessons).
5e-3 is the anchor lr for both configs at d=128 and d=256 and the
lr H-Net's 3.3109 was trained at. Matched lr is part of the
question.

## Runtime and route (the honest problem, and the fix)

Measured T4 step times at d=256 (203 seed 0): 169(c) 5.651 s/step,
163(c) 5.347 s/step. A 16000-step run is therefore ~25.1h (169c)
or ~23.8h (163c) of GPU time — past the 42,000s (11.67h) Kaggle
kernel guard and any single Kaggle session. It cannot run as one
Kaggle kernel. Two routes:

### Primary: Kaggle checkpoint-resume chunks (free)

The trainer already supports exact resume, verified in code Dec 11:
`run_hnet(..., resume=True, ckpt_interval=500)` writes periodic
checkpoints (model + optimizer + RNG + scheduler state +
total_steps) via `checkpoint.periodic_save`, and on resume loads
the latest checkpoint for the config prefix, restores optimizer,
RNG, and scheduler, and continues at step+1
(`prototypes/torch_lab/train_hnet_charlm.py` resume block;
`prototypes/torch_lab/checkpoint.py`). Cosine and tau schedules
continue exactly IF `steps=16000` is passed identically in every
chunk (the trainer warns if total_steps differs — that warning
firing is a falsification event, see below).

One piece does NOT exist yet and must be added before launch: a
clean early stop. The loop currently always runs to `steps`. Add
`stop_after_step` (break after the periodic checkpoint at that
step, write a chunk summary JSON with steps_executed and
resumed_from). Small, surgical change; verification owed before
any 204 kernel pushes:

1. Local resume-equivalence test: short run (e.g. 300 steps,
   d=128) uninterrupted vs split 150+150 with stop/resume —
   final val and a weight checksum must match to float tolerance.
   If they do not match, the chunk route is not exact and 204
   does not launch on Kaggle until fixed.
2. Kaggle handoff smoke: two tiny chunk kernels (e.g. 2x100 steps
   at d=256) proving checkpoint output mounts into the next kernel
   (kernel_sources) and resume picks up at the right step. Run it
   on whichever account has expiring quota; ~20 min.
3. Dataset version bump with the trainer change on BOTH accounts
   (charlesblob/arch-lab and andyrew09/arch-lab), sync-dataset
   discipline as usual. 203 seed-1 kernels already pushed are
   unaffected (they mount the version current at push).

Chunk plan (169c numbers; 163c is ~5% faster): 4 chunks x 4000
steps ≈ 6.3h GPU each, well under the 42,000s guard with smoke +
eval + 20-min margin. Each chunk kernel: steps=16000,
resume=True, stop_after_step at 4000/8000/12000/16000, identical
flags/seed so the checkpoint prefix matches. Chunk k+1 mounts
chunk k's output via kernel_sources and copies
`lab/checkpoints/{prefix}-step*.pt` into its own lab/checkpoints/
before calling run_hnet. Checkpoint size ~135MB (11M params,
weights + Adam moments) — fine for kernel output. Final chunk
also runs the seq-64 eval-only leg (0 steps, init-from link
asserted, 198 lesson) and writes the headline result JSON.

Accounts/quota: both accounts refresh Dec 12 00:00 UTC (Dec 11
7 PM EST) to 30h GPU. 204 seed 0 (~25.1h) fits one account's
week; seed 1, if owed, runs in parallel on the other account.
Wall-clock per seed ≈ 26–28h including queue and three handoffs
(driver-dispatched; each handoff is a push once the prior chunk
lands). Quota guard per chunk as in 203 (smoke projection +
20-min margin vs live remaining, checked before every push).
Bookkeeping: Thomas-account chunks in logs/kaggle-active.txt,
Andrew-account chunks in logs/kaggle-active-andrew.txt, account
named in QUEUE.md/STATE.md per chunk. Never mix the active files.

### Fallback: AWS g5.xlarge (only if the Kaggle route fails verification)

Single uninterrupted run on the existing GPU instance
(i-0aca8b0b751f8a1aa, Elastic IP 18.219.94.246, A10G). H-Net plain
ran 2.172 s/step on A10G; 169(c) A10G step time is unmeasured,
estimate ~2.5–3.0 s/step → 16000 steps ≈ 11–13h ≈ $11–13 at
~$1.01/hr, inside the ~$115.83 remaining under the $200 cap.
Periodic checkpoints stay on local disk; resume is same-machine.
Use this route ONLY if the resume-equivalence test or handoff
smoke fails, or Kaggle quota cannot cover the chunks in the
refresh week — Kaggle first is the standing rule. Budget check
against METRICS.md before any AWS start, instance stopped after,
ps-check first (Dec 1 rule).

## Verdict (pre-registered, val ppl seq-256 vs 3.3109)

Decisive gap D = 3.3109 − val204. Positive = 204 beats H-Net.
Single seed first (cost); second seed only if close.

- PASS (continue/scale): D ≥ +0.10 on seed 0. The config beats
  H-Net clearly at matched budget. Next step is a scaling
  decision for Thomas (bigger/longer, paper), not another screen.
- KILLED (stop/pivot): D ≤ −0.10 on seed 0. Clear miss at matched
  budget with 1.67x params. Per Thomas's Dec 11 rule the
  architecture line has had its fair shot: stop or pivot, no
  rescue candidates.
- CLOSE (second seed owed): |D| < 0.10. Run seed 1 (parallel
  account if quota allows), verdict on the two-seed mean with the
  same ±0.10 bands. If the two-seed mean still lands |D| < 0.05,
  that is a tie — and a tie is not a beat: with 1.67x H-Net's
  params it reads as a miss for continue purposes (stop/pivot),
  recorded as a located finding that the config matches H-Net at
  matched budget. No third seed (156/158 precedent).
- Tie-break guard (163d lesson): if D lands within 0.02 of either
  ±0.10 threshold on seed 0, treat as CLOSE and run seed 1 rather
  than firing PASS/KILLED on a margin inside seed noise. (Seed
  noise at proof scale measured ~0.001–0.03; at 16k steps it is
  unmeasured for this config — another reason close calls get a
  second seed.)

Secondary, reported only: test ppl vs H-Net 3.3992; seq-64
eval-only val; bucket profile; mean chunk length / router health;
params and wall-clock vs H-Net; train-loss curve shape at chunk
boundaries (resume seams must be invisible).

## Falsification (stop, defer verdict, diagnose)

- Param count differs from the 203-verified count for the chosen
  config (169c 11,063,504 / 163c 12,357,328; backbone 3,717,290).
- Any chunk logs the total_steps-mismatch warning, resumes from a
  step other than the chunk boundary, or the scheduler restore
  falls back to last_epoch (LR seam).
- Final steps_executed != 16000, or eval-only leg executes steps,
  or init-from step/sha link mismatches.
- Divergence at 5e-3 (fail-fast non-finite guard fires), router
  disconnects (mean_super_chunks ≤ 1.5), or smoke asserts fail.
- Resume-equivalence local test or Kaggle handoff smoke fails —
  204 does not launch on the chunk route until fixed (AWS
  fallback decision then goes to Thomas/driver with numbers).
- Leak gate: already PASS at d=256 for both configs' exact flags
  (203 dispatch, leaky controls FAIL) — re-run only if flags or
  trainer code touching the model change; the stop_after_step
  addition must not touch model/data paths, and the equivalence
  test is its gate.

## Dispatch checklist (when 203 verdict lands)

1. Read 203 verdict, apply swap rule, record chosen config in
   QUEUE.md row Q-proof-204-long-decider.
2. Trainer stop_after_step change + local resume-equivalence test.
3. Dataset version bump both accounts; Kaggle handoff smoke.
4. Verify live quota both accounts; assign seed 0 to the account
   with room for ~25h; push chunk 1 with watcher + active-file
   discipline per account.
5. Driver dispatches chunks 2–4 as each lands; verdict recorded
   here and in LESSONS.md; Thomas told the verdict plainly either
   way — this one is the decider, it is always reported.
