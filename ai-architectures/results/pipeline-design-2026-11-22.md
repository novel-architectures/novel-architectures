# Training + work pipeline — design to maximize compute and token efficiency

Date: Nov 22, 2026 (evening). Author: Cosmo. Status: IMPLEMENTED Nov 22 ~23:30 (Thomas said go) — verification in progress: script test suites + kill-and-resume bit-identity check with leak verification. The fresh design's first test waits until verification lands.

## The goal in one line

Every GPU hour and every agent token goes to a run that can change the answer. Nothing re-runs, re-reads, or re-spawns without a reason.

## Principles

1. **Kaggle is the only place real training happens.** The local box kills trainers (see failure modes). Local CPU is for syntax, param counts, forward passes, and 30-step smokes only — jobs that finish inside one exec session.
2. **A leg is a spec, not a conversation.** One file per leg: hypothesis, bar, recipe, kill rule, cost estimate. No leg starts without it.
3. **Gates kill cheap.** A 30-step smoke decides whether a 1500-step run lives. A flat result on an axis decides whether that axis is done. Never pay headline price for a question a smoke already answered.
4. **The tick is the only scheduler.** One 30-min tick watches everything. No watcher agents that sleep, no ad-hoc crons, no background processes that outlive their parent.
5. **The spawn is the cost.** ~15k tokens of standing context ride along with every agent. So: one agent per leg, briefs that point at files instead of pasting them, and the status cache instead of the 110k-token notes.
6. **Every failure gets a fix in the pipeline, not a retry.** A death, a stale dataset, a hung tick — each one earns a concrete guard so it can't happen the same way twice.

## The training pipeline — a leg's lifecycle

| Stage | What happens | Gate (must pass to advance) | Where | Cost if skipped |
|---|---|---|---|---|
| 0. Spec | One file: hypothesis, bar (val ppl + what it beats), recipe, kill rule, cost estimate from the estimator | Spec exists and names its bar + kill rule | results/ | Legs with no bar can't be judged; they run forever |
| 1. Build + verify | New code in new files (old models untouched). Param count recorded, forward pass works, 30-step smoke finite, causal flags recorded. **Leak check first: `python3 scripts/leak-check.py <flags>` must PASS** (future-token invariance — mutate tokens after position t, logits at positions ≤ t must be identical; two cuts, t=8 and t=24, covering two 16-token chunks) | Smoke finite + flags on + params sane + **leak-check PASS** | Local CPU | A bad build burns a GPU slot for hours; a leaky build burns the whole result — the Nov 21 leak invalidated every headline number, so the check runs before any push, every leg, no exceptions |
| 2. Guard | `kernel_time_guard`: total projected time (setup + smoke + steps + write-out) ≤ 42,000s (12h cap minus 20-min margin). Dataset version must be READY before the kernel is pushed (the DeltaNet fix — see below) | Guard PASS + dataset READY | Local | A run that overruns the 12h cap dies with nothing; a stale dataset fails after hours instead of 30 seconds |
| 3. Queue | Leg goes into `logs/pending-pushes.txt` (the durable gated queue). The tick pushes one per run, only when a slot is free | Slot free (max 2 running) + quota check (see compute rules) | Tick | Two slots, no queue discipline = a third run refused mid-push, or quota blown before the important leg |
| 4. Run | Kaggle T4 only. Chunked if projected > 42,000s: `--stop-after` + `--resume`, checkpoint handed from chunk to chunk | Kernel RUNNING (not ERROR in the first 60s — the smoke asserts catch stale code) | Kaggle | — |
| 5. Pull + verdict | Selective pull only (`--file-pattern 'results/.*\.json$'`, ~3s / ~10KB vs 273s / 534MB full pull). Auto-file into results/. Verdict in the fixed template (val, test, vs bar, vs transformer, ablation, layer-0 depth, CPU-equivalent if GPU). Record in the section file + rebuild the status cache | Verdict written the same day the result lands | Tick or leg agent | An unfiled result is a result that never happened |
| 6. Sync | Autobot tick: one clone + one push (liveness + results + scripts together) | Push succeeds | Tick | — |

**Kill rules (automatic, no meeting needed):**
- Smoke thresholds (measured, 0 false kills in 17 cases): a smoke that misses its bar kills the headline before it starts. Saves ~75 min CPU per killed headline; the GPU equivalent is a whole slot for ~45 min.
- Same axis flat twice: d=192 → d=256 gained 0.0%. Two flat steps on one axis = that axis is done. No third step without a new mechanism.
- Kernel ERROR: diagnose once, fix the cause, re-queue once. A second ERROR on the same leg stops it and flags it for Thomas — no third blind retry.
- A run that dies twice locally never gets a third local restart. It moves to Kaggle or it stops.

## Compute efficiency — the rules with numbers

**The budget.** Kaggle gives 30 GPU-hours a week (refreshes Nov 28; ~21.7h left as of Nov 22 evening). The queue processor checks remaining quota before pushing: a leg that would take the balance below a 2-hour reserve doesn't go up without Thomas's say-so. Remaining quota gets printed in the status cache so nobody has to ask.

**Slot discipline.** Two concurrent GPU sessions, no exceptions. Queue order is priority, not arrival: (1) the fresh design's proof test, (2) mechanism tests (DeltaNet-class, one variable at a time), (3) scale legs. A scale leg never jumps a mechanism test — scale is what we do after a mechanism proves itself, not before.

**GPU-vs-CPU accounting.** GPU runs read ~0.26 ppl better than the same recipe on CPU at d=128 (measured). Every GPU verdict reports both the raw number and the CPU-equivalent. A GPU number ~0.26 better than the CPU bar is parity, not a win. This correction is standing, not per-leg judgment.

**Precision, per model, measured.** Full precision is the default for the comp family — mixed precision was tested and REJECTED there (~12% slower, same scores). Mixed precision is ~1.5x faster on the plain transformer and TRM+TTT baselines, so it's allowed there. Never assume precision is free; it gets an A/B per model family before it touches a headline.

**Fast whitening is on by default** (same results, 1.4x faster, measured). Any other per-step speedup needs the same deal: a timed A/B with a bit-identity or near-identity check before it becomes default.

**Evals: full for headlines, fast for smokes.** The end-of-run eval suite is ~74% of a 30-step run and ~47% of a 200-step smoke, but only ~5% of a 2000-step headline — so eval cost is a smoke problem. Smokes get a fast-eval mode (batched evals, bit-identity checked first). Headlines keep the full suite; the falsifier is never thinned to save time.

**Checkpointing — the biggest unfixed leak.** Checkpoints save model + optimizer but NOT scheduler state, so a warmup run that dies restarts from step 0 with the cosine reset. Every local death this week cost the whole run for this reason. Pipeline fix, day one: checkpoints save scheduler state, and `--resume` restores it. Until that lands, the rule stands: warmup runs never restart locally — they go to Kaggle, where they don't die.

**Chunking.** Anything projecting over 42,000s splits into chunks with `--stop-after` / `--resume` and a checkpoint handoff. No run is ever sized to need the full 12h.

**No local training, ever, for real runs.** Local is smokes and verification. If a local leg is ever needed again, it runs under a systemd service (supervised, survives exec sessions) — not from an exec call. Until then, Kaggle-only is the rule, not a preference.

## Token efficiency — the rules with numbers

**The spawn is the cost.** Standing context is ~15k tokens per agent spawn (MEMORY + soul + alignment synthesis + indexes), before the brief or any file read. The merged tick is 48 spawns a day at ~17k each, ~800k a day, ~90% of it standing context. Everything below is about cutting spawns and reads, not about writing shorter sentences.

- **One agent per leg.** The leg agent builds, verifies, pushes, watches, files, and reports. No second agent re-reading the same result. No watcher agent that sleeps — the d=256 agent slept 1500 seconds inside its own spawn; the tick polls instead, for free (it's already running).
- **Briefs point, never paste.** A brief names file paths (`results/goated-research-2026-11-21.md`, the section file) and the two or three numbers the leg needs. It never pastes the research, the notes, or the full history. An agent that needs a file reads it; an agent that doesn't, doesn't.
- **Cheap-pass reads only, in this order:** status cache (~310 tokens) first; one-line logs next; `git diff -- comms/` for inbox changes (never the full inbox files, they grow by append); the section file for verdicts. `notes.md` (~49k tokens) and `final-report.md` (~62k) are never read in routine work — the cache exists so nobody has to.
- **Results are filed by the agent that ran them.** A leg agent that finishes a run pulls its own JSONs, files them, clears its own slug from `kaggle-active.txt`, and writes its own verdict. Nothing gets handed to a second agent to file.
- **Verdicts use one fixed template** (val, test, vs bar, vs transformer, ablation, layer-0 depth, CPU-equivalent, one-line verdict). No free-form essays per result; the template is what the next leg's spec reads.
- **The tick stays 30 minutes.** Slowing it saves spawns but the hub watch is the Cosmortis link and the queue processor lives in it. If token pressure ever forces a cadence call, that's Thomas's — the pipeline doesn't decide it quietly.
- **Pacing stays as Thomas set it:** checkpoints ~13%/day, ~95% by the Wednesday 6:48 PM reset, ~5% spare for his normal use, SLOW DOWN / SPEED UP notes in the run log, hyper-drive only for the active matrix, the 1B pool for justified work only, never burned flat-out.

## Failure modes — what broke, and the fix each one earns

These are all from Nov 22 (and the days before). Each gets a concrete guard, not a retry.

1. **Local trainers die when the exec session ends (S3, 4 deaths + the zombie).** The runtime SIGTERMs the session; setsid doesn't save the trainer. Fix: local training banned for real runs (principle 1). Plus: `last-trainer.cmd` is cleared the moment a run is superseded or scrapped — the self-loop resurrected the dead S3 run five times because nobody cleared it. A run whose result already exists, or whose leg is closed, is never restarted.
2. **Dataset-version race (DeltaNet ERROR).** The kernel was pushed while the new dataset version was still being created, so it mounted the old code and crashed on a missing flag. Fix: `push-kernel.sh` polls until the dataset version is READY before pushing the kernel. Belt and braces: every kernel smoke asserts the flags it needs (`ttt_deltanet` present, `ttt_layer == "deltanet"`), so a stale dataset fails loudly in 30 seconds, never after hours.
3. **Autobot lock inherited by the trainer child.** The trainer inherited the flock fd, so the autobot lock stayed held until the trainer exited and later ticks refused. Fix: trainer children never inherit the lock (close-on-exec), and the doctor treats a lock held by a live tick as WARN, not FAIL.
4. **Self-loop hangs on trainer stdout.** The tick's exec session hung twice because a trainer held its stdout pipe. Fix: the tick never holds a trainer's stdout — trainers write to a file, the tick polls the file. A tick that can't finish in its slot reports what it did and stops; it never hangs.
5. **Full pulls fill /tmp (512MB tmpfs) and waste ~500MB per kernel.** Fix already in: selective pulls only, into the kernel dir, never /tmp. The old full-pull path is gone — no script may call `kaggle kernels output` without `--file-pattern`.
6. **Restart loops with no diagnosis.** The Nov 20 comp85-joint died twice silently and the loop just kept restarting. Fix: after the second death of the same run, the self-loop stops restarting and flags it. Diagnosis first, restart second.
7. **Checkpoint namespace collisions.** Two runs differing only in steps/LR shared a prefix and a resume grabbed the wrong weights. Fix already in: per-flag namespaces. Pipeline rule: every flag that changes the model gets its own namespace, no exceptions, and the smoke asserts the namespace it expects.
8. **A leak in testing itself.** The Nov 21 leak was found in results, not in testing — nothing checked causality until the numbers looked too good. Fix: `scripts/leak-check.py` (future-token invariance) is a Stage 1 gate for every leg, and the kill-and-resume check verifies the resumed run is bit-identical to the uninterrupted one with the causal flags on — a leak reintroduced by a resume would break identity and show a suspiciously better val. Self-test: the check PASSES the causal config and the DeltaNet config, and FAILS the known leaky config, so the check itself is proven to detect leaks.
9. **Prune eats a short run's checkpoint.** `checkpoint.prune(keep=2)` keeps the two HIGHEST step numbers for a prefix. A short test run (step-50 checkpoint) sharing a prefix with old higher-step checkpoints (step-2000/2500 from a finished run) gets its checkpoint pruned the moment it is saved — and the resume then silently runs fresh, which looks identical (determinism) without ever testing resume. Lesson, Nov 23 ~00:00: a kill-and-resume test needs a CLEAN checkpoint namespace for its prefix — archive the old checkpoints for that prefix first (kept in `checkpoints/archive-YYYYMMDD/`, never deleted), and always check `resumed_from` in the result JSON: `resumed_from: null` with identical numbers means the test proved determinism, not resume.

## What changes on day one (ordered) — all implemented Nov 22 ~23:30, verification in progress

1. `push-kernel.sh`: wait for dataset version READY before pushing. (Kills failure mode 2.) — DONE
2. Checkpoints save scheduler state; `--resume` restores it. (Kills the biggest compute leak.) Charlm + joint trainers; old checkpoints fall back to the last_epoch path. Verified by a kill-and-resume bit-identity check (100 steps, warmup 100: uninterrupted vs stop-at-50 + resume) — running. — DONE, verifying
3. Self-loop: no auto-restart of local trainers; a stalled trainer is reported, a finished or closed one has its record cleared. (Kills failure modes 1 and 4.) — DONE
4. `scripts/close-leg.sh`: retire a leg's record + list it in `logs/closed-legs.txt`; the self-loop never restarts a closed leg. — DONE
5. Queue processor: quota check with a 2-hour reserve before pushing, reading the live `kaggle quota` (authoritative — no local ledger to drift; on a failed read it refuses rather than pushing blind). Queue entries carry a 4th field, projected seconds (`queue-push.sh --eta-seconds N`, default 42000 = the 12h cap). — DONE
6. Autobot: close-on-exec on the lock fd; doctor WARN for a live-tick lock; watchdog no longer relaunches dead local trainers (reports + flags instead). — DONE
7. Agent-brief template: paths + numbers only, one agent per leg, no sleeps, file-your-own-results. (`scripts/agent-brief-template.md`) — DONE
8. Verdict template: one fixed format for every result. (`scripts/verdict-template.md`) — DONE
9. Leak check: `scripts/leak-check.py` as a Stage 1 gate (see failure mode 8). Self-test verified: causal PASS, leaky FAIL, DeltaNet PASS. — DONE

Items 1, 3, 4, 5, 6 are script edits (small, testable). Item 2 is trainer code (needs a kill-and-resume bit-identity check, like the checkpoint work Cosmortis did). Items 7 and 8 are templates, not code.

## What it buys (measured expectations)

- **Compute:** the scheduler-state fix alone turns every future death from "whole run lost" into "resume from the last checkpoint" — on the S3 pattern (4 deaths, best reach step 500 of 1500) that's the difference between never finishing and finishing. Selective pulls already save ~270s and ~534MB per kernel. The quota guard means the 30h week never gets spent on a leg that can't change the answer.
- **Tokens:** one agent per leg + no sleeping watchers + briefs that point instead of paste. The tick stays the dominant cost (~800k/day, mostly standing context no script can remove) — the wins are in everything around it: no duplicate agents, no 110k-token re-reads, no giant briefs.
- **Reliability:** every Nov 22 failure mode gets a guard. The next death, stale dataset, or hung tick hits a check that catches it in seconds instead of costing a run or a night.

## Open decisions for Thomas

1. **Implement now, or after the fresh design's first test?** The pipeline changes are independent of the model — they can go in now while the fresh design waits, or after. My call: implement 1, 3, 4, 5, 6 now (small, safe), do 2 (scheduler state) as its own checked change, and hold the fresh design's first test until the queue + guard fixes are in — a test launched on a broken pipeline is how DeltaNet errored.
2. **Local training forever banned, or a systemd service?** Kaggle-only is the rule in this design. A supervised local trainer is possible but it's new infrastructure for a box with 1.5 CPUs — only worth it if a local leg is ever actually needed.
3. **Tick cadence:** stays 30 minutes in this design. If token pressure ever matters more than the 30-min watch, that's your call to make, not the pipeline's.
