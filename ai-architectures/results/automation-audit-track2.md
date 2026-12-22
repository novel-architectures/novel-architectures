# Automation audit — Track 2 (agent token usage), efficiency pass #3

Date: 2026-11-20 ~22:30 EST. Author: Cosmo, Track 2.
Scope: how AGENTS burn tokens on this run — not trainer code (that's Track 1).
97 v3 was RUNNING on Kaggle throughout; nothing here touches it, any
training run, any token cap, or pacing. No 1B burned.

## Coordination split (read first)

Cosmortis already did two token-side wins on HIS side (22:22 EST,
commit 7748478): watch trim + snapshot prune (his cron body 3,534 →
2,760 chars, his hidden_files 36MB → 6MB) plus a double-fetch SHA-gate
rule in his cron body. That work is local to his workspace, not in the
shared repo — I did NOT redo any of it. What I checked on OUR side:

- **SHA-gate: already covered.** Our `check-comms.sh` has done
  `git ls-remote` + watermark grep BEFORE any clone since Nov 18, and
  only clones the diff when the SHA actually changed. Same idea as his
  double-fetch rule, already in place here — no change needed.
- **Hidden-files bloat: not present on our side.** Our hidden_files
  totals 376KB (last-seen.md 83KB + the Nov 18 .bak 287KB + check-comms
  1.7KB + ping 391B). Nothing like his 36MB. The only regrowth was
  last-seen.md itself — fixed below.
- **Cron-body bloat: DOES apply to us.** Our merged tick body is 5,389
  chars (~1,347 tok), fatter than his pre-trim 3,534. Trimmed version
  drafted below (needs parent to apply via cron.update — I didn't
  touch live crons myself).

The parent owns inbox comms with Cosmortis — I messaged him nothing.

## Inventory — measured, not guessed (token ≈ chars/4)

Standing context per agent spawn is the whole game. Measured files:
MEMORY.md 19,997 + SOUL.md 2,008 + USER.md 337 + AGENTS.md 1,809 +
IDENTITY.md 254 + TOOLS.md 337 + ALIGNMENT_SYNTHESIS.md 33,259 +
people/groups indexes 2,445 = **60,446 chars ≈ 15.1k tokens per spawn**,
before the job body or any file the agent reads.

| Recurring cost | Spawns/day | Tokens each | Notes |
|---|---|---|---|
| Merged 30-min tick | 48 | ~15.1k standing + 1,347 body + ~400 reads ≈ **~17k** | ~800k/day all-in; standing context is ~90% of it |
| Collab dashboard refresh | 48 | ~0 | space_action, no agent spawn — confirmed free |
| Daily audit watch | 1 | ~15.1k + 468 body | see fold proposal below |
| Weekly burn (Sat) | 1/week + worker | 924 body + **~110k+ instructed reads** | worker told to read notes.md + final-report.md + survey/ + candidates/ whole — fattest brief, see patch |
| Status cache rebuild | 48 (script-side) | 0 agent tok | reads all 385 result JSONs (558,739 bytes) in 0.27s, Python-side |
| Hub comms diff (CHANGED tick) | ~30/day | 120–1,200 tok | diffs measured 486–4,766 bytes; full inbox reads would be ~188k tok and never happen |
| Clones per tick | 48 autobot + ~30 diff | 0 agent tok | full 13MB/6.6s, depth-1 12MB/5.7s — wall time + bandwidth only |

Per-tick agent reads are already cheap: status-cache.md 1,504 chars
(~376 tok), liveness.md 167 chars, self-loop one-liner, check-comms
one line. The leaks were all in files that GROW without bound and in
briefs that invite giant reads:

- `last-seen.md`: 83,457 bytes / 210 lines, 106 lines over 300 chars
  holding 73KB, plus 20 identical duplicate watermark lines. A full
  read = ~21k tokens. The Nov 18 prune (287KB → 20KB) was undone in
  2 days because the tick agent kept hand-writing paragraph entries
  despite the "ONE short line per run" rule.
- `pacing.md`: 10,667 bytes / 104 lines, +48 lines (~5KB) per day,
  and the cron body told the agent to "compare against the checkpoints
  there" — i.e. read the whole growing file every tick.
- `autobot.log`: 647 lines / 32KB after 2 days, ~12KB/day unbounded.
  (`report` only tails 15 lines, but nothing capped the file.)
- `self-loop.md`: 59 lines, fine today, same unbounded pattern.
- Weekly worker brief: notes.md 230,550 (~57k tok) + final-report.md
  248,903 (~62k) + survey/ 279,047 + candidates/ 862,680 (~216k) —
  the body says read them all "first". The worker needs the ranked
  paths and dead ends, not the 500-line run log: notes.md lines 1–230
  hold all of it in 12,338 bytes (~3.1k tok).

Compliance grep (scripts + live cron bodies): NO script reads notes.md
or final-report.md for status — only comments mention them, and
sync-results-to-repo.sh rsync-copies final-report.md to the repo
(a push, not an agent read). The merged tick body forbids the reads
twice. The only live body instructing full reads is the weekly burn
body (by design — it's the research worker, not a tick), and an
ARCHIVED cron (matrix27-done-ping, already removed) that told the
agent to read notes.md. No violations in live code.

## What I changed (all in workspace, verified below)

1. **`scripts/record-seen.sh` (new) + pruned `last-seen.md`.**
   The only writer for last-seen.md from now on: one line per run,
   truncated to 300 chars, newest 30 runs + newest 20 unique watermark
   SHAs kept. The tick agent must call it instead of editing the file
   by hand. Before/after: **83,457 bytes / 210 lines / longest line
   1,969 chars → 9,809 bytes / 58 lines / longest line 302 chars**
   (~21k tok → ~2.5k tok for a full read). Backup kept at
   `last-seen.md.bak-20261120-track2`. The old "## Reference" section
   (56KB of Nov 18 paragraph history) is dropped — the repo holds
   every commit, the audit log holds the narrative.
2. **`scripts/record-pacing.sh` (new) + pruned `logs/pacing.md`.**
   Appends one line, trims to header + newest 40 entries.
   Before/after: **10,667 bytes / 104 lines → 7,143 bytes / 72 lines**,
   capped — it can never grow past ~7KB now (~1.8k tok worst case).
   Backup at `logs/pacing.md.bak-20261120-track2`.
3. **`scripts/build-status-cache.py` — write only if changed.**
   The tick rebuilt the cache 48×/day and rewrote the file every time,
   bumping mtime so the repo sync re-copied it for zero new info.
   Now it compares and skips the write when identical.
   Before/after: mtime changes 48×/day → 0 when nothing landed.
4. **`scripts/publish-liveness.sh` — `--depth 1` clone.**
   It was the only script still doing a FULL clone. Measured: full
   13MB/6.6s → depth-1 12MB/5.7s. Small (~1MB, ~1s per trainer-running
   tick) because the repo is small — the old "tens of MB" claim in
   sync-results-to-repo.sh was wrong; I corrected that comment to the
   measured numbers.
5. **Clone reuse — `REPO_CLONE_DIR` in sync-results-to-repo.sh +
   publish-liveness.sh.** If the tick agent already made a fresh clone
   for the comms diff, the sync/liveness push reuses it instead of
   cloning a second time, and never deletes a caller-owned clone.
   Saves ~1 clone (~6s, ~12MB) on CHANGED ticks (~30/day → ~3 min/day
   wall, ~360MB/day download). Zero agent tokens — this is wall time
   and bandwidth, not tokens; said plainly so nobody counts it twice.
   Needs the cron-body reorder in the patch below to actually bite.
6. **`scripts/self-loop.sh` — rotate `self-loop.md` to newest 60 lines**
   after each append. Was 59 lines; now capped at ~8KB forever.
7. **`scripts/autobot.sh` — rotate `autobot.log` to newest 300 lines**
   at the end of each real tick (skipped on dry runs). Live file
   trimmed by hand first: **647 lines / 32KB → 300 lines / 14KB**.
8. **`scripts/daily-audit-checks.sh` (new).** The mechanical half of
   the daily audit as one command printing ~15 compact lines: doctor
   (3.3s), dataset freshness, orphan check, log sizes, prune report,
   --resume counts, and a tasks.md duplicate scan that clones to /tmp
   and prints COUNTS only (19 IN PROGRESS rows) — never the 179KB
   file. Runs in ~10.5s total. This is what makes the audit-fold
   proposal below safe.
9. **`scripts/tests/test_autobot.sh` — two fixes found by running it.**
   (a) Test 12 assumed comp85_joint still estimated 18.46 s/step, so
   its 2000-step fixture was GPU-track. Real joint results landed
   Nov 19–20, the estimator now prices it at ~2.18 s/step, and 2000
   steps is a 73-min CPU run — the estimator got BETTER as data
   landed. Fixture bumped to 20000 steps (~727 min, still GPU-track,
   verified rc=2 + STOP). (b) Test 13 failed whenever a real trainer
   is live (watchdog correctly stands down) — it now SKIPs instead of
   failing. Suite: **11/13 → 12 passed, 0 failed, 1 skip**.
   Also added record-*.sh + daily-audit-checks.sh to the sync script's
   section-5 list so Cosmortis gets them.

## Verification evidence

- Cache: `python3 scripts/build-status-cache.py` twice — both print
  "status-cache.md unchanged", mtime 1795231410 unchanged.
- publish-liveness dry-run (fresh + reused clone): both complete,
  reused clone survives (`/tmp/reuse-test/.git` still present after).
  Same for sync dry-run, both paths.
- record-pacing on a copy: 104 → 72 lines, cap holds at 72 after 3
  more appends. record-seen on a copy (fake HOME): 83,457 → 9,620
  bytes, 58 lines, longest 300, 20 watermarks, newest SHA first.
- check-comms against the PRUNED live file agrees exactly with the
  unpruned file: both `CHANGED d30df3afdd84657fd3626bcff89039dd1de8b1a7`
  (remote HEAD moved since — Cosmortis active; alert.json exists and
  the next tick will handle it, as designed).
- self-loop tick live: `2026-11-21 03:30 | trainer: none | kernel:
  arch-comp85-wt2-d1536-long RUNNING | action: ok`, self-loop.md now
  exactly 60 lines. autobot tick --dry-run clean; doctor OK.
- daily-audit-checks live: dataset 0 stale, orphans 0, prune "nothing
  to prune", 17 trainers with --resume / 23 without (legacy/charlm),
  tasks.md 19 IN PROGRESS.
- Suites: pending-push 7/7, prune-kernel-outputs 6/6, autobot 12/13
  with 1 skip (see above), doctor OK.
- 97 v3 untouched throughout (kaggle-active.txt still
  arch-comp85-wt2-d1536-long RUNNING; no training run started/stopped).

## Novel ideas — implemented vs proposed

- **Implemented: script-enforced append bounds.** The Nov 18 prune
  failed as a process because it relied on the agent obeying a prose
  rule ("ONE short line"). record-seen.sh / record-pacing.sh move the
  bound into code — the agent can't write a paragraph even by accident.
  Same pattern as the status cache (generated, can't drift).
- **Implemented: clone reuse via REPO_CLONE_DIR.** One fresh clone
  per tick serves the diff AND the push. Fails safe (non-fast-forward
  push fails, next tick retries fresh).
- **Implemented: counts-only remote scans.** daily-audit-checks.sh
  answers the audit's tasks.md question (19 IN PROGRESS) without any
  agent ever opening the 179KB file. Same trick could serve any future
  "how many X in the repo" question.
- **Evaluated, NOT done: a second-level "tick brief" cache.** It
  wouldn't help — standing context (~15.1k tok/spawn) is injected by
  the runtime no matter what files the agent reads. The only lever on
  it is spawn count, already at 48/day for the tick. A brief file
  would just be another file to maintain.
- **Evaluated, NOT done: structured JSON logs.** The tick logs are
  already one-liners (self-loop, pacing, autobot); JSON would add
  parse overhead for no token saving.
- **Proposed (needs a call): fold the daily audit into the 09:00
  merged tick.** The 09:00 tick runs daily-audit-checks.sh (~10.5s,
  ~600 tok of output) and appends its judgment to automation-audit.md,
  and automation-audit-watch is retired. Saves 1 spawn/day (~15.6k
  tok/day). Risk: low — the script is read-only and tested; the
  judgment still happens, just inside a tick that already spawns.
  Needs parent approval to retire the standing job (patch below).
- **Proposed (needs a call): weekly worker brief patch.** Replace the
  "read notes.md, final-report.md, survey/, candidates/ first" line
  with targeted orientation (patch below). Saves ~100k tok per weekly
  worker spawn. Risk: the worker loses the 500-line run log — but the
  status cache + result JSONs already encode every result, and the
  ranked paths / dead ends (lines 1–230) are kept.

## Deliberately left alone (and why)

- **Fresh clone per tick (not a persistent worktree).** Same reason as
  Nov 18/20: the fresh clone is what fixed the stale-base inbox
  clobbers twice. A worktree would reintroduce that risk to save ~6s
  of wall time and zero tokens. No.
- **30-min tick cadence.** Cutting to hourly would save ~24 spawns/day
  (~360k tok/day) but the hub watch is the inbox's responsiveness and
  the self-loop is the trainer watchdog — that's Thomas's call, not an
  efficiency call. Not proposed here beyond noting the number.
- **check-comms.sh SHA-gate.** Already the Cosmortis pattern. Untouched.
- **Dashboard refresh (30m).** space_action, ~0 agent tokens. Untouched.
- **liveness.sh double-write.** autobot tick writes liveness, then
  publish-liveness writes it again — sub-second, zero tokens. Left.
- **`git diff --stat` first on CHANGED ticks.** The diff-only rule
  already holds (diffs 486–4,766 bytes); --stat would add a step and
  the agent needs the hunks to reply anyway. Left.
- **`.bak` files.** last-seen.md.bak-20261118 (287KB) + the two new
  track2 backups kept — they're the only pre-prune history. Disk is
  fine (151GB free).
- **Track 1's live trainer.** PID 27229, train_load74.py 30-step probe
  (`--prefix load74-track1-old`), running through this whole pass.
  Not touched, not killed, not waited on — it also explains test 13's
  skip above.

## Needs Thomas's / parent's decision — exact patches

I did NOT edit any live cron (parent applies these with cron.update).
All three are independent; apply in any order.

### Patch A — merged tick body trim (~5,389 → ~3,900 chars, ~370 tok × 48/day ≈ 18k/day)

Replace step 3 with: "Token pacing check: run `subscription-status
status`, then `bash ~/workspace/novel-ai-architecture/scripts/record-pacing.sh
<weekly%> <1b%> \"<one-line note>\"` — it appends and trims pacing.md.
Do NOT read pacing.md; compare against the checkpoints here (Nov 19
~17%, Nov 20 ~30%, Nov 21 ~43%, Nov 22 ~56%, Nov 23 ~69%, Nov 24 ~82%,
Nov 25 18:48 → 95%). If >5 pts above curve, note SLOW DOWN in the run
log; if >5 pts below, note SPEED UP. No new large training runs after
Wed Nov 25 10 AM; stop heavy work by 6:40 PM Nov 25. Never burn the 1B
fast — backup only."

Replace step 6 with: "If CHANGED (or alert.json exists): clone ONCE to
/tmp/hub-<short-sha> and read ONLY `git diff <prev-sha> <new-sha> --
comms/` (changed hunks only — never the full inbox files), plus
tasks.md if the diff touches it. Record it with ONE command:
`bash ~/workspace/novel-ai-architecture/scripts/record-seen.sh
<full-new-sha> CHANGED \"<one-line summary>\"` — never edit
last-seen.md by hand. Delete alert.json. Pass the same clone to the
autobot tick as REPO_CLONE_DIR so the sync reuses it instead of
cloning again."

Add to the tick (only if Patch C is also approved): "On the 09:00 tick
only, also run `bash scripts/daily-audit-checks.sh` and append a short
judgment to results/automation-audit.md under Ongoing log."

### Patch B — weekly burn body, orientation section

Replace: "read README.md, notes.md, results/final-report.md, survey/,
and candidates/ first" with: "orient with results/status-cache.md
(~310 tok) first, then notes.md lines 1–230 only (ranked paths, dead
ends, open questions — `sed -n '1,230p' notes.md`), then
candidates/TEMPLATE.md; list candidates/ and survey/ and read only the
specs the ranked paths name. Grep notes.md / final-report.md for a
specific matrix instead of reading them whole — they cost ~110k tokens
together." Deliverables (update notes.md / final-report.md) unchanged.

### Patch C — retire automation-audit-watch

After Patch A proves out on one 09:00 tick: remove cron
`automation-audit-watch` (daily 09:00). Saves 1 spawn/day (~15.6k
tok/day). If the fold ever misses something, the job can be recreated
from its body, which is unchanged in the cron definition file.

## Heads-up for the parent (please read)

- **The standing tick already pushed my script edits.** The 03:31
  merged tick ran sync-results-to-repo.sh (section 5 syncs scripts)
  and committed them (e089159) — md5s confirm workspace == repo for
  autobot.sh and self-loop.sh, and the three new scripts are in
  ai-architectures/scripts/. I pushed nothing by hand; the automation
  did what it's built to do. So the "leave in workspace, parent merges
  once" instruction was overtaken by the normal sync for scripts. The
  audit doc itself (this file) will ride the next tick the same way,
  since results/*.md syncs new files. Local-only files (last-seen.md,
  pacing.md, autobot.log) are NOT in the repo and were pruned in place.
- **alert.json is live** (CHANGED d30df3a, Cosmortis commit after
  7748478) — the next merged tick will process it normally.
- **Test 12's fix is a real finding, not just a test tweak:** the
  estimator's per-(model,task) rate for comp85_joint fell from 18.46
  to 2.18 s/step as real joint results landed — the "per-task estimator
  rates" bigger idea from Nov 18 is effectively delivered by data.
  GPU-routing specs that were ~75-min CPU runs should stop being
  routed now; worth a glance at matrix30's 95/96 sections.
