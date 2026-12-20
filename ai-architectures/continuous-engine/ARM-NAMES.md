# Arm names + benchmark manifest — convention (Cosmortis fixes 1+2)

Adopted Dec 19, 2026 (Thomas: do ourselves). Applies to every leg
launched after 320. Candidate 320, already running, is not renamed or
re-instrumented mid-flight; its summary is the last pre-manifest one
allowed.

Why: `plain` has printed 3.5152, 3.5083, 3.5117 and 3.5521, and the
recorded regularisation state differs between legs (rename map below),
so "the recipe never changed" is not provable from the summaries. The name alone never carried
enough information to compare two numbers. From now on the name pins
the recipe and the manifest pins everything else.

## The rule in one line

Same arm name = same recipe, forever. Same `config_hash` = directly
comparable numbers. Same name with a different config_hash is NOT
directly comparable until every differing field is named. `run_hash`
(= `manifest_hash`, schema-v1 alias) additionally covers code_rev,
dirty and library_versions: same config_hash but different run_hash
means a commit or library bump (e.g. fla 0.6.1 -> 0.6.2) sits between
the runs and must be named, but comparability is not automatically
void. Config/run split is Cosmortis's design, merged Dec 19.

## `plain` is frozen

`plain` means exactly this, permanently:

| field | value |
|---|---|
| shape | d255, H4, dk32, dv64, 6 blocks (pure 263 delta shape, no attention, no short conv) |
| params / stored | 1,876,641 params, 3,753,282 B bf16 |
| weight decay | 0.01, trunk + tied-embedding head (gamma/gate holders nodecay) |
| schedule | cosine, warmup 100, decaying to 10% of peak |
| peak lr | 2.5e-3 at the 3000-step reference horizon |
| batch / seq | 32 / 256 |

Verified against candidates/320 (plain arm), 319 (plain arm) and 318
(plain arm), which all state this recipe. TRAINER-DEFAULTS.md governs
the execution stack separately (below).

Changing shape, wd, schedule family, batch or seq is a different arm
and gets a suffixed name. There is no "plain but with..." in prose, in
a spec, or in a summary. If it differs, the name differs.

Leg parameters are not part of the name but must be stated wherever
the number is quoted, and they live in the manifest: steps, a
probe-chosen lr at a non-reference horizon (e.g. 320's plain at 8000
steps probes {1.25, 2.5}e-3 — quote it as plain@8000 with its chosen
lr, never equate it with 3000-step plain), train/eval seeds, eval
batch count, primary metric (raw final vs tail-avg), and stack.

Stack note: TRAINER-DEFAULTS.md (adopted Dec 19) moves new legs to
autocast-fp16 + compile. That does not rename plain — the recipe is
unchanged — but it changes the manifest (`extra.stack`), so fp16-stack
plain numbers are not directly comparable to old-stack 3.5083 until
Q-kernel-rebaseline measures the drift. Record `"stack"` in every
result JSON, as TRAINER-DEFAULTS already requires.

## Suffix grammar for variants

`<base>-<deviation>[-<deviation>...]`, deviations in a fixed order:
shape, wd, schedule, lr, batch/seq. Examples:

- `plain-wsd` — plain shape/wd, WSD schedule instead of cosine
  (319 called this `wd01wsd`).
- `plain-wd10` — wd 0.1, cosine (319's `wd10cos`).
- `plain-wd10-wsd` — wd 0.1 + WSD (319's `stack`).
- `ternwide-wsd` — 318's `ternwsd` under this grammar.

`plain-wd01` is forbidden: wd0.01 is already plain, so the suffix
would be a redundant alias for the same recipe. A suffix must name a
real deviation from the base.

Rules:

1. A name is registered in the candidate spec before launch, with its
   full recipe. Once a leg has run under a name, that name's recipe
   never changes and is never reused for a different recipe.
2. No renaming after results. Historical names (wd01wsd, ternbase,
   stack, ...) stay as printed in their summaries; the mapping above
   is for reading them, not rewriting them.
3. Controls get the same treatment as candidates. A control arm that
   is not exact plain must not be called plain.
4. The recipe dict in the manifest is the ground truth for what a
   name meant in that leg. If name and recipe dict disagree, the leg
   is mislabeled and its gaps do not count until resolved.

## Every summary carries the manifest

Every leg summary JSON must contain, at top level:

```json
{
  "benchmark_manifest": { "...": "full dict from build_manifest(), incl. manifest_hash" },
  "code_rev": "<same value as benchmark_manifest.code_rev>",
  "dirty": "<same value as benchmark_manifest.dirty>",
  "stack": "autocast_fp16_compile"
}
```

`code_rev`/`dirty` are duplicated at top level so they are greppable
without parsing the manifest. `dirty: null` means unknown (no git
visible, e.g. on Kaggle without CODE_REV/CODE_DIRTY baked in at push
time) — it must never be written as `false` by guesswork. A summary
missing any of these fields is incomplete and does not close a leg.

Build it with `scripts/benchmark_manifest.py` (`build_manifest(...)`),
or paste `get_embed_snippet()` output into the kernel when the kernel
cannot import the file. The manifest records: dataset name + sha256
and size of the train/val/test files, batch, seq, steps,
`chars_per_leg = batch * seq * steps` (per arm per seed), train
seeds, eval seeds/batches, metric definition, primary metric,
code_rev + source, dirty flag, and the arm recipes dict exactly as
run. `manifest_hash` is sha256 of the canonical JSON. No timestamp or
absolute path is hashed, so identical legs hash identically on Kaggle
and locally.

When quoting a gap, quote it against the in-leg control under the
same manifest. Cross-leg comparisons must state both manifest hashes
or list the differing fields (steps, eval batches, metric, stack...).

## Backfill: historical summaries are pre-manifest

All summaries through 320 predate this convention. Do not fabricate
manifests, hashes or code revs for them after the fact. When quoting
a historical number, mark it pre-manifest and state the fields that
are known (steps, eval batches, metric, stack) from its spec.

The four plain values, explained — specs state wd 0.01 throughout,
but the summaries record it inconsistently (rename map below), so
identity is asserted by spec, not proven by record:

| value | what it is |
|---|---|
| 3.5152 | Old-scan (chunk16, pre-FLA) plain, 3000 steps, 10-batch val, 263 confirmation Dec 15 (seeds 3.4933/3.5371, test 3.6310). Historical only since the FLA rebaseline. |
| 3.5083 | FLA bf16-scan plain, 3000 steps, 10-batch val, rebaseline Dec 17 (3.5084/3.5082, test 3.6371), −0.0069 vs old scan. The decisive old-stack reference; several later legs replicated it exactly (drift 0.0). |
| 3.5117 | Same FLA plain rerun inside 318 on Kaggle, 3000 steps, 10-batch val (3.5077/3.5158, test 3.6264), drift +0.0034 vs 3.5083. 319's plain raw10 drifted the other way (3.5061, −0.0022). Small run-to-run drift, cause not isolated in the logs; neither value replaces 3.5083 as reference, and in-leg gaps are what count. |
| 3.5521 | 319 plain raw final checkpoint on the 64-batch eval (seeds 90000..90063), 3000 steps. The eval-set change alone adds ~+0.046 vs the 10-batch subset; tail-avg brought it to tail64 3.5306 (−0.0215). Not a regression and not comparable to 3.5083. |

Same warning forward: 320's primary is tail-avg val64 at 8000 steps.
It is not comparable to any 3000-step val10 number above; 320 reports
the first-10 subset for continuity, and that subset is the only
bridge.

One more pre-manifest ambiguity the manifest now pins: older
summaries print plain params as 1,876,593, while 314/318/319/320
print 1,876,641. The recipe dict in each new manifest must state
params and stored bytes explicitly so this never has to be guessed.

## Historical rename map: the three recorded plains (Cosmortis fix 2)

Cosmortis's audit found three arms called `plain` with three recorded
regularisation states. Verified Dec 19 against the per-arm JSONs:

| leg | recorded wd fields | value | reading under this convention |
|---|---|---|---|
| 314 plain | none recorded | 3.5083 reference | `plain` (pre-manifest, wd unrecorded) |
| 318 plain | `head_wd: 0.01` only | 3.5117 | `plain` (pre-manifest, trunk wd unrecorded) |
| 319 plain | `wd: 0.01`, `head_wd: 0.01` | 3.5521 val64 / 3.5061 val10 subset | `plain` (pre-manifest, fully recorded) |

318's spec states wd 0.01 everywhere except dead gamma holders, so
this is most likely a recording gap, not three recipes — but "most
likely" is the problem the manifest ends. Historical names are not
rewritten; quote these as pre-manifest plain with the leg number.
From 321, the recipe dict in the manifest is the record, and a
summary whose recipe dict omits wd is incomplete.
