# 388 BINARY-WIDE GHOST (delete the zero level, buy width)
DESIGNED + BUILT Dec 24, 2026 ~11:00 EST (driver-assigned 388,
size-hunt Candidate B cheap probe, DESIGN-size-hunt-2026-12-24.md;
launched same morning on PC slot, GPU idle since 10:05 after
385 > 387 > 383 chained through the network outage).
Champion xxlongghost384 tail64 3.0272 (385 PASS: 24000 student
steps compute-unmatched, identical stored bytes cap 3,442,470B,
~0.027 from under 3.0). 321 quad proved more levels lose per byte;
the curve is untested below ternary. Binary 1-bit signs delete the
zero level (31.7% of champion codes) and spend the saving on width:
1.48x params at 24,710B UNDER cap. Distinct from 368 fixed-mask
binary sparsity (-0.059). Predicted median gap -0.005, P(PASS)
~18% per design. Design's d544 audit did NOT fit cap with bf16
embedding (4.38MB); audited shape below does.

Arms (per seed, identical batches across student arms):
- teach512 teacher: exact 345/373/379/385 recipe, 3000 steps
  in-leg per seed, shared by both students, discarded at export.
- Control: xlongghost384, 12000 steps, exact 379/385 recipe
  in-leg (WSD warmup400 stable10800 cooldown12000, lr1.25e-3).
- Treatment: binghost416, 12000 steps WSD warmup400, same lr peak
  (inherited, no probe, disclosed), same KD (0.5CE + 0.5*T^2*KL,
  T=2 fixed), same 12000-batch stream. MATCHED horizon vs control:
  mechanism test (binary-wide vs ternary at same bytes), NOT vs
  the 24000-step champion. PASS beats the 12000-step control; new
  champion only if abs < 3.0272. Per-step compute higher (1.48x
  params) disclosed; steps/tokens matched.
- NO CE-only diagnostic arm (379 diag priced KD +0.0131 at 4x;
  no band/recipe decision in 388 turns on the binary KD price).

Shape / ledger (audited exact, fits cap):
- binghost416: d416 H6 dk32 dv64 10blk, SwiGLU h928, binary 1-bit
  signs per-row absmean scale (zero level deleted, exact-zero
  latent maps to +1) on all quant mats (Wq,Wk,Wv,Wgate,Wo,Wmup,
  Wmgate,Wmdown), bf16 tied embedding vocab1153.
- Trunk params 17,971,200 @1bit = 2,246,400B; fp16 row scales
  3,840 rows/blk = 76,800B; fp16 nonquant 133,600B; bf16 embedding
  959,296B; final LN 1,664B. TOTAL 3,417,760B <= cap 3,442,470B
  (saving vs cap 24,710B, exact, no entropy coding/header).
- Params total 18,518,480 (1.48x champion 12,486,000). State
  S 122,880 identical to champion (H6 dk32 dv64 10blk unchanged).

Bands (pre-registered, do not move):
- PROMOTE seed0 gap0 (xlongghost384 - binghost416, tail64)
  >+0.01 + leak/packed/bytes gates both arms -> seed1 immediately
  same leg.
- PASS two-seed mean gap >+0.0235 AND abs <=3.1075 (design parity
  guard) AND gates both seeds both arms.
- KILL seed0 gap0 <-0.01. Else KILLED-BY-BAND.
- No rescue sweeps (no lr/WSD/KD-weight/step/shape variants under
  this number).

Gates: leak 0 all arms; packed/materialized match (binary exact
1-bit packing roundtrip, unpack-materialized eval; control ternary
arithmetic coder roundtrip); binary total bytes <= cap exact
(hard gate; control coded cap entropy-noise disclosed-not-gated
per 339/345/349 precedent, saving>=8% vs 2-bit counter charged
both arms); VERIFY_ONLY pass before training (watchdog
verify-then-train chain); heartbeat wired; checkpoints both
students/seeds; shuffled-scale recorded-not-gated per precedent.

Compute disclosure (required in summary and any report): steps and
tokens matched vs control; treatment per-step compute higher
(1.48x params); shared teach512 discarded; comparison is vs the
12000-step control, not the 24000-step champion 3.0272.

Cost: PC slot only; Kaggle parked to Dec 26, AWS untouched.
ETA from 385 measured (control 0.123 s/step, teacher ~341s/3000):
seed0 teach ~6min + binghost416 12000 at ~0.15-0.17 s/step
(~31min) + control 12000 (~25min) + verify/eval/packed overhead
~= 65-70min; full two-seed on PROMOTE ~= 2.2h. Watchdog ETA
default is launch+55min; heartbeat freshness governs running state.

## Implementation (built Dec 24, 2026)
Prebuilt runner dir kaggle/kernel-388-pc/ (385 pattern):
- run_388.py — derived from kaggle/kernel-385-pc/run_385.py by
  treatment-arm swap (xxlongghost384-24000 -> binghost416-12000
  binary-wide d416/h928; control xlongghost384 exact 12000 recipe
  retained; both warmup400, tail snaps 9600..12000 step400,
  TRAIN_BATCHES 12000 identical stream). quantize() binary branch
  for binghost416 only: sign(W)*s_row, s=absmean row, STE via
  existing ste_linear; ternary control unchanged. Packed gate:
  binary arm exact 1-bit np.packbits roundtrip + unpack-
  materialized eval, actual total exact 3,417,760B, saving vs cap
  reported, hard cap gate in gates_ok; control keeps ternary
  arithmetic coder. Checkpoint: binary packed-bits b64 per matrix.
  EXPECTED/WIDTH/HEADS/MLP_H/NBLOCK_ARM/EXPECTED_BYTES/EST_CODED/
  STORED_PARAMS/HB_SPEC/VERDICT_SPEC/ARM_RECIPES updated; summary
  proof-388-summary.json, gap_xlongghost384_minus_binghost416.
  PASS requires gates both arms both seeds (task text; 385 checked
  candidate gates only in verdict, promote already required both).
- run388.sh / run388verify.sh / register388.ps1 — 385 pattern with
  388 paths (OUTDIR out388, heartbeat-388.json, USE_COMPILE=0 FLA
  bf16 eager, tasks 'Cosmo Train 388' + 'Cosmo Train 388 Verify').

Local verification (VM, no GPU/torch): py_compile OK; bash -n OK
both shell scripts; AST-extracted ARM_RECIPES / VERDICT_SPEC /
ARM_STEPS / HB_SPEC / ledger constants checked; stored_bytes /
twobit_bytes / ledger_fixed_bytes extracted and executed (binary
total 3,417,760 exact, components 2,246,400+76,800+133,600+
959,296+1,664; twobit counter 5,664,160, saving 39.7%; control
est-coded 3,443,486); params recomputed from shapes 18,518,480;
sched_mult/tail_snaps executed (warmup400 both, stable to 10800,
cooldown midpoint 0.5 at 11400, 0 at 12000); binary quantize logic
pure-python checked (levels {-1,+1} only, zero->+1, |Q|=s_row,
1-bit pack/unpack roundtrip exact incl. full-trunk-size array);
stale-reference scan clean (remaining xxlong/24000/385 mentions are
intentional champion/recipe references; no proof-385/warmup800/
horizon remnants). NOT verified locally: VERIFY_ONLY itself (needs
PC CUDA + torch + FLA; main() asserts CUDA) — it runs on the PC in
the watchdog verify-then-train chain before training, same as
373-385. Verify additions for 388: binary quant levels exact +
|Q|==s_row assert per matrix, packbits selftest, ledger component
asserts, shape/param-name checks (cross-arm init identity no
longer applies, shapes differ by design; per-arm same-seed
determinism retained).

## Launch
PC slot via logs/slots.json (pc candidate383 complete,
next_queued=[388]) + scripts/pc_slot_watchdog.py verify-then-train
chain (copy runner, register 'Cosmo Train 388', VERIFY_ONLY first).
Gaming checked exact-exe before launch (RW.exe cooler is not
gaming); never a second trainer; PC never restarted. Launch time,
heartbeat step/GPU and measured s/step recorded in driver report;
verdict appended here when collected.
