# Scale ladder rung 0 + rung 1 — leg spec — Nov 23, 2026

Owner: scale-ladder leg agent (this leg only). MARCH and GDN-2 run in
parallel on their own legs. Do NOT start rung 2 (100M), Griffin, or any
other leg — rung 0+1 only; Thomas decides on rung 2 after seeing these.

## 0. Correction to the brief that launched this leg

The blank-slate brief (results/blank-slate-design-2026-11-23.md §4) says
candidate 91 is "NOT RUN". That is stale. Verified Nov 23 ~13:45 EST:

- **Candidate 91 LANDED Nov 20 ~11:12 EST — PASS, and VALID.**
  Transformer WT-103 d=128/1500, val 9.132 / test 9.220, T4, 43.8s.
  Kernel charlesblob/arch-transformer-wt103-d128. Result in
  results/torch-transformer-charlm-d128-wt103.json. The transformer has
  no TTT layer, so the Nov 21 leak does not touch it. Sanity bar
  (val < 15) passed. Recorded in results/matrix29-section.md.
- **Candidate 92 LANDED Nov 20 ~13:01 EST — but LEAKY, do not use.**
  TRM+TTT val 2.764 / test 2.809. Ran before the Nov 21 leak fix
  (TTTFastWeightLayer updated on the full chunk before queries read
  it), so the number is inflated like every pre-fix TTT number
  (WT2 comp85: 2.00 leaky vs 4.66 clean). Needs a clean re-run.
- **Candidate 93 LANDED Nov 20 ~13:01–14:42 EST — but LEAKY, do not use.**
  comp85 val 2.279 / test 2.314 (seed 0), 2.250 / 2.273 (seed 1).
  Same pre-fix leak. Also ran WITHOUT lattice (lr 2e-3 defaults), so
  it is not even comp101. Needs a clean re-run.

So "run rung 0 first" becomes: **91 is done; re-run 92 and 93 clean.**
Without clean 92/93 the ladder has no d=128 anchor on WT-103 and no
mechanism claim on WT-103 means anything. The clean re-runs are part
of rung 0 as the brief defines it (§4: 92/93 are "the same-model
comparisons that make the ladder meaningful").

## 1. Shared val/test verified (brief §4: "verify at rung 0, do not assume")

WT-103 valid/test are byte-identical to WT2 valid/test except one
trailing newline each (valid 1,148,008 vs 1,148,007 bytes; test
1,292,014 vs 1,292,013; `cmp` reports EOF on the WT2 file at the
last byte). The WT-103-training + WT2-eval protocol is sound and the
numbers are comparable across corpora.

## 2. Clean 92 — TRM+TTT WT-103, d=128/1500 (rung 0 completion)

- Config: trm_ttt, d=128, 1500 steps, batch 64, seed 0, WT-103,
  AdamW lr 2e-3 (the Nov 20 budget — only the causal fix changes, so
  the leak's contribution is isolated), TF32 off, T4.
- Code: new `--causal-ttt` flag in train_gpu.py, threaded through
  build_model (already accepts causal_ttt) into TTTFastWeightLayer.
  Result gets `-causal` suffix + `causal_ttt: true` in the JSON so it
  never overwrites the leaky file.
- Kernel: kaggle/kernel-trm-ttt-wt103-d128-causal/ (copy of the Nov 20
  kernel + causal flag). 30-step GPU smoke first, then the headline.
- Bars: val < 91's 9.132 AND test finite and < 2x val (candidate 92
  spec). A fail here kills trm_ttt on WT-103, it does not kill the
  ladder.
- Result file: results/torch-trm_ttt-charlm-d128-s1500-wt103-causal.json
  (suffix from train_gpu.py).

## 3. Clean 93 — comp101 WT-103, d=128/1500 (rung 0 completion)

- Config: comp101 (comp85 + lattice), d=128, 1500 steps, batch 64,
  seed 0, WT-103, AdamW lr 2e-3 (Nov 20 budget), warmup 0,
  `--causal-ttt --lattice`, TF32 off, T4.
- Code: no change needed — train_comp85_charlm.py already supports
  --causal-ttt + --lattice; the `-causal` result suffix and the
  separate checkpoint namespace already exist.
- Kernel: kaggle/kernel-comp85-wt103-d128-causal/ (copy of the Nov 20
  kernel + --lattice --causal-ttt). 30-step GPU smoke first.
- Bars: val < 92-clean's val AND stack ablation >= 2x intact
  (candidate 93 spec).
- Result file: results/torch-comp101-charlm-d128-wt103-causal.json
  (suffix from train_comp85_charlm.py).

## 4. Rung 1 LR probe — comp101 d=512, seq 512, WT-103

- Config: comp101, d=512, seq 512, WT-103, batch 64, seed 0,
  `--causal-ttt --lattice`, TF32 off, T4. Warmup 100 (matches the
  intended headline config). 500 steps per LR.
- LRs probed: 1e-3, 2e-3, 5e-3. The d=128 LR (5e-3) is not the d=512
  LR — the probe settles it. Pick the best val ppl; ties go to the
  lower LR.
- Code: new `--seq-len` threading (train.py `_make_lm(...,
  seq_len=128)` + run_charlm85 `seq_len` param + CLI arg). Default
  128 = bit-identical to the old path. seq_len recorded in the result
  JSON + `-seq512` result suffix + checkpoint-namespace suffix.
  No WSD schedule: the trainer only implements cosine (+ warmup);
  the brief's "WSD trunk preferred" is noted as a deviation, cosine
  is used for the probe and the headline.
- Kernel: kaggle/kernel-comp101-wt103-d512-lrprobe/. 30-step GPU
  smoke first (validates the seq-512 path + T4 memory), then the
  three 500-step probes in one kernel session. Result files:
  results/torch-comp101-charlm-d512-s500-wt103-causal-warmup100-lr<LR>.json
  (via --result-name), plus one printed DONE JSON with all three.
- The probe also measures s/step at d=512/seq 512 — that number
  decides the headline shape (below). Report it plainly.

## 5. Rung 1 headline — comp101 d=512, seq 512, WT-103, 12k steps

- Config: comp101, d=512, seq 512, WT-103, batch 64, seed 0,
  `--causal-ttt --lattice`, TF32 off, T4. LR = probe winner, warmup
  100, cosine schedule. 12k steps = Chinchilla-optimal for 20M
  (400M chars: 12000 x 64 x 512).
- Expected (brief §4, enwik8 curve): ~1.10–1.20 bpc
  (val ppl ~2.14–2.30). Kill: val ppl > 2.6 says the family scales
  worse than a plain transformer — mechanism is a tax, not a win.
  Otherwise a measurement, not a pass/fail.
- Shape decision (from the probe's measured s/step): if 12k steps
  fits one kernel with margin under the 42,000s cap, run it straight.
  If not, split into chunks with --stop-after/--resume (the
  Cosmortis B-12k pattern). Do NOT queue the headline until the
  probe has landed and the shape is decided.
- Result file: results/torch-comp101-charlm-d512-wt103-causal-warmup100-s12000-seq512.json
  (suffix from the trainer). Report val/test ppl AND bpc
  (bpc = log2(ppl)) for every result on this leg.

## 6. Pipeline discipline (all legs on this leg)

- leak-check.py Stage 1 gate locally before any push:
  `--lattice --causal-ttt --d 512` (rung 1 config) and
  `--lattice --causal-ttt --d 128` (93-clean config). A FAIL stops
  the leg.
- Local CPU verification of the code changes (default path
  bit-identical: param counts + a short steps=5 trainer run).
- Dataset: sync-dataset.sh --apply after the code changes, then
  version the dataset and wait for READY before queueing (the gated
  queue pushes with --no-dataset, so the version must already exist).
- Queue via scripts/queue-push.sh with a real ETA from
  scripts/kernel_time_guard.py. The queue pushes one kernel at a
  time (never while one is RUNNING) and guards the live quota with
  a 2h reserve. Kaggle quota ~15h at leg start, refresh Nov 28.
- Kaggle-only. No local training runs. No new large training runs
  after Wed Nov 25 10 AM; stop heavy work by 6:40 PM Nov 25
  (weekly reset 6:48 PM).

## 7. Cost / quota sketch (at leg start, Nov 23 ~13:45 EST)

- Clean 92: ~1h T4. Clean 93: ~1h T4 (Nov 20 comp85 took 1965s).
  LR probe: 3 x 500 steps at d=512/seq 512, unknown s/step until
  measured — budget 4h worst case. Headline: decided from the probe.
  Total rung 0+1 ≈ 4–8h against ~15h quota. Fits.

## 8. What the numbers imply (to fill in)

- Rung 1 bpc vs the brief's corrected curve: 20M → ~1.10–1.20 bpc
  (falls short of 1.00), 100M borderline, 200–300M where the
  crossing is evidenced. If rung 1 lands ~1.10–1.20, the ladder is
  on the curve and rung 2 (100M) is the next measurement — Thomas's
  call, and rung 2's 61k-step leg does NOT fit Kaggle (rented A100).
- If rung 1 lands > 2.6 ppl (> 1.38 bpc), the family scales worse
  than a plain transformer and the mechanism is a tax.
