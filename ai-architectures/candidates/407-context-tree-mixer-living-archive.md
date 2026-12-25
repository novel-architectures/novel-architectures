# 407 CONTEXT-TREE MIXER (Living Archive, pure non-LLM, CPU)

DESIGNED Dec 24, 2026. Thomas ordered Living Archive 407/408 FIRST after
390, before 392/397/396. Spec + CPU runner built and CPU-verified;
NOT launched, queue/STATE/slots untouched (parent registers).
ADVERSARIAL AUDIT Dec 24 (logs/non-llm-direction-2026-12-24/audit-407.md):
GO with fixes, all applied below before any val/test eval. Biggest hole:
streaming growth (+176KB per 2MB train stream) exceeded the original
55,907B headroom, so the after-stream assert would have crashed the leg
with no summary. Fix: thresholds pruned to reserve growth room +
exact byte-budget freeze backstop + after-stream ledger as gate.
Source: `logs/non-llm-direction-2026-12-24/SYNTHESIS.md` leg 1.
Champion xxlongghost384 tail64 3.0272 ppl = 1.1076 nats/char,
cap 3,442,470B, cold seq-256 val64 protocol.

## Plain verdict / prediction (revised by train-split smoke, read this)
The synthesis prior (cold 2.98-3.30, PROMOTE ~15%, streaming beat
40-60%) does **not** survive contact with train-split dev data.
Measured on train only (counts first 8,951,562B of WT2 train, dev =
next train slices, val never touched; audit-replicated exactly):
original thresholds frozen dev 1.3314 nats/byte (devA 500kB) ≈ 3.80
ppl/char; streaming over the next 2MB of train: frozen 1.3511 →
adaptive 1.2912 nats/byte ≈ 3.65 ppl, but stored form grew +176,398B,
over the byte cap. Audited thresholds [1,1,2,3,6,14,28] (reserve):
devA 1.3359, stream halving-update 1.2924 with growth +148,589B
inside the reserved headroom. Runner smoke (counts 2MB train, eval
next 200kB train, audited runner): frozen 4.1112, streaming 3.8959
ppl. Revised priors, locked before the leg: cold ppl 3.7-4.1,
P(PASS) <2%, P(PROMOTE) <5%; streaming ppl 3.5-3.8,
P(STREAM-PASS) <2%; adaptation signature (streaming beats
frozen-stream by >0.0235) ~85%. This leg is now a cheap falsifier
and attribution measurement, expected KILL cold and streaming, with
a real adaptation signature as the likely positive readout. It runs
in minutes on CPU, so the falsification is nearly free; if Thomas
wants to re-order after this prior revision, that is his call before
launch, bands below do not move either way.
Decision rule (synthesis): if 407 and 408 both miss their bars,
non-LLM is wrong as core; return to the LM stack and keep only
hybrid add-ons that measured. A 407 KILL with a strong adaptation
signature still prices the mixture-residual hybrid (synthesis
PROMOTE ~35% for residual-on-champion, a different candidate).

## Mechanism (strict version, no neural core)
- Byte-level Bayesian context tree: suffix contexts orders 0..7 over
  UTF-8 bytes. Prediction by counting only; no weights, no gradient
  descent, no teacher, no attention, no embedding.
- Counts from WT2 **train split only**. Per-order context thresholds
  (min capped count total to store a context) k=1..7:
  [1,1,2,3,6,14,28] (audit reserve revision; original [1,1,2,3,6,10,20]
  left only 55,907B headroom, less than measured streaming growth).
  Pair counts capped at 1023.
- Escape-weight context mixing (PAQ-lite): recursively
  p_k(c) = cnt/(tot + ALPHA*distinct)
           + ALPHA*distinct/(tot + ALPHA*distinct) * p_{k-1}(c),
  ALPHA = 12, p_{-1} = uniform over 256 bytes. Each order mixes its
  count distribution with the lower-order distribution; ALPHA and
  thresholds were selected on train-split dev slices only (alpha
  sweep 0.5..24, optimum ~12; threshold sets compared at fixed
  alpha), then locked here before any val/test eval.
- A learned linear mixer over cumulative order experts was tested on
  train-dev and collapsed to the pure backoff (weight → highest
  order, no gain), so no learned mixer weights exist to audit.
- Streaming: prequential predict-then-update over valid.txt in file
  order. New (context,next) pairs allowed inside **existing contexts
  only** (no new contexts; creating them measured +0.017 nats/byte
  better on train-dev but breaks the byte cap, rejected). Counts
  capped at 1023 by halving-rescale of the whole context, so tot
  always equals the count sum and the distribution stays normalized
  (original code capped at 4095 while tot kept growing: unnormalized,
  and its "existing entries only" claim was false as coded). Byte
  honesty: thresholds reserve ~377KB headroom for growth, plus an
  exact serialize+zlib budget check every 131,072 streamed bytes
  freezes adaptation if the stored form comes within 24,576B of the
  cap; final after-stream ledger is a gate (STREAM-VOID-BYTES),
  summary written either way. Train-dev: reserve thresholds stream
  1.2924 nats/byte byte-legal vs freeze-only original thresholds
  1.3350 (freeze at ~524kB retained only ~27% of adaptation gain).
- Stored form: columnar serialization (front-coded sorted contexts,
  separate shared-prefix/suffix/distinct/next/count streams), zlib-9.
  Prediction runs on tables **deserialized from the stored blob**.
  Storing raw or compressed train text as the model is banned; the
  pruned tables are the model.

## Arms / controls / baselines (attribution)
1. `ctm407` — candidate above, cold + streaming.
2. `ngram5_ppmc_a1` — plain order-5 n-gram, classic PPM-C ALPHA=1,
   **unpruned** (all order<=5 counts stored; it cannot spend the
   full cap at order<=5, charged actual bytes, equal-or-less).
3. `ngram5_a12` — same unpruned order-5 tables, ALPHA=12: isolates
   escape-weight mixing from context depth.
4. `ngram3_ppmc_a1` — small order-3 baseline, charged actual.
5. `shuffled_context` control — candidate tables, context bytes
   reversed per order. GATED (audit fix; originally recorded only):
   shuffled ppl must exceed candidate cold ppl + 0.0235 or the leg
   is VOID-SHUFFLED-CONTROL. Train-dev shuffled 4.2808 vs 1.3314
   nats/byte, so the gate has enormous margin if eval is clean.
6. `alpha1_ppmc_ablation` — candidate tables, ALPHA=1.
7. `max_order3_ablation` — candidate tables truncated to order 3.
8. `stream_frozen` ablation — streaming order, no updates.
Engagement readouts: per-order context hit rate and mean escape
weight on cold val64; adaptation gain streaming vs frozen-stream
and vs cold. If orders 6-7 barely engage or escape weight ~1, the
depth/mixing story is dead regardless of headline ppl.

## Eval protocol (cold and streaming separate, never blended)
- Cold: exact champion val64. 64 batches x 32 rows x seq256 chars,
  torch CPU Generator seeds 90000+i, `randint(0, len(valid)-257,
  (32,))`, context resets per row, first char of each row is context
  only, 524,288 scored chars. Byte model scores total nats of the
  same text (sum over UTF-8 bytes of scored chars, context = all
  preceding bytes in the row); ppl = exp(nats / scored chars).
  Same text probability the champion scores; decomposition differs,
  quantity does not.
- Streaming: valid.txt in file order, prequential, first char free
  as seed context, remaining chars scored, update after each byte
  (within-char byte updates use earlier bytes of the same char,
  which were themselves predicted first; disclosed). First/second
  half ppl reported. Order locked; no peeking, no tuning on eval.
- Test cold64: same protocol on test.txt, recorded-not-gated.
- Statistics: row-cluster (2048 rows) SE and 95% CI for cold ppl in
  summary; gap CI treats champion 3.0272 as a fixed constant
  (per-row champion losses unavailable, disclosed). House noise
  floor SD 0.01177 ppl, PASS gate 0.0235 = 2 SD. Counting is
  deterministic: no seeds, single run; house two-seed PASS rule is
  inapplicable and that is stated, not hidden.

## Byte ledger (all bytes count, actual serialized, asserted)
Measured at build (full WT2 train, VERIFY_ONLY local run):
| item | bytes |
|---|---|
| stored blob, columnar raw | 5,932,132 |
| stored blob, zlib-9 (charged) | 3,028,624 |
| runner code run_407.py + run407.sh + run407verify.sh | 37,086 |
| **total charged** | **3,065,710 <= cap 3,442,470** |
| headroom (streaming growth reserve) | 376,760 |
Runner recomputes and asserts the actual total in-leg (fail-closed;
code ledger asserts all three files exist, audit fix). Headroom is
deliberate streaming reserve, not unspent budget: measured growth
+148,589B over a 2MB train stream at these thresholds, valid stream
is 1.148MB, budget-freeze backstop caps the rest.
Baselines charged identically (same code bytes): ngram5 total
2,584,918 (unpruned, cannot spend more at order<=5), ngram3 total
294,784. Candidate contexts 418,945, pairs 2,167,002.
Peak RAM reported separately in summary (audited local verify peak
RSS 0.96GB; original runner 1.59GB in verify and an estimated >3GB
in the full leg from holding all baseline tables + streaming copy,
fixed by blob-only baselines and in-place adaptation). RAM is not
stored bytes, same convention as champion state, BUT vessel honesty:
as-run Python-dict tables (~1GB) are ~40x champion bf16 weight RAM
(~25MB); a compact array runtime might reach tens of MB but is not
built or gated here, so a PASS would not prove vessel runtime
parity. Libraries (numpy counting, torch CPU window indices only)
are platform, same convention as champion torch/FLA, disclosed, not
charged; register/launcher/heartbeat files likewise platform, same
as champion legs. No GPU.

## Pre-registered bands (unmoved after result)
Cold, gap = 3.0272 - cold_val64_ppl:
- PASS: gap > +0.0235 AND abs ppl <= 3.0507 AND gates (ledger,
  after-stream ledger, exact leak check, shuffled gate). Crown
  only if abs < 3.0272.
- PROMOTE: gap > +0.01 AND gates (promotes the direction to a
  hybrid-residual design; deterministic leg, no seed1 exists).
- KILL: gap < -0.01. Else KILLED-BY-BAND. No rescue: no alpha,
  threshold, order, or cap variants under this number.
Streaming, separate verdict, never overrides cold:
- STREAM-PASS: streaming ppl <= 3.0037 (champion - 0.0235).
- STREAM-PROMOTE: streaming ppl <= 3.0172 (champion - 0.01).
- Else STREAM-KILL; STREAM-VOID-BYTES if after-stream ledger > cap;
  STREAM-VOID-SHUFFLED-CONTROL if shuffled gate fails. Adaptation
  signature reported separately: streaming beats frozen-stream by
  > 0.0235 ppl. Two verdicts = disclosed multiplicity; neither is
  selected post hoc, both bars pre-registered at the house gate.

## Adversarial fairness audit (holes + mitigations)
1. **Byte vs char scoring.** Champion predicts 1153-char vocab;
   candidate predicts UTF-8 bytes. Mitigation: identical scored
   text and denominator (chars); total log-probability of the same
   string is the same quantity either decomposition. Disclosed in
   runner and summary protocol string.
2. **Compression loophole.** zlib-9 on tables vs champion
   arithmetic-coded ternary codes. Mitigation: zlib is the weaker,
   standard, stdlib coder; raw columnar size (5.93MB) reported;
   decoder code charged in ledger; no lzma (measured smaller,
   rejected to keep the stored form conservative). Stored-corpus
   memorization banned explicitly; pruned tables only, prediction
   from deserialized blob, roundtrip exact asserted.
3. **Val/test leakage into tables.** Mitigation: code phase order —
   train read, tables built, serialized, hashed, ledger asserted,
   *then* valid/test opened; VERIFY_ONLY/SMOKE never open them.
   File sha256 asserted against locked hashes (train c58d555a…,
   valid 714a24a5…, test aca2f467…). Byte model also avoids the
   house protocol's train+val+test charset-union vocab.
4. **Natural corpus overlap.** WT2 splits share phrases; sampled
   fraction of val 32-byte substrings present in train is measured
   and reported in summary. Same exposure the champion trained
   with; decontamination here means no val/test counts, not
   removing natural overlap the champion also saw.
5. **Hyperparameter tuning on eval.** Mitigation: ALPHA/thresholds
   selected on train-split dev slices only (counts 8.95MB, dev
   next train slices), locked in this spec and runner constants
   before the leg; smoke runs on train slice only. Selection bias
   is confined to train and disclosed with the dev numbers above.
6. **Streaming peeking / growth.** Predict-then-update per byte,
   file order locked. Audit found growth was NOT cap-safe as built
   (+176KB/2MB vs 55,907B headroom, new pairs created despite the
   existing-entries claim, unnormalized counts past the 4095 cap,
   after-stream assert would crash with no summary). Fixed: reserve
   thresholds + halving-rescale + exact budget-freeze check +
   after-stream ledger as gate. Frozen-stream ablation isolates
   adaptation from full-context effect. Cold windows reset context
   per row exactly like champion; streaming full-context advantage
   is why the scores are never blended and streaming has its own bar.
7. **Baseline fairness.** Champion abs gate 3.0507 plus equal-or-
   less-byte n-gram baselines (unpruned order-5 cannot spend the
   cap; charged actual) so a win/loss attributes to depth+mixing
   vs plain n-gram vs champion, not to byte spend.
8. **Noise / single run.** 524,288 scored chars, row-cluster CI in
   summary, house gate 0.0235 = 2 SD; deterministic counting has
   no seed variance to average. Gap CI treats champion as fixed.
9. **Compute/RAM honesty.** CPU only, single-threaded scoring
   (measured 6.4us/byte frozen, ~13.5us/byte adaptive on train-dev);
   audited local verify 53s wall, peak RSS 0.96GB. Full leg
   projected ~2-3 min CPU (builds + 8 cold evals + 2 streams +
   ~8 budget serialize checks at ~3s), peak RAM ~1.2-1.7GB
   projected; actuals in summary. Run BESIDE the GPU queue, not in
   its chain: in-chain it idles the GPU for its whole duration for
   zero benefit. Beside a GPU leg it costs one CPU core + ~1.5GB
   RAM; parent confirms PC headroom. Launcher flock prevents
   verify+full running concurrently on shared OUTDIR/heartbeat.
10. **Count cap / pruning distortion.** Counts capped 1023 and
    contexts pruned by locked thresholds; both are part of the
    model definition, identical in stored form and scoring, and
    the alpha=1 / max-order-3 ablations price their effect. Audit
    train-dev mull: cap 1023 beats 255/4095/16383/uncapped at
    alpha=12; proportional rescale T=256..2048 no gain; PPM
    exclusion helps only at alpha=1 (1.3701) and still loses to
    locked mixing (1.3272 dev200k); order-8 thr40 gains 0.0042
    nats for +269KB, net-negative after reallocating bytes from
    lower orders; threshold frontier is near-optimal for cold.
    Untested PAQ organs (secondary/word/sparse contexts, match
    model, logistic mixing) are bounded by the same arithmetic:
    even a generous 0.03-nat gain leaves cold ~3.7, nowhere near
    PASS 3.0037, so their absence cannot flip the verdict; they
    are hybrid/next-candidate material, not a strawman hole.
11. **Leak check was vacuous.** Original future-swap asserted
    abs(pa-pa)==0 and could never fail. Replaced with exact
    score-window future-swap (bitwise identical prefix nats under
    A/z continuations), verified in VERIFY_ONLY.
12. **Cold protocol exactness.** Audit compared against champion
    runner (385): same randint bounds (idx in [0, n-258]), same
    257-char rows, same 256 scored chars, first char context-only,
    no BOS/padding either side. Byte decomposition wastes mass on
    invalid UTF-8 / non-vocab chars and must predict continuation
    bytes: conservative against the candidate, disclosed. Champion
    vocab is a train+val+test charset union; candidate uses no
    val/test information at all, also conservative.

## Anti-re-pitch (5 lines)
1. Not 395 local-memory hybrid: no champion, no logit blend, no
   neural core anywhere; pure counting stands or dies alone.
2. Not a PAQ re-implementation claim: PAQ/context-tree/PPM are
   published; ours is the byte-capped, audit-locked falsifier at
   the champion's exact cap and protocol, nothing more.
3. Not "just an n-gram": unpruned order-5 baselines at equal-or-
   less bytes plus alpha/depth ablations are in-leg, so if depth
   and mixing add nothing, the summary says so in numbers.
4. Not 408 episodic/program cache: no episodes, corrections, or
   task suite; judged on cold/streaming ppl only, SAVE is 408's.
5. Not the hybrid mixture-residual: residual-on-champion is a
   future candidate only if this pure leg's adaptation/engagement
   readouts earn it; no champion organ is smuggled in here.

## Honest novelty
Context trees, PPM, PAQ context mixing, and escape-weight backoff
are all published (Rissanen context-tree weighting, Cleary/Witten
PPM, Mahoney PAQ). None is claimed as invented here. Ours is only
the strict pure-counting test at the champion's exact byte cap,
exact cold protocol, separate prequential streaming bar, equal-byte
baselines, and pre-registered bands — a falsifier for the Living
Archive direction, priced in minutes of CPU.

## Runner
`kaggle/kernel-407-pc/` (run_407.py, run407.sh, run407verify.sh,
register407.ps1), house pattern kernel-392-pc: VERIFY_ONLY
fail-closed (full-train ledger + baselines + roundtrip + exact leak
+ budget-freeze machinery proof + train-slice smoke, valid/test
never opened), heartbeat HB_PATH (refreshed inside long CPU phases;
fallback writer status fixed by audit), summary
`proof-407-summary.json` in OUTDIR (means/verdict/verdict_spec/
benchmark_manifest compatible), CPU-only, launcher flock.
SMOKE=1 runs train-slice smoke only, labeled not-a-verdict.
Parent registers/launches after 390, beside the GPU queue not in
its chain; nothing launched by this spec. Any runner edit after
the audit hash lock requires re-audit.

- 407 CONTEXT-TREE MIXER KILL Dec 25, 2026 ~00:27 EST (instant-result hook collected/recorded; PC CPU pure-counting deterministic single run 47.7s): ctm407 cold val64 3.7297 vs champion xxlongghost384 3.0272 gap -0.7025 vs PROMOTE >+0.01 / PASS >+0.0235 abs<=3.0507 FAIL, KILL <-0.01 decisive, test 3.8036 recorded not gated. Streaming separate STREAM-KILL: adaptive 3.5158 vs stream-pass <=3.0037, but adaptation signature real (vs frozen-stream 3.6797 gain +0.1638, vs cold +0.2139). Beats equal-byte baselines ngram5_a12 3.9762 / ngram5_ppmc_a1 4.1115 / ngram3_ppmc_a1 6.5165, so depth+mixing adds ~0.25 over best ngram, nowhere near champion. Gates pass: shuffled-context 74.8605, exact future-swap leak pass, byte ledger 3,065,710B <= cap 3,442,470B (after streaming 3,143,634B); peak RSS 1031.9MB disclosed, vessel runtime parity NOT proven. Expected falsifier per revised prior (cold 3.7-4.1, P(PASS)<2%): pure non-LLM counting is not competitive cold at champion bytes; adaptation signature only prices a future mixture-residual hybrid, no rescue/tuning sweep. Champion xxlongghost384 3.0272 (385) stands ~0.027 from under 3.0. 408 Living Archive leg still decides the both-miss rule. Local queue chained 392 HORIZON-16X, verified live 00:29 EST GPU99% task_running hb_step1096 hb_age0.16m queue [397,396,391,393,394], seed0 ETA ~03:05-03:40 EST, no duplicate launch; STATE/QUEUE owed driver (two-writer).
