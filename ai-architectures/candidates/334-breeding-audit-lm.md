# Candidate 334 — BREEDING AUDIT (untrained crossover/soup of trained checkpoints)

Designed Dec 21, 2026 ~12:20 EST, driver tick. Origin: vessel-trip Trip 3 reserve
(driver-handoff 2026-12-20) + breeding priority entry 2026-12-21 ~08:45 EST
(Thomas asked 02:31 EST whether breeding was tested; it was not — no compatible
checkpoints existed). Unblocked by 333 saving both seeds' checkpoints + packed
codes for both ternary arms. Runs before another allocation tweak. $0, Kaggle
free (Andrew). Report verdict to Thomas (he asked personally).

## Question
Can two independently trained compatible models be bred — averaged or spliced —
and still work untrained? If yes, a whole lane opens (train a population cheap,
breed winners, no retraining). If children collapse, naive breeding is closed at
this scale and we stop spending thought on it.

## Parents (judged, documented)
- PRIMARY pair: entdeep384 seed0 x seed1 (champion trunk, d384 H6 dk32 dv64
  10blk ternary SwiGLU h528, identical shape/mechanism, tail64 3.3321 / 3.3228
  in 333). Cleanest compatible pair; verdict is read on this pair.
- SECONDARY diagnostic pair: hybrid384 seed0 x seed1 (h527, blocks 2/5/8 gated
  sliding-window attention, tail64 3.3498 / 3.3407). Same shape/mechanism within
  the pair, so the same children are valid; reported as replication diagnostic,
  does not move the primary verdict.
- NOT crossed: hybrid384 x entdeep384. MLP width differs (h527 vs h528) and
  blocks 2/5/8 differ in mechanism (attention vs delta scan) despite matching
  matrix shapes in the mixer; a cross would confound shape/mechanism mismatch
  with breeding damage. No invalid cross forced.

## Representation (fairness)
Parents are the exact stored models (ckpt-333-<arm>-seed<n>.json: arithmetic-
coded ternary codes x fp16 row scales + fp16 nonquant + bf16 embedding).
Latent reconstruction: latent = stored_weight / row_mean(|code|), so the STE
ternary quantizer (scale = row absmean) recovers exactly the stored codes and
fp16 scales. Children are bred in latent space and evaluated WITH the quantizer
active, same as the parents' tail64 eval — a child is therefore a ternary model
in the same storage class (storage-matched caveat: child coded bytes are not
re-measured; viability here is about function, coded size would be re-measured
before any storage claim). No permutation/head alignment: naive breeding is the
claim under test; alignment would be a rescue sweep.

## Children (per pair, all untrained, no fine-tuning)
1. soup: elementwise mean of all parameters (soup control — averaging damage).
2. block crossover A: blocks 0-4 from seed0, blocks 5-9 from seed1;
   embedding + final LN averaged (shared interface).
3. block crossover B: reciprocal (blocks 0-4 seed1, 5-9 seed0; emb/LN averaged).
4. MLP row crossover A: everything averaged EXCEPT MLP hidden units spliced —
   units [0, h/2) from seed0, [h/2, h) from seed1 (Wmup/Wmgate rows and Wmdown
   columns move together per unit, every block).
5. MLP row crossover B: reciprocal unit halves.
Soup is the control: crossover children are read against soup as well as parents
(splice damage beyond averaging damage).

## Eval protocol
Same as 333: wikitext2-raw-v1, batch 32, seq 256, tail64 = 64 val batches,
eval seeds 90000..90063, autocast fp16, FLA gated delta scan (hybrid attention
blocks as in 333), leak check (future-swap) on every parent and child.
RECONSTRUCTION GATE (fairness, checked first): each reconstructed parent must
reproduce its recorded 333 tail64 within 0.001. If any parent fails, stop,
record the failure, and do not report child numbers as a verdict.
Untrained eval only: lr-probe / second-seed training rules do not apply (no
training); both crossover directions are run instead of a second seed.

## Pre-registered bands (driver-handoff 2026-12-21, do not move)
Per child vs the WORSE parent of its pair (primary pair worse parent = seed0
3.3321 recorded; read against reconstructed parent numbers in-kernel):
- child within 0.05 of worse parent (child <= worse + 0.05): VIABLE, lane opens.
- child > 0.25 worse than worse parent (child > worse + 0.25): STILLBORN, closed.
- between: inconclusive for that child type; no crossover-ratio rescue sweep,
  no alignment rescue, no fine-tune rescue in this leg.
Verdict: VIABLE if any primary-pair crossover child (block or MLP-row, either
direction) is within 0.05; STILLBORN if all primary crossover children are
>0.25 worse; otherwise INCONCLUSIVE (soup alone viable = averaging works,
crossover does not — recorded as its own outcome, lane is soup-only).
Honest prior: different seeds = permuted heads/neurons, naive crossover usually
collapses; soup of independently trained nets also usually fails without shared
init. P(viable crossover) low (~10-15%), P(stillborn) high. That is why it is a
cheap audit, not a proof leg.

## Execution
Kaggle Andrew andyrew09/arch-334-breeding-audit, free, guard-checked. Parent
checkpoint JSONs shipped as private dataset andyrew09/arch-334-breeding-ckpts;
wikitext from andyrew09/arch-lab (same as 333). Summary:
proof-334-breeding-summary.json (parents reconstructed vs recorded, children,
leak, verdict per bands above). ETA well under 1h (12 evals + leak, no training).
