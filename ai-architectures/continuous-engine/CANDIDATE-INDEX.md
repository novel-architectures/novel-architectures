# Candidate index

Generated at 2026-12-20T04:13:17+00:00 by `scripts/candidate_index.py` — do not hand-edit.
Regenerate: `python3 scripts/candidate_index.py` · Staleness check: `python3 scripts/candidate_index.py --check` (fails if sources changed since generation).

- Proof summaries: 76 (`results/proof-*-summary.json`)
- Candidate specs: 307 (`candidates/*.md`)
- Verdict coverage: 62 labelled, 14 unlabelled, 8 distinct verdict spellings
- Rows carrying a benchmark manifest: 0 (pre-manifest through 320; required from 321, see ARM-NAMES.md)
- Newest source modified: 2026-12-20T04:13:10+00:00
- Source fingerprint: `a53c1c3b0f80444bd6ea7d02b0664658f73bae23f93b9c7b2feae553f63c8999`

Headline means are each arm's `val_ppl` (lower is better); gaps are the summary's signed `gap_*`/`margin_*` fields as recorded. `—` means the field was absent in that summary.

## Proof summaries

| Candidate | Verdict | Steps | Headline means (arm: val) | Gaps | Config | Source |
|---|---|---:|---|---|---|---|
| 204-169c-d256-s16000-lr2p5e-3-seed0-chunk1-chunk | — | 4001 | val: 3.5918 | — | — | [proof-204-169c-d256-s16000-lr2p5e-3-seed0-chunk1-chunk-summary.json](../results/proof-204-169c-d256-s16000-lr2p5e-3-seed0-chunk1-chunk-summary.json) |
| 204-169c-d256-s16000-lr2p5e-3-seed1-chunk1-chunk | — | 4001 | val: 3.5964 | — | — | [proof-204-169c-d256-s16000-lr2p5e-3-seed1-chunk1-chunk-summary.json](../results/proof-204-169c-d256-s16000-lr2p5e-3-seed1-chunk1-chunk-summary.json) |
| 204-169c-d256-s16000-lr2p5e-3-seed1-chunk2-chunk | — | 8001 | val: 3.3579 | — | — | [proof-204-169c-d256-s16000-lr2p5e-3-seed1-chunk2-chunk-summary.json](../results/proof-204-169c-d256-s16000-lr2p5e-3-seed1-chunk2-chunk-summary.json) |
| 204-169c-d256-s16000-lr2p5e-3-seed1-chunk3-chunk | — | 12001 | val: 3.2334 | — | — | [proof-204-169c-d256-s16000-lr2p5e-3-seed1-chunk3-chunk-summary.json](../results/proof-204-169c-d256-s16000-lr2p5e-3-seed1-chunk3-chunk-summary.json) |
| 204-aws | — | 16000 | val: 3.2546 | — | — | [proof-204-aws-summary.json](../results/proof-204-aws-summary.json) |
| 204-chunk1-lr2p5 | — | 4001 | val: 3.5918 | — | — | [proof-204-chunk1-lr2p5-summary.json](../results/proof-204-chunk1-lr2p5-summary.json) |
| 204-lrstab | — | 2000 | — | — | — | [proof-204-lrstab-summary.json](../results/proof-204-lrstab-summary.json) |
| 204-lrstab-169c-d256-s16000-stop2000-lr2p5e-3-seed0-chunk | — | 2001 | val: 3.8200 | — | — | [proof-204-lrstab-169c-d256-s16000-stop2000-lr2p5e-3-seed0-chunk-summary.json](../results/proof-204-lrstab-169c-d256-s16000-stop2000-lr2p5e-3-seed0-chunk-summary.json) |
| 204-lrstab-169c-d256-s16000-stop2000-lr3p5e-3-seed0-chunk | — | 2001 | val: 3.9705 | — | — | [proof-204-lrstab-169c-d256-s16000-stop2000-lr3p5e-3-seed0-chunk-summary.json](../results/proof-204-lrstab-169c-d256-s16000-stop2000-lr3p5e-3-seed0-chunk-summary.json) |
| 204-lrstab-lr2p5e-3 | — | 2001 | val: 3.8200 | — | — | [proof-204-lrstab-lr2p5e-3-summary.json](../results/proof-204-lrstab-lr2p5e-3-summary.json) |
| 204-lrstab-lr3p5e-3 | — | 2001 | val: 3.9705 | — | — | [proof-204-lrstab-lr3p5e-3-summary.json](../results/proof-204-lrstab-lr3p5e-3-summary.json) |
| 204-seed1-chunk1-lr2p5 | — | 4001 | val: 3.5964 | — | — | [proof-204-seed1-chunk1-lr2p5-summary.json](../results/proof-204-seed1-chunk1-lr2p5-summary.json) |
| 204-seed1-chunk2-lr2p5 | — | 8001 | val: 3.3579 | — | — | [proof-204-seed1-chunk2-lr2p5-summary.json](../results/proof-204-seed1-chunk2-lr2p5-summary.json) |
| 204-seed1-chunk3-lr2p5 | — | 12001 | val: 3.2334 | — | — | [proof-204-seed1-chunk3-lr2p5-summary.json](../results/proof-204-seed1-chunk3-lr2p5-summary.json) |
| 204-seed1-chunk4-lr2p5 | TIE/MISS per pre-registered bands: two-seed mean ahead by 0.0438 < 0.05 continue threshold, \|D\|<0.05 tie band; not continue/scale on this evidence, pivot per Thomas Dec 11 agreement (Thomas final call) | 16000 | val: 3.2796 | — | — | [proof-204-seed1-chunk4-lr2p5-summary.json](../results/proof-204-seed1-chunk4-lr2p5-summary.json) |
| 219 | PROOF KILLED | — | primary: 3.7761, plain: 3.8339, shuffled: 3.7778 | gap_plain_minus_primary: +0.0578, gap_shuffled_minus_primary: +0.0017 | — | [proof-219-summary.json](../results/proof-219-summary.json) |
| 226 | PROOF KILLED | — | primary: 3.8259, plain: 3.8435, shuffled: 3.8259 | gap_plain_minus_primary: +0.0177, gap_shuffled_minus_primary: +0.0000 | — | [proof-226-summary.json](../results/proof-226-summary.json) |
| 243 | PROOF KILLED | — | sine: 3.8009, tanh: 3.8419, softsign: 3.8659 | gap_softsign_minus_sine: +0.0649, gap_tanh_minus_sine: +0.0410 | — | [proof-243-summary.json](../results/proof-243-summary.json) |
| 248 | PROOF KILLED | — | primary: 3.7415, alloc219: 3.7760, shuffled: 3.7386 | gap_alloc219_minus_primary: +0.0345, gap_shuffled_minus_primary: -0.0029 | — | [proof-248-summary.json](../results/proof-248-summary.json) |
| 251 | KILLED | — | primary: 3.8831, k2form: 3.8928, shuffled: 3.8838 | gap_k2form_minus_primary: +0.0097, gap_shuffled_minus_primary: +0.0008 | — | [proof-251-summary.json](../results/proof-251-summary.json) |
| 252 | KILLED | — | deform: 3.8107, fixed: 3.8418, rolled: 3.8408 | gap_fixed_minus_deform: +0.0311, gap_rolled_minus_deform: +0.0301 | — | [proof-252-summary.json](../results/proof-252-summary.json) |
| 253 | KILLED | — | multistream: 3.8439, single: 3.8418, identitymix: 3.8944 | gap_identitymix_minus_multistream: +0.0505, gap_single_minus_multistream: -0.0021 | — | [proof-253-summary.json](../results/proof-253-summary.json) |
| 254 | KILLED | — | mtp: 3.8655, single: 3.8406, shuffled: 3.8556 | gap_shuffled_minus_mtp: -0.0099, gap_single_minus_mtp: -0.0248 | — | [proof-254-summary.json](../results/proof-254-summary.json) |
| 255 | KILLED | — | bilinear: 3.8129, additive: 3.8418, rolled: 3.8818 | gap_additive_minus_bilinear: +0.0289, gap_rolled_minus_bilinear: +0.0689 | — | [proof-255-summary.json](../results/proof-255-summary.json) |
| 257 | KILLED | — | depthread: 3.8262, single: 3.8418, uniform: 3.8424 | gap_single_minus_depthread: +0.0156, gap_uniform_minus_depthread: +0.0162 | — | [proof-257-summary.json](../results/proof-257-summary.json) |
| 258 | KILLED | — | pointer: 3.8142, single: 3.8526, rolled: 3.8627 | gap_rolled_minus_pointer: +0.0485, gap_single_minus_pointer: +0.0385 | — | [proof-258-summary.json](../results/proof-258-summary.json) |
| 259 | KILLED | — | neftune: 3.8541, single: 3.8418, hiddennoise: 3.8400 | gap_hiddennoise_minus_neftune: -0.0141, gap_single_minus_neftune: -0.0123 | — | [proof-259-summary.json](../results/proof-259-summary.json) |
| 260 | KILLED | — | ema: 3.9127, single: 3.8418, tailavg: 3.8248 | gap_single_minus_ema: -0.0709, gap_tailavg_minus_ema: -0.0878 | — | [proof-260-summary.json](../results/proof-260-summary.json) |
| 261 | KILLED | — | mask: 3.9590, single: 3.8418, randrepl: 4.1361 | gap_randrepl_minus_mask: +0.1771, gap_single_minus_mask: -0.1172 | — | [proof-261-summary.json](../results/proof-261-summary.json) |
| 262 | KILLED | — | mixture: 3.8574, single: 3.8526, shuffled: 3.8464 | gap_shuffled_minus_mixture: -0.0110, gap_single_minus_mixture: -0.0048, gap_vs_anchor_3p8418: -0.0156 | — | [proof-262-summary.json](../results/proof-262-summary.json) |
| 263 | PASS | — | delta: 3.6824, single: 3.8418, additive: 3.7427 | gap_additive_minus_delta: +0.0604, gap_single_minus_delta: +0.1594, gap_vs_anchor_3p8418: +0.1594 | — | [proof-263-summary.json](../results/proof-263-summary.json) |
| 263-confirm | PASS | 3000 | delta: 3.5152, single: 3.7144, additive: 3.5531 | gap_additive_minus_delta: +0.0379, gap_single_minus_delta: +0.1991 | — | [proof-263c-summary.json](../results/proof-263c-summary.json) |
| 263-rung2-6000 | PASS | 6000 | delta: 3.4028, single: 3.6416, additive: 3.4367 | gap_additive_minus_delta: +0.0339, gap_single_minus_delta: +0.2387 | — | [proof-263r2-summary.json](../results/proof-263r2-summary.json) |
| 263-rung3-shape3000 | PASS | 3000 | scaled: 3.2990, current: 3.5152 | gap_current_minus_scaled: +0.2162 | — | [proof-263r3-summary.json](../results/proof-263r3-summary.json) |
| 263-rung4-decider16000 | PIVOT | 16000 | mean: 3.5970 | margin_hnet_minus_mean: -0.2861 | — | [proof-263r4-summary.json](../results/proof-263r4-summary.json) |
| 279 | KILLED | 3000 | shortconv: 3.4855, plain: 3.5152, vonly: 3.4880 | gap_plain_minus_shortconv: +0.0297, gap_vonly_minus_shortconv: +0.0024 | — | [proof-279-summary.json](../results/proof-279-summary.json) |
| 280 | KILLED | 3000 | geo2: 3.5608, plain: 3.5152, geo2add: 3.6346 | gap_geo2add_minus_geo2: +0.0737, gap_plain_minus_geo2: -0.0456 | — | [proof-280-summary.json](../results/proof-280-summary.json) |
| 281 | KILLED | 3000 | surprise: 3.5100, plain: 3.5152, random: 3.6237 | gap_plain_minus_surprise: +0.0052, gap_random_minus_surprise: +0.1137 | — | [proof-281-summary.json](../results/proof-281-summary.json) |
| 282 | KILLED | 3000 | twoscale: 3.5198, plain: 3.5126, shuffled: 3.4995 | gap_plain_minus_twoscale: -0.0072, gap_shuffled_minus_twoscale: -0.0203 | — | [proof-282-summary.json](../results/proof-282-summary.json) |
| 283 | KILLED | 3000 | erase: 3.5288, plain: 3.5152, evalerase: 3.5845 | gap_evalerase_minus_erase: +0.0557, gap_plain_minus_erase: -0.0136 | — | [proof-283-summary.json](../results/proof-283-summary.json) |
| 284 | KILLED | 3000 | vectorbeta: 3.4951, plain: 3.5083, shuffledbeta: 3.5258 | gap_plain_minus_vectorbeta: +0.0132, gap_shuffledbeta_minus_vectorbeta: +0.0307 | — | [proof-284-summary.json](../results/proof-284-summary.json) |
| 286 | KILLED | 3000 | slot: 3.5405, plain: 3.5152, randslot: 3.5884 | gap_plain_minus_slot: -0.0253, gap_randslot_minus_slot: +0.0479 | — | [proof-286-summary.json](../results/proof-286-summary.json) |
| 287 | KILLED | 3000 | phase: 3.4835, plain: 3.5152, frozen: 3.5159 | gap_frozen_minus_phase: +0.0324, gap_plain_minus_phase: +0.0317 | — | [proof-287-summary.json](../results/proof-287-summary.json) |
| 290 | KILLED | 3000 | kalman: 3.5134, plain: 3.5152, shuffled: 3.5169 | gap_plain_minus_kalman: +0.0018, gap_shuffled_minus_kalman: +0.0034 | — | [proof-290-summary.json](../results/proof-290-summary.json) |
| 291 | KILLED | 3000 | vsa: 3.5234, plain: 3.5083, identity: 3.5461 | gap_identity_minus_vsa: +0.0227, gap_plain_minus_vsa: -0.0152 | — | [proof-291-summary.json](../results/proof-291-summary.json) |
| 292 | KILLED | 3000 | bcbias: 3.4993, plain: 3.5083, frozenbias: 3.4971 | gap_frozenbias_minus_bcbias: -0.0022, gap_plain_minus_bcbias: +0.0090 | — | [proof-292-summary.json](../results/proof-292-summary.json) |
| 293 | KILLED | 3000 | ring16: 4.9106, plain: 3.5083, identityring: 5.0865 | gap_identityring_minus_ring16: +0.1759, gap_plain_minus_ring16: -1.4023 | — | [proof-293-summary.json](../results/proof-293-summary.json) |
| 294 | KILLED | 3000 | gdn2: 3.7698, plain: 3.5083, identitygate: 3.7839 | gap_identitygate_minus_gdn2: +0.0141, gap_plain_minus_gdn2: -0.2615 | — | [proof-294-summary.json](../results/proof-294-summary.json) |
| 295 | KILLED | 3000 | eraseaddr: 3.7819, plain: 3.5083, identityaddr: 3.7828 | gap_identityaddr_minus_eraseaddr: +0.0009, gap_plain_minus_eraseaddr: -0.2736 | — | [proof-295-summary.json](../results/proof-295-summary.json) |
| 296 | KILLED | 3000 | spectral: 3.7686, plain: 3.5083, normmatch: 3.7702 | gap_normmatch_minus_spectral: +0.0015, gap_plain_minus_spectral: -0.2604 | — | [proof-296-summary.json](../results/proof-296-summary.json) |
| 297 | KILLED | 3000 | twohop: 3.7880, plain: 3.5083, shuffledhop: 3.7786 | gap_plain_minus_twohop: -0.2797, gap_shuffledhop_minus_twohop: -0.0094 | — | [proof-297-summary.json](../results/proof-297-summary.json) |
| 298 | KILLED | 3000 | recallaux: 3.8123, plain: 3.5083, shuffledrecall: 3.8787 | gap_plain_minus_recallaux: -0.3040, gap_shuffledrecall_minus_recallaux: +0.0664 | — | [proof-298-summary.json](../results/proof-298-summary.json) |
| 299 | KILLED | 3000 | thoughtwrite: 3.7774, plain: 3.5083, shuffledthought: 3.7863 | gap_plain_minus_thoughtwrite: -0.2692, gap_shuffledthought_minus_thoughtwrite: +0.0088 | — | [proof-299-summary.json](../results/proof-299-summary.json) |
| 300 | KILLED | 3000 | scratchpad: 3.9653, plain: 3.5083, shuffledslot: 3.8325 | gap_plain_minus_scratchpad: -0.4570, gap_shuffledslot_minus_scratchpad: -0.1328 | — | [proof-300-summary.json](../results/proof-300-summary.json) |
| 301 | KILLED | 3000 | deliberate: 3.7820, plain: 3.5083, shuffledthought: 3.7788 | gap_plain_minus_deliberate: -0.2737, gap_shuffledthought_minus_deliberate: -0.0031 | — | [proof-301-summary.json](../results/proof-301-summary.json) |
| 302 | KILLED | 3000 | streamcarry: 3.8979, plain: 3.5083, shuffledcarry: 3.8969 | gap_plain_minus_streamcarry: -0.3896, gap_shuffledcarry_minus_streamcarry: -0.0010 | — | [proof-302-summary.json](../results/proof-302-summary.json) |
| 303 | KILLED | 3000 | predcode: 3.7750, plain: 3.5083, shuffledpred: 3.7978 | gap_plain_minus_predcode: -0.2667, gap_shuffledpred_minus_predcode: +0.0228 | — | [proof-303-summary.json](../results/proof-303-summary.json) |
| 304 | KILLED | 3000 | vqwrite: 4.5361, plain: 3.5083, frozencode: 7.6485 | gap_frozencode_minus_vqwrite: +3.1124, gap_plain_minus_vqwrite: -1.0278 | — | [proof-304-summary.json](../results/proof-304-summary.json) |
| 305 | KILLED | 3000 | noveltyread: 3.7894, plain: 3.5083, shufflednovelty: 3.7938 | gap_plain_minus_noveltyread: -0.2811, gap_shufflednovelty_minus_noveltyread: +0.0045 | — | [proof-305-summary.json](../results/proof-305-summary.json) |
| 306 | KILLED | 3000 | selfkey: 3.8097, plain: 3.4996, shuffledvalue: 3.8849 | gap_plain_minus_selfkey: -0.3101, gap_shuffledvalue_minus_selfkey: +0.0752 | — | [proof-306-summary.json](../results/proof-306-summary.json) |
| 308 | KILLED | 3000 | plain: 3.5083, betarange: 3.5111, vectorbeta: 3.4974, dp2: 3.4879 | gap_betarange_minus_dp2: +0.0233, gap_plain_minus_dp2: +0.0204, gap_vectorbeta_minus_dp2: +0.0095 | — | [proof-308-summary.json](../results/proof-308-summary.json) |
| 309 | KILLED | 3000 | plain: 3.5083, diag: 3.5523, full: 3.5354 | gap_diag_minus_full: +0.0169, gap_plain_minus_full: -0.0271 | — | [proof-309-summary.json](../results/proof-309-summary.json) |
| 310 | KILLED | — | — | — | — | [proof-310-summary.json](../results/proof-310-summary.json) |
| 311 | KILLED | 3000 | plain: 3.5083, hybrid64: 3.5072, swa64: 3.5551, hybrid32: 3.5283 | gap_plain_minus_hybrid32: -0.0200, gap_plain_minus_hybrid64: +0.0011, gap_swa64_minus_hybrid64: +0.0479 | — | [proof-311-summary.json](../results/proof-311-summary.json) |
| 312 | KILLED | 3000 | plain: 3.5083, mlp3: 3.5665, linmlp3: 3.9109, mlp6narrow: 3.4594 | gap_linmlp3_minus_mlp3: +0.3444, gap_plain_minus_mlp3: -0.0582, gap_plain_minus_mlp6narrow: +0.0489 | — | [proof-312-summary.json](../results/proof-312-summary.json) |
| 313 | KILLED | 3000 | plain: 3.5083, hier4: 3.7297, hier4shuf: 3.7753, hier2: 3.6659 | gap_hier4shuf_minus_hier4: +0.0456, gap_plain_minus_hier2: -0.1576, gap_plain_minus_hier4: -0.2214 | — | [proof-313-summary.json](../results/proof-313-summary.json) |
| 314 | PASS | 3000 | plain: 3.5083, ternwide: 3.3976, fpwide: 3.3142, ternplain: 3.6946 | gap_fpwide_minus_ternwide: -0.0834, gap_plain_minus_ternplain: -0.1863, gap_plain_minus_ternwide: +0.1107 | — | [proof-314-summary.json](../results/proof-314-summary.json) |
| 315 | KILLED | 3000 | plain: 3.5083, trans1: 3.5719, lag8: 3.9568, halftrans: 3.4677 | gap_lag8_minus_trans1: +0.3849, gap_plain_minus_halftrans: +0.0406, gap_plain_minus_trans1: -0.0636 | — | [proof-315-summary.json](../results/proof-315-summary.json) |
| 316 | KILLED | 3000 | plain: 3.5083, sparse8: 3.5622, randmask8: 3.5315, sparse16: 3.5209 | gap_plain_minus_sparse16: -0.0127, gap_plain_minus_sparse8: -0.0539, gap_randmask8_minus_sparse8: -0.0307 | — | [proof-316-summary.json](../results/proof-316-summary.json) |
| 317 | KILLED | 3000 | plain: 3.5083, swiglu6: 3.4372, gelu6: 3.4525, bilinear6: 3.4366 | gap_gelu6_minus_bilinear6: +0.0159, gap_gelu6_minus_swiglu6: +0.0154, gap_plain_minus_bilinear6: +0.0717, gap_plain_minus_gelu6: +0.0557, gap_plain_minus_swiglu6: +0.0711 | — | [proof-317-summary.json](../results/proof-317-summary.json) |
| 318 | KILLED | 3000 | plain: 3.5117, ternbase: 3.3806, ternwsd: 3.3667, ternlal: 3.3934 | gap_plain_minus_ternlal: +0.1183, gap_ternbase_minus_ternlal: -0.0128, gap_ternwsd_minus_ternlal: -0.0267 | — | [proof-318-summary.json](../results/proof-318-summary.json) |
| 319 | KILLED | 3000 | plain: 3.5521, wd01wsd: 3.5396, wd10cos: 3.5600, stack: 3.5540 | gap_best_single_minus_stack_tail: -0.0205, gap_plain_minus_stack_tail: -0.0278 | — | [proof-319-summary.json](../results/proof-319-summary.json) |
| 320 | PASS | 8000 | plain: 3.4058, ternwide: 3.2517 | gap_plain_minus_ternwide_tail64: +0.1308, gap_raw64_secondary: +0.1541 | — | [proof-320-summary.json](../results/proof-320-summary.json) |
| eff-runtime | ieee-compile: adopt=False; tf32: adopt=False; tf32-compile: adopt=False | — | — | — | — | [proof-eff-runtime-summary.json](../results/proof-eff-runtime-summary.json) |
| fla-rebaseline | REBASELINE_RECORDED | 3000 | plain_fla: 3.5083, additive_old: 3.5531 | — | — | [proof-fla-rebaseline-summary.json](../results/proof-fla-rebaseline-summary.json) |
| scale263fix | CONTINUE | 8000 | A_wd001: 3.2492, B_wd01: 3.2198 | margin_A_vs_hnet: +0.0617, margin_B_minus_A_val: +0.0294, margin_B_vs_hnet: +0.0911 | — | [proof-scale263fix-summary.json](../results/proof-scale263fix-summary.json) |

## Candidate specs

| Candidate | Spec | Title |
|---|---|---|
| 01 | [01-surprise-delta.md](../candidates/01-surprise-delta.md) | Candidate 01 — Surprise-Gated Delta Memory |
| 02 | [02-ttt-fastweight.md](../candidates/02-ttt-fastweight.md) | Candidate 02 — Two-Timescale Fast-Weight Memory (TTT consolidation) |
| 03 | [03-skip-lm.md](../candidates/03-skip-lm.md) | Candidate 03 — Surprise-Skip Adaptive Compute |
| 04 | [04-sorted-key-memory.md](../candidates/04-sorted-key-memory.md) | Candidate 04 — Sorted-Key Memory (SKM) |
| 05 | [05-stack-counter.md](../candidates/05-stack-counter.md) | Candidate 05 — Stack + Counter Machine (SCM) |
| 06 | [06-ttt-hybrid.md](../candidates/06-ttt-hybrid.md) | Candidate 06 — TTT + Attention Hybrid (2-layer) |
| 07 | [07-ttt-hybrid4.md](../candidates/07-ttt-hybrid4.md) | Candidate 07 — TTT 3:1 Hybrid (4-layer) |
| 08 | [08-ttt-delta-hybrid.md](../candidates/08-ttt-delta-hybrid.md) | Candidate 08 — TTT + DeltaNet + Attention Hybrid |
| 09 | [09-bounded-surprise.md](../candidates/09-bounded-surprise.md) | Candidate 09 — Bounded Surprise Gating |
| 12 | [12-recurrent-looped-transformer.md](../candidates/12-recurrent-looped-transformer.md) | Candidate 12 — Recurrent Looped Transformer (cross-token feedback) |
| 13 | [13-tiny-recursive-model.md](../candidates/13-tiny-recursive-model.md) | Candidate 13 — Tiny Recursive Model (single-net latent recursion) |
| 14 | [14-atlas-omega-rule.md](../candidates/14-atlas-omega-rule.md) | Candidate 14 — ATLAS / Omega-rule test-time memorisation |
| 15 | [15-differentiable-neural-computer.md](../candidates/15-differentiable-neural-computer.md) | Candidate 15 — Differentiable Neural Computer (external memory matrix) |
| 16 | [16-product-key-memory-layers.md](../candidates/16-product-key-memory-layers.md) | Candidate 16 — Product-key memory layers (sparse trainable lookup) |
| 17 | [17-native-sparse-attention.md](../candidates/17-native-sparse-attention.md) | Candidate 17 — Native Sparse Attention (hierarchical compress + select + local) |
| 18 | [18-trm-ttt.md](../candidates/18-trm-ttt.md) | Candidate 18 — TRM + TTT Stack |
| 19 | [19-trm-attn.md](../candidates/19-trm-attn.md) | Candidate 19 — TRM + Attention Stack |
| 20 | [20-cram-energy-descent.md](../candidates/20-cram-energy-descent.md) | Candidate 20 — CRAM Energy Descent (Hopfield-style, parity test) |
| 21 | [21-ttt-trm-attn.md](../candidates/21-ttt-trm-attn.md) | Candidate 21 — TTT + TRM + Attention (three-pole stack) |
| 22 | [22-armt.md](../candidates/22-armt.md) | Candidate 22 — ARMT (Associative Recurrent Memory Transformer) |
| 23 | [23-memreasoner.md](../candidates/23-memreasoner.md) | Candidate 23 — MemReasoner (temporal memory + iterative read) |
| 24 | [24-hrm.md](../candidates/24-hrm.md) | Candidate 24 — HRM (Hierarchical Reasoning Model) |
| 25 | [25-atlas-v2.md](../candidates/25-atlas-v2.md) | Candidate 25 — ATLAS v2 (Omega rule + polynomial feature maps + Muon-lite) |
| 26 | [26-gated-deltanet-2.md](../candidates/26-gated-deltanet-2.md) | Candidate 26 — Gated DeltaNet-2 (decoupled erase and write) |
| 27 | [27-log-linear-gdn.md](../candidates/27-log-linear-gdn.md) | Candidate 27 — Log-Linear Gated DeltaNet (Fenwick-tree multi-scale state) |
| 28 | [28-mixture-of-recursions.md](../candidates/28-mixture-of-recursions.md) | Candidate 28 — Mixture-of-Recursions (adaptive recursion depth per token) |
| 29 | [29-sleep-consolidation.md](../candidates/29-sleep-consolidation.md) | Candidate 29 — Sleep consolidation (Nested Learning / Hope-lite replay) |
| 30 | [30-library-of-layers.md](../candidates/30-library-of-layers.md) | Candidate 30 — Library of Layers (adaptively ordering layers at runtime) |
| 44 | [44-composition-fix.md](../candidates/44-composition-fix.md) | Candidate 44 — Stack + Register Composition with PCGrad (the 41 fix) |
| 45 | [45-knn-memory.md](../candidates/45-knn-memory.md) | Candidate 45 — In-Context kNN Memory (exact nearest-neighbour vote, no softmax dilution) |
| 46 | [46-relational-memory-core.md](../candidates/46-relational-memory-core.md) | Candidate 46 — Relational Memory Core (slots that talk to each other) |
| 49 | [49-separate-trunk-composition.md](../candidates/49-separate-trunk-composition.md) | Candidate 49 — Separate-Trunk Composition (Stack + Register, No Shared Trunk) |
| 50 | [50-cagrad-composition-fix.md](../candidates/50-cagrad-composition-fix.md) | Candidate 50 — CAGrad Composition Fix (41's Model with Conflict-Averse Gradient Descent) |
| 51 | [51-slot-diversity-rmc.md](../candidates/51-slot-diversity-rmc.md) | Candidate 51 — Slot-Diversity RMC (Relational Memory Core with an Explicit Slot-Diversity Penalty) |
| 54 | [54-orthogonal-key-projection.md](../candidates/54-orthogonal-key-projection.md) | Candidate 54 — Orthogonal Key Projection |
| 55 | [55-act-trm.md](../candidates/55-act-trm.md) | Candidate 55 — Adaptive Computation Time in TRM |
| 56 | [56-train-at-load-wider-keys.md](../candidates/56-train-at-load-wider-keys.md) | Candidate 56 — Train at Load, Wider Keys + the 128-Pair Probe |
| 58 | [58-two-hop-value-refined-read.md](../candidates/58-two-hop-value-refined-read.md) | Candidate 58 — Two-Hop Value-Refined Read |
| 59 | [59-progressive-columns-composition.md](../candidates/59-progressive-columns-composition.md) | Candidate 59 — Progressive Columns: 52-Read + Stack + Counter |
| 63 | [63-sequential-columns-freezing.md](../candidates/63-sequential-columns-freezing.md) | Candidate 63 — Sequential Columns with Freezing: 59's Named Follow-Up |
| 64 | [64-topk-value-refinement-read.md](../candidates/64-topk-value-refinement-read.md) | Candidate 64 — Top-k Value-Refinement Read: Fix the Conversion, Not the Ranking |
| 66 | [66-stack-port-vocab-matched-head.md](../candidates/66-stack-port-vocab-matched-head.md) | Candidate 66 — 36's Stack, Ported Faithfully (vocab-matched rcopy head + random-restart seed clause) |
| 67 | [67-residual-value-refinement-read.md](../candidates/67-residual-value-refinement-read.md) | Candidate 67 — Residual Value-Refinement Read (64 + the hop-1 stem kept, zero-init) |
| 68 | [68-teacher-forced-stack-entropy-floor.md](../candidates/68-teacher-forced-stack-entropy-floor.md) | Candidate 68 — Teacher-Forced Stack with Entropy Floor |
| 69 | [69-surprise-gated-latent-reset-trm.md](../candidates/69-surprise-gated-latent-reset-trm.md) | Candidate 69 — Surprise-Gated Latent Reset TRM (TRM-SGR) |
| 70 | [70-drift-triggered-resupervision-stack.md](../candidates/70-drift-triggered-resupervision-stack.md) | Candidate 70 — Drift-Triggered Re-Supervision Stack (68 + closed-loop re-teaching) |
| 71 | [71-answer-disagreement-reset-trm.md](../candidates/71-answer-disagreement-reset-trm.md) | Candidate 71 — Answer-Disagreement-Gated Latent Reset TRM (TRM-ADR) |
| 72 | [72-anti-diagonal-reversal-attention.md](../candidates/72-anti-diagonal-reversal-attention.md) | Candidate 72 — Anti-Diagonal Reversal Attention (task-loss-only reversal, no stack, no supervision) |
| 73 | [73-rule-gated-answer-transform-trm.md](../candidates/73-rule-gated-answer-transform-trm.md) | Candidate 73 — Rule-Gated Answer Transform TRM (TRM-RGT: factor the rule out of the state, gate the answer) |
| 74 | [74-whitened-store-conditioned-read.md](../candidates/74-whitened-store-conditioned-read.md) | Candidate 74 — Whitened Store-Conditioned Read (Mahalanobis scoring in the store's own geometry) |
| 75 | [75-hard-top1-read.md](../candidates/75-hard-top1-read.md) | Candidate 75 — Hard Top-1 Read (straight-through argmax selection on 52's load-trained read) |
| 76 | [76-swa-ema-stack-gate.md](../candidates/76-swa-ema-stack-gate.md) | Candidate 76 — SWA / EMA Stack Gate (weight averaging over the training trajectory, evaluated on the seed-0 gate) |
| 77 | [77-transductive-store-adaptation.md](../candidates/77-transductive-store-adaptation.md) | Candidate 77 — Transductive Store Adaptation (test-time gradient steps on the row's own store pairs before answering) |
| 78 | [78-anchor-shared-ttt-state.md](../candidates/78-anchor-shared-ttt-state.md) | Candidate 78 — Anchor Shared TTT State (one fast-weight matrix written once, read by every layer through learned read maps) |
| 79 | [79-hard-stack-execution.md](../candidates/79-hard-stack-execution.md) | Candidate 79 — Hard Stack Execution (argmax push/pop/no-op, neural controller + exact executor) |
| 80 | [80-dagger-free-running-supervision.md](../candidates/80-dagger-free-running-supervision.md) | Candidate 80 — DAgger Free-Running Supervision (dataset aggregation on the controller's own induced states) |
| 81 | [81-constant-small-anchor.md](../candidates/81-constant-small-anchor.md) | Candidate 81 — Constant Small Anchor (aux action loss weight fixed at 0.1, never annealed) |
| 82 | [82-wise-ft-checkpoint-interpolation.md](../candidates/82-wise-ft-checkpoint-interpolation.md) | Candidate 82 — WiSE-FT Checkpoint Interpolation (evaluate single points on the segment between the good mid-training checkpoint and the drifted final) |
| 83 | [83-professor-forcing-stack.md](../candidates/83-professor-forcing-stack.md) | Candidate 83 — Professor Forcing Stack Gate (adversarial dynamics matching between teacher-forced and free-running hidden states) |
| 84 | [84-graph-random-walk-memory.md](../candidates/84-graph-random-walk-memory.md) | Candidate 84 — Graph + Random-Walk Memory (the past as a graph, retrieval as a walk) |
| 85 | [85-stack-ttt-hybrid.md](../candidates/85-stack-ttt-hybrid.md) | Candidate 85 — 81 + TTT Hybrid (discrete stack + fast-weight LM, aimed at the WT2 gap) |
| 86 | [86-param-matched-81-rematch.md](../candidates/86-param-matched-81-rematch.md) | Candidate 86 — Param-Matched 81 Rematch (81 vs transformer at equal params on WikiText-2) |
| 87 | [87-balanced-stack.md](../candidates/87-balanced-stack.md) | Candidate 87 — Balanced Stack (depth budget + push cost, teach the stack to pop on text) |
| 88 | [88-85-scale.md](../candidates/88-85-scale.md) | Candidate 88 — 85 at Scale (harder data OR bigger model — OPEN QUESTION, needs Thomas) |
| 89 | [89-85-second-seed.md](../candidates/89-85-second-seed.md) | Candidate 89 — 85 Second Seed (joint seed 0 + WT2 seed 1) |
| 90 | [90-param-matched-85.md](../candidates/90-param-matched-85.md) | Candidate 90 — Param-Matched 85 (hybrid vs transformer at equal params on WikiText-2) |
| 91 | [91-wt103-pipeline-transformer-baseline.md](../candidates/91-wt103-pipeline-transformer-baseline.md) | Candidate 91 — WT-103 Pipeline + Transformer Baseline |
| 92 | [92-trm-ttt-wt103-baseline.md](../candidates/92-trm-ttt-wt103-baseline.md) | Candidate 92 — TRM+TTT WT-103 Baseline |
| 93 | [93-85-wt103.md](../candidates/93-85-wt103.md) | Candidate 93 — 85 on WikiText-103 |
| 94 | [94-85-d1536-wt2.md](../candidates/94-85-d1536-wt2.md) | Candidate 94 — 85 at d=1536 on WikiText-2 (the max scale-up) |
| 95 | [95-joint-guard-d512.md](../candidates/95-joint-guard-d512.md) | Candidate 95 — joint guard at d=512 (the scale guard) |
| 96 | [96-85-d1536-wt103.md](../candidates/96-85-d1536-wt103.md) | Candidate 96 — 85 at d=1536 on WikiText-103 (gated) |
| 97 | [97-85-d1536-wt2-long.md](../candidates/97-85-d1536-wt2-long.md) | Candidate 97 — 85 at d=1536 on WikiText-2, LONG run (12,000 steps) |
| 98 | [98-origin-anchored-fastweight.md](../candidates/98-origin-anchored-fastweight.md) | Candidate 98 — Origin-Anchored Fast Weight (a second TTT state that remembers the start of the sequence) |
| 99 | [99-mechanism-width-scaling.md](../candidates/99-mechanism-width-scaling.md) | Candidate 99 — Mechanism-Width Scaling (TTT fast weight, stack controller and push dim scale with d) |
| 100 | [100-muon-recipe-99m.md](../candidates/100-muon-recipe-99m.md) | Candidate 100 — Muon + Width-Scaled LR at 99M (the recipe hypothesis for the scale failure) |
| 101 | [101-lattice-streams.md](../candidates/101-lattice-streams.md) | Candidate 101 — Lattice Streams (persistent per-layer horizontal latent state, a new scaling axis) |
| 102 | [102-hard-token-microfitting.md](../candidates/102-hard-token-microfitting.md) | Candidate 102 — Hard-Token Microfitting (eval-only test-time adaptation on the LM leg, on the tokens the model gets wrong) |
| 103 | [103-hnet-dynamic-chunking.md](../candidates/103-hnet-dynamic-chunking.md) | Candidate 103 — H-Net dynamic chunking (single-stage, comp101 as main network) |
| 104 | [104-mixture-of-depths.md](../candidates/104-mixture-of-depths.md) | Candidate 104 — Mixture-of-Depths (MoD) char-LM |
| 105 | [105-trm-iterative-refinement.md](../candidates/105-trm-iterative-refinement.md) | Candidate 105 — Tiny Recursive Model (TRM) char-LM: iterative latent refinement |
| 106 | [106-diffusion-charlm.md](../candidates/106-diffusion-charlm.md) | Candidate 106 — Diffusion char-LM: iterative denoising (parallel, revisable generation) |
| 107 | [107-uttt-dense-shared-memory.md](../candidates/107-uttt-dense-shared-memory.md) | Candidate 107 — uTTT-Dense: one fast-weight memory shared across all layers |
| 108 | [108-select-ttt-surprise-writes.md](../candidates/108-select-ttt-surprise-writes.md) | Candidate 108 — Select-TTT: surprise-weighted fast-weight writes |
| 109 | [109-deltaproduct-multi-step.md](../candidates/109-deltaproduct-multi-step.md) | Candidate 109 — DeltaProduct: multiple GD steps per token |
| 110 | [110-integral-deltanet-read-slow-state.md](../candidates/110-integral-deltanet-read-slow-state.md) | Candidate 110 — Integral DeltaNet: read the slow (integral) state |
| 111 | [111-swgdn-sliding-window-qkv.md](../candidates/111-swgdn-sliding-window-qkv.md) | Candidate 111 — SWGDN: sliding-window attention over q/k/v before the delta-rule updates |
| 112 | [112-muir-matched-filter-readout.md](../candidates/112-muir-matched-filter-readout.md) | Candidate 112 — Muir: matched-filter readout of the fast weight |
| 113 | [113-kra-ridge-solve-update.md](../candidates/113-kra-ridge-solve-update.md) | Candidate 113 — KRA: proximal ridge solve as the fast-weight update |
| 114 | [114-origin-anchored-fastweight-seq256.md](../candidates/114-origin-anchored-fastweight-seq256.md) | Candidate 114 — Origin-Anchored Fast Weight at seq 256 (Bilateral Log-Linear Attention transfer) |
| 115 | [115-e2ttt-momentum-tokenwise.md](../candidates/115-e2ttt-momentum-tokenwise.md) | Candidate 115 — E2-TTT momentum token-wise chunk update |
| 116 | [116-recall-elicited-lm-training.md](../candidates/116-recall-elicited-lm-training.md) | Candidate 116 — Recall-elicited LM training (objective, not a mechanism) |
| 117 | [117-aux-loss-hop1-read.md](../candidates/117-aux-loss-hop1-read.md) | Candidate 117 — Aux-Loss Hop-1 Read (64 + auxiliary CE on the hop-1 read) |
| 118 | [118-residual-aux-loss-hop1-read.md](../candidates/118-residual-aux-loss-hop1-read.md) | Candidate 118 — Residual + Aux-Loss Hop-1 Read (67 + 117) |
| 119 | [119-mira-resonant-pole-iir.md](../candidates/119-mira-resonant-pole-iir.md) | Candidate 119 — Resonant-Pole Complex IIR (MIRA-style lattice-ladder) |
| 120 | [120-fsq-discrete-state.md](../candidates/120-fsq-discrete-state.md) | Candidate 120 — FSQ Discrete-State Bottleneck on the Lattice State |
| 121 | [121-chunk-learned-retrieval.md](../candidates/121-chunk-learned-retrieval.md) | Candidate 121 — Chunk-Level Learned Dense Retrieval (in-model RETRO-style) |
| 122 | [122-wave-cellular-automaton-memory.md](../candidates/122-wave-cellular-automaton-memory.md) | Candidate 122 — Wave / Cellular-Automaton Memory (WCA) |
| 123 | [123-kan-spline-feedforward.md](../candidates/123-kan-spline-feedforward.md) | Candidate 123 — KAN Feedforward (Kolmogorov–Arnold spline MLP) |
| 124 | [124-coconut-latent-thought.md](../candidates/124-coconut-latent-thought.md) | Candidate 124 — Coconut Continuous Latent Thought (per-token latent recurrence) |
| 125 | [125-hyper-connections.md](../candidates/125-hyper-connections.md) | Candidate 125 — Dynamic Hyper-Connections (learned residual routing) |
| 126 | [126-blt-entropy-chunker.md](../candidates/126-blt-entropy-chunker.md) | Candidate 126 — BLT Entropy Patching as the H-Net Chunker |
| 127 | [127-filler-pause-tokens.md](../candidates/127-filler-pause-tokens.md) | Candidate 127 — Filler / Pause Tokens (dot-by-dot hidden computation) |
| 128 | [128-weights-as-code-distilled.md](../candidates/128-weights-as-code-distilled.md) | Candidate 128 — frozen n-gram tables + Engram feedback (wtable-distilled) |
| 129 | [129-bottleneck-filler-tokens.md](../candidates/129-bottleneck-filler-tokens.md) | Candidate 129 — Bottleneck-Mask Filler Tokens (fillers made load-bearing) |
| 130 | [130-multiscale-hnet.md](../candidates/130-multiscale-hnet.md) | Candidate 130 — Multi-Scale H-Net (parallel fixed-patch chunkers at two resolutions) |
| 131 | [131-hyena-long-convolution.md](../candidates/131-hyena-long-convolution.md) | Candidate 131 — Hyena-Style Long-Convolution Mixer (data-controlled long convolution, no attention, no recurrence, no fast weights) |
| 132 | [132-two-level-fastweight.md](../candidates/132-two-level-fastweight.md) | Candidate 132 — Two-Level Fast-Weight Memory (token-level TTT state + chunk-level consolidated state) |
| 133 | [133-dynamic-copy-channel.md](../candidates/133-dynamic-copy-channel.md) | Candidate 133 — Dynamic Cache / Repetition Copy Channel (comp101 + a soft copy readout) |
| 134 | [134-multi-horizon-aux-prediction.md](../candidates/134-multi-horizon-aux-prediction.md) | Candidate 134 — Multi-Horizon Auxiliary Prediction (multi-token prediction loss on comp101) |
| 135 | [135-hnet-lattice-readout.md](../candidates/135-hnet-lattice-readout.md) | Candidate 135 — H-Net Trunk + Lattice Readout (composition of the run's best trunk and best readout) |
| 136 | [136-focal-hard-token-loss.md](../candidates/136-focal-hard-token-loss.md) | Candidate 136 — Focal Hard-Token Loss Reweighting (focal loss on comp101) |
| 137 | [137-adaptive-compute-time.md](../candidates/137-adaptive-compute-time.md) | Candidate 137 — Adaptive Compute Time per Token (ACT on the TTT state) |
| 138 | [138-mixture-of-experts-feedforward.md](../candidates/138-mixture-of-experts-feedforward.md) | Candidate 138 — Mixture-of-Experts Feedforward (expert-choice routing) |
| 139 | [139-learned-state-reset.md](../candidates/139-learned-state-reset.md) | Candidate 139 — Learned State Reset (a flush gate on the single TTT state) |
| 140 | [140-bigram-conditioned-embeddings.md](../candidates/140-bigram-conditioned-embeddings.md) | Candidate 140 — Bigram-Conditioned Character Embeddings |
| 141 | [141-hybrid-mamba3-swa.md](../candidates/141-hybrid-mamba3-swa.md) | Candidate 141 — Hybrid Selective SSM (Mamba-3) + Sliding-Window Attention |
| 142 | [142-differential-attention-coupled-qk.md](../candidates/142-differential-attention-coupled-qk.md) | Candidate 142 — Differential Attention + Coupled Query-Key Dynamics |
| 143 | [143-xlstm-mlstm.md](../candidates/143-xlstm-mlstm.md) | Candidate 143 — xLSTM mLSTM Matrix Memory |
| 144 | [144-looped-transformer-shared-memory.md](../candidates/144-looped-transformer-shared-memory.md) | Candidate 144 — Looped Transformer with Shared Memory (lpt) |
| 145 | [145-hgrn2-hierarchical-forget.md](../candidates/145-hgrn2-hierarchical-forget.md) | Candidate 145 — HGRN2: gated linear RNN with state expansion + hierarchical forget bounds (hgrn2) |
| 146 | [146-hyper-connections.md](../candidates/146-hyper-connections.md) | Candidate 146 — Hyper-connections: n parallel residual streams (hyperconn) |
| 147 | [147-muon-optimizer.md](../candidates/147-muon-optimizer.md) | Candidate 147 — Muon optimiser on the comp101 baseline (muon) |
| 148 | [148-lact-chunkwise-ttt.md](../candidates/148-lact-chunkwise-ttt.md) | Candidate 148 — LaCT chunkwise test-time training: a SwiGLU fast-weight memory updated once per chunk with a Muon step (lact) |
| 149 | [149-gated-deltanet-hnet-global.md](../candidates/149-gated-deltanet-hnet-global.md) | Candidate 149 — Gated DeltaNet / Kimi Delta Attention as H-Net's global-stage mixer, 3:1 with full attention (gdn-hnet-global) |
| 150 | [150-hgrn2-hnet-encoder-decoder-flat.md](../candidates/150-hgrn2-hnet-encoder-decoder-flat.md) | Candidate 150 — HGRN2 as H-Net's encoder/decoder mixer, FLAT (hgrn2-hnet-encdec-flat) |
| 151 | [151-hnet-router-bigram-compression-sweep.md](../candidates/151-hnet-router-bigram-compression-sweep.md) | Candidate 151 — H-Net router: bigram features + compression-ratio sweep (hnet-router-bigram-compression-sweep) |
| 152 | [152-mhc-sinkhorn-hyperconn.md](../candidates/152-mhc-sinkhorn-hyperconn.md) | Candidate 152 — Manifold-constrained hyper-connections (mHC), Sinkhorn-projected (mhc-sinkhorn-hyperconn) |
| 153 | [153-mesa-scaffold-mlstm.md](../candidates/153-mesa-scaffold-mlstm.md) | Candidate 153 — Orthogonalized / Mesa read as a removable training scaffold for mLSTM matrix memory (mesa-scaffold-mlstm) |
| 154 | [154-scoped-muon-hnet-global.md](../candidates/154-scoped-muon-hnet-global.md) | Candidate 154 — Muon, scoped: Muon only for H-Net's global stage + router, AdamW elsewhere (scoped-muon-hnet-global) |
| 155 | [155-recall-eliciting-training-intervention.md](../candidates/155-recall-eliciting-training-intervention.md) | Candidate 155 — Recall-eliciting training intervention: in-context repetition + Thresholded LongCE on the unchanged H-Net (recall-eliciting-training-intervention) |
| 156 | [156-hgrn2-encoder-only-bounds.md](../candidates/156-hgrn2-encoder-only-bounds.md) | Candidate 156 — HGRN2 encoder-only + hierarchical forget bounds: locating 150's bounds gain in the encoder (hgrn2-encoder-only-bounds) |
| 157 | [157-dynamic-hyperconnections.md](../candidates/157-dynamic-hyperconnections.md) | Candidate 157 — Dynamic H̃ hyper-connections: the paper's input-dependent mixing, smoke-gated (dynamic-hyperconnections) |
| 158 | [158-per-head-forget-bounds.md](../candidates/158-per-head-forget-bounds.md) | Candidate 158 — Per-head forget bounds on the HGRN2 encoder: does the rank cost come from sharing one floor per block? (per-head-forget-bounds) |
| 159 | [159-looped-hgrn2-encoder.md](../candidates/159-looped-hgrn2-encoder.md) | Candidate 159 — Looped HGRN2 encoder inside H-Net: does the refinement 144 measured transfer to the encoder where the gain lives? (looped-hgrn2-encoder) |
| 160 | [160-gated-residual.md](../candidates/160-gated-residual.md) | Candidate 160 — Gated residual (ReZero-style zero-init per-block residual gate) on the comp101 trunk (gated-residual) |
| 161 | [161-param-matched-encoder-depth.md](../candidates/161-param-matched-encoder-depth.md) | Candidate 161 — Param-matched encoder depth: 8-block unshared HGRN2 encoder vs 4-block widened encoder on the enc-only+block-bounds baseline (param-matched-depth) |
| 162 | [162-hgrn2-state-expansion-bounds.md](../candidates/162-hgrn2-state-expansion-bounds.md) | Candidate 162 — Doubled HGRN2 state expansion under forget bounds on the enc-only baseline: is the rank tax a capacity limit? (state-expansion-bounds) |
| 163 | [163-decoder-depth-encoder-8block.md](../candidates/163-decoder-depth-encoder-8block.md) | Candidate 163 — Decoder depth on the 8-block encoder: does the seq-256-only lever have a seq-64 twin? (decoder-depth) |
| 164 | [164-encoder-depth-placement-fine-vs-coarse.md](../candidates/164-encoder-depth-placement-fine-vs-coarse.md) | Candidate 164 — Encoder depth placement: fine (encoder1) vs coarse (encoder2) second pass — where does the depth gain live? (encoder-depth-placement) |
| 165 | [165-fine-stage-skip-encoder1-decoder.md](../candidates/165-fine-stage-skip-encoder1-decoder.md) | Candidate 165 — Fine-stage skip: encoder1 output straight to the decoder (fine-stage-skip) |
| 166 | [166-seq256-pretrain-seq64-finetune.md](../candidates/166-seq256-pretrain-seq64-finetune.md) | Candidate 166 — Seq-256 pretrain → seq-64 fine-tune: is the seq-64 gap tokens, not architecture? (seq256-pretrain-seq64-finetune) |
| 167 | [167-vector-mlstm-fine-encoder.md](../candidates/167-vector-mlstm-fine-encoder.md) | Candidate 167 — Vector-state mLSTM as the fine-stage (encoder1) mixer — the one surviving mixer, in the one position where depth pays (vector-mlstm-fine-encoder) |
| 168 | [168-mixed-pass-fine-encoder.md](../candidates/168-mixed-pass-fine-encoder.md) | Candidate 168 — Mixed-pass vector/HGRN2 in the fine encoder — localizing the 167 timescale reversal by pass (mixed-pass-fine-encoder) |
| 169 | [169-168d-mixed-pass-deep-decoder.md](../candidates/169-168d-mixed-pass-deep-decoder.md) | Candidate 169 — 168(d) mixed-pass encoder + 163 deep decoder: do the two located findings stack? (mixed-pass-deep-decoder) |
| 170 | [170-168c-mixed-pass-decloop.md](../candidates/170-168c-mixed-pass-decloop.md) | Candidate 170 — 168(c) mixed-pass encoder + 163 deep decoder: does the decloop repair the seq-256 reversal? (mixed-pass1-decloop) |
| 170 | [170-both-stack-mixed-pass-deep-decoder.md](../candidates/170-both-stack-mixed-pass-deep-decoder.md) | Candidate 170 — both-stack mixed-pass encoder + deep decoder: does the encoder2 second pass restore the seq-64 transfer? (both-stack-mixed-pass-deep-decoder) |
| 171 | [171-168c-mixed-pass-decloop.md](../candidates/171-168c-mixed-pass-decloop.md) | Candidate 171 — 168(c) mixed-pass encoder + 163 deep decoder: does the decloop repair the seq-256 reversal? (mixed-pass1-decloop) |
| 172 | [172-paired-rescreen.md](../candidates/172-paired-rescreen.md) | Rescreen 172-paired — Position-resolved val diagnostic on the 168(c)/(d) reversal, with common-init pairing |
| 172 | [172-position-resolved-val-diagnostic.md](../candidates/172-position-resolved-val-diagnostic.md) | Candidate 172 — Position-resolved val diagnostic on the 168(c)/(d) reversal: is the seq-256 loss positional, or is it sequence length? (position-resolved-diagnostic) |
| 173 | [173-double-length-seq64-gap-growth.md](../candidates/173-double-length-seq64-gap-growth.md) | Candidate 173 — Double-length tokens-matched re-screen: does the seq-64 gap keep growing past 800 steps? (seq64-gap-growth) |
| 175 | [175-code-domain-ordering.md](../candidates/175-code-domain-ordering.md) | Candidate 175 — code-domain ordering screen |
| 176 | [176-late-position-gradient-amplification.md](../candidates/176-late-position-gradient-amplification.md) | Candidate 176 — late-position gradient amplification |
| 177 | [177-scope-exit-state-decay.md](../candidates/177-scope-exit-state-decay.md) | Candidate 177 — scope-exit state decay (code-domain-first) |
| 178 | [178-content-partitioned-state.md](../candidates/178-content-partitioned-state.md) | Candidate 178 — content-partitioned state (code-domain-first) |
| 179 | [179-64stream-pool-alternative.md](../candidates/179-64stream-pool-alternative.md) | Candidate 179 — the 64-stream pool alternative (SUPERSEDED, recorded as fallback) |
| 179 | [179-cross-window-state-carryover.md](../candidates/179-cross-window-state-carryover.md) | Candidate 179 — cross-window state carry-over (code-domain-first) |
| 181 | [181-64stream-pool-carryover.md](../candidates/181-64stream-pool-carryover.md) | Candidate 181 — cross-window state carry-over under the 64-stream pool protocol (code-domain-first) |
| 182 | [182-dilated-conv-trunk.md](../candidates/182-dilated-conv-trunk.md) | Candidate 182 — pure dilated causal-convolution trunk (WaveNet/ByteNet-style) |
| 183 | [183-vq-chunk-bottleneck.md](../candidates/183-vq-chunk-bottleneck.md) | Candidate 183 — vector-quantized chunk bottleneck (VQ-H-Net) |
| 184 | [184-pointer-copy-head.md](../candidates/184-pointer-copy-head.md) | Candidate 184 — pointer-copy head on the H-Net trunk |
| 185 | [185-bidirectional-chunk-encoder.md](../candidates/185-bidirectional-chunk-encoder.md) | Candidate 185 — bidirectional intra-chunk encoder (BICE) on the H-Net trunk |
| 186 | [186-ngpt-normalized-hnet.md](../candidates/186-ngpt-normalized-hnet.md) | Candidate 186 — nGPT-normalized H-Net (nH-Net) |
| 187 | [187-local-retrieval-stacked-config.md](../candidates/187-local-retrieval-stacked-config.md) | Candidate 187 — Content-addressed local retrieval on the stacked config |
| 188 | [188-design-report.md](../candidates/188-design-report.md) | Design batch 188 — design report (Dec 8, 2026) |
| 188 | [188-mixed-corpus-wikitext-code.md](../candidates/188-mixed-corpus-wikitext-code.md) | Candidate 188 — Mixed-corpus training: WikiText + code, evaluated on WikiText |
| 189 | [189-design-report.md](../candidates/189-design-report.md) | Design report — batch 189 (candidates 189 + 190) |
| 189 | [189-mixed-corpus-dose-25.md](../candidates/189-mixed-corpus-dose-25.md) | Candidate 189 — Mixed-corpus dose: 25% code / 75% WikiText, evaluated on WikiText |
| 189 | [189-paired-rescreen.md](../candidates/189-paired-rescreen.md) | Rescreen 189-paired — Paired re-screen of the 25% code dose, with common-init pairing |
| 190 | [190-code-curriculum-wikitext.md](../candidates/190-code-curriculum-wikitext.md) | Candidate 190 — Code as a curriculum phase: code pretrain → WikiText fine-tune, evaluated on WikiText |
| 191 | [191-design-report.md](../candidates/191-design-report.md) | Design 191 — why two candidates, why each survives |
| 191 | [191-short-code-phase-curriculum.md](../candidates/191-short-code-phase-curriculum.md) | Candidate 191 — Shorter code phase: 25% code / 75% WikiText, sequential curriculum |
| 192 | [192-rework-verified-self-rewrite.md](../candidates/192-rework-verified-self-rewrite.md) | Candidate 192 (rework) — Verified self-rewrite on code, inserted into the 190 curriculum |
| 192 | [192-verified-self-rewrite-code-curriculum.md](../candidates/192-verified-self-rewrite-code-curriculum.md) | Candidate 192 — Verified self-rewrite on code, inserted into the 190 curriculum |
| 193 | [193-design-report.md](../candidates/193-design-report.md) | Design report — batch 193 (candidates 193 + 194) |
| 193 | [193-edit-based-self-rewrite.md](../candidates/193-edit-based-self-rewrite.md) | Candidate 193 — Edit-based self-rewrite: one good line at a time, inside real code |
| 194 | [194-length-curriculum-wikitext.md](../candidates/194-length-curriculum-wikitext.md) | Candidate 194 — Length curriculum within WikiText: short→long vs long→short vs flat |
| 195 | [195-two-phase-schedule-one-length.md](../candidates/195-two-phase-schedule-one-length.md) | Candidate 195 — Two-phase schedule at one length: schedule alone vs the 194 gain |
| 196 | [196-single-cosine-length-curriculum.md](../candidates/196-single-cosine-length-curriculum.md) | Candidate 196 — Single 500-step cosine across the length change: order alone |
| 197 | [197-code-phase-length-order-stack.md](../candidates/197-code-phase-length-order-stack.md) | Candidate 197 — Stacked curricula: code phase at the winning length order's first length |
| 198 | [198-length-split-75-25.md](../candidates/198-length-split-75-25.md) | Candidate 198 — Length split 75/25: dose on the length axis |
| 199 | [199-local-conv-branch-169c.md](../candidates/199-local-conv-branch-169c.md) | Candidate 199 — Local-conv parallel branch on 169(c): an RF29 detail path beside the chunked encoder |
| 200 | [200-iterative-energy-retrieval.md](../candidates/200-iterative-energy-retrieval.md) | Candidate 200 — Iterative Energy Retrieval (IER): the read is a fixed-point clean-up, not one dot product |
| 201 | [201-length-order-proof-scale.md](../candidates/201-length-order-proof-scale.md) | Candidate 201 — Length-order proof scale: short→long vs long→short vs flat at d=128/1500 |
| 202 | [202-163c-proof-anchor-lr.md](../candidates/202-163c-proof-anchor-lr.md) | Candidate 202 — 163(c) proof at the anchor lr (5e-3): was the Dec 7 proof failure an lr artifact? |
| 203 | [203-163c-vs-169c-d256-head-to-head.md](../candidates/203-163c-vs-169c-d256-head-to-head.md) | Candidate 203 — 163(c) vs 169(c) at d=256: does the HGRN2 second pass scale? |
| 204 | [204-long-decider-d256-16k.md](../candidates/204-long-decider-d256-16k.md) | Candidate 204 — the long decider: best config at d=256/16k vs H-Net 3.3109 |
| 205 | [205-matrix-product-state-automaton.md](../candidates/205-matrix-product-state-automaton.md) | Candidate 205 — Matrix-product-state automaton: the whole model is one learned state machine |
| 206 | [206-topk-sparse-activation-mlp.md](../candidates/206-topk-sparse-activation-mlp.md) | Candidate 206 — Top-k sparse-activation MLP: wide but mostly silent feed-forward layers |
| 207 | [207-any-order-permutation-lm.md](../candidates/207-any-order-permutation-lm.md) | Candidate 207 — Any-order permutation LM: train in every factorisation order, evaluate left-to-right |
| 208 | [208-qrnn-conv-pooling-lm.md](../candidates/208-qrnn-conv-pooling-lm.md) | Candidate 208 — Quasi-RNN: parallel conv gates + minimal recurrent pooling |
| 209 | [209-causal-mlp-mixer-lm.md](../candidates/209-causal-mlp-mixer-lm.md) | Candidate 209 — Causal MLP-Mixer: learned position mixing, no attention |
| 210 | [210-gated-causal-conv-lm.md](../candidates/210-gated-causal-conv-lm.md) | Candidate 210 — Gated causal conv LM: multiplicative local selection, no attention/recurrence |
| 211 | [211-rwkv-wkv-lm.md](../candidates/211-rwkv-wkv-lm.md) | Candidate 211 — RWKV/WKV LM: linear attention with token-shift, whole model |
| 212 | [212-glu-full-conv-lm.md](../candidates/212-glu-full-conv-lm.md) | Candidate 212 — GLU-gated FULL causal conv LM (208-shape revival) |
| 213 | [213-fixed-pool-unet-conv-lm.md](../candidates/213-fixed-pool-unet-conv-lm.md) | Candidate 213 — Fixed-pool U-Net conv LM (hierarchy without a router) |
| 214 | [214-bounded-gated-full-conv-lm.md](../candidates/214-bounded-gated-full-conv-lm.md) | Candidate 214 — Bounded-candidate gated full conv LM (208 revival) |
| 215 | [215-grouped-multiscale-conv-lm.md](../candidates/215-grouped-multiscale-conv-lm.md) | Candidate 215 — Grouped multi-scale causal conv LM |
| 216 | [216-conv-local-attention-conformer-lm.md](../candidates/216-conv-local-attention-conformer-lm.md) | Candidate 216 — Conv + sliding-window attention (Conformer) LM |
| 217 | [217-product-key-memory-conv-lm.md](../candidates/217-product-key-memory-conv-lm.md) | Candidate 217 — Product-key memory on dense conv trunk LM |
| 218 | [218-deep-bounded-gated-conv-lm.md](../candidates/218-deep-bounded-gated-conv-lm.md) | Candidate 218 — Deep-narrow bounded gated conv LM |
| 219 | [219-ngram-hash-bounded-conv-lm.md](../candidates/219-ngram-hash-bounded-conv-lm.md) | Candidate 219 — Hashed n-gram input + bounded gated conv LM |
| 220 | [220-dynamic-kernel-conv-lm.md](../candidates/220-dynamic-kernel-conv-lm.md) | Candidate 220 — Dynamic-kernel causal conv LM |
| 221 | [221-adaptive-rf-dual-branch-conv-lm.md](../candidates/221-adaptive-rf-dual-branch-conv-lm.md) | Candidate 221 — Adaptive-RF dual-branch gated conv LM |
| 222 | [222-quadratic-factorization-cross-conv-lm.md](../candidates/222-quadratic-factorization-cross-conv-lm.md) | Candidate 222 — Quadratic factorization-cross layer on dense conv trunk LM |
| 223 | [223-ista-sparse-coding-conv-lm.md](../candidates/223-ista-sparse-coding-conv-lm.md) | Candidate 223 — ISTA sparse-coding layer on dense conv trunk LM |
| 224 | [224-shared-iteration-cellular-conv-lm.md](../candidates/224-shared-iteration-cellular-conv-lm.md) | Candidate 224 — Weight-shared iterated local-rule conv LM |
| 225 | [225-echo-state-reservoir-conv-lm.md](../candidates/225-echo-state-reservoir-conv-lm.md) | Candidate 225 — Fixed echo-state reservoir branch + conv trunk LM |
| 226 | [226-spline-kan-bounded-conv-lm.md](../candidates/226-spline-kan-bounded-conv-lm.md) | Candidate 226 — Spline (KAN-style) candidate + bounded gated conv LM |
| 227 | [227-legendre-memory-bounded-conv-lm.md](../candidates/227-legendre-memory-bounded-conv-lm.md) | Candidate 227 — Legendre (HiPPO) polynomial memory + bounded gated conv LM |
| 228 | [228-lowrank-factorized-conv-lm.md](../candidates/228-lowrank-factorized-conv-lm.md) | Candidate 228 — Low-rank factorized bounded conv LM |
| 229 | [229-table-capacity-allocation-lm.md](../candidates/229-table-capacity-allocation-lm.md) | Candidate 229 — Input-table capacity allocation LM |
| 230 | [230-spline-table-composition-lm.md](../candidates/230-spline-table-composition-lm.md) | Candidate 230 — Spline candidate + hashed-table composition LM |
| 231 | [231-mixture-of-softmaxes-head-lm.md](../candidates/231-mixture-of-softmaxes-head-lm.md) | Candidate 231 — Mixture-of-softmaxes output head LM |
| 232 | [232-ngram-order-table-lm.md](../candidates/232-ngram-order-table-lm.md) | Candidate 232 — N-gram order table allocation LM |
| 233 | [233-spline-gate-bounded-conv-lm.md](../candidates/233-spline-gate-bounded-conv-lm.md) | Candidate 233 — Spline gate + bounded gated conv LM |
| 234 | [234-gated-interpolation-residual-lm.md](../candidates/234-gated-interpolation-residual-lm.md) | Candidate 234 — Gated-interpolation residual LM |
| 235 | [235-k3-kernel-bounded-conv-lm.md](../candidates/235-k3-kernel-bounded-conv-lm.md) | Candidate 235 — Kernel-width (k3) bounded conv LM |
| 236 | [236-swiglu-ffn-bounded-conv-lm.md](../candidates/236-swiglu-ffn-bounded-conv-lm.md) | Candidate 236 — SwiGLU FFN + bounded gated conv LM |
| 237 | [237-maxout-candidate-bounded-conv-lm.md](../candidates/237-maxout-candidate-bounded-conv-lm.md) | Candidate 237 — Maxout candidate + bounded gated conv LM |
| 238 | [238-layerscale-bounded-conv-lm.md](../candidates/238-layerscale-bounded-conv-lm.md) | Candidate 238 — LayerScale residual + bounded gated conv LM |
| 239 | [239-factorized-embedding-bounded-conv-lm.md](../candidates/239-factorized-embedding-bounded-conv-lm.md) | Candidate 239 — Factorized embedding + bounded gated conv LM |
| 240 | [240-learned-pos-emb-bounded-conv-lm.md](../candidates/240-learned-pos-emb-bounded-conv-lm.md) | Candidate 240 — Learned positional embedding + bounded gated conv LM |
| 241 | [241-postln-bounded-conv-lm.md](../candidates/241-postln-bounded-conv-lm.md) | Candidate 241 — Post-LN bounded gated conv LM |
| 242 | [242-stochastic-depth-bounded-conv-lm.md](../candidates/242-stochastic-depth-bounded-conv-lm.md) | Candidate 242 — Stochastic-depth bounded gated conv LM |
| 243 | [243-sine-candidate-bounded-conv-lm.md](../candidates/243-sine-candidate-bounded-conv-lm.md) | Candidate 243 — Sine candidate + bounded gated conv LM |
| 244 | [244-separable-conv-bounded-gated-lm.md](../candidates/244-separable-conv-bounded-gated-lm.md) | Candidate 244 — Depthwise-separable bounded gated conv LM |
| 245 | [245-reversible-coupling-conv-lm.md](../candidates/245-reversible-coupling-conv-lm.md) | Candidate 245 — Reversible coupling bounded gated conv LM |
| 246 | [246-sam-optimizer-bounded-conv-lm.md](../candidates/246-sam-optimizer-bounded-conv-lm.md) | Candidate 246 — SAM optimizer + bounded gated conv LM |
| 247 | [247-sandwich-ln-bounded-conv-lm.md](../candidates/247-sandwich-ln-bounded-conv-lm.md) | Candidate 247 — Sandwich-LN bounded gated conv LM |
| 248 | [248-sine-table-composition-lm.md](../candidates/248-sine-table-composition-lm.md) | Candidate 248 — Sine candidate + hashed-table composition LM |
| 249 | [249-sine-frequency-bounded-conv-lm.md](../candidates/249-sine-frequency-bounded-conv-lm.md) | Candidate 249 — Learnable sine frequency bounded conv LM |
| 250 | [250-sine-separable-composition-lm.md](../candidates/250-sine-separable-composition-lm.md) | Candidate 250 — Sine + separable-conv composition LM |
| 251 | [251-large-kernel-depthwise-conv-lm.md](../candidates/251-large-kernel-depthwise-conv-lm.md) | Candidate 251 — Large-kernel depthwise bounded conv LM |
| 252 | [252-deformable-lag-conv-lm.md](../candidates/252-deformable-lag-conv-lm.md) | Candidate 252 — Deformable learned-lag bounded conv LM |
| 253 | [253-multistream-residual-conv-lm.md](../candidates/253-multistream-residual-conv-lm.md) | Candidate 253 — Multi-stream residual (hyper-connection) bounded conv LM |
| 254 | [254-multitoken-prediction-aux-lm.md](../candidates/254-multitoken-prediction-aux-lm.md) | Candidate 254 — Multi-token prediction auxiliary-loss bounded conv LM |
| 255 | [255-bilinear-tap-product-conv-lm.md](../candidates/255-bilinear-tap-product-conv-lm.md) | Candidate 255 — Bilinear tap-product bounded conv LM |
| 256 | [256-selective-ssm-lm.md](../candidates/256-selective-ssm-lm.md) | Candidate 256 — Selective state-space (Mamba-lite) LM |
| 257 | [257-dense-depth-read-conv-lm.md](../candidates/257-dense-depth-read-conv-lm.md) | Candidate 257 — Dense depth-read bounded conv LM |
| 258 | [258-pointer-copy-head-conv-lm.md](../candidates/258-pointer-copy-head-conv-lm.md) | Candidate 258 — Pointer-copy head bounded conv LM |
| 259 | [259-neftune-embedding-noise-lm.md](../candidates/259-neftune-embedding-noise-lm.md) | Candidate 259 — NEFTune embedding-noise bounded conv LM |
| 260 | [260-ema-weight-averaging-lm.md](../candidates/260-ema-weight-averaging-lm.md) | Candidate 260 — EMA weight-averaging bounded conv LM |
| 261 | [261-input-mask-denoising-conv-lm.md](../candidates/261-input-mask-denoising-conv-lm.md) | Candidate 261 — Input span-mask denoising bounded conv LM |
| 262 | [262-context-mixture-embedding-conv-lm.md](../candidates/262-context-mixture-embedding-conv-lm.md) | Candidate 262 — Context-mixture embedding bounded conv LM |
| 263 | [263-deltanet-matrix-state-lm.md](../candidates/263-deltanet-matrix-state-lm.md) | Candidate 263 — Delta-rule matrix-state (DeltaNet-lite) LM |
| 264 | [264-moe-routed-experts-conv-lm.md](../candidates/264-moe-routed-experts-conv-lm.md) | Candidate 264 — Top-1 routed mixture-of-experts conv LM |
| 265 | [265-manifold-mixup-conv-lm.md](../candidates/265-manifold-mixup-conv-lm.md) | Candidate 265 — Manifold mixup bounded conv LM |
| 266 | [266-rezero-branch-scale-conv-lm.md](../candidates/266-rezero-branch-scale-conv-lm.md) | Candidate 266 — ReZero branch-scale bounded conv LM |
| 267 | [267-vq-bottleneck-conv-lm.md](../candidates/267-vq-bottleneck-conv-lm.md) | Candidate 267 — Vector-quantized bottleneck bounded conv LM |
| 268 | [268-test-time-training-conv-lm.md](../candidates/268-test-time-training-conv-lm.md) | Candidate 268 — Test-time training (online adaptation) conv LM |
| 269 | [269-muon-optimizer-conv-lm.md](../candidates/269-muon-optimizer-conv-lm.md) | Candidate 269 — Muon optimizer bounded conv LM |
| 270 | [270-self-distillation-conv-lm.md](../candidates/270-self-distillation-conv-lm.md) | Candidate 270 — Born-again self-distillation conv LM |
| 271 | [271-seed-ensemble-matched-params-lm.md](../candidates/271-seed-ensemble-matched-params-lm.md) | Candidate 271 — Seed-ensemble matched-params bounded conv LM |
| 272 | [272-focal-loss-reweighting-conv-lm.md](../candidates/272-focal-loss-reweighting-conv-lm.md) | Candidate 272 — Focal-loss token reweighting bounded conv LM |
| 273 | [273-small-batch-long-trajectory-conv-lm.md](../candidates/273-small-batch-long-trajectory-conv-lm.md) | Candidate 273 — Small-batch long-trajectory bounded conv LM |
| 274 | [274-deep-supervision-conv-lm.md](../candidates/274-deep-supervision-conv-lm.md) | Candidate 274 — Deep-supervision bounded conv LM |
| 275 | [275-wsd-schedule-conv-lm.md](../candidates/275-wsd-schedule-conv-lm.md) | Candidate 275 — Warmup-stable-decay schedule bounded conv LM |
| 276 | [276-topk-sparse-branch-conv-lm.md](../candidates/276-topk-sparse-branch-conv-lm.md) | Candidate 276 — Top-k sparse branch bounded conv LM |
| 277 | [277-branch-dropout-conv-lm.md](../candidates/277-branch-dropout-conv-lm.md) | Candidate 277 — Branch dropout bounded conv LM |
| 278 | [278-label-smoothing-conv-lm.md](../candidates/278-label-smoothing-conv-lm.md) | Candidate 278 — Label-smoothing objective bounded conv LM |
| 279 | [279-deltanet-shortconv-qkv-lm.md](../candidates/279-deltanet-shortconv-qkv-lm.md) | Candidate 279 — DeltaNet + short causal conv on q/k/v (conditional) |
| 280 | [280-deltanet-head-geometry-lm.md](../candidates/280-deltanet-head-geometry-lm.md) | Candidate 280 — DeltaNet head geometry: more/smaller states (conditional) |
| 281 | [281-surprise-gated-delta-write-lm.md](../candidates/281-surprise-gated-delta-write-lm.md) | Candidate 281 — Surprise-gated delta write (novel on 263) |
| 282 | [282-two-timescale-delta-heads-lm.md](../candidates/282-two-timescale-delta-heads-lm.md) | Candidate 282 — Two-timescale delta heads (novel on 263) |
| 283 | [283-state-erase-regularization-lm.md](../candidates/283-state-erase-regularization-lm.md) | Candidate 283 — State-erase regularization (novel on 263) |
| 284 | [284-vector-beta-delta-lm.md](../candidates/284-vector-beta-delta-lm.md) | Candidate 284 — Vector (per-value-channel) beta delta write |
| 285 | [285-cross-block-state-carry-delta-lm.md](../candidates/285-cross-block-state-carry-delta-lm.md) | Candidate 285 — Cross-block delta state carry (depth-threaded state) |
| 286 | [286-slot-competitive-delta-lm.md](../candidates/286-slot-competitive-delta-lm.md) | Candidate 286 — Slot-competitive delta write (hard addressing inside the state) |
| 287 | [287-phase-rotated-delta-lm.md](../candidates/287-phase-rotated-delta-lm.md) | Candidate 287 — Phase-rotated (oscillatory) delta state |
| 288 | [288-error-feedback-delta-lm.md](../candidates/288-error-feedback-delta-lm.md) | Candidate 288 — Error-feedback delta write (sigma-delta memory) |
| 289 | [289-householder-rotation-delta-lm.md](../candidates/289-householder-rotation-delta-lm.md) | Candidate 289 — Householder rotation write (norm-preserving memory) |
| 290 | [290-kalman-precision-delta-lm.md](../candidates/290-kalman-precision-delta-lm.md) | Candidate 290 — Kalman precision-gated memory write |
| 291 | [291-vsa-binding-memory-lm.md](../candidates/291-vsa-binding-memory-lm.md) | Candidate 291 — Vector-symbolic binding memory (no delta correction) |
| 292 | [292-bc-bias-delta-lm.md](../candidates/292-bc-bias-delta-lm.md) | Candidate 292 — B,C-bias delta (Mamba-3 bias transfer into pure 263) |
| 293 | [293-fifo-ring-fading-summary-lm.md](../candidates/293-fifo-ring-fading-summary-lm.md) | Candidate 293 — FIFO ring + fading summary (Scrap S-332, assigned by driver Dec 17, 2026) |
| 294 | [294-gdn2-decoupled-erase-write-lm.md](../candidates/294-gdn2-decoupled-erase-write-lm.md) | Candidate 294 — GDN2 decoupled erase/write gates (Scrap S-333, assigned by driver Dec 17, 2026) |
| 295 | [295-eda-erase-address-lm.md](../candidates/295-eda-erase-address-lm.md) | Candidate 295 — EDA erase-address delta (Scrap S-334, assigned by driver Dec 17, 2026) |
| 296 | [296-spectral-consolidation-delta-lm.md](../candidates/296-spectral-consolidation-delta-lm.md) | Candidate 296 — Spectral consolidation delta (Thomas novel-rules pivot Dec 17, 2026) |
| 297 | [297-two-hop-read-delta-lm.md](../candidates/297-two-hop-read-delta-lm.md) | Candidate 297 — Two-hop iterative read delta (Thomas novel-rules pivot Dec 17, 2026) |
| 298 | [298-associative-recall-aux-loss-delta-lm.md](../candidates/298-associative-recall-aux-loss-delta-lm.md) | Candidate 298 — Associative-recall auxiliary loss delta |
| 299 | [299-latent-thought-writes-delta-lm.md](../candidates/299-latent-thought-writes-delta-lm.md) | Candidate 299 — Latent thought writes delta (latent thinking space, Dec 17, 2026) |
| 300 | [300-latent-scratchpad-slots-delta-lm.md](../candidates/300-latent-scratchpad-slots-delta-lm.md) | Candidate 300 — Persistent latent scratchpad slots delta (Dec 17, 2026) |
| 301 | [301-state-self-deliberation-delta-lm.md](../candidates/301-state-self-deliberation-delta-lm.md) | Candidate 301 — State self-deliberation delta (latent thinking space, Dec 17, 2026) |
| 302 | [302-stateful-stream-carry-delta-lm.md](../candidates/302-stateful-stream-carry-delta-lm.md) | Candidate 302 — Stateful stream-carry training delta |
| 303 | [303-predictive-coding-local-loss-delta-lm.md](../candidates/303-predictive-coding-local-loss-delta-lm.md) | Candidate 303 — Predictive-coding local loss delta |
| 304 | [304-vq-compressed-write-delta-lm.md](../candidates/304-vq-compressed-write-delta-lm.md) | Candidate 304 — VQ-compressed write delta |
| 305 | [305-novelty-gated-readout-delta-lm.md](../candidates/305-novelty-gated-readout-delta-lm.md) | Candidate 305 — Novelty-gated readout delta |
| 306 | [306-self-keying-write-delta-lm.md](../candidates/306-self-keying-write-delta-lm.md) | Candidate 306 — Self-keying write delta |
| 307 | [307-head-competition-readout-delta-lm.md](../candidates/307-head-competition-readout-delta-lm.md) | Candidate 307 — Inter-head competitive readout delta |
| 310 | [310-scim-sparse-conjunctive-index-lm.md](../candidates/310-scim-sparse-conjunctive-index-lm.md) | Candidate 310 — MEGA-4 SCIM: Sparse Conjunctive Index Memory |
| 311 | [311-mega5-hybrid-anchor-swa64-lm.md](../candidates/311-mega5-hybrid-anchor-swa64-lm.md) | Candidate 311 — MEGA-5 hybrid anchor: DeltaNet + sliding-window attention calibration |
| 312 | [312-delta-mlp-trunk-allocation-lm.md](../candidates/312-delta-mlp-trunk-allocation-lm.md) | Candidate 312 — Delta+MLP trunk allocation (the missing channel mixer) |
| 313 | [313-multirate-hierarchical-delta-lm.md](../candidates/313-multirate-hierarchical-delta-lm.md) | Candidate 313 — Multi-rate hierarchical delta trunk |
| 314 | [314-ternary-bytematched-wide-delta-lm.md](../candidates/314-ternary-bytematched-wide-delta-lm.md) | Candidate 314 — Ternary byte-matched wide delta (vessel track) |
| 315 | [315-transition-write-delta-lm.md](../candidates/315-transition-write-delta-lm.md) | Candidate 315 — Transition-write delta (lag-1 key pairing) |
| 316 | [316-sparse-key-delta-lm.md](../candidates/316-sparse-key-delta-lm.md) | Candidate 316 — Sparse-key delta (top-8 address sparsification) |
| 317 | [317-swiglu-mixer-frozen-narrow-lm.md](../candidates/317-swiglu-mixer-frozen-narrow-lm.md) | Candidate 317 — Multiplicative channel mixer at frozen narrow shape (SwiGLU form test) |
| 318 | [318-ternwide-lal-headlr-wsd-lm.md](../candidates/318-ternwide-lal-headlr-wsd-lm.md) | Candidate 318 — Ternwide LAL recipe: compensated head-LR + WSD (318-LAL) |
| 319 | [319-recipe-stage-a-lm.md](../candidates/319-recipe-stage-a-lm.md) | Candidate 319 Recipe Stage A — plain 263 wd x schedule factorial + tail-avg |
| 320 | [320-critic-8k-tuned-plain-vs-ternwide-lm.md](../candidates/320-critic-8k-tuned-plain-vs-ternwide-lm.md) | Candidate 320 Critic 8K — tuned plain vs tuned ternwide, era decider |
| G201 | [G201-hebbian-fast-weights.md](../candidates/G201-hebbian-fast-weights.md) | Candidate G201 — Hebbian fast-weight key-value memory (REJECTED at port, not queued) |
| G211 | [G211-tapered-width-hierarchy.md](../candidates/G211-tapered-width-hierarchy.md) | Candidate G211 — Tapered width allocation across hierarchy stages |
| G219 | [G219-value-residual-cross-stage.md](../candidates/G219-value-residual-cross-stage.md) | Candidate G219 — Cross-stage value-residual skip (fine-to-decoder, inside the mixer) |
| TEMPLATE | [TEMPLATE.md](../candidates/TEMPLATE.md) | Candidate template |
| brainstorm | [brainstorm-divergent.md](../candidates/brainstorm-divergent.md) | Divergent architecture brainstorm — working notes |
| code | [code-hnet-first-test.md](../candidates/code-hnet-first-test.md) | Code probe — H-Net vs comp101 on Python code (char-LM) |
