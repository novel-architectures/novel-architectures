# 427 DYNASTY GEN4 x HORIZON GHOST (earned by 419 PASS+CROWN)
QUEUED-NEXT Dec 26, 2026 ~17:40 EST behind PC 416 running, queue [427,417]
(Thomas 17:35 push-up order; 415 crashed pre-training, 416 auto-chained
16:58 and was NOT interrupted). Runner built kaggle/kernel-427-pc/
run_427.py md5 e01b5072 (clone 419, frozen 419 ckpts hash-gated both
seeds), copied to PC ai-lab md5-verified, local-queue readback
current=416 queue=[427,417]. PC VERIFY_ONLY owed before launch.
Nothing launched yet. Next candidate: 428.
Champion dynastyghost384 tail64 2.9416 (419, 48000 steps two-seed,
ship-raw 2.8964).

## Earned how
419 GEN3 PASS+CROWN Dec 26 ~16:50 EST: dynastyghost384 (KD from
frozen 414) tail64 2.9416 vs xxxlongghost384 control 2.9901, mean
gap +0.04852 vs PASS >+0.0235, acked 175. 419 spec: PASS earns gen4
only as a NEW candidate number — this is it. No gen5 rescue without
a 427 PASS.

## Arms (mirror 419 frame exactly)
- Treatment: fresh dynastyghost384 exact champion bytes, 48000
  steps, KD from frozen 419 checkpoint seed-matched, hash-gated
  (fetch from PC out419 at build; hash-verify or VOID, no substitute
  teacher).
- Control: xxxlongghost384 teach512-KD 48000 in-leg (392 recipe),
  steps/tokens matched, compute-matched disclosed.
- Both-arm lr probe {0.625,1.25,2.5}e-3 x400, winner locked per arm
  (419 winner 2.5e-3 not inherited). Ship-raw primary + tail64
  bands. Leak/packed/coded gates standard.

## Bands (pre-registered, mirror 419 shifted to new record)
- PROMOTE gap0 > +0.01 + gates, then seed1 same leg.
- PASS 2-seed mean gap > +0.0235 AND abs tail64 <= 2.9651
  (2.9416+0.0235) + gates.
- KILL gap0 < -0.01, else KILLED-BY-BAND.
- Crown only tail64 < 2.9416. No rescue.
- Read honestly: gen-over-gen crown margin shrank (414->419 tail64
  +0.0039, inside noise SD 0.01177; ship-raw +0.0117). Gen4 tests
  whether compounding still pays at matched compute or has flattened
  into the floor. Prediction: PASS vs control likely (~70%, gap has
  held +0.045..+0.049 two gens), crown a coin flip (~50%).

## Migration Dec 26, 2026 ~20:28 EST
Thomas gaming, ordered migrate to AWS/free PC. PC attempt stopped no verdict (control seed0 step42467/48000, no summary). Fresh restart AWS g4dn.xlarge T4, fp16 eager stack both arms (compile smoke hung, USE_COMPILE=0 disclosed), arms/steps/bands/teacher hashes identical, VERIFY_ONLY PASS. ETA seed0 pair ~04:55 EST Dec27, full ~13:25 EST Dec27 if PROMOTE. Est ~$9-12, committed $12, projected cumulative $163.71/$200. PC queue [416,417] held paused (Local Queue disabled + hold.json), driver releases.


## SCRAPPED Dec 26, 2026 21:16 EST by Thomas
Vanilla Gen4, outcome known / crown flattening (gen3 moved record only 0.0039). PC attempt stopped no verdict, AWS attempt stopped control seed0 ~step1750/48000, instance stopped, no verdict/rescue, do not rerun as vanilla gen4.
