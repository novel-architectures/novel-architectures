# 387 FAST-WEIGHT GHOST (Thomas order Dec 23 2026 ~23:44 EST: "run the fast one")
Design: DESIGN-worldshaking-hunt-2026-12-23.md top pick.
Champion xlongghost384 3.0840, 12000 steps, shared teach512.
Arms: fast384 top4 blocks nonlinear MLP 64->64->64 fast-weight state,
chunk analytic inner-gradient ||f_W(k)-v||^2, meta-learned init/proj/bounded inner lr;
xlongghost384 in-leg control; frozen384 inner lr0 diagnostic.
Eval ablations freeze-at-init + shuffled k-v mandatory.
Bands PROMOTE gap0>+0.01, PASS 2-seed mean>+0.0235 abs<=3.1075, KILL gap0<-0.01.
Mechanism gates: inner loss falls, freeze hurts>=0.005, shuffle destroys>=half gap.
Stored <=cap, state bits <=122880, leak0 future probe, VERIFY_ONLY first.
Predicted median +0.012, P(PASS)~22%. No inner-lr/chunk/block rescue.
Queue: after 382 (running ETA 00:32), ahead 383/385 per Thomas order.
