# 374 TIMESCALE HEADS (fast and slow heads on purpose)
DESIGNED Dec 23, 2026 mechanism-first. Claim: every delta head
starts with the same decay prior, so heads must discover their own
retention timescale from identical starting points and many settle
redundantly. Initializing per-head decay bias log-spaced across
heads (fast heads forget in tens of tokens, slow heads hold
thousands) gives the state a built-in multi-timescale spectrum.
Lineage: multi-timescale state tried early (110 slow-state, 119
resonant pole) at other shapes/scales; ours is decay-prior spread
only, exact champion shape, inside the ghost recipe. Decay biases
stay trainable exactly as champion; only their init changes, zero
stored-byte change, ledger identity.
Arms: time384 exact champion shape/ledger, per-head decay bias
init log-spaced locked range (half-life ~16 to ~2048 tokens across
heads, same every layer), ghost recipe shared teach512; ghost384
in-leg. lr probe time384 only before proof (init change can shift
stability). Gates leak0, packed coder, state-size identity,
record final per-head half-lives either way (did specialization
survive training). PROMOTE>+0.01 PASS 2-seed>+0.0235 abs<=3.3036
KILL<-0.01. No range/spacing/per-layer rescue.
Predicted gap +0.015, P(PASS) ~20%.
