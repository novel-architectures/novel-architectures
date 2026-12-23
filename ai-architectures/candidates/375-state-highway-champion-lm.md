# 375 STATE HIGHWAY (let layers share recurrent state)
DESIGNED Dec 23, 2026 mechanism-first. Claim: each block keeps a
private delta state and layers only communicate through the token
stream, so a fact written into layer 2's state is invisible to
layer 6's memory except as re-encoded activations. A fixed
cross-layer state mix (each block's state receives a locked 0.1
additive contribution from the previous block's state, same head
dims, applied at chunk boundaries, causal) gives memory a vertical
path. Zero new parameters, zero stored-byte change, ledger
identity; mixing coefficient is a locked constant, not learned.
Arms: hwy384 exact champion shape/ledger, state mix 0.1 locked,
ghost recipe shared teach512; ghost384 in-leg. lr probe hwy384
only (state feedback can destabilize; fail-fast on state-norm
blow-up guard). Gates leak0 (mix is past-chunk only, future-leak
probe mandatory), packed coder, state-size identity, record state
norms per layer either way. PROMOTE>+0.01 PASS 2-seed>+0.0235
abs<=3.3036 KILL<-0.01. No coefficient/direction/per-layer rescue.
Predicted gap +0.012, P(PASS) ~18% (real mechanism, real
instability and redundancy risk).
