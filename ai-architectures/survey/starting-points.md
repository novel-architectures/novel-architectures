# Survey starter — non-transformer architectures (Nov 13, 2026)

Fill this in during the Nov 18 run with current sources. Do not invent
numbers; cite what was actually read.

## Families to cover
1. State-space models (SSM): S4, Mamba / Mamba-2, selective SSMs.
   What they fix: linear-time long context, constant-size state.
   What they lose: in-context recall vs attention, state bottleneck.
2. Linear / kernel attention: Performer, cosFormer, RetNet.
   What they fix: O(n) instead of O(n^2).
   What they lose: recall precision, softmax sharpness.
3. RWKV and friends: RNN-style with parallel training.
4. Hyena / long convolutions: implicit long filters.
5. Test-time training (TTT): update weights at test time instead of
   only carrying a state. TTT-Linear, Titans.
6. Diffusion / non-autoregressive generation: parallel decoding.
7. Hybrids: attention for recall plus SSM for the long tail, e.g.
   Jamba, Griffin, Hymba-style mixes.

## Questions every candidate must answer
- What is the state, and how big is it per token of context?
- How does it recall something from 100k tokens ago?
- What task would it fail that a transformer passes?
- What is the training cost per token vs a transformer at same size?

## Thomas's earlier numbers (for context, not as targets)
- Non-transformer matching/beating frontier transformers on most
  things: about 40% by 2030, about 70% by 2035 (his Nov 6 answer).
- Turning point: AI automating AI research, point estimate Q2 2028.
- METR Nov 5: Anthropic improving about 2x as fast, about 80% of the
  speedup from AI helping build AI.
