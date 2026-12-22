#!/usr/bin/env python3
"""Tau sweep on a comp101 checkpoint: eval val perplexity at several
stack temperatures. The chunk-1 trainer evals at tau=0.1, but a 12000-step
run is only at tau~0.87 at step 3000 — if val is good at the training
tau and bad at 0.1, the 8.12 is a premature-sharp-tau eval artifact,
not a broken model.

Usage: python3 scripts/tau-sweep-chunk1.py <checkpoint.pt>
Writes results/tau-sweep-<ckpt-stem>.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prototypes" / "torch_lab"))

import checkpoint  # noqa: E402
from comp85 import Comp85Model  # noqa: E402
from train_comp85_charlm import _eval_lm, _make_lm, _set_tau  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lm-data", default="wikitext103")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = torch.device("cpu")
    t0 = time.time()

    lm = _make_lm("charlm", args.lm_data, seq_len=args.seq_len)
    model = Comp85Model(d=args.d, k=6, vocab=lm.vocab, key_dim=16, val_dim=16,
                        max_depth=32, push_dim=16,
                        scale_mechanisms=False,
                        lattice=True, causal_ttt=True,
                        ttt_deltanet=False, ttt_gdn2=False,
                        ttt_march=False, ttt_focus=False,
                        ttt_hyperloop=False, ttt_longhorn=False,
                        ttt_toaster=False,
                        griffin=False, moe=False,
                        moe_n_experts=8, moe_top_k=2,
                        moe_expert_hidden=None, moe_shared_hidden=None,
                        moe_aux_coef=0.01, pop_bias=0.0)
    model.to(dev)
    step, extra = checkpoint.load(args.ckpt, model)
    print(f"loaded step {step}", flush=True)

    # Training tau at step 3000 of a 12000-step cosine:
    # tau = 0.1 + 0.9*0.5*(1+cos(pi*3000/12000)) = 0.868
    # Decisive points only (val at tau 0.1 already confirmed = 8.1175
    # by scripts/reeval-chunk1.py): 0.5, the training tau 0.868, 1.0.
    taus = [0.5, 0.868, 1.0]
    sweep = {}
    for tau in taus:
        _set_tau(model, tau)
        acc, loss, _ = _eval_lm(model, lm, 64, dev, "val")
        recon = getattr(model.ttt_block.mixer, "last_recon_loss", None)
        sweep[str(tau)] = {"acc": acc, "loss": loss,
                           "ppl": float(math.exp(loss)),
                           "ttt_recon_loss_val": recon}
        print(f"TAU {tau}: val loss={loss:.4f} ppl={math.exp(loss):.4f} "
              f"acc={acc:.4f} recon={recon}", flush=True)

    # Stack ablation at the training tau (0.868): does the stack help
    # there, as it did at d=128 / the 500-step probe?
    _set_tau(model, 0.868)
    for blk in model.stack_layers:
        blk.mixer.set_ablate(stack=True)
    ab_acc, ab_loss, _ = _eval_lm(model, lm, 64, dev, "val")
    for blk in model.stack_layers:
        blk.mixer.set_ablate(stack=False)
    print(f"ABLATION-STACK @tau0.868: loss={ab_loss:.4f} "
          f"ppl={math.exp(ab_loss):.4f} acc={ab_acc:.4f}", flush=True)

    out = {"ckpt": str(args.ckpt), "step": step, "tau_sweep_val": sweep,
           "ablation_stack_at_tau0.868": {
               "loss": ab_loss, "ppl": float(math.exp(ab_loss)),
               "acc": ab_acc},
           "seconds": time.time() - t0, "device": "cpu"}
    print(json.dumps(out, indent=2))
    out_path = (Path(__file__).resolve().parent.parent / "results"
                / f"tau-sweep-{args.ckpt.stem}.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
