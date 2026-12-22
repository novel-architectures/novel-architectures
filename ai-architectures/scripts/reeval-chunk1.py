#!/usr/bin/env python3
"""Re-evaluate a comp101 checkpoint on CPU, replicating the trainer's
final eval exactly (same model build, same _eval_lm, same tau=0.1,
same 10 batches seeded 90000+i, same stack + lattice ablations).

Usage: python3 scripts/reeval-chunk1.py <checkpoint.pt> [--split val|test]
Writes a JSON summary to stdout and to results/reeval-<ckpt-stem>.json.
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
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cpu")
    t0 = time.time()

    lm = _make_lm("charlm", args.lm_data, seq_len=args.seq_len)
    vocab = lm.vocab
    print(f"vocab={vocab} ckpt={args.ckpt}", flush=True)

    model = Comp85Model(d=args.d, k=6, vocab=vocab, key_dim=16, val_dim=16,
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
    print(f"params={model.n_params()}", flush=True)
    step, extra = checkpoint.load(args.ckpt, model)
    print(f"loaded step {step} extra keys {sorted(extra.keys())}", flush=True)

    _set_tau(model, 0.1)
    val_acc, val_loss, diag = _eval_lm(model, lm, 64, dev, "val")
    print(f"VAL acc={val_acc:.4f} loss={val_loss:.4f} ppl={math.exp(val_loss):.4f}",
          flush=True)
    gate_means = model.lattice_gate_means()
    test_acc, test_loss, _ = _eval_lm(model, lm, 64, dev, "test")
    print(f"TEST acc={test_acc:.4f} loss={test_loss:.4f} ppl={math.exp(test_loss):.4f}",
          flush=True)

    for blk in model.stack_layers:
        blk.mixer.set_ablate(stack=True)
    ab_acc, ab_loss, _ = _eval_lm(model, lm, 64, dev, "val")
    for blk in model.stack_layers:
        blk.mixer.set_ablate(stack=False)
    print(f"ABLATION-STACK acc={ab_acc:.4f} loss={ab_loss:.4f} "
          f"ppl={math.exp(ab_loss):.4f}", flush=True)

    lattice_diag = {"gate_means": gate_means}
    model.set_lattice_ablate("all")
    _, lat_ab_loss, _ = _eval_lm(model, lm, 64, dev, "val")
    lattice_diag["zero_val_perplexity"] = float(math.exp(lat_ab_loss))
    for tap in ("ttt", "mlp", "ctrl"):
        model.set_lattice_ablate(tap)
        _, tap_loss, _ = _eval_lm(model, lm, 64, dev, "val")
        lattice_diag[f"{tap}_val_perplexity"] = float(math.exp(tap_loss))
    model.set_lattice_ablate(None)
    print(f"LATTICE {json.dumps(lattice_diag)}", flush=True)

    ttt_recon = getattr(model.ttt_block.mixer, "last_recon_loss", None)
    print(f"TTT_RECON {ttt_recon}", flush=True)

    out = {
        "ckpt": str(args.ckpt), "step": step,
        "val_acc": val_acc, "val_loss": val_loss,
        "val_perplexity": float(math.exp(val_loss)),
        "test_acc": test_acc, "test_loss": test_loss,
        "test_perplexity": float(math.exp(test_loss)),
        "ablation_stack_val_perplexity": float(math.exp(ab_loss)),
        "ablation_stack_val_accuracy": ab_acc,
        "lattice_diag": lattice_diag,
        "ttt_recon_loss_val": ttt_recon,
        "stack_diag_val": diag,
        "seconds": time.time() - t0,
        "device": "cpu",
    }
    print(json.dumps(out, indent=2))
    out_path = (Path(__file__).resolve().parent.parent / "results"
                / f"reeval-{args.ckpt.stem}.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
