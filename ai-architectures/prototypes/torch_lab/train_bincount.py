"""Train + evaluate candidate 40 (Differentiable Binary Counter).

Usage:
  python3 train_bincount.py --task parity --steps 200 --train-len 8 --eval-lens 8
      (smoke test)
  python3 train_bincount.py --task parity --steps 200 --train-len 8 --eval-lens 8 \
      --tau-anneal
      (smoke test with the spec's carry-sharpness variant: the v1
      smoke stalls because the soft XOR has an attracting fixed
      point at b_0 = 0.5, where the gate gradient vanishes -- the
      anneal sharpens the gate 1.0 -> 0.2 so the flips stay clean)
  python3 train_bincount.py --task parity --steps 1000        (headline:
      train len 16, eval len 16/32/64)
  python3 train_bincount.py --task copy --steps 1500          (only if
      parity passes: standard chain)
  python3 train_bincount.py --task mqar --steps 2000
  python3 train_bincount.py --task switch --steps 2000
  python3 train_bincount.py --task charlm --steps 1500

Same LR / optimizer / steps as the flat transformer runs in train.py
and the candidate 36 runs in train_scm.py, so the comparison is
clean. Parity is the whole claim: train len <=16, task loss only,
no aux supervision anywhere, no curriculum. The counter is the
whole model for parity (BinCountParityModel: embedding -> binary
counter -> head reading ONLY b_0); for the other tasks the register
is an auxiliary state alongside a small transformer trunk.

Ablations are eval-time on the SAME trained weights: carry
propagation disabled, and register frozen at zero. Both are
reported in the parity result JSON, plus the per-bit flip-rate
diagnostic (if bits 1+ never flip, the model is a single-bit
toggle, not a binary counter).

Writes ai-architectures/results/torch-bincount-<task>[-sN][-seedN].json
with the same core fields as train_scm.py plus counter diagnostics
(flip rates / carry survival / gate stats) and the falsifier
verdicts from candidate 40's spec.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from bincount import BinCountLayer, BinCountParityModel
from models import Block, CausalAttention, SequenceModel
from tasks import VOCAB, CharLM, batch_parity, get_batch
from train import masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "tiny-shakespeare.txt"

DEFAULT_STEPS = {"mqar": 2000, "copy": 1500, "rcopy": 1500, "parity": 1000,
                 "charlm": 1500, "switch": 2000}

# Baselines from the run (ai-architectures/results/final-report.md).
BASELINE = {
    "mqar": {"trm_attn": 86.5, "transformer": 46.7},
    "copy": {"trm_attn": 98.0, "transformer": None},
    "rcopy": {"scm": 99.1, "transformer": 71.1},
    "parity": {"trm_attn": 50.0, "transformer": 50.0},  # chance
    "switch": {"trm_attn": 82.4, "transformer": 48.6},
    "charlm": {"trm_attn": None, "transformer": 9.96},  # perplexity
}


def build_parity(d=64, k=6):
    return BinCountParityModel(d=d, k=k)


def build_general(vocab, d=64, k=6):
    # Small transformer trunk + the register as an auxiliary state.
    layers = [Block(d, CausalAttention(d)),
              Block(d, CausalAttention(d)),
              Block(d, BinCountLayer(d, k=k))]
    return SequenceModel(vocab, d, layers, "bincount")


def _counter_layer(model):
    if isinstance(model, BinCountParityModel):
        return model.layer
    for layer in model.layers:
        if isinstance(layer.mixer, BinCountLayer):
            return layer.mixer
    return None


def _eval_parity(model, layer, batch, length, n_batches=10, ablate=None,
                 eval_tau=1.0):
    """Held-out parity accuracy at one length, optionally with an
    eval-time ablation ('carry' or 'register') on the same weights."""
    layer.set_tau(eval_tau)
    if ablate == "carry":
        layer.set_ablate(carry=True)
    elif ablate == "register":
        layer.set_ablate(register=True)
    else:
        layer.set_ablate()
    model.eval()
    accs = []
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = batch_parity(batch, length=length, seed=90000 + i)
            logits = model(x)
            accs.append(masked_acc(logits, y, mask))
    layer.set_ablate()
    return float(sum(accs) / len(accs))


def _eval_generic(model, layer, task, batch, lm, n_batches=10, eval_tau=1.0):
    if layer is not None:
        layer.set_tau(eval_tau)
        layer.set_ablate()
    model.eval()
    accs, eval_losses = [], []
    with torch.no_grad():
        for i in range(n_batches):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split="val")
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    return (float(sum(accs) / len(accs)),
            float(sum(eval_losses) / len(eval_losses)))


def run(task, steps=None, batch=64, seed=0, d=64, k=6, train_len=16,
        eval_lens=(16, 32, 64), tau_anneal=False, frozen_gate=False):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    if task == "parity":
        model = build_parity(d=d, k=k)
    else:
        model = build_general(vocab, d=d, k=k)
    layer = _counter_layer(model)
    layer.set_frozen_gate(frozen_gate)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=2e-3 * 0.1)
    t0 = time.time()
    losses = []
    for step in range(steps):
        # Gate temperature: fixed 1.0 in v1; the spec's carry-sharpness
        # variant anneals 1.0 -> 0.2 (cosine) so the soft XOR flips
        # cleanly instead of saturating at the 0.5 fixed point.
        tau = (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * step / steps))
               if tau_anneal else 1.0)
        layer.set_tau(tau)
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        elif task == "parity":
            x, y, mask = batch_parity(batch, length=train_len, seed=1000 + step)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    result = {
        "model": "bincount",
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "k_bits": k,
        "train_len": train_len if task == "parity" else None,
        "params": model.n_params(),
        "tau_anneal": tau_anneal,
        "frozen_gate": frozen_gate,
        "eval_tau": 0.2 if tau_anneal else 1.0,
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "seconds": round(time.time() - t0, 1),
    }
    if task == "parity":
        eval_tau = 0.2 if tau_anneal else 1.0
        parity_acc = {}
        for L in eval_lens:
            parity_acc[str(L)] = _eval_parity(model, layer, batch, L,
                                              eval_tau=eval_tau)
        result["parity_by_len"] = parity_acc
        result["heldout_accuracy"] = parity_acc.get(
            str(train_len), parity_acc[str(eval_lens[0])])
        # Eval-time ablations on the same trained weights.
        abl_carry, abl_reg = {}, {}
        for L in eval_lens:
            abl_carry[str(L)] = _eval_parity(model, layer, batch, L,
                                             ablate="carry",
                                             eval_tau=eval_tau)
            abl_reg[str(L)] = _eval_parity(model, layer, batch, L,
                                           ablate="register",
                                           eval_tau=eval_tau)
        result["ablation_carry"] = abl_carry
        result["ablation_register"] = abl_reg
        # Diagnostics from a len-32 eval pass: per-bit flip rates,
        # carry survival, gate stats, and the b_0 trajectory.
        with torch.no_grad():
            x, y, mask = batch_parity(8, length=32, seed=99999)
            layer.set_tau(eval_tau)
            layer.set_ablate()
            model.eval()
            _ = model(x)
            result["flip_rates_len32"] = [round(v, 3)
                                          for v in layer.last_flip_rates]
            result["carry_survival_len32"] = round(
                layer.last_carry_survival, 4)
            result["gate_on_ones"] = round(layer.last_gate_on_ones, 3)
            result["gate_on_zeros"] = round(layer.last_gate_on_zeros, 3)
            result["b0_traj_len32"] = [round(v, 2)
                                       for v in layer.last_b0[0].tolist()]
            result["b0_traj_inputs"] = [int(v)
                                        for v in x[0, :32].tolist()]
        # Flip rates under the carry ablation: a real counter halves
        # the flip rate per bit; with the carry disabled every bit
        # flips at the bit-0 rate (six copies of the toggle, not a
        # counter). Parity itself cannot tell these apart (it only
        # reads the LSB), so this is the test that the carry does
        # the counting.
        with torch.no_grad():
            x, y, mask = batch_parity(8, length=32, seed=99999)
            layer.set_tau(eval_tau)
            layer.set_ablate(carry=True)
            model.eval()
            _ = model(x)
            result["flip_rates_len32_carry_ablated"] = [
                round(v, 3) for v in layer.last_flip_rates]
            layer.set_ablate()
    else:
        acc, ev_loss = _eval_generic(model, layer, task, batch, lm,
                                     eval_tau=0.2 if tau_anneal else 1.0)
        result["heldout_accuracy"] = acc
        result["eval_loss"] = ev_loss
        if task == "charlm":
            result["val_perplexity"] = float(math.exp(ev_loss))
    # Falsifier verdicts from the candidate 40 spec.
    base = BASELINE.get(task, {})
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    result["falsifier_stability"] = "KILL-DIVERGED" if diverged else "OK"
    if task == "parity":
        len32 = result["parity_by_len"].get("32")
        if len32 is None:
            # Smoke run (no len-32 eval): report the smoke length
            # instead of a vacuous KILL.
            smoke_len = str(max(int(L) for L in result["parity_by_len"]))
            smoke_acc = result["parity_by_len"][smoke_len]
            result["falsifier_parity"] = (
                "SMOKE-PASS" if smoke_acc > 0.80 else "SMOKE-FAIL")
            result["falsifier_carry_ablation"] = "SMOKE-ONLY"
            result["falsifier_register_ablation"] = "SMOKE-ONLY"
        else:
            result["falsifier_parity"] = (
                "PASS" if len32 > 0.80 else
                "WEAKENED-PASS" if len32 > 0.55 else
                "KILL")
            # Carry ablation: the spec's literal reading (parity must
            # drop when the carry is disabled) is WRONG for this
            # architecture -- parity reads only the LSB, whose update
            # never involves the carry, so the parity number cannot
            # drop under this ablation even for a perfect counter.
            # The honest test is the flip-rate comparison: with the
            # carry on, bit i flips at ~half the rate of bit i-1
            # (a real binary counter); with it off, every bit flips
            # at the bit-0 rate (six copies of one toggle). The
            # verdict below uses that comparison, and the parity
            # number under ablation is reported for the record.
            cabl32 = result["ablation_carry"].get("32", 0.0)
            result["carry_ablation_parity_len32"] = cabl32
            hi_on = result["flip_rates_len32"][1:]
            hi_off = result["flip_rates_len32_carry_ablated"][1:]
            halving = (max(hi_on) < 0.6 * result["flip_rates_len32"][0]
                       if hi_on else False)
            flat = (min(hi_off) > 0.6 * result["flip_rates_len32_carry_ablated"][0]
                    if hi_off else False)
            result["falsifier_carry_ablation"] = (
                "OK-CARRY-USED" if halving and flat else
                "KILL-MECHANISM" if not halving else
                "CHECK-FLIP-RATES")
            # Register ablation: if freezing the register keeps parity
            # solved, the answer did not come from the counter.
            rabl32 = result["ablation_register"].get("32", 0.0)
            result["falsifier_register_ablation"] = (
                "KILL-REGISTER-NOT-USED" if rabl32 >= len32 - 0.05 and len32 > 0.55
                else "OK-REGISTER-USED")
        # Toggle check: if bits 1+ never flip, the model is a
        # single-bit toggle, not a binary counter -- downgrade the
        # mechanism claim even if parity passes.
        hi_flips = result["flip_rates_len32"][1:]
        result["falsifier_toggle"] = (
            "DOWNGRADE-TOGGLE" if max(hi_flips) < 0.05
            else "OK-FULL-COUNTER")
    if task == "mqar":
        result["falsifier_mqar"] = (
            "BEAT-TRM-ATTN" if result["heldout_accuracy"] * 100 >= base["trm_attn"] else
            "BELOW-TRANSFORMER" if result["heldout_accuracy"] * 100 < base["transformer"] else
            "BELOW-BAR-SECONDARY")
    if task == "charlm":
        result["falsifier_charlm"] = (
            "WORSE-THAN-TRANSFORMER" if result["val_perplexity"] > base["transformer"] else
            "BEATS-TRANSFORMER")
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    # Matrix 17 fix: the original file had no -d suffix, so a d=128
    # run would overwrite the d=64 result (candidate 40's PASS file).
    if d != 64:
        suffix += f"-d{d}"
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if task == "parity" and train_len != 16:
        suffix += f"-len{train_len}"
    if tau_anneal:
        suffix += "-tauanneal"
    if frozen_gate:
        suffix += "-frozengate"
    path = RESULTS / f"torch-bincount-{task}{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="parity")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--tau-anneal", action="store_true",
                    help="spec carry-sharpness variant: anneal the gate "
                         "temperature 1.0 -> 0.2 over training (eval at "
                         "0.2); use only after the v1 smoke stalls")
    ap.add_argument("--frozen-gate", action="store_true",
                    help="DIAGNOSTIC ONLY, not the headline: fix the input "
                         "gate at 1.0 (every token counts) to test whether "
                         "the adder + head can solve parity when the wiring "
                         "is given rather than learned")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, d=args.d, k=args.k,
        train_len=args.train_len, eval_lens=tuple(args.eval_lens),
        tau_anneal=args.tau_anneal, frozen_gate=args.frozen_gate,
        seed=args.seed)
