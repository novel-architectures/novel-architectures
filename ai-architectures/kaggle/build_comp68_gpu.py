"""Generate train_comp68_joint_gpu.py from train_comp68_joint.py by
mechanical transformation. Every replacement asserts its pattern was
found, so a drift in the CPU file fails loudly instead of silently
producing a CPU-fallback bundle (the LoL lesson).

Device handling added:
- run(..., device="cuda"): model.to(dev), batches .to(dev), gold .to(dev),
  zero-scalars created on logits.device.
- _eval_task uses module-global _DEV (set by run()).
- _stack_diag_gpu: _stack_diag from train_comp68.py with batch moves.
- Result JSON gains device/device_name/tf32 fields and a -d128 suffix.
"""
import re
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent / "prototypes" / "torch_lab"


def must_replace(src, old, new, count=1):
    n = src.count(old)
    assert n == count, f"pattern found {n}x (expected {count}x): {old[:90]!r}"
    return src.replace(old, new)


def main():
    src = (LAB / "train_comp68_joint.py").read_text()

    # --- header: GPU docstring, drop the CPU thread pin ---
    src = re.sub(r'^""".*?"""', '''"""Train + evaluate candidate 68 JOINT headline on GPU (Kaggle track).

Mechanically generated from train_comp68_joint.py by
build_comp68_gpu.py — same trainer, same teacher-forcing schedule
(p_tf 1.0 -> 0 over steps 0-600), aux action CE (w_act cosine 1.0
-> 0 over steps 0-1200), entropy floor 0.5*max(0, 0.5-H) while tau
> 0.5, same three-backward gradient assembly — plus device moves
(model + every batch + gold actions to DEVICE) and device/TF32
fields in the result JSON. Result file gains a -d128 suffix when
d != 64 so it never collides with the d=64 JSON.
"""''', src, count=1, flags=re.DOTALL)
    src = must_replace(
        src,
        "import torch\ntorch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster\n",
        "import torch\n")

    # --- imports: drop _stack_diag (replaced by the GPU copy below) ---
    src = must_replace(
        src,
        "from train_comp68 import _gold_actions, _ctrl_entropy, _stack_diag",
        "from train_comp68 import _gold_actions, _ctrl_entropy")

    # --- module-global device for _eval_task ---
    src = must_replace(
        src,
        'SHARED_PREFIXES = ("emb.",)  # 59: embedding only is shared',
        '_DEV = torch.device("cpu")  # set by run(); _eval_task moves batches here\n\n'
        'SHARED_PREFIXES = ("emb.",)  # 59: embedding only is shared')

    # --- _stack_diag_gpu: extract from train_comp68.py, transform ---
    t68 = (LAB / "train_comp68.py").read_text()
    m = re.search(r"(def _stack_diag\(model, batch=64\):.*?)\n\n\ndef _save_ckpt",
                  t68, flags=re.DOTALL)
    assert m, "_stack_diag not found in train_comp68.py"
    diag = m.group(1)
    diag = diag.replace("def _stack_diag(model, batch=64):",
                        "def _stack_diag_gpu(model, batch=64, dev=None):")
    diag = diag.replace(
        '"""Stack diagnostics on held-out rcopy batches (eval, tau 0.1):',
        '"""GPU copy of _stack_diag (train_comp68.py): same diagnostics,\n    batches moved to dev. Stack diagnostics on held-out rcopy batches (eval, tau 0.1):')
    n = diag.count('x, y, mask = get_batch("rcopy", batch, seed=90000 + i)')
    assert n == 2, f"_stack_diag get_batch lines: {n}"
    diag = diag.replace(
        'x, y, mask = get_batch("rcopy", batch, seed=90000 + i)',
        'x, y, mask = get_batch("rcopy", batch, seed=90000 + i)\n'
        '            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)')
    src = must_replace(
        src,
        'def _train_batch(task, batch, step, train_len):',
        diag + '\n\n\ndef _train_batch(task, batch, step, train_len):')

    # --- _eval_task: move batches to _DEV ---
    src = must_replace(
        src,
        '            logits = model(x, task)\n            losses.append(masked_ce(logits, y, mask).item())',
        '            x, y, mask = x.to(_DEV), y.to(_DEV), mask.to(_DEV)\n'
        '            logits = model(x, task)\n'
        '            losses.append(masked_ce(logits, y, mask).item())')

    # --- run(): device param + setup + model move ---
    src = must_replace(
        src,
        "def run(steps=2000, batch=64, seed=0, d=64, k=6, lr=2e-3,\n"
        "        max_depth=32, key_dim=16, val_dim=16, push_dim=16, train_len=16,\n"
        "        eval_lens=(16, 32, 64)):",
        "def run(steps=2000, batch=64, seed=0, d=64, k=6, lr=2e-3,\n"
        "        max_depth=32, key_dim=16, val_dim=16, push_dim=16, train_len=16,\n"
        "        eval_lens=(16, 32, 64), device=\"cuda\"):")
    src = must_replace(
        src,
        "    torch.manual_seed(seed)\n"
        "    model = Comp68Model(d=d, k=k, key_dim=key_dim, val_dim=val_dim,\n"
        "                        max_depth=max_depth, push_dim=push_dim)",
        "    torch.manual_seed(seed)\n"
        "    global _DEV\n"
        "    dev = torch.device(device)\n"
        "    _DEV = dev\n"
        "    model = Comp68Model(d=d, k=k, key_dim=key_dim, val_dim=val_dim,\n"
        "                        max_depth=max_depth, push_dim=push_dim)\n"
        "    model.to(dev)\n"
        "    pdev = next(model.parameters()).device\n"
        "    print(f\"MODEL DEVICE: {pdev} (requested {dev}) \"\n"
        "          f\"params={model.n_params()} d={d}\", flush=True)\n"
        "    # NB: torch.device(\"cuda\") != torch.device(\"cuda:0\") —\n"
        "    # compare type + index (None index = any index of that type).\n"
        "    assert pdev.type == dev.type and (dev.index is None\n"
        "                                      or pdev.index == dev.index), \\\n"
        "        f\"model not on {dev} (got {pdev}) — abort\"")

    # --- training loop: batch + gold moves ---
    src = must_replace(
        src,
        "            x, y, mask = _train_batch(task, batch, step, train_len)",
        "            x, y, mask = _train_batch(task, batch, step, train_len)\n"
        "            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)")
    src = must_replace(
        src,
        "                if gold is None or gold.shape[1] != x.shape[1]:\n"
        "                    gold = _gold_actions(batch, x.shape[1])",
        "                if gold is None or gold.shape[1] != x.shape[1]:\n"
        "                    gold = _gold_actions(batch, x.shape[1]).to(dev)")
    src = must_replace(
        src,
        "                l_act = torch.zeros((), dtype=logits.dtype)\n"
        "                h_mean = torch.zeros((), dtype=logits.dtype)",
        "                l_act = torch.zeros((), dtype=logits.dtype,\n"
        "                                  device=logits.device)\n"
        "                h_mean = torch.zeros((), dtype=logits.dtype,\n"
        "                                   device=logits.device)")
    src = must_replace(
        src,
        "                else:\n"
        "                    l_ent = torch.zeros((), dtype=logits.dtype)",
        "                else:\n"
        "                    l_ent = torch.zeros((), dtype=logits.dtype,\n"
        "                                       device=logits.device)")

    # --- diagnostics: batch moves ---
    src = must_replace(
        src,
        "        x, y, mask = batch_parity(8, length=32, seed=99999)",
        "        x, y, mask = batch_parity(8, length=32, seed=99999)\n"
        "        x, y, mask = x.to(dev), y.to(dev), mask.to(dev)")
    n = src.count('x, y, mask = get_batch("rcopy", batch, seed=90000 + i)\n'
                  '            model.eval()\n'
                  '            _ = model(x, "rcopy")\n'
                  '            depths.append(stack_layers[0].last_mean_depth)')
    assert n == 1, f"rcopy diag block: {n}"
    src = must_replace(
        src,
        '            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)\n'
        '            model.eval()\n'
        '            _ = model(x, "rcopy")\n'
        '            depths.append(stack_layers[0].last_mean_depth)',
        '            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)\n'
        '            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)\n'
        '            model.eval()\n'
        '            _ = model(x, "rcopy")\n'
        '            depths.append(stack_layers[0].last_mean_depth)')
    n = src.count('x, y, mask = get_batch("mqar", batch, seed=90000 + i,\n'
                  '                                   n_pairs=8, n_queries=8)')
    assert n == 1, f"mqar diag get_batch lines: {n}"
    src = must_replace(
        src,
        '            x, y, mask = get_batch("mqar", batch, seed=90000 + i,\n'
        '                                   n_pairs=8, n_queries=8)',
        '            x, y, mask = get_batch("mqar", batch, seed=90000 + i,\n'
        '                                   n_pairs=8, n_queries=8)\n'
        '            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)')
    src = must_replace(
        src,
        "    result.update(_stack_diag(model, batch))",
        "    result.update(_stack_diag_gpu(model, batch, dev))")

    # --- result: device fields + -d128 suffix ---
    src = must_replace(
        src,
        '        "params": model.n_params(),\n'
        '        "seconds": round(time.time() - t0, 1),',
        '        "params": model.n_params(),\n'
        '        "seconds": round(time.time() - t0, 1),\n'
        '        "device": str(dev),\n'
        '        "device_name": (torch.cuda.get_device_name(0)\n'
        '                        if dev.type == "cuda" else "cpu"),\n'
        '        "cuda_available": torch.cuda.is_available(),\n'
        '        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,\n'
        '        "tf32_cudnn": torch.backends.cudnn.allow_tf32,\n'
        '        "torch_version": torch.__version__,')
    src = must_replace(
        src,
        '    suffix = ""\n'
        '    if steps != 2000:\n'
        '        suffix += f"-s{steps}"\n'
        '    if seed != 0:\n'
        '        suffix += f"-seed{seed}"',
        '    suffix = ""\n'
        '    if d != 64:\n'
        '        suffix += f"-d{d}"\n'
        '    if steps != 2000:\n'
        '        suffix += f"-s{steps}"\n'
        '    if seed != 0:\n'
        '        suffix += f"-seed{seed}"')

    # --- __main__: --d and --device ---
    src = must_replace(
        src,
        '    ap.add_argument("--seed", type=int, default=0)\n'
        '    args = ap.parse_args()\n'
        '    run(steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed)',
        '    ap.add_argument("--seed", type=int, default=0)\n'
        '    ap.add_argument("--d", type=int, default=64)\n'
        '    ap.add_argument("--device", default="cuda")\n'
        '    args = ap.parse_args()\n'
        '    run(steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed,\n'
        '        d=args.d, device=args.device)')

    out = LAB / "train_comp68_joint_gpu.py"
    out.write_text(src)
    print(f"wrote {out} ({len(src)} bytes)")


if __name__ == "__main__":
    sys.exit(main())
