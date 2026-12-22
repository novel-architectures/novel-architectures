"""Train + evaluate candidate 71 (Answer-Disagreement-Gated Latent
Reset TRM, matrix 22).

Host trm_attn exactly ([TRMLayer r=3, attn], ~108k) with the TRM
layer replaced by ADRTRMLayer. No new parameters: the detector
reads answer distributions through the model's own output head
on the intermediate latents (p1 after iteration 1, p2 after
iteration 2); D_t = total variation between p1 and p2 at each
query position; c = argmax D_t; the latent resets to zero past
c; one more iteration rebuilds it (total 3 = control's R, no
compute confound). Loss = task loss only (no aux loss — 69's
aux head is gone with the inverted signal). AdamW lr 2e-3,
2000 steps, seed 0 AND seed 1 for the switch headline.

Falsifier (spec 71): detector PROBE first — the model trains
EXACTLY as trm_attn (reset skipped, detector logs only), 2000
steps, switch, seed 1 (trm_attn's adapting seed, 82.4%): hit
rate >= 80% (argmax D_t within +/-1 of the gold first-post-flip
query position 22; chance 3/8 = 37.5%). If the probe fails,
KILLED at the probe — no reset variant is built, no switch
headline is run. If it passes: switch headline 2000 steps per
seed — overall >= 80% BOTH seeds, part-2 >= 75% AND part-1
>= 80% both seeds, change-point hit rate >= 80% both seeds,
reset-disabled ablation (same weights, reset off, eval only)
within +/-5 pts of the same-seed trm_attn control (42.1% seed 0
/ 82.4% seed 1). MQAR guard >= 80% at 2000 steps, seed 0
(trm_attn: 86.5%).

Smoke (reset variant only, after the probe passes): switch,
200 steps. Criteria: finite loss, the reset fires on > 50% of
eval rows (c < T-1, i.e. there is latent past c to zero — a
detector stuck on the last query position never fires), c takes
>= 2 distinct values across eval rows (a detector stuck on one
position is a build failure), change-point hit rate >= 50%
(above the 37.5% chance).

Usage:
  python3 train_trm_adr.py --task switch --steps 2000 --seed 1 --probe-only   (detector probe)
  python3 train_trm_adr.py --task switch --steps 200    (reset-variant smoke)
  python3 train_trm_adr.py --task switch --steps 2000   (headline seed 0)
  python3 train_trm_adr.py --task switch --steps 2000 --seed 1
  python3 train_trm_adr.py --task mqar --steps 2000     (MQAR guard, seed 0)

Writes ../results/torch-trm_adr-<task>[-sN][-seedN][-probe].json.
Checkpoints (local only, NOT synced) live in
../checkpoints/trm_adr-<task>[-seedN][-probe].pt.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from tasks import get_batch
from train import masked_acc, masked_ce
from trm_adr import ADRModel

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"


def _eval(model, task, batch, n_batches=10, no_reset=False):
    """Held-out eval on fresh batches (seeds 90000+i, as train.py).
    Returns overall acc, eval loss, and (switch only) part-1 acc,
    part-2 acc, change-point hit rate vs the gold first-post-flip
    query position (flip index + 1, computed from the batch — not
    hard-coded), the D histogram over query positions, mean D at
    the gold position vs elsewhere, answer entropy per query
    position, reset-fires fraction, and z_delta."""
    adr = model.adr
    adr.no_reset = no_reset
    model.eval()
    accs, losses = [], []
    p1_accs, p2_accs, hits, margins, zds = [], [], [], [], []
    c_hist = {}
    d_sums, d_counts = None, 0
    ent_sums = None
    fires, c_all = 0, 0
    gold_pos = None
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = get_batch(task, batch, seed=90000 + i)
            logits = model(x, mask)
            losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
            zds.append(adr.last_z_delta)
            if task == "switch":
                flip_pos = (x == 62).nonzero(as_tuple=True)[1]
                flip = int(flip_pos[0])
                gold = flip + 1  # first post-flip query position
                gold_pos = gold
                pos = torch.arange(x.shape[1]).unsqueeze(0)
                m1 = mask * (pos < flip).float()
                m2 = mask * (pos > flip).float()
                p1_accs.append(masked_acc(logits, y, m1))
                p2_accs.append(masked_acc(logits, y, m2))
                c = adr.last_change_point
                if c is not None:
                    hits.append(float(
                        ((c - gold).abs() <= 1).float().mean()))
                    for v in c.tolist():
                        c_hist[str(v)] = c_hist.get(str(v), 0) + 1
                    fires += int((c < x.shape[1] - 1).sum())
                    c_all += int(c.numel())
                margins.append(adr.last_disagreement_margin)
                if adr.last_disagreement is not None:
                    d = adr.last_disagreement  # (B, nq), -inf padded
                    d0 = torch.where(torch.isfinite(d), d,
                                     torch.zeros_like(d))
                    d_sums = (d0.sum(dim=0) if d_sums is None
                              else d_sums + d0.sum(dim=0))
                    d_counts += d.shape[0]
                if adr.last_answer_entropy_per_pos is not None:
                    e = adr.last_answer_entropy_per_pos
                    ent_sums = (e.sum(dim=0) if ent_sums is None
                                else ent_sums + e.sum(dim=0))
    adr.no_reset = False
    out = {
        "heldout_accuracy": float(sum(accs) / len(accs)),
        "eval_loss": float(sum(losses) / len(losses)),
        "z_delta": float(sum(zds) / len(zds)),
    }
    if task == "switch":
        out["switch_part1_accuracy"] = float(sum(p1_accs) / len(p1_accs))
        out["switch_part2_accuracy"] = float(sum(p2_accs) / len(p2_accs))
        out["changepoint_hit_rate"] = float(sum(hits) / len(hits))
        out["changepoint_gold_position"] = gold_pos
        out["disagreement_margin"] = float(sum(margins) / len(margins))
        out["changepoint_histogram"] = c_hist
        out["reset_fires_frac"] = (fires / c_all) if c_all else 0.0
        out["distinct_changepoints"] = len(c_hist)
        modal = max(c_hist.values()) if c_hist else 0
        out["modal_changepoint_frac"] = (
            modal / c_all) if c_all else 0.0
        if d_sums is not None and d_counts:
            mean_d = (d_sums / d_counts).tolist()
            out["mean_disagreement_per_query_position"] = [
                round(v, 4) for v in mean_d]
            # Gold index: query positions are 17-20, 22-25 in the
            # standard layout; find gold_pos in the first batch's
            # query positions (read from the mask, not hard-coded).
            x0, _, mask0 = get_batch(task, batch, seed=90000)
            qpos0 = (mask0[0] > 0).nonzero(as_tuple=True)[0].tolist()
            if gold_pos in qpos0:
                gi = qpos0.index(gold_pos)
                others = [v for j, v in enumerate(mean_d) if j != gi]
                out["mean_disagreement_at_gold"] = round(mean_d[gi], 4)
                out["mean_disagreement_elsewhere"] = round(
                    sum(others) / len(others), 4) if others else 0.0
            out["query_positions"] = qpos0
        if ent_sums is not None and d_counts:
            out["mean_answer_entropy_per_query_position"] = [
                round(v, 4) for v in (ent_sums / d_counts).tolist()]
    return out


def run(task, steps, batch, lr, seed, probe_only=False):
    torch.manual_seed(seed)
    vocab = 64
    model = ADRModel(vocab, d=64)
    model.adr.no_reset = probe_only
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    for step in range(steps):
        x, y, mask = get_batch(task, batch, seed=1000 + step)
        logits = model(x, mask)
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.3f} "
                  f"margin {model.adr.last_disagreement_margin:.3f} "
                  f"ent {model.adr.last_answer_entropy:.3f} "
                  f"z_delta {model.adr.last_z_delta:.3f}",
                  flush=True)
    secs = time.time() - t0
    result = {
        "model": "trm_adr", "candidate": 71, "task": task,
        "steps": steps, "batch": batch, "seed": seed, "d": 64,
        "params": model.n_params(),
        "seconds": round(secs, 1),
        "probe_only": probe_only,
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
    }
    result.update(_eval(model, task, batch))
    if task == "switch":
        # Reset-disabled ablation: same trained weights, reset off.
        abl = _eval(model, task, batch, no_reset=True)
        result["ablation_no_reset_accuracy"] = abl["heldout_accuracy"]
        result["ablation_no_reset_part1"] = abl["switch_part1_accuracy"]
        result["ablation_no_reset_part2"] = abl["switch_part2_accuracy"]
        result["ablation_no_reset_hit_rate"] = abl["changepoint_hit_rate"]
    if probe_only and task == "switch" and steps == 2000:
        hit = result["changepoint_hit_rate"]
        result["probe_pass"] = bool(hit >= 0.80)
        result["probe_bar"] = "hit rate >= 80% (chance 37.5%)"
    if steps == 200 and task == "switch" and not probe_only:
        hit = result["changepoint_hit_rate"]
        fires = result["reset_fires_frac"]
        distinct = result["distinct_changepoints"]
        ok = (math.isfinite(result["final_train_loss"])
              and fires > 0.50 and distinct >= 2 and hit >= 0.50)
        result["smoke_pass"] = bool(ok)
        result["smoke_hit_rate_ge_50pct"] = bool(hit >= 0.50)
        result["smoke_reset_fires_gt_50pct"] = bool(fires > 0.50)
        result["smoke_changepoint_varies"] = bool(distinct >= 2)
    if steps == 2000:
        CKPT.mkdir(parents=True, exist_ok=True)
        tag = f"trm_adr-{task}{'-seed' + str(seed) if seed else ''}"
        if probe_only:
            tag += "-probe"
        path = CKPT / f"{tag}.pt"
        torch.save({"state_dict": model.state_dict(), "seed": seed}, path)
        result["checkpoint"] = str(path) + " (local only)"
    suffix = ""
    if steps != 2000:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if probe_only:
        suffix += "-probe"
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"torch-trm_adr-{task}{suffix}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["switch", "mqar"], default="switch")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args()
    run(args.task, args.steps, args.batch, args.lr, args.seed,
        probe_only=args.probe_only)
