"""Periodic checkpointing + resume for the torch_lab trainers.

Approved by Thomas 2026-11-17 ~21:57 EST as a reliability fix (VM deaths /
SIGTERMs kept killing long runs with no way back except a full restart).

Design
-------
* Checkpoints live in <workspace-root>/checkpoints/ — the same CKPT dir the
  trainers already use for their final pass-only saves (ROOT is resolved
  from this file's location, never from the cwd).
* Periodic files are named ``{prefix}-step{N}.pt`` and hold model state,
  optimizer state, the step, and an optional ``extra`` dict (e.g. an EMA
  shadow copy, a scheduler state, a probe trajectory).
* Writes are atomic: write to a ``.tmp`` sibling, then rename. A SIGTERM
  mid-write can never leave a half-written checkpoint behind — the worst
  case is a stale ``.tmp`` file, which ``latest()`` ignores.
* ``prune()`` keeps the N newest periodic files for a prefix (default 2)
  and deletes older ones, so the checkpoints dir does not grow unbounded.
  Final pass-only saves (``comp70-gate.pt`` etc.) are NOT periodic files
  and are never pruned by this module.

Wiring contract (for the trainer that uses this — NOT wired in yet)
--------------------------------------------------------------------
* Add ``--resume`` (resume from the latest ``{prefix}-step*.pt`` if one
  exists, else start fresh) and ``--ckpt-interval`` (default 1000).
  Pass the run's total steps as ``before_step`` to ``latest()`` so a
  short run never resumes from a checkpoint past its own step count
  (a 200-step smoke resuming from a step-1500 checkpoint executes
  zero steps and used to crash on the empty loss list).
* In the training loop, after each optimiser step call
  ``periodic_save(prefix, model, optimizer, step, interval, extra=...)``.
* On resume, restore model + optimizer (+ ``extra``) and continue the
  loop from ``step + 1``. The cosine schedule / tau anneal must be
  rebuilt from the restored step, not from 0 — a resumed run that
  re-anneals from scratch silently changes the training it claims to
  continue. Log the resumed step in the result JSON (``resumed_from``).
* Smoke runs (200 steps) need no periodic saves — the interval only
  fires at multiples of it, and a 200-step run never reaches 500.
"""

import re
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CKPT = ROOT / "checkpoints"

_STEP_RE = re.compile(r"-step(\d+)\.pt$")


def _step_of(path: Path) -> int:
    m = _STEP_RE.search(path.name)
    return int(m.group(1)) if m else -1


def periodic_path(prefix: str, step: int) -> Path:
    """Full path for one periodic checkpoint, e.g. comp77-gate-step1500.pt."""
    return CKPT / f"{prefix}-step{step}.pt"


def save(path: Path, model, optimizer, step: int, extra=None) -> Path:
    """Save model + optimizer + step atomically (temp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "step": int(step),
        "extra": extra or {},
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # atomic on the same filesystem
    return path


def load(path: Path, model, optimizer=None):
    """Restore model (+ optimizer) from a checkpoint. Returns (step, extra)."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state_dict"])
    if optimizer is not None and payload.get("optimizer_state") is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    return int(payload["step"]), payload.get("extra", {})


def latest(prefix: str, before_step=None):
    """Newest periodic checkpoint for a prefix, or None if there is none.

    Only ``{prefix}-step{N}.pt`` files count; ``.tmp`` files and final
    pass-only saves are ignored.

    ``before_step`` (a run's total step count): only checkpoints saved
    strictly before that step are eligible. Without it, a short run
    (e.g. a 200-step smoke) could resume from a checkpoint saved by a
    longer run past its own step count (e.g. step 1500) and then execute
    zero steps — the training loop is empty and the result computation
    divides by zero. Pass the run's total steps and such checkpoints
    are skipped; the run starts fresh instead.
    """
    CKPT.mkdir(parents=True, exist_ok=True)
    cands = [p for p in CKPT.glob(f"{prefix}-step*.pt") if _step_of(p) >= 0]
    if before_step is not None:
        cands = [p for p in cands if _step_of(p) < before_step]
    if not cands:
        return None
    return max(cands, key=_step_of)


def mean_last(values, n=50):
    """Mean of the last ``n`` values, or NaN when there are none.

    Belt-and-braces for the result computation: a run that executes
    zero training steps (e.g. resumed at its own final step) must not
    crash on ``sum([]) / len([])``. With the ``before_step`` guard in
    ``latest()`` that cannot happen via resume, but the result line
    should still not be the thing that explodes.
    """
    tail = list(values)[-n:] if values else []
    return float(sum(tail) / len(tail)) if tail else float("nan")


def prune(prefix: str, keep: int = 2) -> list:
    """Delete all but the ``keep`` newest periodic checkpoints. Returns the
    deleted paths (empty list if nothing was pruned)."""
    CKPT.mkdir(parents=True, exist_ok=True)
    cands = sorted(
        [p for p in CKPT.glob(f"{prefix}-step*.pt") if _step_of(p) >= 0],
        key=_step_of,
    )
    doomed = cands[: max(0, len(cands) - keep)]
    for p in doomed:
        p.unlink(missing_ok=True)
    return doomed


def periodic_save(prefix: str, model, optimizer, step: int, interval: int = 1000,
                  extra=None):
    """Save + prune when ``step`` is a multiple of ``interval``.

    Returns the saved path, or None when this step is not a save step.
    No-op for step 0 (there is nothing to resume from yet).
    """
    if interval <= 0 or step <= 0 or step % interval != 0:
        return None
    path = save(periodic_path(prefix, step), model, optimizer, step, extra=extra)
    prune(prefix, keep=2)
    return path
