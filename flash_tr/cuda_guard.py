"""Strict remote Colab CUDA guard and atomic checkpoint utilities (no silent fallback)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def verify_remote_cuda(expected_gpu: Optional[str] = None) -> Dict[str, Any]:
    """Fail fast if CUDA is missing or hardware does not match expected_gpu."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is NOT available on remote runtime (no CPU fallback allowed).")
    dev_name = torch.cuda.get_device_name(0)
    if expected_gpu and expected_gpu.lower() not in dev_name.lower():
        raise RuntimeError(
            f"GPU mismatch: expected {expected_gpu!r}, got {dev_name!r} (no silent fallback)."
        )
    # Real CUDA matmul check
    a = torch.randn((256, 256), device="cuda:0", dtype=torch.bfloat16)
    b = torch.randn((256, 256), device="cuda:0", dtype=torch.bfloat16)
    c = (a @ b).float().mean().item()
    if c != c:
        raise RuntimeError("CUDA matmul sanity check produced NaN.")
    torch.cuda.synchronize()
    props = torch.cuda.get_device_properties(0)
    return {
        "device_name": dev_name,
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }


def vram_snapshot() -> Dict[str, float]:
    """Return current and peak allocated/reserved VRAM in GB."""
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / (1024**3), 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / (1024**3), 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
    }


def append_metric(artifacts_dir: str | Path, record: Dict[str, Any]) -> None:
    p = Path(artifacts_dir) / "metrics.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(record)
    rec.setdefault("ts_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_save_checkpoint(
    state: Dict[str, Any],
    ckpt_dir: str | Path,
    step: int,
    name: Optional[str] = None,
    keep_last: int = 3,
) -> Path:
    d = Path(ckpt_dir)
    d.mkdir(parents=True, exist_ok=True)
    fname = name if name else f"ckpt_step_{step:06d}.pt"
    target = d / fname
    tmp = d / f".{fname}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, target)
    digest = sha256_file(target)
    latest = d / "latest.json"
    tmp_l = d / ".latest.json.tmp"
    tmp_l.write_text(
        json.dumps({"step": step, "filename": fname, "sha256": digest}),
        encoding="utf-8",
    )
    os.replace(tmp_l, latest)
    if name is None and keep_last > 0:
        all_ckpts = sorted(d.glob("ckpt_step_*.pt"))
        for old in all_ckpts[:-keep_last]:
            try:
                old.unlink()
            except Exception:
                pass
    return target
