"""FR-Spec frequency-ranked speculative vocabulary compression (`t2d` / `d2t`).

Follows exact `vllm-project/speculators` and `EAGLE-3` conventions:
  - `t2d`: boolean tensor `[target_vocab_size]`, True for selected top-V_d tokens.
  - `d2t`: int64 tensor `[draft_vocab_size]`, offset `used_tokens[i] - i` so that
           `target_token_id = draft_token_id + d2t[draft_token_id]`.
  - Sliced frozen readout: `W_draft = W_target[t2d, :]` (no retraining required).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch


@dataclass
class VocabMapping:
    target_vocab_size: int
    draft_vocab_size: int
    t2d: Optional[torch.Tensor]  # [target_vocab_size] bool (None if full vocab)
    d2t: Optional[torch.Tensor]  # [draft_vocab_size] int64 offset (None if full vocab)
    train_coverage: float
    always_included_ids: Tuple[int, ...] = (0, 1, 2)

    @property
    def is_compressed(self) -> bool:
        return self.t2d is not None and self.d2t is not None

    def draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        if not self.is_compressed:
            return draft_ids
        d2t = self.d2t.to(device=draft_ids.device)
        return draft_ids + d2t[draft_ids]

    def slice_lm_head(self, target_lm_head_weight: torch.Tensor) -> torch.Tensor:
        if not self.is_compressed:
            return target_lm_head_weight
        return target_lm_head_weight[self.t2d.to(device=target_lm_head_weight.device), :].contiguous()

    def measure_coverage(self, token_sequences: Iterable[Sequence[int]]) -> Dict[str, float]:
        total = 0
        covered = 0
        t2d_cpu = self.t2d.cpu().tolist() if self.is_compressed else None
        for seq in token_sequences:
            for tid in seq:
                if 0 <= tid < self.target_vocab_size:
                    total += 1
                    if t2d_cpu is None or t2d_cpu[tid]:
                        covered += 1
        return {
            "total_tokens": total,
            "covered_tokens": covered,
            "coverage": covered / max(1, total),
        }

    def save(self, out_dir: str | Path) -> Path:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            "target_vocab_size": self.target_vocab_size,
            "draft_vocab_size": self.draft_vocab_size,
            "is_compressed": self.is_compressed,
            "train_coverage": self.train_coverage,
            "always_included_ids": list(self.always_included_ids),
        }
        (d / "vocab_mapping_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.is_compressed:
            torch.save({"t2d": self.t2d.cpu(), "d2t": self.d2t.cpu()}, d / "vocab_mapping.pt")
        return d

    @classmethod
    def load(cls, out_dir: str | Path) -> "VocabMapping":
        d = Path(out_dir)
        meta = json.loads((d / "vocab_mapping_meta.json").read_text(encoding="utf-8"))
        if meta["is_compressed"]:
            tensors = torch.load(d / "vocab_mapping.pt", map_location="cpu", weights_only=True)
            t2d, d2t = tensors["t2d"].to(torch.bool), tensors["d2t"].to(torch.long)
        else:
            t2d, d2t = None, None
        return cls(
            target_vocab_size=int(meta["target_vocab_size"]),
            draft_vocab_size=int(meta["draft_vocab_size"]),
            t2d=t2d,
            d2t=d2t,
            train_coverage=float(meta["train_coverage"]),
            always_included_ids=tuple(meta.get("always_included_ids", [0, 1, 2])),
        )


def build_frequency_ranked_mapping(
    token_counts: Counter,
    target_vocab_size: int,
    draft_vocab_size: int,
    always_include: Sequence[int] = (0, 1, 2),
) -> VocabMapping:
    """Build FR-Spec `t2d`/`d2t` mapping selecting top-`draft_vocab_size` tokens by frequency."""
    if draft_vocab_size >= target_vocab_size:
        return VocabMapping(
            target_vocab_size=target_vocab_size,
            draft_vocab_size=target_vocab_size,
            t2d=None,
            d2t=None,
            train_coverage=1.0,
            always_included_ids=tuple(always_include),
        )
    if draft_vocab_size <= 0:
        raise ValueError(f"draft_vocab_size must be positive, got {draft_vocab_size}")

    # Filter valid token IDs
    clean_counts = Counter(
        {int(tid): int(cnt) for tid, cnt in token_counts.items() if 0 <= int(tid) < target_vocab_size and cnt > 0}
    )
    total_freq = sum(clean_counts.values())

    selected: set[int] = set()
    for tid in always_include:
        if 0 <= tid < target_vocab_size and len(selected) < draft_vocab_size:
            selected.add(int(tid))

    for tid, _ in clean_counts.most_common():
        if len(selected) >= draft_vocab_size:
            break
        selected.add(tid)

    # Backfill deterministically with lowest unused token IDs if corpus had fewer unique tokens
    if len(selected) < draft_vocab_size:
        for tid in range(target_vocab_size):
            if tid not in selected:
                selected.add(tid)
                if len(selected) >= draft_vocab_size:
                    break

    used_tokens = sorted(selected)
    assert len(used_tokens) == draft_vocab_size

    covered_freq = sum(clean_counts.get(tid, 0) for tid in used_tokens)
    train_cov = covered_freq / max(1, total_freq)

    t2d = torch.zeros(target_vocab_size, dtype=torch.bool)
    t2d[used_tokens] = True
    d2t = torch.tensor([used_tokens[i] - i for i in range(draft_vocab_size)], dtype=torch.long)

    return VocabMapping(
        target_vocab_size=target_vocab_size,
        draft_vocab_size=draft_vocab_size,
        t2d=t2d,
        d2t=d2t,
        train_coverage=train_cov,
        always_included_ids=tuple(always_include),
    )
