"""Sequence packing and collation utilities with strict document-boundary & loss-mask tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch


@dataclass
class TokenizedDocument:
    input_ids: List[int]
    loss_mask: List[int]  # 1 for supervised tokens, 0 for prompt/ignored tokens
    domain: str
    doc_id: str
    training_mode: str = "continued_pretraining"  # "continued_pretraining" | "assistant_only_sft"


def pack_documents(
    docs: Sequence[TokenizedDocument],
    max_seq_len: int,
    pad_token_id: int = 2,
    eos_token_id: int = 1,
    append_eos: bool = False,
) -> List[Dict[str, torch.Tensor]]:
    """Pack tokenized documents into fixed-length chunks with exact `doc_ids` and `loss_mask`.

    Never merges two documents without incrementing `doc_id`, so Soft-MTP and EAGLE-3 TTT
    attention strictly isolate every document and never compute cross-document losses.
    """
    blocks: List[Dict[str, torch.Tensor]] = []
    cur_ids: List[int] = []
    cur_mask: List[int] = []
    cur_doc: List[int] = []
    next_doc_int = 0

    def _flush() -> None:
        nonlocal cur_ids, cur_mask, cur_doc, next_doc_int
        if not cur_ids:
            return
        pad_len = max_seq_len - len(cur_ids)
        ids = cur_ids + [pad_token_id] * pad_len
        mask = cur_mask + [0] * pad_len
        dids = cur_doc + [-1] * pad_len
        attn = [1] * len(cur_ids) + [0] * pad_len
        blocks.append(
            {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "loss_mask": torch.tensor(mask, dtype=torch.long),
                "doc_ids": torch.tensor(dids, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
            }
        )
        cur_ids, cur_mask, cur_doc = [], [], []
        next_doc_int = 0

    for doc in docs:
        ids = list(doc.input_ids)
        mask = list(doc.loss_mask)
        if append_eos and (not ids or ids[-1] != eos_token_id):
            ids.append(eos_token_id)
            mask.append(1)
        if len(ids) < 4:
            continue

        # Truncate overly long single document cleanly
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            mask = mask[:max_seq_len]

        if cur_ids and len(cur_ids) + len(ids) > max_seq_len:
            _flush()

        cur_ids.extend(ids)
        cur_mask.extend(mask)
        cur_doc.extend([next_doc_int] * len(ids))
        next_doc_int += 1

        if len(cur_ids) == max_seq_len:
            _flush()

    _flush()
    return blocks


def collate_packed_batch(items: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        key: torch.stack([it[key] for it in items], dim=0)
        for key in ("input_ids", "loss_mask", "doc_ids", "attention_mask")
    }
