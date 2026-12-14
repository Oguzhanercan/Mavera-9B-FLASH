"""Structural check of a downloaded release export (CPU only).

Usage:  FLASH_EXPORT_DIR=./Mavera-9B-FLASH/16k python -m pytest -q tests/test_release_export.py
Skipped when FLASH_EXPORT_DIR is not set.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

EXPORT_DIR = os.environ.get("FLASH_EXPORT_DIR")
pytestmark = pytest.mark.skipif(not EXPORT_DIR, reason="FLASH_EXPORT_DIR not set")

D, V_TARGET, N_AUX = 4096, 144000, 3
EXPECTED_SHAPES = {
    "fc.weight": (D, N_AUX * D),
    "layers.0.self_attn.q_proj.weight": (32 * 128, 2 * D),
    "layers.0.self_attn.k_proj.weight": (8 * 128, 2 * D),
    "layers.0.self_attn.v_proj.weight": (8 * 128, 2 * D),
    "layers.0.self_attn.o_proj.weight": (D, 32 * 128),
    "layers.0.self_attn.q_norm.weight": (128,),
    "layers.0.self_attn.k_norm.weight": (128,),
    "layers.0.mlp.gate_proj.weight": (4096, D),
    "layers.0.mlp.up_proj.weight": (4096, D),
    "layers.0.mlp.down_proj.weight": (D, 4096),
    "layers.0.input_layernorm.weight": (D,),
    "layers.0.hidden_norm.weight": (D,),
    "layers.0.post_attention_layernorm.weight": (D,),
    "norm.weight": (D,),
}


def test_release_export_structure():
    from safetensors.torch import load_file

    root = Path(EXPORT_DIR or ".")
    cfg = json.loads((root / "config.json").read_text())
    vd = int(cfg["draft_vocab_size"])
    assert cfg["speculators_model_type"] == "eagle3"
    assert cfg["eagle_aux_hidden_state_layer_ids"] == [12, 24, 35]

    sd = load_file(str(root / "model.safetensors"))
    assert set(sd) == set(EXPECTED_SHAPES) | {"lm_head.weight", "t2d", "d2t"}
    for k, shape in EXPECTED_SHAPES.items():
        assert tuple(sd[k].shape) == shape, k
    assert sum(sd[k].numel() for k in EXPECTED_SHAPES) == 167_788_800

    assert tuple(sd["lm_head.weight"].shape) == (vd, D)
    t2d, d2t = sd["t2d"].bool(), sd["d2t"].long()
    assert t2d.shape == (V_TARGET,) and int(t2d.sum()) == vd
    # d2t is an offset table: target_id = draft_id + d2t[draft_id]
    assert torch.equal(torch.arange(vd) + d2t, torch.nonzero(t2d).squeeze(-1))
    assert bool(t2d[0] and t2d[1] and t2d[2])  # bos / eos / pad always draftable
