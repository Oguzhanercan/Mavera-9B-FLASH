"""Export FLASH-Head checkpoints to vLLM Speculators `Eagle3DraftModel` format.

Produces a self-contained HuggingFace directory containing:
  - `config.json` with `speculators_config`, `transformer_layer_config`, `draft_vocab_size`,
    and `eagle_aux_hidden_state_layer_ids`.
  - `model.safetensors` with `fc.weight`, `layers.0.*`, `norm.weight`, `embed_tokens.weight`,
    `lm_head.weight` (full or FR-Spec sliced), and `t2d`/`d2t` buffers when compressed.
  - Preserved Bilge `LICENSE`, `NOTICE`, and `TRADEMARK.md` attribution files when available.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from safetensors.torch import save_file

from flash_tr.modeling.flash_head import FlashHead
from flash_tr.modeling.vocab_mapping import VocabMapping


def export_to_speculators_eagle3(
    flash_head: FlashHead,
    output_dir: str | Path,
    *,
    verifier_name_or_path: str = "BILGEM-AI/Bilge-9B-base",
    verifier_embed_weight: Optional[torch.Tensor] = None,
    verifier_lm_head_weight: Optional[torch.Tensor] = None,
    vocab_mapping: Optional[VocabMapping] = None,
    speculative_tokens: int = 2,
    save_dtype: torch.dtype = torch.bfloat16,
    bilge_meta_dir: Optional[str | Path] = None,
    include_verifier_weights: bool = True,
) -> Dict[str, Any]:
    """Export FLASH-Head in vLLM `speculators` Eagle3 format and return export manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = flash_head.config

    draft_vocab_size = (
        vocab_mapping.draft_vocab_size if vocab_mapping is not None else cfg.vocab_size
    )
    use_compressed = vocab_mapping is not None and vocab_mapping.is_compressed

    transformer_layer_config = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": 1,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": cfg.max_position_embeddings,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_parameters": {"rope_theta": cfg.rope_theta, "rope_type": "default"},
        "rope_theta": cfg.rope_theta,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "sliding_window": None,
        "use_sliding_window": False,
        "tie_word_embeddings": False,
        "use_cache": True,
        "bos_token_id": cfg.bos_token_id,
        "eos_token_id": cfg.eos_token_id,
        "pad_token_id": cfg.pad_token_id,
        "dtype": str(save_dtype).replace("torch.", ""),
    }

    speculators_config_json = {
        "architectures": ["Eagle3DraftModel"],
        "model_type": "speculators",
        "speculators_model_type": "eagle3",
        "draft_vocab_size": draft_vocab_size,
        "norm_before_residual": cfg.norm_before_residual,
        "norm_before_fc": False,
        "fc_norm": cfg.fc_norm,
        "norm_output": cfg.norm_output,
        "embed_requires_grad": False,
        "target_hidden_size": cfg.hidden_size,
        "eagle_aux_hidden_state_layer_ids": list(cfg.aux_layer_ids),
        "transformer_layer_config": transformer_layer_config,
        "speculators_config": {
            "algorithm": "eagle3",
            "default_proposal_method": "greedy",
            "proposal_methods": [
                {
                    "proposal_type": "greedy",
                    "speculative_tokens": int(speculative_tokens),
                }
            ],
            "verifier": {
                "name_or_path": verifier_name_or_path,
                "architectures": ["Qwen3ForCausalLM"],
            },
        },
        "flash_tr_metadata": {
            "shared_frozen_lm_head": cfg.shared_frozen_lm_head,
            "qk_norm": cfg.qk_norm,
            "aux_layer_ids_convention": "vllm_pre_layer_and_hf_hidden_states_index",
            "compressed_vocab": use_compressed,
            "train_vocab_coverage": vocab_mapping.train_coverage if vocab_mapping else 1.0,
        },
    }

    (out / "config.json").write_text(
        json.dumps(speculators_config_json, indent=2), encoding="utf-8"
    )

    # Assemble safetensors state dict
    tensors: Dict[str, torch.Tensor] = {}
    for name, param in flash_head.state_dict().items():
        if name.startswith("rotary_emb."):
            continue
        tensors[name] = param.detach().to(device="cpu", dtype=save_dtype).contiguous()

    if use_compressed and vocab_mapping is not None:
        tensors["t2d"] = vocab_mapping.t2d.detach().to(device="cpu", dtype=torch.bool).contiguous()
        tensors["d2t"] = vocab_mapping.d2t.detach().to(device="cpu", dtype=torch.long).contiguous()

    if include_verifier_weights:
        if verifier_embed_weight is not None:
            tensors["embed_tokens.weight"] = (
                verifier_embed_weight.detach().to(device="cpu", dtype=save_dtype).contiguous()
            )
        if verifier_lm_head_weight is not None:
            w_lm = (
                vocab_mapping.slice_lm_head(verifier_lm_head_weight)
                if use_compressed and vocab_mapping is not None
                else verifier_lm_head_weight
            )
            tensors["lm_head.weight"] = w_lm.detach().to(device="cpu", dtype=save_dtype).contiguous()

    weights_path = out / "model.safetensors"
    save_file(tensors, str(weights_path))

    # Preserve Bilge license / attribution files
    if bilge_meta_dir is not None:
        meta_path = Path(bilge_meta_dir)
        for fname in ("LICENSE", "NOTICE", "TRADEMARK.md"):
            src = meta_path / fname
            if src.exists():
                shutil.copy2(src, out / fname)

    manifest = {
        "output_dir": str(out),
        "weights_file": str(weights_path),
        "weights_size_mb": round(weights_path.stat().st_size / (1024**2), 2),
        "num_tensors": len(tensors),
        "tensor_keys": sorted(tensors.keys()),
        "draft_vocab_size": draft_vocab_size,
        "aux_layer_ids": list(cfg.aux_layer_ids),
    }
    (out / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
