"""Locked inference and generation configuration for PROJECT FLASH-TR.

Enforces `repetition_penalty = 1.0` and neutralizes any inherited Hugging Face
`generation_config.json` defaults so Bilge-9B-base never suffers silent
repetition-penalty or sampling drift.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


LOCKED_REPETITION_PENALTY = 1.0


def build_locked_generate_kwargs(
    *,
    max_new_tokens: int,
    pad_token_id: int,
    eos_token_id: Any,
    do_sample: bool = False,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    repetition_penalty: float = LOCKED_REPETITION_PENALTY,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Return explicit `model.generate(...)` kwargs overriding inherited HF defaults."""
    if float(repetition_penalty) != 1.0:
        raise ValueError(
            f"Refusing repetition_penalty={repetition_penalty}; must be locked to 1.0 "
            "to avoid Bilge-9B generation degradation."
        )
    kw: Dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(do_sample),
        "repetition_penalty": 1.0,
        "pad_token_id": int(pad_token_id),
        "eos_token_id": eos_token_id,
        "use_cache": bool(use_cache),
    }
    if do_sample:
        kw["temperature"] = float(0.7 if temperature is None else temperature)
        kw["top_p"] = float(0.9 if top_p is None else top_p)
    else:
        kw["temperature"] = None
        kw["top_p"] = None
        kw["top_k"] = None
    return kw


def sanitize_model_generation_config(model: Any) -> Dict[str, Any]:
    """Neutralize inherited HF generation_config fields in-place and return before/after."""
    before: Dict[str, Any] = {}
    after: Dict[str, Any] = {}
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        before = gen_cfg.to_dict()
        gen_cfg.repetition_penalty = 1.0
        gen_cfg.do_sample = False
        gen_cfg.temperature = None
        gen_cfg.top_p = None
        gen_cfg.top_k = None
        after = gen_cfg.to_dict()
    return {"inherited_generation_config": before, "locked_generation_config": after}


def capture_provenance(model: Any, tokenizer: Any, model_id: str) -> Dict[str, Any]:
    """Capture verified model revision, architecture properties, and locked gen config."""
    cfg = getattr(model, "config", None)
    gen_info = sanitize_model_generation_config(model)
    return {
        "model_id": model_id,
        "model_commit_hash": getattr(cfg, "_commit_hash", None) if cfg else None,
        "architectures": getattr(cfg, "architectures", None) if cfg else None,
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None) if cfg else None,
        "hidden_size": getattr(cfg, "hidden_size", None) if cfg else None,
        "intermediate_size": getattr(cfg, "intermediate_size", None) if cfg else None,
        "vocab_size": getattr(cfg, "vocab_size", None) if cfg else None,
        "num_attention_heads": getattr(cfg, "num_attention_heads", None) if cfg else None,
        "num_key_value_heads": getattr(cfg, "num_key_value_heads", None) if cfg else None,
        "head_dim": getattr(cfg, "head_dim", None) if cfg else None,
        "rms_norm_eps": getattr(cfg, "rms_norm_eps", None) if cfg else None,
        "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", None) if cfg else None,
        "transformers_version_model": getattr(cfg, "transformers_version", None) if cfg else None,
        "dtype": str(getattr(model, "dtype", None)),
        "attn_implementation": getattr(cfg, "_attn_implementation", None) if cfg else None,
        "tokenizer": {
            "vocab_size": len(tokenizer),
            "bos_token": tokenizer.bos_token,
            "bos_token_id": tokenizer.bos_token_id,
            "eos_token": tokenizer.eos_token,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token": tokenizer.pad_token,
            "pad_token_id": tokenizer.pad_token_id,
            "padding_side": tokenizer.padding_side,
        },
        **gen_info,
    }
