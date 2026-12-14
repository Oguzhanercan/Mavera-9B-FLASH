"""Configuration dataclasses for PROJECT FLASH-TR."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple


@dataclass
class FlashHeadConfig:
    """Configuration for the EAGLE-3-compatible FLASH-Head drafter.

    All architectural defaults are verified against `BILGEM-AI/Bilge-9B-base`
    (`Qwen3ForCausalLM`, 36 layers, hidden_size=4096, vocab_size=144000,
    32 query heads, 8 KV heads, head_dim=128, rms_norm_eps=1e-6, rope_theta=1e6).
    """

    # Target model geometry
    hidden_size: int = 4096
    vocab_size: int = 144000
    num_target_layers: int = 36
    # Tap points in HF `outputs.hidden_states[i]` / vLLM `eagle_aux_hidden_state_layer_ids`
    # convention: index i in [1, num_target_layers - 1] is the pre-final-norm output of
    # 0-indexed decoder layer (i - 1) == residual stream immediately before layer i.
    # For 36-layer Bilge-9B-base: [12, 24, 35] = outputs of 0-indexed layers 11, 23, 34.
    aux_layer_ids: Tuple[int, ...] = (12, 24, 35)

    # Draft recurrent Transformer block geometry
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960
    qk_norm: bool = True  # Matches Qwen3DecoderEagle3FirstLayer in vllm-project/speculators
    norm_before_residual: bool = False
    fc_norm: bool = False  # Optional per-tap RMSNorm before fc fusion
    norm_output: bool = False  # Whether recurrent feedback uses post-norm hidden (Eagle 3.1)

    # Readout & vocabulary compression
    draft_vocab_size: int = 144000  # Full vocab during Soft-MTP; compressed via FR-Spec in F2
    shared_frozen_lm_head: bool = True
    pad_token_id: int = 2
    bos_token_id: int = 0
    eos_token_id: int = 1

    # Training-Time Test unrolling
    num_draft_steps: int = 2  # K=2 initially; scale to 3 only after positive acceptance/latency

    def to_dict(self) -> dict:
        d = asdict(self)
        d["aux_layer_ids"] = list(self.aux_layer_ids)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "FlashHeadConfig":
        d = dict(data)
        if "aux_layer_ids" in d:
            d["aux_layer_ids"] = tuple(int(x) for x in d["aux_layer_ids"])
        return cls(**d)


@dataclass
class SoftMTPConfig:
    """Configuration for Soft-MTP / Hard-MTP / Direct-KL training objective."""

    objective: str = "soft_mtp"  # "ntp" | "hard_mtp" | "soft_mtp" | "direct_kl"
    mtp_weight: float = 1.0
    horizon_weights: Optional[List[float]] = None  # If None, uniform 1/K
    fp32_routing: bool = True  # Compute straight-through coupling & CE grads in FP32
    ce_backend: str = "chunked"  # "naive" | "chunked" | "liger" | "cce"
    ce_chunk_size: int = 1024  # Token chunk size for memory-bounded exact linear CE
    ignore_index: int = -100
    include_ntp_loss: bool = True  # True for Track B & exact Soft-MTP; False only for pure-head baselines


@dataclass
class ExperimentProvenance:
    """Provenance metadata locked across every FLASH-TR run."""

    model_id: str = "BILGEM-AI/Bilge-9B-base"
    model_revision: Optional[str] = None
    repetition_penalty: float = 1.0
    decoding_mode: str = "greedy"
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2
    padding_side: str = "right"
    max_new_tokens: int = 256
    prompt_serialization: str = "raw_base_completion_no_chat_template"
    extra: dict = field(default_factory=dict)
