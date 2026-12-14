"""FLASH-Head: EAGLE-3-compatible multi-layer fusion recurrent Transformer drafter.

Matches `vllm-project/speculators` `Eagle3DraftModel` (`Qwen3DecoderEagle3FirstLayer`)
parameter names and mathematical behavior so checkpoints export cleanly to vLLM while
supporting exact Soft-MTP straight-through gradient recovery via the shared frozen `lm_head`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from flash_tr.config import FlashHeadConfig


class RMSNorm(nn.Module):
    """Qwen3/Llama-compatible RMSNorm with FP32 variance accumulation."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        work_dtype = torch.float64 if input_dtype == torch.float64 else torch.float32
        x = hidden_states.to(work_dtype)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # cos, sin: [B, 1, L, head_dim]
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class RotaryEmbedding(nn.Module):
    """Dynamic RoPE table computed in float32 (or float64 when requested) and cast to x.dtype."""

    def __init__(self, head_dim: int, rope_theta: float = 1_000_000.0):
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = float(rope_theta)
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        )
        self.register_buffer("inv_freq_f64", inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, L]
        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        inv_freq = self.inv_freq_f64.to(device=position_ids.device, dtype=work_dtype)
        pos = position_ids.to(device=position_ids.device, dtype=work_dtype)
        # [B, L, head_dim // 2]
        freqs = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)  # [B, L, head_dim]
        cos = emb.cos().unsqueeze(1).to(dtype=dtype)
        sin = emb.sin().unsqueeze(1).to(dtype=dtype)
        return cos, sin


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    b, n_kv, slen, hd = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(b, n_kv, n_rep, slen, hd)
        .reshape(b, n_kv * n_rep, slen, hd)
    )


class FlashAttention(nn.Module):
    """EAGLE-3 GQA attention accepting concatenated `[embed, hidden]` (2 * hidden_size)."""

    def __init__(self, config: FlashHeadConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = 1.0 / math.sqrt(self.head_dim)

        if self.num_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        self.q_proj = nn.Linear(2 * self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(
            2 * self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            2 * self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.qk_norm = config.qk_norm
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        fused_input: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, q_len, _ = fused_input.shape

        q = self.q_proj(fused_input).view(bsz, q_len, self.num_heads, self.head_dim)
        k = self.k_proj(fused_input).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        v = self.v_proj(fused_input).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = q.transpose(1, 2)  # [B, H, L, D]
        k = k.transpose(1, 2)  # [B, H_kv, L, D]
        v = v.transpose(1, 2)  # [B, H_kv, L, D]

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_value is not None:
            past_k, past_v = past_key_value
            k_full = torch.cat([past_k, k], dim=2)
            v_full = torch.cat([past_v, v], dim=2)
        else:
            k_full, v_full = k, v

        new_kv = (k_full, v_full)

        k_rep = repeat_kv(k_full, self.num_key_value_groups)
        v_rep = repeat_kv(v_full, self.num_key_value_groups)

        # Use PyTorch SDPA (exact in float64, fast flash/math kernels in bf16/fp32)
        attn_out = F.scaled_dot_product_attention(
            q,
            k_rep,
            v_rep,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scaling,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out), new_kv


class FlashMLP(nn.Module):
    """SwiGLU MLP matching Qwen3/Llama draft layer."""

    def __init__(self, config: FlashHeadConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class FlashDecoderLayer(nn.Module):
    """Single recurrent EAGLE-3 first decoder layer (matches `layers.0.*` in Speculators)."""

    def __init__(self, config: FlashHeadConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.norm_before_residual = config.norm_before_residual
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hidden_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = FlashAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FlashMLP(config)

    def forward(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        residual = hidden_states
        normed_embeds = self.input_layernorm(input_embeds)
        normed_hidden = self.hidden_norm(hidden_states)
        if self.norm_before_residual:
            residual = normed_hidden
        fused = torch.cat((normed_embeds, normed_hidden), dim=-1)

        attn_out, new_kv = self.self_attn(
            fused,
            cos=cos,
            sin=sin,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
        )
        h = residual + attn_out
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h, new_kv


def build_ttt_attention_mask(
    seq_len: int,
    step_idx: int,
    doc_ids: Optional[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 1,
) -> torch.Tensor:
    """Build exact EAGLE-3 TTT attention mask for draft step `step_idx` (0-indexed).

    Query length = T; KV length = (step_idx + 1) * T.
    - Against step 0 KV (columns [0..T-1]): causal (q >= k) AND same valid document.
    - Against step s KV (s = 1..step_idx, columns [s*T .. (s+1)*T - 1]): diagonal only (k == q)
      for valid non-padding positions!
    This matches inference KV-cache attention bit-for-bit with zero future leakage.
    """
    q_idx = torch.arange(seq_len, device=device)
    causal = q_idx[:, None] >= q_idx[None, :]  # [T, T]

    if doc_ids is None:
        base_allow = causal.unsqueeze(0).expand(batch_size, -1, -1)  # [B, T, T]
        valid_q = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
    else:
        valid_q = doc_ids != -1  # [B, T]
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]  # [B, T, T]
        base_allow = causal.unsqueeze(0) & same_doc & valid_q[:, :, None]

    # Ensure every query row attends to at least itself (prevents NaN softmax on padding rows)
    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    base_allow = base_allow | eye

    if step_idx == 0:
        allow = base_allow
    else:
        diag = eye.expand(batch_size, -1, -1)
        allow = torch.cat([base_allow] + [diag] * step_idx, dim=-1)  # [B, T, (step_idx+1)*T]

    # Convert boolean allow mask to additive float mask (0.0 for allow, -inf for block)
    # SDPA accepts boolean masks directly AND additive float masks; boolean avoids -inf NaN edge cases
    # Wait: PyTorch SDPA boolean mask semantics: True = ATTEND, False = MASK OUT.
    # Verified across PyTorch 2.x CPU/CUDA math/mem_efficient backends.
    return allow.unsqueeze(1)  # [B, 1, T, (step_idx+1)*T]


class FlashHead(nn.Module):
    """Multi-layer fusion EAGLE-3-compatible recurrent drafter for Bilge-9B.

    State dict naming matches `vllm-project/speculators` `Eagle3DraftModel`:
      - `fc.weight`
      - `layers.0.{input_layernorm, hidden_norm, self_attn.*, post_attention_layernorm, mlp.*}.*`
      - `norm.weight`
    Embeddings and LM head are owned by the target model (frozen & shared during Soft-MTP).
    """

    def __init__(self, config: FlashHeadConfig):
        super().__init__()
        self.config = config
        num_aux = len(config.aux_layer_ids)
        self.num_aux = num_aux

        if config.fc_norm:
            self.fc_norm = nn.ModuleList(
                [RMSNorm(config.hidden_size, eps=config.rms_norm_eps) for _ in range(num_aux)]
            )
        else:
            self.fc_norm = None

        self.fc = nn.Linear(num_aux * config.hidden_size, config.hidden_size, bias=False)
        self.layers = nn.ModuleList([FlashDecoderLayer(config)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.head_dim, rope_theta=config.rope_theta)

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)

    def fuse_features(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        """Fuse concatenated multi-layer target hidden states `[B, T, num_aux * D] -> [B, T, D]`."""
        expected = self.num_aux * self.config.hidden_size
        if aux_hidden_states.shape[-1] != expected:
            raise ValueError(
                f"Expected aux_hidden_states last dim {expected}, got {aux_hidden_states.shape[-1]}"
            )
        x = aux_hidden_states
        if self.fc_norm is not None:
            chunks = x.chunk(self.num_aux, dim=-1)
            x = torch.cat([n(c) for n, c in zip(self.fc_norm, chunks)], dim=-1)
        return self.fc(x)

    def forward_ttt(
        self,
        aux_hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        embed_tokens: nn.Embedding,
        doc_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        num_draft_steps: Optional[int] = None,
    ) -> List[torch.Tensor]:
        """Training-Time Test unrolled forward pass for K future horizons.

        Alignment:
          `input_ids = [x_0, x_1, ..., x_{T-1}]`
          `aux_hidden_states[:, t]` comes from target prefix `x_0 .. x_t`.
          For horizon `k = d + 1` (`d = 0 .. K-1`):
            - Inputs at anchor `t`: token `x_{t + 1 + d}` and recurrent state `r_d[:, t]`.
            - Predicts target token `x_{t + 1 + k} = x_{t + 2 + d}` (same target as NTP at `t + k`!).
            - Output `z_k` is sliced to `[:, :T - k, :]` so `z_k[:, t]` aligns with `z_ntp[:, t + k]`.

        Zero-leakage guarantee:
          At step `d`, position `t` ONLY sees `aux_hidden_states[:, <=t]` (within same document)
          and `input_ids[:, t + 1 + d]` (masked to `pad_token_id` whenever `t + 1 + d` crosses
          a document boundary or exceeds sequence length!).
        """
        K = self.config.num_draft_steps if num_draft_steps is None else int(num_draft_steps)
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if seq_len <= K:
            raise ValueError(f"Sequence length {seq_len} must exceed num_draft_steps {K}")

        features = self.fuse_features(aux_hidden_states)  # [B, T, D]
        dtype = features.dtype

        if position_ids is None:
            if doc_ids is None:
                base_pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
            else:
                # Reset position_ids per packed document
                base_pos = compute_packed_position_ids(doc_ids)
        else:
            base_pos = position_ids

        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        h_curr = features
        z_outputs: List[torch.Tensor] = []

        for d in range(K):
            k = d + 1
            # Shifted input token for step d: at anchor t, feed x_{t + k}
            pad_tok = torch.full((bsz, k), self.config.pad_token_id, dtype=input_ids.dtype, device=device)
            step_ids = torch.cat([input_ids[:, k:], pad_tok], dim=1)  # [B, T]
            if doc_ids is not None:
                # Mask out any shifted token that crosses a packed document boundary!
                shifted_doc = torch.cat(
                    [doc_ids[:, k:], torch.full((bsz, k), -1, dtype=doc_ids.dtype, device=device)],
                    dim=1,
                )
                same_doc_shift = (doc_ids != -1) & (doc_ids == shifted_doc)
                step_ids = torch.where(same_doc_shift, step_ids, pad_tok[:, :1].expand_as(step_ids))

            with torch.no_grad() if not embed_tokens.weight.requires_grad else torch.enable_grad():
                step_embeds = embed_tokens(step_ids).to(dtype=dtype)

            # RoPE position matches exact token position of x_{t + k} = base_pos + k
            step_pos = base_pos + k
            cos, sin = self.rotary_emb(step_pos, dtype=dtype)
            attn_mask = build_ttt_attention_mask(
                seq_len=seq_len,
                step_idx=d,
                doc_ids=doc_ids,
                device=device,
                dtype=dtype,
                batch_size=bsz,
            )

            h_out, past_kv = self.layers[0](
                input_embeds=step_embeds,
                hidden_states=h_curr,
                cos=cos,
                sin=sin,
                attention_mask=attn_mask,
                past_key_value=past_kv,
            )

            if self.config.norm_output:
                h_normed = self.norm(h_out)
                h_curr = h_normed
            else:
                h_normed = self.norm(h_out)
                h_curr = h_out

            # Slice to the exact valid span [0 .. T - k - 1] matching NTP positions [k .. T - 1]
            z_outputs.append(h_normed[:, : seq_len - k, :])

        return z_outputs

    def step_decode(
        self,
        input_ids: torch.Tensor,
        features: torch.Tensor,
        embed_tokens: nn.Embedding,
        position_ids: torch.Tensor,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        is_fused: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Single-step or prefix-extension inference forward with KV cache.

        Args:
            input_ids: `[B, L]` token IDs (`x_{t+1}` for prefix/step-0, or drafted tokens for step>=1).
            features: `[B, L, D]` if `is_fused=True`, else `[B, L, 3*D]` raw aux hidden states.
            position_ids: `[B, L]` absolute token positions (matching `base_pos + k` in TTT!).
            past_key_value: Optional `(past_k, past_v)` of shape `[B, H_kv, P, head_dim]`.

        Returns:
            `(next_recurrent_hidden, post_norm_readout_z, new_past_key_value)`
        """
        if not is_fused:
            features = self.fuse_features(features)
        dtype = features.dtype
        bsz, q_len = input_ids.shape
        device = input_ids.device

        step_embeds = embed_tokens(input_ids).to(dtype=dtype)
        cos, sin = self.rotary_emb(position_ids, dtype=dtype)

        past_len = 0 if past_key_value is None else past_key_value[0].shape[2]
        if q_len == 1:
            attn_mask = None  # Single query attends to all past + self
        else:
            # Causal mask over [past_len + q_len]
            q_idx = torch.arange(q_len, device=device) + past_len
            k_idx = torch.arange(past_len + q_len, device=device)
            allow = (q_idx[:, None] >= k_idx[None, :]).unsqueeze(0).unsqueeze(0).expand(bsz, 1, -1, -1)
            attn_mask = allow

        h_out, new_kv = self.layers[0](
            input_embeds=step_embeds,
            hidden_states=features,
            cos=cos,
            sin=sin,
            attention_mask=attn_mask,
            past_key_value=past_key_value,
        )
        z = self.norm(h_out)
        next_hidden = z if self.config.norm_output else h_out
        return next_hidden, z, new_kv

    def parameter_breakdown(self) -> Dict[str, int]:
        """Programmatically compute exact parameter counts per architectural component."""
        breakdown: Dict[str, int] = {}
        breakdown["fc"] = sum(p.numel() for p in self.fc.parameters())
        if self.fc_norm is not None:
            breakdown["fc_norm"] = sum(p.numel() for p in self.fc_norm.parameters())
        layer0 = self.layers[0]
        breakdown["attn_qkv_o"] = sum(
            p.numel()
            for name, p in layer0.self_attn.named_parameters()
            if name.startswith(("q_proj", "k_proj", "v_proj", "o_proj"))
        )
        breakdown["attn_qk_norm"] = sum(
            p.numel()
            for name, p in layer0.self_attn.named_parameters()
            if name.startswith(("q_norm", "k_norm"))
        )
        breakdown["mlp"] = sum(p.numel() for p in layer0.mlp.parameters())
        breakdown["layer_norms"] = (
            sum(p.numel() for p in layer0.input_layernorm.parameters())
            + sum(p.numel() for p in layer0.hidden_norm.parameters())
            + sum(p.numel() for p in layer0.post_attention_layernorm.parameters())
            + sum(p.numel() for p in self.norm.parameters())
        )
        breakdown["total_trainable_head"] = sum(p.numel() for p in self.parameters())
        return breakdown


def compute_packed_position_ids(doc_ids: torch.Tensor) -> torch.Tensor:
    """Compute per-document 0-indexed position IDs for packed sequences `[B, T]`."""
    bsz, seq_len = doc_ids.shape
    pos = torch.zeros_like(doc_ids, dtype=torch.long)
    for b in range(bsz):
        cur_doc = -2
        cur_pos = 0
        row = doc_ids[b].tolist()
        out_row = [0] * seq_len
        for t, d in enumerate(row):
            if d == -1:
                out_row[t] = 0
            elif d != cur_doc:
                cur_doc = d
                cur_pos = 0
                out_row[t] = 0
            else:
                cur_pos += 1
                out_row[t] = cur_pos
        pos[b] = torch.tensor(out_row, dtype=torch.long, device=doc_ids.device)
    return pos


def extract_target_features_with_hooks(
    target_model: nn.Module,
    input_ids: torch.Tensor,
    aux_layer_ids: Sequence[int],
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    past_key_values=None,
    use_cache: bool = False,
    no_grad: bool = False,
    detach_aux_layer_ids: Sequence[int] = (),
) -> Tuple[torch.Tensor, torch.Tensor, object]:
    """Run target `Qwen3ForCausalLM` base model and capture only the requested 3 aux layers
    plus post-norm `z_ntp`, avoiding storing all 36 layer hidden states in VRAM.

    Layer ID convention:
      `aux_layer_id = i` (1 <= i <= num_hidden_layers) captures the output of 0-indexed
      `decoder_layers[i - 1]` (pre-final-norm residual stream), matching HF `hidden_states[i]`
      for `1 <= i <= num_hidden_layers - 1` and vLLM `eagle_aux_hidden_state_layer_ids`.

    Layer-selective MTP gradient routing (F7):
      Any layer ID listed in `detach_aux_layer_ids` is detached ONLY on the concatenated
      `aux_cat` tensor passed to the drafter (`stop_gradient(h_lid)`), preserving the exact
      same forward representation for the drafter AND leaving `z_ntp` (ordinary NTP path)
      100% untouched across all layers.
    """
    # Resolve underlying base transformer (supports plain Qwen3ForCausalLM and PEFT-wrapped models)
    base_causal = target_model
    if hasattr(base_causal, "get_base_model"):
        base_causal = base_causal.get_base_model()
    inner_model = base_causal.model
    decoder_layers = inner_model.layers
    num_layers = len(decoder_layers)

    for lid in aux_layer_ids:
        if not (1 <= lid <= num_layers):
            raise ValueError(f"aux_layer_id {lid} out of valid range [1, {num_layers}]")
    detach_set = set(int(x) for x in detach_aux_layer_ids)
    for lid in detach_set:
        if lid not in aux_layer_ids:
            raise ValueError(f"detach_aux_layer_id {lid} must be in aux_layer_ids {tuple(aux_layer_ids)}")

    captured: Dict[int, torch.Tensor] = {}
    handles = []

    def _make_hook(lid: int):
        def _hook(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            captured[lid] = h
        return _hook

    for lid in aux_layer_ids:
        handles.append(decoder_layers[lid - 1].register_forward_hook(_make_hook(lid)))

    try:
        ctx = torch.no_grad() if no_grad else torch.enable_grad()
        with ctx:
            # Call inner transformer directly so we NEVER materialize full [B, T, V] logits!
            out = inner_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_hidden_states=False,
                return_dict=True,
            )
            z_ntp = out.last_hidden_state  # Already passed through inner_model.norm!
            aux_parts = [
                captured[lid].detach() if lid in detach_set else captured[lid]
                for lid in aux_layer_ids
            ]
            aux_cat = torch.cat(aux_parts, dim=-1)
    finally:
        for h in handles:
            h.remove()

    return aux_cat, z_ntp, out.past_key_values
