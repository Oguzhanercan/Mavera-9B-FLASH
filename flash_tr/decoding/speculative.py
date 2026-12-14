"""Exact Greedy Speculative Decoding with KV-Cache Rollback and FR-Spec Support.

Guarantees token-for-token mathematical equivalence with standard greedy decoding
(`repetition_penalty=1.0`, `do_sample=False`) across all edge cases:
  - Full acceptance (K drafted + 1 bonus token)
  - Partial rejection (m < K accepted + 1 target correction token)
  - Complete rejection (0 accepted + 1 target correction token)
  - EOS inside accepted draft prefix or as target bonus/correction
  - Target selecting a token outside the compressed FR-Spec draft vocabulary
  - Exact KV-cache cropping for BOTH target `DynamicCache` and draft `(k, v)` cache
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache

from flash_tr.modeling.flash_head import FlashHead, extract_target_features_with_hooks
from flash_tr.modeling.vocab_mapping import VocabMapping


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _crop_target_cache(cache: DynamicCache, max_length: int) -> None:
    """Crop a HuggingFace DynamicCache in-place to exact sequence length `max_length`
    safely across both transformers 4.x and 5.x DynamicCache implementations (zero-copy view)."""
    cur_len = cache.get_seq_length()
    if cur_len <= max_length:
        return
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = layer.keys[:, :, :max_length, :]
                layer.values = layer.values[:, :, :max_length, :]
        return
    if hasattr(cache, "key_cache"):
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = cache.key_cache[i][:, :, :max_length, :]
            cache.value_cache[i] = cache.value_cache[i][:, :, :max_length, :]
        return
    cache.crop(-(cur_len - max_length))


def _crop_draft_kv(
    kv: Optional[Tuple[torch.Tensor, torch.Tensor]], max_length: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if kv is None or max_length <= 0:
        return None
    return (kv[0][:, :, :max_length, :].contiguous(), kv[1][:, :, :max_length, :].contiguous())


@dataclass
class SpeculativeDecodeResult:
    generated_ids: List[int]  # Newly generated token IDs only (excluding prompt)
    full_ids: List[int]  # Prompt + generated IDs
    termination_reason: str  # "eos" | "max_new_tokens"
    num_rounds: int
    target_forwards: int
    accepted_per_round: List[int]
    committed_per_round: List[int]
    per_horizon_hits: List[int]
    per_horizon_trials: List[int]
    ttft_s: float
    total_time_s: float
    draft_time_s: float
    verify_time_s: float

    @property
    def mean_accepted(self) -> float:
        return sum(self.accepted_per_round) / max(1, len(self.accepted_per_round))

    @property
    def mean_committed(self) -> float:
        return sum(self.committed_per_round) / max(1, len(self.committed_per_round))

    @property
    def decode_tokens_per_sec(self) -> float:
        decode_t = max(1e-9, self.total_time_s - self.ttft_s)
        return max(0, len(self.generated_ids) - 1) / decode_t if len(self.generated_ids) > 1 else 0.0

    @property
    def total_tokens_per_sec(self) -> float:
        return len(self.generated_ids) / max(1e-9, self.total_time_s)

    @property
    def per_horizon_acceptance_rate(self) -> List[float]:
        return [
            h / max(1, t) for h, t in zip(self.per_horizon_hits, self.per_horizon_trials)
        ]


def _compute_lm_head_logits(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    fp32_lm_head: bool = False,
) -> torch.Tensor:
    if fp32_lm_head and hidden.dtype != torch.float64:
        return F.linear(hidden.float(), lm_head_weight.float())
    return F.linear(hidden, lm_head_weight)


@torch.inference_mode()
def standard_greedy_decode(
    target_model: nn.Module,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_ids: Sequence[int] = (1,),
    fp32_lm_head: bool = False,
) -> Tuple[List[int], Dict[str, float]]:
    """Reference exact greedy decoding using target model KV cache (batch_size=1)."""
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError("Expected prompt_ids of shape [1, L]")
    device = prompt_ids.device
    eos_set = set(int(x) for x in eos_token_ids)
    base_causal = target_model.get_base_model() if hasattr(target_model, "get_base_model") else target_model
    inner_model = base_causal.model
    lm_weight = base_causal.lm_head.weight

    _sync_if_cuda(device)
    t0 = time.perf_counter()

    cache = DynamicCache()
    if fp32_lm_head:
        out = inner_model(input_ids=prompt_ids, past_key_values=cache, use_cache=True, return_dict=True)
        cache = out.past_key_values
        logits_last = _compute_lm_head_logits(out.last_hidden_state[:, -1:, :], lm_weight, fp32_lm_head=True)
        next_tok = int(logits_last[0, 0].argmax(dim=-1).item())
    else:
        out = target_model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax(dim=-1).item())

    _sync_if_cuda(device)
    ttft_s = time.perf_counter() - t0

    generated: List[int] = []
    target_forwards = 1
    if max_new_tokens > 0:
        generated.append(next_tok)
        cur_pos = prompt_ids.shape[1]
        while len(generated) < max_new_tokens and next_tok not in eos_set:
            step_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            pos_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            if fp32_lm_head:
                out = inner_model(
                    input_ids=step_in,
                    position_ids=pos_ids,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                cache = out.past_key_values
                logits_last = _compute_lm_head_logits(out.last_hidden_state[:, -1:, :], lm_weight, fp32_lm_head=True)
                next_tok = int(logits_last[0, 0].argmax(dim=-1).item())
            else:
                out = target_model(
                    input_ids=step_in,
                    position_ids=pos_ids,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
            generated.append(next_tok)
            cur_pos += 1
            target_forwards += 1

    _sync_if_cuda(device)
    total_s = time.perf_counter() - t0
    return generated, {
        "ttft_s": ttft_s,
        "total_time_s": total_s,
        "target_forwards": target_forwards,
        "tokens_per_sec": len(generated) / max(1e-9, total_s),
        "decode_tokens_per_sec": max(0, len(generated) - 1) / max(1e-9, total_s - ttft_s)
        if len(generated) > 1
        else 0.0,
    }


@torch.inference_mode()
def exact_greedy_speculative_decode(
    target_model: nn.Module,
    flash_head: FlashHead,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    num_draft_steps: int = 2,
    eos_token_ids: Sequence[int] = (1,),
    vocab_mapping: Optional[VocabMapping] = None,
    draft_lm_head_weight: Optional[torch.Tensor] = None,
    fp32_lm_head: bool = False,
) -> SpeculativeDecodeResult:
    """Exact greedy speculative decoding for batch_size=1 with KV-cache rollback.

    Mathematical invariant maintained at the start of every speculation round:
      - `committed_tokens` has length `L` (`x_0 .. x_{L-1}`).
      - `target_cache` has exact KV entries for `x_0 .. x_{L-2}` (length `L - 1`).
      - `pending_target_aux` holds the target auxiliary hidden states for the newly committed
        positions NOT yet ingested into `draft_kv` (at round 0: positions `0 .. L - 2`;
        after a round with `m` accepted draft tokens: positions `(prev_L - 1) .. (L - 2)`).
      - `last_committed_token` is `x_{L-1}`, which has NOT yet been fed to `target_model`!
      - To draft `x_L, ..., x_{L + K - 1}`:
        1. Sync `draft_kv` on `pending_target_aux` paired with their corresponding next tokens
           `x_{start+1} .. x_{L-1}` (exact match to TTT step 0!). The final output of this
           sync IS `draft_step_0` predicting `x_L` (token `d_0`), and `draft_kv` now has exact
           confirmed prefix length `L - 1`!
        2. For `d = 1 .. K - 1`: run `flash_head.step_decode` on `(d_{d-1}, h_draft)` using
           an ephemeral extension of `draft_kv` (leaving confirmed `draft_kv` length `L - 1`
           untouched for clean rollback!).
        3. Verify `[last_committed_token, d_0, ..., d_{K-1}]` in ONE target forward pass!
           Target logits at index `i` (`0 <= i < K`) verify `d_i`; index `K` gives the bonus
           token if all `K` drafts match!
        4. Accept longest matching prefix `m in [0..K]`, append `d_0..d_{m-1}` + `t_m`
           (stopping early if EOS or `max_new_tokens` hit!), crop `target_cache` to exact
           new length `L_new - 1`, and store `pending_target_aux = verify_aux[:, :m+1]` for
           the next round's draft KV sync!
    """
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError("Expected prompt_ids of shape [1, P]")
    device = prompt_ids.device
    eos_set = set(int(x) for x in eos_token_ids)
    K = int(num_draft_steps)

    # Resolve shared frozen embedding & readout weights
    base_causal = target_model.get_base_model() if hasattr(target_model, "get_base_model") else target_model
    embed_tokens = base_causal.model.embed_tokens
    target_lm_weight = base_causal.lm_head.weight
    if draft_lm_head_weight is not None:
        W_draft = draft_lm_head_weight
    elif vocab_mapping is not None and vocab_mapping.is_compressed:
        W_draft = vocab_mapping.slice_lm_head(target_lm_weight)
    else:
        W_draft = target_lm_weight

    aux_layer_ids = flash_head.config.aux_layer_ids
    P = prompt_ids.shape[1]

    _sync_if_cuda(device)
    t0 = time.perf_counter()

    # --- Prefill target on prompt x_0 .. x_{P-1} ---
    target_cache = DynamicCache()
    prefill_pos = torch.arange(P, device=device, dtype=torch.long).unsqueeze(0)
    aux_prefill, z_ntp_prefill, target_cache = extract_target_features_with_hooks(
        target_model,
        input_ids=prompt_ids,
        aux_layer_ids=aux_layer_ids,
        position_ids=prefill_pos,
        past_key_values=target_cache,
        use_cache=True,
        no_grad=True,
    )
    first_logits = _compute_lm_head_logits(z_ntp_prefill[:, -1:, :], target_lm_weight, fp32_lm_head=fp32_lm_head)
    first_tok = int(first_logits[0, 0].argmax(dim=-1).item())

    _sync_if_cuda(device)
    ttft_s = time.perf_counter() - t0

    full_ids: List[int] = prompt_ids[0].tolist()
    generated: List[int] = []
    target_forwards = 1
    draft_time_s = 0.0
    verify_time_s = 0.0
    accepted_per_round: List[int] = []
    committed_per_round: List[int] = []
    per_horizon_hits = [0] * K
    per_horizon_trials = [0] * K

    if max_new_tokens <= 0:
        return SpeculativeDecodeResult(
            generated_ids=[],
            full_ids=full_ids,
            termination_reason="max_new_tokens",
            num_rounds=0,
            target_forwards=1,
            accepted_per_round=[],
            committed_per_round=[],
            per_horizon_hits=per_horizon_hits,
            per_horizon_trials=per_horizon_trials,
            ttft_s=ttft_s,
            total_time_s=ttft_s,
            draft_time_s=0.0,
            verify_time_s=0.0,
        )

    generated.append(first_tok)
    full_ids.append(first_tok)
    if first_tok in eos_set or len(generated) >= max_new_tokens:
        _sync_if_cuda(device)
        return SpeculativeDecodeResult(
            generated_ids=generated,
            full_ids=full_ids,
            termination_reason="eos" if first_tok in eos_set else "max_new_tokens",
            num_rounds=0,
            target_forwards=1,
            accepted_per_round=[],
            committed_per_round=[],
            per_horizon_hits=per_horizon_hits,
            per_horizon_trials=per_horizon_trials,
            ttft_s=ttft_s,
            total_time_s=time.perf_counter() - t0,
            draft_time_s=0.0,
            verify_time_s=0.0,
        )

    # State invariant:
    # - `target_cache` holds KV for full_ids[0 .. L-2] (length P = L - 1)
    # - `pending_aux` holds target aux states for positions [draft_kv_len .. L-2]
    # - `draft_kv` is None (length 0), and `pending_aux` has length P (positions 0..P-1)
    draft_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    draft_kv_len = 0
    pending_aux = aux_prefill  # [1, P, 3*D]

    termination_reason = "max_new_tokens"

    while len(generated) < max_new_tokens:
        L = len(full_ids)  # target_cache has length L - 1; last token full_ids[L - 1] not yet in target_cache
        remaining = max_new_tokens - len(generated)
        k_this_round = min(K, remaining)

        # ---- 1. Draft k_this_round tokens ----
        _sync_if_cuda(device)
        td0 = time.perf_counter()

        # Sync confirmed draft_kv on pending_aux (positions draft_kv_len .. L - 2)
        # Paired with next tokens full_ids[draft_kv_len + 1 .. L - 1] at RoPE positions draft_kv_len + 1 .. L - 1
        n_sync = pending_aux.shape[1]
        sync_tok_ids = torch.tensor(
            [full_ids[draft_kv_len + 1 : draft_kv_len + 1 + n_sync]],
            dtype=torch.long,
            device=device,
        )
        sync_pos = torch.arange(
            draft_kv_len + 1, draft_kv_len + 1 + n_sync, dtype=torch.long, device=device
        ).unsqueeze(0)

        h_step, z_step, draft_kv = flash_head.step_decode(
            input_ids=sync_tok_ids,
            features=pending_aux,
            embed_tokens=embed_tokens,
            position_ids=sync_pos,
            past_key_value=draft_kv,
            is_fused=False,
        )
        draft_kv_len += n_sync
        assert draft_kv_len == L - 1

        # Draft token d_0 from last position of z_step
        d0_logits = F.linear(z_step[:, -1:, :], W_draft)
        d0_raw = d0_logits[0, 0].argmax(dim=-1)
        d0 = int(vocab_mapping.draft_to_target(d0_raw).item()) if (vocab_mapping and vocab_mapping.is_compressed) else int(d0_raw.item())
        draft_tokens: List[int] = [d0]

        # Autoregressive draft steps d = 1 .. k_this_round - 1 using temporary extended KV
        if k_this_round > 1:
            temp_kv = draft_kv
            h_rec = h_step[:, -1:, :]
            prev_draft_tok = d0
            for d in range(1, k_this_round):
                step_in = torch.tensor([[prev_draft_tok]], dtype=torch.long, device=device)
                # Position of prev_draft_tok = (L - 1) + d = L - 1 + d
                step_pos = torch.tensor([[L - 1 + d]], dtype=torch.long, device=device)
                h_rec, z_rec, temp_kv = flash_head.step_decode(
                    input_ids=step_in,
                    features=h_rec,
                    embed_tokens=embed_tokens,
                    position_ids=step_pos,
                    past_key_value=temp_kv,
                    is_fused=True,
                )
                dk_logits = F.linear(z_rec, W_draft)
                dk_raw = dk_logits[0, 0].argmax(dim=-1)
                dk = int(vocab_mapping.draft_to_target(dk_raw).item()) if (vocab_mapping and vocab_mapping.is_compressed) else int(dk_raw.item())
                draft_tokens.append(dk)
                prev_draft_tok = dk

        _sync_if_cuda(device)
        draft_time_s += time.perf_counter() - td0

        # ---- 2. Target verification forward pass on [last_committed, d_0, ..., d_{k-1}] ----
        _sync_if_cuda(device)
        tv0 = time.perf_counter()

        verify_ids = torch.tensor(
            [[full_ids[-1]] + draft_tokens], dtype=torch.long, device=device
        )  # [1, 1 + k_this_round]
        verify_pos = torch.arange(
            L - 1, L - 1 + 1 + k_this_round, dtype=torch.long, device=device
        ).unsqueeze(0)

        aux_verify, z_ntp_verify, target_cache = extract_target_features_with_hooks(
            target_model,
            input_ids=verify_ids,
            aux_layer_ids=aux_layer_ids,
            position_ids=verify_pos,
            past_key_values=target_cache,
            use_cache=True,
            no_grad=True,
        )
        target_forwards += 1

        verify_logits = _compute_lm_head_logits(z_ntp_verify, target_lm_weight, fp32_lm_head=fp32_lm_head)  # [1, 1 + k_this_round, V]
        target_preds = verify_logits[0].argmax(dim=-1).tolist()  # length 1 + k_this_round

        _sync_if_cuda(device)
        verify_time_s += time.perf_counter() - tv0

        # ---- 3. Exact greedy verification & rollback ----
        n_accepted = 0
        for d in range(k_this_round):
            per_horizon_trials[d] += 1
            if draft_tokens[d] == target_preds[d]:
                n_accepted += 1
                per_horizon_hits[d] += 1
            else:
                break

        # Tokens to commit: accepted drafts [0 .. n_accepted-1] + target token at index n_accepted
        round_tokens: List[int] = []
        hit_eos = False
        for d in range(n_accepted):
            tok = draft_tokens[d]
            round_tokens.append(tok)
            if tok in eos_set or len(generated) + len(round_tokens) >= max_new_tokens:
                hit_eos = tok in eos_set
                break

        if not hit_eos and len(generated) + len(round_tokens) < max_new_tokens:
            bonus_or_corr = target_preds[n_accepted]
            round_tokens.append(bonus_or_corr)
            if bonus_or_corr in eos_set:
                hit_eos = True

        generated.extend(round_tokens)
        full_ids.extend(round_tokens)
        accepted_per_round.append(n_accepted)
        committed_per_round.append(len(round_tokens))

        if hit_eos:
            termination_reason = "eos"
            break
        if len(generated) >= max_new_tokens:
            termination_reason = "max_new_tokens"
            break

        # Maintain exact KV cache invariant:
        # New full_ids length is L_new = L + n_accepted + 1.
        # Target cache currently holds entries up to L - 1 + (1 + k_this_round) = L + k_this_round.
        # We MUST keep exact entries for full_ids[0 .. L_new - 2], i.e. length L_new - 1 = (L - 1) + (n_accepted + 1)!
        new_target_cache_len = len(full_ids) - 1
        _crop_target_cache(target_cache, new_target_cache_len)

        # Next round's pending_aux = aux_verify[:, :n_accepted + 1, :] (positions L-1 .. L_new-2)
        pending_aux = aux_verify[:, : n_accepted + 1, :].contiguous()

    _sync_if_cuda(device)
    total_time_s = time.perf_counter() - t0
    return SpeculativeDecodeResult(
        generated_ids=generated,
        full_ids=full_ids,
        termination_reason=termination_reason,
        num_rounds=len(accepted_per_round),
        target_forwards=target_forwards,
        accepted_per_round=accepted_per_round,
        committed_per_round=committed_per_round,
        per_horizon_hits=per_horizon_hits,
        per_horizon_trials=per_horizon_trials,
        ttft_s=ttft_s,
        total_time_s=total_time_s,
        draft_time_s=draft_time_s,
        verify_time_s=verify_time_s,
    )
