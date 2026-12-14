"""Runtime-Aware Adaptive Draft Depth Policy (K in {0, 1, 2, 3, 4}) for FLASH-TR V2.

Preserves the exact greedy speculative verification guarantee at every step while
eliminating systematic slowdowns on long-context or low-acceptance workloads:
  - K = 0 executes ordinary autoregressive decoding directly (zero draft overhead!).
  - Uses lightweight observable runtime signals:
      1. Measured EMA per-horizon acceptance probabilities.
      2. Measured EMA draft-step latency and target verify latency (optimizing actual
         time-per-output-token, NOT raw accepted token count!).
      3. Online draft confidence (top-1 vs top-2 logit margin) for early draft stopping.
      4. Prompt / current context length priors (conservative at >= 4K context until
         empirical acceptance proves speedup).
  - Periodic recovery probing after K=0 fallback cooldown allows re-enabling drafting
    if a long-context prompt transitions into a high-acceptance region (e.g., code/SQL).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache

from flash_tr.decoding.speculative import (
    SpeculativeDecodeResult,
    _compute_lm_head_logits,
    _crop_target_cache,
    _sync_if_cuda,
)
from flash_tr.modeling.flash_head import FlashHead, extract_target_features_with_hooks
from flash_tr.modeling.vocab_mapping import VocabMapping


@dataclass
class AdaptiveDraftConfig:
    """Configuration for lightweight runtime-aware adaptive draft depth selection."""

    max_k: int = 4
    candidate_ks: Tuple[int, ...] = (0, 1, 2, 3, 4)
    # Online EMA smoothing factors (gentle enough to avoid single-miss oscillation)
    ema_accept_alpha: float = 0.15
    ema_time_alpha: float = 0.20
    # Draft confidence early-stop: stop extending draft beyond step d (0-indexed)
    # when top1-top2 draft logit margin is tiny (drafter near-tie -> high rejection risk)
    min_logit_margin_to_continue: float = 0.15
    # Safety margin: require predicted spec TPOT <= (1 - speedup_hysteresis) * ar_tpot
    # to prefer k > 0 over K = 0 AR fallback
    speedup_hysteresis: float = 0.015
    # Minimum speculative rounds before allowing K=0 AR fallback (prevents premature cold-start fallback)
    min_rounds_before_fallback: int = 3
    # Cooldown steps spent in K=0 pure AR before probing K=1 again
    fallback_cooldown_short_ctx: int = 12
    fallback_cooldown_long_ctx: int = 32
    long_ctx_threshold: int = 3072
    very_long_ctx_threshold: int = 6144
    # Initial per-horizon conditional acceptance priors (short vs long ctx)
    init_p_short: Tuple[float, ...] = (0.62, 0.54, 0.48, 0.42)
    init_p_long: Tuple[float, ...] = (0.48, 0.40, 0.34, 0.28)
    init_p_very_long: Tuple[float, ...] = (0.38, 0.30, 0.24, 0.20)


class AdaptiveDraftPolicy:
    """Lightweight observable-signal controller choosing K in {0, 1, 2, 3, 4} to minimize TPOT."""

    def __init__(self, config: Optional[AdaptiveDraftConfig] = None, prompt_len: int = 128):
        self.cfg = AdaptiveDraftConfig() if config is None else config
        self.max_k = min(int(self.cfg.max_k), max(self.cfg.candidate_ks))

        # Initialize conditional acceptance priors based on prompt context length
        if prompt_len >= self.cfg.very_long_ctx_threshold:
            init_p = list(self.cfg.init_p_very_long)
        elif prompt_len >= self.cfg.long_ctx_threshold:
            init_p = list(self.cfg.init_p_long)
        else:
            init_p = list(self.cfg.init_p_short)
        while len(init_p) < self.max_k:
            init_p.append(init_p[-1] * 0.85)
        self.p_cond: List[float] = init_p[: self.max_k]

        # Measured timing EMAs (seconds); calibrated to steady-state A100 ratios and
        # updated from live steady-state round timings (excluding round-0 prefill sync!)
        self.ar_step_s: Optional[float] = None
        self.verify_base_s: Optional[float] = None
        self.verify_per_k_s: float = 0.0018  # ~1.8 ms marginal verify cost per extra draft token
        self.draft_step_s: float = 0.0022    # ~2.2 ms per steady-state draft step
        self.draft_sync_s: float = 0.0008

        self.in_fallback: bool = False
        self.fallback_steps_remaining: int = 0
        self.consecutive_zero_accepts: int = 0
        self.rounds_observed: int = 0
        self.k_history: List[int] = []
        self.early_stops: int = 0

    def _effective_ar_step_s(self) -> float:
        if self.ar_step_s is not None:
            return self.ar_step_s
        if self.verify_base_s is not None:
            return self.verify_base_s
        return 0.050

    def _predict_tpot(self, k: int, current_ctx_len: int) -> float:
        ar_s = self._effective_ar_step_s()
        if k == 0:
            return ar_s
        # Expected committed tokens = 1 + sum_{j=0}^{k-1} prod_{i=0}^{j} p_cond[i]
        exp_committed = 1.0
        surv = 1.0
        for i in range(k):
            surv *= max(0.0, min(1.0, self.p_cond[i]))
            exp_committed += surv

        # Context-length penalty on extra verify tokens (moderate KV bandwidth overhead at >=4K)
        ctx_scale = 1.0 + max(0.0, (current_ctx_len - 2048) / 4096.0) * 0.25
        t_verify_k = (self.verify_base_s if self.verify_base_s is not None else ar_s) + k * self.verify_per_k_s * ctx_scale
        t_draft_k = self.draft_sync_s + k * self.draft_step_s * (1.0 + max(0.0, (current_ctx_len - 2048) / 8192.0) * 0.15)
        return (t_verify_k + t_draft_k) / max(1.0, exp_committed)

    def choose_k(self, current_ctx_len: int, remaining_tokens: int) -> int:
        """Select optimal draft depth K in {0, 1, ..., min(max_k, remaining_tokens)}."""
        if remaining_tokens <= 1:
            return 0

        # If currently in K=0 AR fallback cooldown, stay at K=0 until cooldown expires
        if self.in_fallback and self.fallback_steps_remaining > 0:
            self.fallback_steps_remaining -= 1
            return 0

        # If cooldown just expired, run a cheap K=2 (or K=1 at very long ctx) probe
        if self.in_fallback and self.fallback_steps_remaining == 0:
            self.in_fallback = False
            return 1 if current_ctx_len >= self.cfg.long_ctx_threshold else min(2, remaining_tokens)

        max_allowed = min(self.max_k, remaining_tokens)
        ar_tpot = self._predict_tpot(0, current_ctx_len)
        best_k = 0
        best_tpot = ar_tpot * (1.0 - self.cfg.speedup_hysteresis)

        # Warm-start initial rounds to measure true acceptance before considering K=0 fallback
        if self.rounds_observed < self.cfg.min_rounds_before_fallback:
            best_k = min(2 if current_ctx_len >= self.cfg.long_ctx_threshold else 3, max_allowed)
            best_tpot = self._predict_tpot(best_k, current_ctx_len)
            for k in self.cfg.candidate_ks:
                if k <= 0 or k > max_allowed:
                    continue
                pred = self._predict_tpot(k, current_ctx_len)
                if pred < best_tpot:
                    best_tpot = pred
                    best_k = k
            return best_k

        for k in self.cfg.candidate_ks:
            if k <= 0 or k > max_allowed:
                continue
            pred = self._predict_tpot(k, current_ctx_len)
            if pred < best_tpot:
                best_tpot = pred
                best_k = k

        if best_k == 0:
            self.in_fallback = True
            self.fallback_steps_remaining = (
                self.cfg.fallback_cooldown_long_ctx
                if current_ctx_len >= self.cfg.long_ctx_threshold
                else self.cfg.fallback_cooldown_short_ctx
            )
            self.fallback_steps_remaining = max(0, self.fallback_steps_remaining - 1)
        return best_k

    def should_continue_drafting(self, step_d: int, k_budget: int, top1_minus_top2_margin: float) -> bool:
        """Online confidence-based early-stop during drafting loop (0-indexed step_d)."""
        if step_d + 1 >= k_budget:
            return False
        if top1_minus_top2_margin < self.cfg.min_logit_margin_to_continue:
            self.early_stops += 1
            return False
        return True

    def observe_ar_step(self, step_time_s: float) -> None:
        self.k_history.append(0)
        if self.ar_step_s is None:
            self.ar_step_s = step_time_s
        else:
            a = self.cfg.ema_time_alpha
            self.ar_step_s = (1.0 - a) * self.ar_step_s + a * step_time_s

    def observe_spec_round(
        self,
        k_drafted: int,
        n_accepted: int,
        draft_time_s: float,
        verify_time_s: float,
        current_ctx_len: int,
        is_prefill_sync: bool = False,
    ) -> None:
        self.rounds_observed += 1
        self.k_history.append(k_drafted)
        a_acc = self.cfg.ema_accept_alpha
        a_t = self.cfg.ema_time_alpha

        # Update conditional acceptance probabilities for each tested horizon
        for d in range(min(k_drafted, self.max_k)):
            if d < n_accepted:
                self.p_cond[d] = (1.0 - a_acc) * self.p_cond[d] + a_acc * 1.0
            elif d == n_accepted:
                self.p_cond[d] = (1.0 - a_acc) * self.p_cond[d] + a_acc * 0.0
                break

        if n_accepted == 0:
            self.consecutive_zero_accepts += 1
        else:
            self.consecutive_zero_accepts = 0

        # Only update steady-state draft step timing when NOT doing one-time prompt prefill sync!
        if k_drafted > 0 and not is_prefill_sync:
            est_per_step = min(0.015, draft_time_s / float(k_drafted))
            self.draft_step_s = (1.0 - a_t) * self.draft_step_s + a_t * est_per_step
        if self.verify_base_s is None:
            self.verify_base_s = max(1e-5, verify_time_s - k_drafted * self.verify_per_k_s)
        else:
            implied_base = max(1e-5, verify_time_s - k_drafted * self.verify_per_k_s)
            self.verify_base_s = (1.0 - a_t) * self.verify_base_s + a_t * implied_base
        if self.ar_step_s is None:
            self.ar_step_s = self.verify_base_s

        # Trigger K=0 cooldown on sustained zero acceptance (4+ consecutive misses at >=3K ctx)
        if self.consecutive_zero_accepts >= 4 and current_ctx_len >= self.cfg.long_ctx_threshold:
            self.in_fallback = True
            self.fallback_steps_remaining = self.cfg.fallback_cooldown_long_ctx


@dataclass
class AdaptiveSpeculativeResult(SpeculativeDecodeResult):
    k_history: List[int] = field(default_factory=list)
    k_histogram: Dict[int, int] = field(default_factory=dict)
    ar_fallback_steps: int = 0
    early_stops: int = 0
    final_p_cond: List[float] = field(default_factory=list)


def _draft_token_and_margin(
    z_vec: torch.Tensor,
    W_draft: torch.Tensor,
    vocab_mapping: Optional[VocabMapping],
) -> Tuple[int, float]:
    """Compute greedy draft token ID and top1 - top2 logit margin (cheap confidence signal)."""
    logits = F.linear(z_vec, W_draft)[0, 0]  # [V_d]
    top2_vals, top2_idx = torch.topk(logits, k=2, dim=-1)
    d_raw = top2_idx[0]
    margin = float((top2_vals[0] - top2_vals[1]).item())
    tok = (
        int(vocab_mapping.draft_to_target(d_raw).item())
        if (vocab_mapping is not None and vocab_mapping.is_compressed)
        else int(d_raw.item())
    )
    return tok, margin


@torch.inference_mode()
def adaptive_greedy_speculative_decode(
    target_model: nn.Module,
    flash_head: FlashHead,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    policy_config: Optional[AdaptiveDraftConfig] = None,
    eos_token_ids: Sequence[int] = (1,),
    vocab_mapping: Optional[VocabMapping] = None,
    draft_lm_head_weight: Optional[torch.Tensor] = None,
    fp32_lm_head: bool = False,
) -> AdaptiveSpeculativeResult:
    """Exact greedy speculative decoding with runtime-aware Adaptive Draft Depth K in {0..4}.

    Guarantees identical verification semantics to `exact_greedy_speculative_decode` while
    falling back to pure ordinary autoregressive decoding (K=0, zero draft overhead) when
    drafting is predicted to increase TPOT.
    """
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError("Expected prompt_ids of shape [1, P]")
    device = prompt_ids.device
    eos_set = set(int(x) for x in eos_token_ids)
    P = prompt_ids.shape[1]

    policy = AdaptiveDraftPolicy(policy_config, prompt_len=P)
    max_k = policy.max_k

    base_causal = target_model.get_base_model() if hasattr(target_model, "get_base_model") else target_model
    inner_model = base_causal.model
    embed_tokens = inner_model.embed_tokens
    target_lm_weight = base_causal.lm_head.weight
    if draft_lm_head_weight is not None:
        W_draft = draft_lm_head_weight
    elif vocab_mapping is not None and vocab_mapping.is_compressed:
        W_draft = vocab_mapping.slice_lm_head(target_lm_weight)
    else:
        W_draft = target_lm_weight

    aux_layer_ids = flash_head.config.aux_layer_ids

    _sync_if_cuda(device)
    t0 = time.perf_counter()

    # Prefill target on prompt x_0 .. x_{P-1}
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
    per_horizon_hits = [0] * max_k
    per_horizon_trials = [0] * max_k
    ar_fallback_steps = 0

    def _finish(term_reason: str) -> AdaptiveSpeculativeResult:
        _sync_if_cuda(device)
        hist: Dict[int, int] = {}
        for kv in policy.k_history:
            hist[kv] = hist.get(kv, 0) + 1
        return AdaptiveSpeculativeResult(
            generated_ids=generated,
            full_ids=full_ids,
            termination_reason=term_reason,
            num_rounds=len(accepted_per_round),
            target_forwards=target_forwards,
            accepted_per_round=accepted_per_round,
            committed_per_round=committed_per_round,
            per_horizon_hits=per_horizon_hits,
            per_horizon_trials=per_horizon_trials,
            ttft_s=ttft_s,
            total_time_s=time.perf_counter() - t0,
            draft_time_s=draft_time_s,
            verify_time_s=verify_time_s,
            k_history=list(policy.k_history),
            k_histogram=hist,
            ar_fallback_steps=ar_fallback_steps,
            early_stops=policy.early_stops,
            final_p_cond=[round(x, 4) for x in policy.p_cond],
        )

    if max_new_tokens <= 0:
        return _finish("max_new_tokens")

    generated.append(first_tok)
    full_ids.append(first_tok)
    if first_tok in eos_set or len(generated) >= max_new_tokens:
        return _finish("eos" if first_tok in eos_set else "max_new_tokens")

    # State invariant (identical to exact_greedy_speculative_decode, extended for K=0):
    # - `target_cache` has KV for full_ids[0 .. L-2] (length L - 1).
    # - `pending_aux_chunks` stores target aux slices for positions [draft_kv_len .. L-2].
    #   During K=0 AR fallback steps, we append the 1-token aux slice (zero draft compute!)
    #   so if drafting re-engages later, `draft_kv` catches up in ONE batched sync with ZERO error!
    draft_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    draft_kv_len = 0
    pending_aux_chunks: List[torch.Tensor] = [aux_prefill]

    termination_reason = "max_new_tokens"

    while len(generated) < max_new_tokens:
        L = len(full_ids)
        remaining = max_new_tokens - len(generated)
        k_budget = policy.choose_k(current_ctx_len=L, remaining_tokens=remaining)

        if k_budget == 0:
            # ---- Pure K=0 Ordinary Autoregressive Fallback Step ----
            _sync_if_cuda(device)
            ta0 = time.perf_counter()
            step_in = torch.tensor([[full_ids[-1]]], dtype=torch.long, device=device)
            step_pos = torch.tensor([[L - 1]], dtype=torch.long, device=device)
            aux_ar, z_ar, target_cache = extract_target_features_with_hooks(
                target_model,
                input_ids=step_in,
                aux_layer_ids=aux_layer_ids,
                position_ids=step_pos,
                past_key_values=target_cache,
                use_cache=True,
                no_grad=True,
            )
            ar_logits = _compute_lm_head_logits(z_ar, target_lm_weight, fp32_lm_head=fp32_lm_head)
            next_tok = int(ar_logits[0, 0].argmax(dim=-1).item())
            _sync_if_cuda(device)
            dt_ar = time.perf_counter() - ta0

            verify_time_s += dt_ar
            target_forwards += 1
            ar_fallback_steps += 1
            policy.observe_ar_step(dt_ar)

            generated.append(next_tok)
            full_ids.append(next_tok)
            accepted_per_round.append(0)
            committed_per_round.append(1)
            pending_aux_chunks.append(aux_ar)

            if next_tok in eos_set:
                termination_reason = "eos"
                break
            if len(generated) >= max_new_tokens:
                termination_reason = "max_new_tokens"
                break
            continue

        # ---- Speculative Round with K_budget in {1..4} + Online Confidence Early-Stop ----
        _sync_if_cuda(device)
        td0 = time.perf_counter()

        pending_aux = (
            pending_aux_chunks[0]
            if len(pending_aux_chunks) == 1
            else torch.cat(pending_aux_chunks, dim=1)
        )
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

        d0, margin0 = _draft_token_and_margin(z_step[:, -1:, :], W_draft, vocab_mapping)
        draft_tokens: List[int] = [d0]

        if policy.should_continue_drafting(0, k_budget, margin0):
            temp_kv = draft_kv
            h_rec = h_step[:, -1:, :]
            prev_draft_tok = d0
            for d in range(1, k_budget):
                step_in = torch.tensor([[prev_draft_tok]], dtype=torch.long, device=device)
                step_pos = torch.tensor([[L - 1 + d]], dtype=torch.long, device=device)
                h_rec, z_rec, temp_kv = flash_head.step_decode(
                    input_ids=step_in,
                    features=h_rec,
                    embed_tokens=embed_tokens,
                    position_ids=step_pos,
                    past_key_value=temp_kv,
                    is_fused=True,
                )
                dk, margink = _draft_token_and_margin(z_rec, W_draft, vocab_mapping)
                draft_tokens.append(dk)
                prev_draft_tok = dk
                if not policy.should_continue_drafting(d, k_budget, margink):
                    break

        k_actual = len(draft_tokens)
        _sync_if_cuda(device)
        dt_draft = time.perf_counter() - td0
        draft_time_s += dt_draft

        # ---- Target Verification Forward Pass ----
        _sync_if_cuda(device)
        tv0 = time.perf_counter()

        verify_ids = torch.tensor(
            [[full_ids[-1]] + draft_tokens], dtype=torch.long, device=device
        )
        verify_pos = torch.arange(
            L - 1, L - 1 + 1 + k_actual, dtype=torch.long, device=device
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

        verify_logits = _compute_lm_head_logits(z_ntp_verify, target_lm_weight, fp32_lm_head=fp32_lm_head)
        target_preds = verify_logits[0].argmax(dim=-1).tolist()

        _sync_if_cuda(device)
        dt_verify = time.perf_counter() - tv0
        verify_time_s += dt_verify

        # ---- Exact Greedy Verification & Rollback ----
        n_accepted = 0
        for d in range(k_actual):
            per_horizon_trials[d] += 1
            if draft_tokens[d] == target_preds[d]:
                n_accepted += 1
                per_horizon_hits[d] += 1
            else:
                break

        policy.observe_spec_round(
            k_drafted=k_actual,
            n_accepted=n_accepted,
            draft_time_s=dt_draft,
            verify_time_s=dt_verify,
            current_ctx_len=L,
            is_prefill_sync=(n_sync > max_k + 2),
        )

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

        new_target_cache_len = len(full_ids) - 1
        _crop_target_cache(target_cache, new_target_cache_len)
        pending_aux_chunks = [aux_verify[:, : n_accepted + 1, :].contiguous()]

    return _finish(termination_reason)
