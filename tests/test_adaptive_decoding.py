"""CPU exactness & behavioral tests for Adaptive Draft Depth (K in {0, 1, 2, 3, 4})."""

from __future__ import annotations

from collections import Counter

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from flash_tr.config import FlashHeadConfig
from flash_tr.decoding.adaptive import (
    AdaptiveDraftConfig,
    AdaptiveDraftPolicy,
    adaptive_greedy_speculative_decode,
)
from flash_tr.decoding.speculative import standard_greedy_decode
from flash_tr.modeling.flash_head import FlashHead
from flash_tr.modeling.vocab_mapping import build_frequency_ranked_mapping


def _make_pair(vocab_size: int = 80, seed: int = 123, dtype: torch.dtype = torch.float64):
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
    )
    target = Qwen3ForCausalLM(qcfg).to(dtype=dtype).eval()
    fcfg = FlashHeadConfig(
        hidden_size=32,
        vocab_size=vocab_size,
        num_target_layers=6,
        aux_layer_ids=(2, 4, 6),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=32,
        num_draft_steps=4,
        pad_token_id=2,
        bos_token_id=0,
        eos_token_id=1,
    )
    head = FlashHead(fcfg).to(dtype=dtype).eval()
    return target, head


def test_adaptive_exact_match_with_fallback_and_probing():
    """Low-acceptance random drafter triggers K=0 fallback + K=1 probes while staying bit-exact."""
    target, head = _make_pair(vocab_size=80, seed=77, dtype=torch.float64)
    prompt = torch.tensor([[5, 12, 23, 34, 45, 56, 67]], dtype=torch.long)

    ref_ids, _ = standard_greedy_decode(target, prompt, max_new_tokens=40, eos_token_ids=(1,))

    # Aggressive short cooldown so we exercise spec -> K=0 fallback -> K=1 probe -> K=0 transitions!
    acfg = AdaptiveDraftConfig(
        max_k=4,
        fallback_cooldown_short_ctx=4,
        fallback_cooldown_long_ctx=4,
        speedup_hysteresis=0.05,
        init_p_short=(0.10, 0.05, 0.02, 0.01),
    )
    res = adaptive_greedy_speculative_decode(
        target, head, prompt, max_new_tokens=40, policy_config=acfg, eos_token_ids=(1,)
    )

    assert res.generated_ids == ref_ids, f"Mismatch: {res.generated_ids} != {ref_ids}"
    assert res.ar_fallback_steps > 0, "Expected K=0 AR fallback steps on low-acceptance drafter"
    assert 0 in res.k_histogram
    assert any(k > 0 for k in res.k_histogram), "Expected recovery probing rounds with K > 0"


def test_adaptive_exact_match_compressed_vocab_and_fp32_lm_head():
    """Verify adaptive decoding with FR-Spec compressed vocab + FP32 LM-head matches AR exactly."""
    target, head = _make_pair(vocab_size=80, seed=88, dtype=torch.float32)
    counts = Counter({i: 100 - i for i in range(3, 55)})
    vm = build_frequency_ranked_mapping(counts, target_vocab_size=80, draft_vocab_size=24)
    prompt = torch.tensor([[10, 15, 20, 25, 30]], dtype=torch.long)

    ref_ids, _ = standard_greedy_decode(
        target, prompt, max_new_tokens=30, eos_token_ids=(1,), fp32_lm_head=True
    )
    acfg = AdaptiveDraftConfig(
        max_k=4,
        fallback_cooldown_short_ctx=3,
        min_logit_margin_to_continue=0.1,
    )
    res = adaptive_greedy_speculative_decode(
        target,
        head,
        prompt,
        max_new_tokens=30,
        policy_config=acfg,
        eos_token_ids=(1,),
        vocab_mapping=vm,
        fp32_lm_head=True,
    )
    assert res.generated_ids == ref_ids


def test_adaptive_exact_match_early_eos():
    """Verify EOS inside speculative rounds AND K=0 fallback stops identically to AR."""
    target, head = _make_pair(vocab_size=80, seed=99, dtype=torch.float64)
    prompt = torch.tensor([[3, 8, 19, 42]], dtype=torch.long)

    # First see what token appears at step 7 and treat it as EOS
    probe_ids, _ = standard_greedy_decode(target, prompt, max_new_tokens=20, eos_token_ids=(999,))
    forced_eos = probe_ids[7]

    ref_ids, _ = standard_greedy_decode(target, prompt, max_new_tokens=20, eos_token_ids=(forced_eos,))
    res = adaptive_greedy_speculative_decode(
        target,
        head,
        prompt,
        max_new_tokens=20,
        policy_config=AdaptiveDraftConfig(max_k=4, fallback_cooldown_short_ctx=3),
        eos_token_ids=(forced_eos,),
    )
    assert res.generated_ids == ref_ids
    assert res.termination_reason == "eos"
    assert res.generated_ids[-1] == forced_eos


def test_adaptive_policy_selects_higher_k_when_acceptance_high_and_zero_when_low():
    """Verify latency-optimal controller ramps up K when acceptance is high and falls back when low."""
    pol_high = AdaptiveDraftPolicy(AdaptiveDraftConfig(max_k=4), prompt_len=128)
    for _ in range(10):
        pol_high.observe_spec_round(
            k_drafted=3, n_accepted=3, draft_time_s=0.006, verify_time_s=0.055, current_ctx_len=160
        )
    k_high = pol_high.choose_k(current_ctx_len=160, remaining_tokens=64)
    assert k_high >= 3, f"Expected K>=3 for high acceptance, got {k_high}"

    pol_low = AdaptiveDraftPolicy(AdaptiveDraftConfig(max_k=4), prompt_len=8192)
    for _ in range(5):
        pol_low.observe_spec_round(
            k_drafted=2, n_accepted=0, draft_time_s=0.008, verify_time_s=0.062, current_ctx_len=8200
        )
    k_low = pol_low.choose_k(current_ctx_len=8200, remaining_tokens=64)
    assert k_low == 0, f"Expected K=0 fallback on 8K zero-acceptance workload, got {k_low}"
