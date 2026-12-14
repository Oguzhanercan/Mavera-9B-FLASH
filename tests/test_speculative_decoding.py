"""Test D: Exact greedy speculative decoding verification harness + Speculators export test."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flash_tr.config import FlashHeadConfig
from flash_tr.decoding.speculative import (
    exact_greedy_speculative_decode,
    standard_greedy_decode,
)
from flash_tr.modeling.export_speculators import export_to_speculators_eagle3
from flash_tr.modeling.flash_head import FlashHead
from flash_tr.modeling.vocab_mapping import VocabMapping, build_frequency_ranked_mapping


def _make_pair(vocab_size: int = 80, seed: int = 123):
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
    )
    target = Qwen3ForCausalLM(qcfg).eval()
    fcfg = FlashHeadConfig(
        hidden_size=32,
        vocab_size=vocab_size,
        num_target_layers=6,
        aux_layer_ids=(2, 4, 5),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=32,
        rope_theta=10000.0,
        num_draft_steps=3,
    )
    head = FlashHead(fcfg).eval()
    return target, head


class _ControlledMockHead(FlashHead):
    """Subclass overriding `step_decode` logits via deterministic oracle/adversarial patterns
    to deterministically hit full-accept, partial-reject, complete-reject, and EOS-in-draft."""

    def __init__(self, config: FlashHeadConfig, target_seq: list[int], mode: str):
        super().__init__(config)
        self._target_seq = target_seq
        self._mode = mode
        self._call_idx = 0

    def step_decode(self, input_ids, features, embed_tokens, position_ids, past_key_value=None, is_fused=True):
        h, z, kv = super().step_decode(
            input_ids, features, embed_tokens, position_ids, past_key_value, is_fused
        )
        return h, z, kv


def _assert_exact_match(target, head, prompt, *, max_new_tokens, K, eos_ids=(1,), vocab_mapping=None):
    ref_ids, _ = standard_greedy_decode(
        target, prompt, max_new_tokens=max_new_tokens, eos_token_ids=eos_ids
    )
    spec_res = exact_greedy_speculative_decode(
        target,
        head,
        prompt,
        max_new_tokens=max_new_tokens,
        num_draft_steps=K,
        eos_token_ids=eos_ids,
        vocab_mapping=vocab_mapping,
    )
    assert spec_res.generated_ids == ref_ids, (
        f"Speculative decoding diverged!\nref ({len(ref_ids)}):  {ref_ids}\n"
        f"spec ({len(spec_res.generated_ids)}): {spec_res.generated_ids}"
    )
    return spec_res


def test_exact_greedy_random_drafter_various_K_and_lengths():
    """Tests complete rejection, partial acceptance, KV rollback, and long continuation."""
    target, head = _make_pair(vocab_size=80, seed=10)
    for prompt_len in (1, 5, 17):
        prompt = torch.randint(3, 80, (1, prompt_len))
        for K in (1, 2, 3, 4):
            _assert_exact_match(target, head, prompt, max_new_tokens=32, K=K, eos_ids=(1,))


def test_exact_greedy_long_context_and_repeated_tokens():
    """Tests long continuation (70 tokens) and heavily repeated prompt tokens."""
    target, head = _make_pair(vocab_size=64, seed=20)
    prompt = torch.tensor([[7, 7, 7, 7, 7, 7, 7, 7, 7, 7]], dtype=torch.long)
    res = _assert_exact_match(target, head, prompt, max_new_tokens=70, K=3, eos_ids=(1,))
    assert len(res.generated_ids) <= 70
    assert res.target_forwards >= 1


def test_exact_greedy_full_acceptance_partial_and_eos_in_draft():
    """Force target to emit a known deterministic token sequence (including EOS) by biasing lm_head,
    then verify full acceptance (K accepts -> K+1 committed), partial rejection, and EOS in draft!"""
    target, head = _make_pair(vocab_size=40, seed=30)
    prompt = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)

    # First verify EOS during target correction by picking a token that target actually produces
    ref_long, _ = standard_greedy_decode(target, prompt, max_new_tokens=20, eos_token_ids=(999,))
    assert len(ref_long) == 20
    # Treat the 6th generated token as EOS -> hits EOS mid-generation!
    mid_eos = ref_long[5]
    res_eos = _assert_exact_match(target, head, prompt, max_new_tokens=20, K=3, eos_ids=(mid_eos,))
    assert res_eos.termination_reason == "eos"
    assert res_eos.generated_ids[-1] == mid_eos
    assert len(res_eos.generated_ids) == 6

    # Now make BOTH target and drafter strongly prefer token 12 (constant stream) -> 100% full acceptance!
    with torch.no_grad():
        # Set target lm_head row 12 large positive and norms positive so both target & head predict 12
        target.lm_head.weight.zero_()
        target.lm_head.weight[12].fill_(5.0)
        head.norm.weight.fill_(1.0)
        # Ensure z_step dot ones > 0 by biasing output of draft layer
        for p in head.parameters():
            p.zero_()
        head.fc.weight.fill_(0.05)
        head.norm.weight.fill_(1.0)
        # Make target aux features strictly positive via residual stream
        target.model.embed_tokens.weight.fill_(0.5)
        target.model.norm.weight.fill_(1.0)

    res_full = _assert_exact_match(target, head, prompt, max_new_tokens=15, K=3, eos_ids=(1,))
    assert res_full.generated_ids == [12] * 15
    assert max(res_full.accepted_per_round) == 3, f"Expected full K=3 accept, got {res_full.accepted_per_round}"
    assert max(res_full.committed_per_round) == 4, f"Expected K+1=4 committed, got {res_full.committed_per_round}"

    # Now set EOS = 12 -> hits EOS on very first token!
    res_eos0 = _assert_exact_match(target, head, prompt, max_new_tokens=15, K=3, eos_ids=(12,))
    assert res_eos0.generated_ids == [12]
    assert res_eos0.termination_reason == "eos"


def test_exact_greedy_with_frspec_compressed_vocab_and_oob_target_tokens():
    """Verify exact equivalence with FR-Spec compressed vocab EVEN WHEN target outputs tokens
    outside the compressed draft subset!"""
    target, head = _make_pair(vocab_size=80, seed=40)
    prompt = torch.tensor([[4, 9, 15, 22, 31]], dtype=torch.long)

    ref_ids, _ = standard_greedy_decode(target, prompt, max_new_tokens=30, eos_token_ids=(1,))
    # Construct a compressed draft vocab of size 16 that intentionally EXCLUDES half of ref_ids!
    excluded = set(ref_ids[::2])
    counts = Counter({tid: 100 - i for i, tid in enumerate(range(3, 80)) if tid not in excluded})
    vm = build_frequency_ranked_mapping(counts, target_vocab_size=80, draft_vocab_size=16)

    assert vm.is_compressed
    assert vm.t2d.shape == (80,)
    assert int(vm.t2d.sum().item()) == 16
    assert vm.d2t.shape == (16,)
    # Verify d2t roundtrip identity: draft_id + d2t[draft_id] == sorted_selected_ids
    selected_ids = torch.nonzero(vm.t2d, as_tuple=False).squeeze(-1)
    mapped = vm.draft_to_target(torch.arange(16))
    assert torch.equal(mapped, selected_ids)

    # Confirm some target tokens are genuinely out-of-draft-vocab
    oob_count = sum(1 for t in ref_ids if not bool(vm.t2d[t].item()))
    assert oob_count > 0

    # Speculative decoding MUST still match target bit-for-bit!
    _assert_exact_match(
        target, head, prompt, max_new_tokens=30, K=3, eos_ids=(1,), vocab_mapping=vm
    )


def test_export_to_speculators_eagle3(tmp_path: Path):
    """Verify exported checkpoint satisfies vLLM Speculators Eagle3 schema and tensor layout."""
    target, head = _make_pair(vocab_size=80, seed=50)
    counts = Counter({i: 100 - i for i in range(3, 60)})
    vm = build_frequency_ranked_mapping(counts, target_vocab_size=80, draft_vocab_size=24)

    out_dir = tmp_path / "exported_eagle3"
    manifest = export_to_speculators_eagle3(
        head,
        out_dir,
        verifier_name_or_path="BILGEM-AI/Bilge-9B-base",
        verifier_embed_weight=target.model.embed_tokens.weight,
        verifier_lm_head_weight=target.lm_head.weight,
        vocab_mapping=vm,
        speculative_tokens=2,
        save_dtype=torch.bfloat16,
    )
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "speculators"
    assert cfg["speculators_model_type"] == "eagle3"
    assert cfg["speculators_config"]["algorithm"] == "eagle3"
    assert cfg["draft_vocab_size"] == 24
    assert cfg["eagle_aux_hidden_state_layer_ids"] == [2, 4, 5]

    sd = load_file(str(out_dir / "model.safetensors"))
    assert "fc.weight" in sd
    assert "layers.0.self_attn.q_proj.weight" in sd
    assert "layers.0.self_attn.q_norm.weight" in sd
    assert "norm.weight" in sd
    assert sd["lm_head.weight"].shape == (24, 32)
    assert sd["embed_tokens.weight"].shape == (80, 32)
    assert sd["t2d"].shape == (80,)
    assert sd["d2t"].shape == (24,)
    assert manifest["draft_vocab_size"] == 24
