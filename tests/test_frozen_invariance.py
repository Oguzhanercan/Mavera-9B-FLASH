"""Test C: Frozen-backbone invariance & hook feature-extraction bit-equivalence."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flash_tr.config import FlashHeadConfig, SoftMTPConfig
from flash_tr.decoding.speculative import standard_greedy_decode
from flash_tr.modeling.flash_head import FlashHead, extract_target_features_with_hooks
from flash_tr.objectives.soft_mtp import build_preshifted_ntp_labels, compute_mtp_objective


def _hash_model_params(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def test_hook_extraction_matches_hf_hidden_states_bit_exact():
    torch.manual_seed(55)
    qcfg = Qwen3Config(
        vocab_size=64,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=6,
        rms_norm_eps=1e-6,
    )
    target = Qwen3ForCausalLM(qcfg).eval()
    inp = torch.randint(0, 64, (2, 10))
    aux_ids = (2, 4, 5)

    with torch.no_grad():
        hf_out = target(input_ids=inp, output_hidden_states=True)
        aux_hook, z_ntp_hook, _ = extract_target_features_with_hooks(
            target, inp, aux_layer_ids=aux_ids, no_grad=True
        )
        aux_hf = torch.cat([hf_out.hidden_states[i] for i in aux_ids], dim=-1)
        z_ntp_hf = hf_out.hidden_states[-1]  # post-final-norm in Qwen3Model

    assert (aux_hook - aux_hf).abs().max().item() == 0.0
    assert (z_ntp_hook - z_ntp_hf).abs().max().item() == 0.0


def test_frozen_backbone_invariance_under_soft_and_hard_mtp():
    torch.manual_seed(77)
    qcfg = Qwen3Config(
        vocab_size=64,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=6,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    target = Qwen3ForCausalLM(qcfg).eval()
    for p in target.parameters():
        p.requires_grad_(False)

    fcfg = FlashHeadConfig(
        hidden_size=24,
        vocab_size=64,
        num_target_layers=6,
        aux_layer_ids=(2, 4, 5),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=6,
        intermediate_size=24,
        num_draft_steps=2,
    )
    head = FlashHead(fcfg)

    prompt = torch.randint(3, 64, (1, 8))
    before_hash = _hash_model_params(target)
    before_gen, _ = standard_greedy_decode(target, prompt, max_new_tokens=20, eos_token_ids=(1,))
    before_head_hash = _hash_model_params(head)

    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    for obj_name in ("soft_mtp", "hard_mtp"):
        cfg = SoftMTPConfig(objective=obj_name, mtp_weight=1.0, fp32_routing=True, ce_backend="chunked")
        for _ in range(3):
            inp = torch.randint(3, 64, (2, 12))
            labels = build_preshifted_ntp_labels(inp)
            opt.zero_grad()
            aux, z_ntp, _ = extract_target_features_with_hooks(
                target, inp, fcfg.aux_layer_ids, no_grad=True
            )
            z_drafts = head.forward_ttt(aux, inp, target.model.embed_tokens)
            out = compute_mtp_objective(z_ntp, z_drafts, target.lm_head.weight, labels, config=cfg)
            out.total_loss.backward()
            opt.step()

    after_hash = _hash_model_params(target)
    after_gen, _ = standard_greedy_decode(target, prompt, max_new_tokens=20, eos_token_ids=(1,))
    after_head_hash = _hash_model_params(head)

    assert before_hash == after_hash, "Frozen target parameters were mutated!"
    assert before_gen == after_gen, "Frozen target greedy output changed!"
    assert before_head_hash != after_head_hash, "FLASH-Head parameters did not update!"
    for name, p in target.named_parameters():
        assert p.grad is None, f"Frozen target parameter {name} unexpectedly received a gradient!"
