"""Test B: Strict no-future-leakage and TTT train-vs-inference equivalence."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flash_tr.config import FlashHeadConfig
from flash_tr.modeling.flash_head import FlashHead, extract_target_features_with_hooks


def _make_model(seed: int = 11):
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=64,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=6,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        tie_word_embeddings=False,
    )
    target = Qwen3ForCausalLM(qcfg).double().eval()
    fcfg = FlashHeadConfig(
        hidden_size=24,
        vocab_size=64,
        num_target_layers=6,
        aux_layer_ids=(2, 4, 5),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=6,
        intermediate_size=24,
        rope_theta=10000.0,
        num_draft_steps=3,
    )
    head = FlashHead(fcfg).double().eval()
    return target, head


@torch.no_grad()
def test_no_future_target_hidden_or_token_leakage():
    """Perturbing aux_h[:, >t] or input_ids[:, >t+k] must have EXACTLY 0.0 effect on z_k[:, t]."""
    target, head = _make_model(seed=101)
    T = 14
    inp = torch.randint(3, 64, (1, T))
    aux, _, _ = extract_target_features_with_hooks(target, inp, head.config.aux_layer_ids, no_grad=True)

    z_orig = head.forward_ttt(aux, inp, target.model.embed_tokens, num_draft_steps=3)

    t = 5  # Anchor position
    # 1. Perturb ALL future target aux hidden states (> t)
    aux_pert = aux.clone()
    aux_pert[:, t + 1 :, :] += 10.0 * torch.randn_like(aux_pert[:, t + 1 :, :])
    z_pert_aux = head.forward_ttt(aux_pert, inp, target.model.embed_tokens, num_draft_steps=3)
    for k_idx in range(3):
        diff = (z_orig[k_idx][:, : t + 1, :] - z_pert_aux[k_idx][:, : t + 1, :]).abs().max().item()
        assert diff == 0.0, f"Future aux hidden leaked into horizon k={k_idx + 1} at <=t! diff={diff}"

    # 2. For each horizon k, perturbing input_ids[:, > t + k] must have EXACTLY 0.0 effect on z_k[:, t]
    for k in (1, 2, 3):
        inp_pert = inp.clone()
        inp_pert[:, t + k + 1 :] = (inp_pert[:, t + k + 1 :] + 7) % 60 + 3
        z_pert_tok = head.forward_ttt(aux, inp_pert, target.model.embed_tokens, num_draft_steps=3)
        diff = (z_orig[k - 1][:, t, :] - z_pert_tok[k - 1][:, t, :]).abs().max().item()
        assert diff == 0.0, f"Future token > t+k leaked into horizon k={k} at t={t}! diff={diff}"


@torch.no_grad()
def test_no_cross_document_leakage_in_packed_stream():
    """Perturbing document 1 must have EXACTLY 0.0 effect on document 0, and vice versa."""
    target, head = _make_model(seed=202)
    T = 14
    inp = torch.randint(3, 64, (1, T))
    doc_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    aux = torch.randn(1, T, 3 * 24, dtype=torch.float64)

    z_orig = head.forward_ttt(aux, inp, target.model.embed_tokens, doc_ids=doc_ids, num_draft_steps=2)

    # Perturb document 1 completely -> document 0 positions must be bit-identical
    inp_p1 = inp.clone()
    inp_p1[:, 7:] = (inp_p1[:, 7:] + 13) % 60 + 3
    aux_p1 = aux.clone()
    aux_p1[:, 7:, :] += 5.0
    z_p1 = head.forward_ttt(aux_p1, inp_p1, target.model.embed_tokens, doc_ids=doc_ids, num_draft_steps=2)
    for k in (1, 2):
        # Valid doc-0 anchor positions for horizon k are 0 .. 7 - 1 - k
        valid_end = 7 - k
        diff = (z_orig[k - 1][:, :valid_end, :] - z_p1[k - 1][:, :valid_end, :]).abs().max().item()
        assert diff == 0.0, f"Doc 1 leaked into Doc 0 at horizon k={k}: diff={diff}"

    # Perturb document 0 completely -> document 1 positions must be bit-identical
    inp_p0 = inp.clone()
    inp_p0[:, :7] = (inp_p0[:, :7] + 17) % 60 + 3
    aux_p0 = aux.clone()
    aux_p0[:, :7, :] += 5.0
    z_p0 = head.forward_ttt(aux_p0, inp_p0, target.model.embed_tokens, doc_ids=doc_ids, num_draft_steps=2)
    for k in (1, 2):
        diff = (z_orig[k - 1][:, 7:, :] - z_p0[k - 1][:, 7:, :]).abs().max().item()
        assert diff == 0.0, f"Doc 0 leaked into Doc 1 at horizon k={k}: diff={diff}"


@torch.no_grad()
def test_ttt_matches_incremental_inference_kv_rollout():
    """Verify forward_ttt matches step_decode KV-cache rollout to float64 precision (<1e-12)."""
    target, head = _make_model(seed=303)
    T = 12
    inp = torch.randint(3, 64, (1, T))
    aux, _, _ = extract_target_features_with_hooks(target, inp, head.config.aux_layer_ids, no_grad=True)

    z_ttt = head.forward_ttt(aux, inp, target.model.embed_tokens, num_draft_steps=3)

    # Now simulate incremental inference from prefix ending at anchor t = 6 (so prefix length P = 7: x_0..x_6,
    # target just predicted x_7, and we draft x_8, x_9, x_10!)
    t = 6
    P = t + 1
    # Step 0: ingest aux[:, :P] paired with inp[:, 1:P+1] at positions 1..P
    h0, z0, draft_kv = head.step_decode(
        input_ids=inp[:, 1 : P + 1],
        features=aux[:, :P, :],
        embed_tokens=target.model.embed_tokens,
        position_ids=torch.arange(1, P + 1, dtype=torch.long).unsqueeze(0),
        past_key_value=None,
        is_fused=False,
    )
    diff0 = (z0[:, -1, :] - z_ttt[0][:, t, :]).abs().max().item()
    assert diff0 < 1e-12, f"Step 0 TTT vs inference mismatch: {diff0}"

    # Step 1: feed token x_{t+2} and recurrent h0[:, -1:] at position P + 1
    h1, z1, kv1 = head.step_decode(
        input_ids=inp[:, t + 2 : t + 3],
        features=h0[:, -1:, :],
        embed_tokens=target.model.embed_tokens,
        position_ids=torch.tensor([[P + 1]], dtype=torch.long),
        past_key_value=draft_kv,
        is_fused=True,
    )
    diff1 = (z1[:, 0, :] - z_ttt[1][:, t, :]).abs().max().item()
    assert diff1 < 1e-12, f"Step 1 TTT vs inference mismatch: {diff1}"

    # Step 2: feed token x_{t+3} and recurrent h1 at position P + 2
    _, z2, _ = head.step_decode(
        input_ids=inp[:, t + 3 : t + 4],
        features=h1,
        embed_tokens=target.model.embed_tokens,
        position_ids=torch.tensor([[P + 2]], dtype=torch.long),
        past_key_value=kv1,
        is_fused=True,
    )
    diff2 = (z2[:, 0, :] - z_ttt[2][:, t, :]).abs().max().item()
    assert diff2 < 1e-12, f"Step 2 TTT vs inference mismatch: {diff2}"
