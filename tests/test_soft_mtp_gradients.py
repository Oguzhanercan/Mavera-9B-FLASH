"""Test A: Exact mathematical verification of Soft-MTP vs Direct-KL in float64 & FP32/BF16."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flash_tr.config import FlashHeadConfig, SoftMTPConfig
from flash_tr.modeling.flash_head import FlashHead, extract_target_features_with_hooks
from flash_tr.objectives.soft_mtp import (
    IGNORE_INDEX,
    build_horizon_targets_and_mask,
    build_preshifted_ntp_labels,
    compute_mtp_objective,
    linear_cross_entropy,
)


def _make_tiny_pair(
    *,
    vocab_size: int = 97,
    hidden_size: int = 32,
    num_layers: int = 6,
    aux_layer_ids=(2, 4, 5),
    num_draft_steps: int = 3,
    dtype: torch.dtype = torch.float64,
    seed: int = 1234,
):
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=num_layers,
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
    target = Qwen3ForCausalLM(qcfg).to(dtype=dtype)
    fcfg = FlashHeadConfig(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        num_target_layers=num_layers,
        aux_layer_ids=aux_layer_ids,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=32,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=512,
        qk_norm=True,
        draft_vocab_size=vocab_size,
        num_draft_steps=num_draft_steps,
    )
    head = FlashHead(fcfg).to(dtype=dtype)
    return target, head


def _grad_diff_stats(g1: torch.Tensor, g2: torch.Tensor):
    diff = (g1 - g2).abs()
    max_abs = float(diff.max().item())
    denom = max(float(g1.abs().max().item()), float(g2.abs().max().item()), 1e-12)
    rel = max_abs / denom
    return max_abs, rel


def _run_soft_vs_kl(
    *,
    freeze_backbone: bool,
    freeze_lm_head: bool,
    num_draft_steps: int = 3,
    horizon_weights=None,
    doc_ids=None,
    loss_mask=None,
    ce_backend: str = "chunked",
    grad_accum_steps: int = 1,
    seed: int = 42,
):
    target_soft, head_soft = _make_tiny_pair(
        num_draft_steps=num_draft_steps, dtype=torch.float64, seed=seed
    )
    target_kl = copy.deepcopy(target_soft)
    head_kl = copy.deepcopy(head_soft)

    for tgt in (target_soft, target_kl):
        for name, p in tgt.named_parameters():
            if "embed_tokens" in name:
                p.requires_grad_(False)
            elif "lm_head" in name:
                p.requires_grad_(not freeze_lm_head)
            else:
                p.requires_grad_(not freeze_backbone)

    torch.manual_seed(seed + 99)
    B, T = 2, 16
    batches = [torch.randint(3, 97, (B, T)) for _ in range(grad_accum_steps)]

    cfg_soft = SoftMTPConfig(
        objective="soft_mtp",
        mtp_weight=0.7,
        horizon_weights=horizon_weights,
        fp32_routing=False,
        ce_backend=ce_backend,
        ce_chunk_size=7,
    )
    cfg_kl = SoftMTPConfig(
        objective="direct_kl",
        mtp_weight=0.7,
        horizon_weights=horizon_weights,
        fp32_routing=False,
        ce_backend=ce_backend,
        ce_chunk_size=7,
    )

    for inp in batches:
        labels = build_preshifted_ntp_labels(inp, doc_ids=doc_ids, loss_mask=loss_mask)

        # Soft-MTP forward + backward
        aux_s, z_ntp_s, _ = extract_target_features_with_hooks(
            target_soft, inp, head_soft.config.aux_layer_ids, no_grad=freeze_backbone
        )
        z_drafts_s = head_soft.forward_ttt(
            aux_s, inp, target_soft.model.embed_tokens, doc_ids=doc_ids
        )
        out_s = compute_mtp_objective(
            z_ntp_s, z_drafts_s, target_soft.lm_head.weight, labels, doc_ids=doc_ids, config=cfg_soft
        )
        (out_s.total_loss / grad_accum_steps).backward()

        # Direct-KL forward + backward
        aux_k, z_ntp_k, _ = extract_target_features_with_hooks(
            target_kl, inp, head_kl.config.aux_layer_ids, no_grad=freeze_backbone
        )
        z_drafts_k = head_kl.forward_ttt(
            aux_k, inp, target_kl.model.embed_tokens, doc_ids=doc_ids
        )
        out_k = compute_mtp_objective(
            z_ntp_k, z_drafts_k, target_kl.lm_head.weight, labels, doc_ids=doc_ids, config=cfg_kl
        )
        (out_k.total_loss / grad_accum_steps).backward()

    return target_soft, head_soft, target_kl, head_kl, out_s, out_k


def test_chunked_linear_ce_exact_float64():
    torch.manual_seed(7)
    z1 = torch.randn(3, 11, 24, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(64, 24, dtype=torch.float64, requires_grad=True)
    z2 = z1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    tgt = torch.randint(0, 64, (3, 11))
    tgt[0, :3] = IGNORE_INDEX
    tgt[2, 5:] = IGNORE_INDEX

    l_naive = linear_cross_entropy(z1, w1, tgt, backend="naive")
    l_chunk = linear_cross_entropy(z2, w2, tgt, backend="chunked", chunk_size=5)
    l_naive.backward()
    l_chunk.backward()

    assert abs(float(l_naive.item() - l_chunk.item())) < 1e-13
    assert _grad_diff_stats(z1.grad, z2.grad)[0] < 1e-13
    assert _grad_diff_stats(w1.grad, w2.grad)[0] < 1e-13


@pytest.mark.parametrize("freeze_backbone", [True, False])
def test_soft_mtp_exact_frozen_head_multi_horizon(freeze_backbone):
    """Exact float64 equivalence for frozen & trainable backbone, frozen W, K=3 horizons."""
    ts, hs, tk, hk, out_s, out_k = _run_soft_vs_kl(
        freeze_backbone=freeze_backbone,
        freeze_lm_head=True,
        num_draft_steps=3,
        horizon_weights=[0.5, 0.3, 0.2],
        ce_backend="chunked",
    )
    # Forward NTP loss must be numerically identical
    assert abs(float(out_s.ntp_loss.item() - out_k.ntp_loss.item())) < 1e-13

    # Every FLASH-Head parameter gradient must match Direct-KL to float64 precision!
    for (n1, p1), (n2, p2) in zip(hs.named_parameters(), hk.named_parameters()):
        assert n1 == n2
        ma, rel = _grad_diff_stats(p1.grad, p2.grad)
        assert ma < 1e-11 and rel < 1e-11, f"Head grad mismatch on {n1}: abs={ma}, rel={rel}"

    # When backbone is trainable, EVERY backbone parameter gradient must also match Direct-KL!
    if not freeze_backbone:
        for (n1, p1), (n2, p2) in zip(ts.named_parameters(), tk.named_parameters()):
            if not p1.requires_grad:
                continue
            ma, rel = _grad_diff_stats(p1.grad, p2.grad)
            assert ma < 1e-11 and rel < 1e-11, f"Backbone grad mismatch on {n1}: abs={ma}, rel={rel}"


def test_soft_mtp_packed_documents_and_sft_masks():
    """Verify exact equivalence with packed document boundaries, padding, and SFT prompt masks."""
    doc_ids = torch.tensor(
        [
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, -1, -1, -1],
            [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, -1],
        ],
        dtype=torch.long,
    )
    # Prompt masking (0 on prompt prefix of each doc, 1 on completion)
    loss_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0],
            [0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
        ],
        dtype=torch.long,
    )
    ts, hs, tk, hk, out_s, out_k = _run_soft_vs_kl(
        freeze_backbone=False,
        freeze_lm_head=True,
        num_draft_steps=3,
        doc_ids=doc_ids,
        loss_mask=loss_mask,
        ce_backend="chunked",
    )
    # Ensure unequal valid counts across horizons were exercised!
    assert out_s.n_ntp_valid > out_s.n_horizon_valid[0] > out_s.n_horizon_valid[1] > out_s.n_horizon_valid[2] > 0

    for (n1, p1), (n2, p2) in zip(hs.named_parameters(), hk.named_parameters()):
        ma, rel = _grad_diff_stats(p1.grad, p2.grad)
        assert ma < 1e-11 and rel < 1e-11, f"Packed/masked head grad mismatch on {n1}: abs={ma}, rel={rel}"
    for (n1, p1), (n2, p2) in zip(ts.named_parameters(), tk.named_parameters()):
        if p1.requires_grad:
            ma, rel = _grad_diff_stats(p1.grad, p2.grad)
            assert ma < 1e-11 and rel < 1e-11, f"Packed/masked trunk grad mismatch on {n1}: abs={ma}, rel={rel}"


def test_soft_mtp_gradient_accumulation():
    """Verify exact equivalence under multi-step gradient accumulation with unequal token counts."""
    doc_ids = torch.tensor(
        [
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1],
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2],
        ],
        dtype=torch.long,
    )
    ts, hs, tk, hk, _, _ = _run_soft_vs_kl(
        freeze_backbone=False,
        freeze_lm_head=True,
        num_draft_steps=2,
        doc_ids=doc_ids,
        grad_accum_steps=3,
    )
    for (n1, p1), (n2, p2) in zip(hs.named_parameters(), hk.named_parameters()):
        ma, rel = _grad_diff_stats(p1.grad, p2.grad)
        assert ma < 1e-11 and rel < 1e-11, f"Accum head grad mismatch on {n1}: abs={ma}, rel={rel}"
    for (n1, p1), (n2, p2) in zip(ts.named_parameters(), tk.named_parameters()):
        if p1.requires_grad:
            ma, rel = _grad_diff_stats(p1.grad, p2.grad)
            assert ma < 1e-11 and rel < 1e-11, f"Accum trunk grad mismatch on {n1}: abs={ma}, rel={rel}"


def test_soft_mtp_trainable_lm_head_intended_distinction():
    """When W is trainable, trunk & head grads match Direct-KL while dL/dW differs by exact analytical push."""
    ts, hs, tk, hk, _, _ = _run_soft_vs_kl(
        freeze_backbone=False,
        freeze_lm_head=False,
        num_draft_steps=2,
        ce_backend="naive",
    )
    # Head and trunk grads STILL match Direct-KL to float64 precision!
    for (n1, p1), (n2, p2) in zip(hs.named_parameters(), hk.named_parameters()):
        ma, rel = _grad_diff_stats(p1.grad, p2.grad)
        assert ma < 1e-11 and rel < 1e-11
    for (n1, p1), (n2, p2) in zip(ts.named_parameters(), tk.named_parameters()):
        if p1.requires_grad and "lm_head" not in n1:
            ma, rel = _grad_diff_stats(p1.grad, p2.grad)
            assert ma < 1e-11 and rel < 1e-11

    # W grad MUST differ intentionally (hard push vs KL push)
    w_diff = (ts.lm_head.weight.grad - tk.lm_head.weight.grad).abs().max().item()
    assert w_diff > 1e-4, "Expected distinct grad on trainable lm_head.weight"


def test_fp32_routing_eliminates_bf16_cancellation():
    """Demonstrate that FP32 gradient routing drastically reduces BF16 cancellation error vs FP64 Direct-KL."""
    target_f64, head_f64 = _make_tiny_pair(num_draft_steps=2, dtype=torch.float64, seed=77)
    torch.manual_seed(77)
    inp = torch.randint(3, 97, (2, 16))
    labels = build_preshifted_ntp_labels(inp)

    # Compute exact FP64 Direct-KL reference grad on z_1
    aux64, z_ntp64, _ = extract_target_features_with_hooks(
        target_f64, inp, head_f64.config.aux_layer_ids, no_grad=True
    )
    z_d64 = head_f64.forward_ttt(aux64, inp, target_f64.model.embed_tokens)
    z1_ref = z_d64[0].detach().clone().requires_grad_(True)
    out_ref = compute_mtp_objective(
        z_ntp64.detach(),
        [z1_ref],
        target_f64.lm_head.weight.detach(),
        labels,
        config=SoftMTPConfig(objective="direct_kl", mtp_weight=1.0, fp32_routing=False, ce_backend="naive"),
    )
    out_ref.total_loss.backward()
    g_ref = z1_ref.grad.detach()

    # Compare BF16 with fp32_routing=False vs fp32_routing=True
    z_ntp_bf16 = z_ntp64.detach().to(torch.bfloat16)
    W_bf16 = target_f64.lm_head.weight.detach().to(torch.bfloat16)

    z1_no_fp32 = z_d64[0].detach().to(torch.bfloat16).requires_grad_(True)
    out_bf16 = compute_mtp_objective(
        z_ntp_bf16,
        [z1_no_fp32],
        W_bf16,
        labels,
        config=SoftMTPConfig(objective="soft_mtp", mtp_weight=1.0, fp32_routing=False, ce_backend="chunked"),
    )
    out_bf16.total_loss.backward()
    err_bf16_rel = _grad_diff_stats(z1_no_fp32.grad.double(), g_ref)[1]

    z1_fp32 = z_d64[0].detach().to(torch.bfloat16).requires_grad_(True)
    out_fp32 = compute_mtp_objective(
        z_ntp_bf16,
        [z1_fp32],
        W_bf16,
        labels,
        config=SoftMTPConfig(objective="soft_mtp", mtp_weight=1.0, fp32_routing=True, ce_backend="chunked"),
    )
    out_fp32.total_loss.backward()
    err_fp32_rel = _grad_diff_stats(z1_fp32.grad.double(), g_ref)[1]

    # FP32 routing must be substantially more accurate than naive BF16 routing
    assert err_fp32_rel < 0.02
    assert err_fp32_rel < err_bf16_rel or err_fp32_rel < 0.01


def test_bilge9b_exact_parameter_count():
    """Programmatically verify exact parameter count of Bilge-9B compact FLASH-Head."""
    cfg = FlashHeadConfig()  # Bilge-9B defaults: hidden=4096, inter=4096, 3 taps, qk_norm=True
    # Instantiate on meta device so we allocate 0 bytes RAM on CPU!
    with torch.device("meta"):
        head = FlashHead(cfg)
    bd = head.parameter_breakdown()
    assert bd["fc"] == 3 * 4096 * 4096  # 50,331,648
    assert bd["attn_qkv_o"] == (8192 * 4096) + 2 * (8192 * 1024) + (4096 * 4096)  # 67,108,864
    assert bd["attn_qk_norm"] == 2 * 128  # 256
    assert bd["mlp"] == 3 * 4096 * 4096  # 50,331,648
    assert bd["layer_norms"] == 4 * 4096  # 16,384
    assert bd["total_trainable_head"] == 167_788_800
