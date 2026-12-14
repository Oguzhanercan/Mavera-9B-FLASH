"""Exact Soft-MTP, Hard-MTP, and Direct-KL objectives for PROJECT FLASH-TR.

Key correctness properties:
1. Exact straight-through KL gradient recovery (`JaydenTeoh/Soft-MTP` identity):
     grad_{z_k}(L_total) = (w_k / N_k) * (p_k - stop_gradient(q_ntp)) @ W
2. Exact mask intersection & packed-document boundary protection:
     M_k[b, t] = M_ntp[b, t + k] & (doc_ids[b, t] == doc_ids[b, t + k]) & (doc_ids[b, t] != -1)
   and the straight-through delta is strictly gated by M_k so no gradient leaks across
   document boundaries or masked prompt positions.
3. Exact float64 scaling coefficient `s_k = w_k * (N_ntp / N_k)`.
4. FP32 gradient routing (`fp32_routing=True`) to prevent BF16 catastrophic cancellation
   when subtracting `(q_ntp - e_y)W` from `(p_k - e_y)W`.
5. Exact memory-bounded chunked linear cross-entropy (`ChunkedLinearCrossEntropy`) that
   never materializes `[B * T, V]` logits (144,000-token vocab safe on single GPU) and
   preserves exact float64/float32 analytical gradients for both `z` and `W`.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from flash_tr.config import SoftMTPConfig


IGNORE_INDEX = -100


class _ChunkedLinearCEFunction(torch.autograd.Function):
    """Memory-bounded exact linear cross-entropy over chunked token slices.

    Computes exact mean CE over non-ignored targets and exact analytical `grad_z`
    (and `grad_W` if `W.requires_grad`), accumulating in FP64 for FP64 inputs and
    FP32 for FP32/BF16/FP16 inputs. Never materializes the full `[N, V]` logit matrix.
    """

    @staticmethod
    def forward(
        ctx,
        z: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        chunk_size: int,
    ) -> torch.Tensor:
        orig_shape = z.shape
        D = orig_shape[-1]
        z_flat = z.reshape(-1, D)
        t_flat = targets.reshape(-1)
        N = z_flat.shape[0]

        work_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        valid_mask = t_flat != ignore_index
        n_valid = int(valid_mask.sum().item())

        if n_valid == 0:
            ctx.n_valid = 0
            ctx.save_for_backward(z, weight, targets)
            ctx.ignore_index = ignore_index
            ctx.chunk_size = chunk_size
            return torch.zeros((), device=z.device, dtype=work_dtype)

        total_nll = torch.zeros((), device=z.device, dtype=work_dtype)
        # Recompute logits chunk-by-chunk during backward (classic activation-checkpointing
        # tradeoff: zero [N, V] storage, exact math).
        W_work = weight.to(work_dtype)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            t_c = t_flat[start:end]
            m_c = t_c != ignore_index
            if not bool(m_c.any()):
                continue
            z_c = z_flat[start:end][m_c].to(work_dtype)
            t_v = t_c[m_c]
            logits_c = F.linear(z_c, W_work)
            total_nll = total_nll + F.cross_entropy(logits_c, t_v, reduction="sum")

        loss = total_nll / float(n_valid)
        ctx.n_valid = n_valid
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        ctx.save_for_backward(z, weight, targets)
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        z, weight, targets = ctx.saved_tensors
        n_valid = ctx.n_valid
        ignore_index = ctx.ignore_index
        chunk_size = ctx.chunk_size

        need_z = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]

        if n_valid == 0 or (not need_z and not need_w):
            gz = torch.zeros_like(z) if need_z else None
            gw = torch.zeros_like(weight) if need_w else None
            return gz, gw, None, None, None

        work_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        D = z.shape[-1]
        z_flat = z.reshape(-1, D)
        t_flat = targets.reshape(-1)
        N = z_flat.shape[0]

        scale = grad_output.to(work_dtype) / float(n_valid)
        grad_z_flat = torch.zeros((N, D), device=z.device, dtype=work_dtype) if need_z else None
        grad_w_acc = torch.zeros_like(weight, dtype=work_dtype) if need_w else None

        W_work = weight.to(work_dtype)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            t_c = t_flat[start:end]
            m_c = t_c != ignore_index
            if not bool(m_c.any()):
                continue
            idx_local = torch.nonzero(m_c, as_tuple=False).squeeze(-1)
            z_c = z_flat[start:end][idx_local].to(work_dtype)
            t_v = t_c[idx_local]

            logits_c = F.linear(z_c, W_work)
            probs = F.softmax(logits_c, dim=-1)
            probs.scatter_add_(
                -1,
                t_v.unsqueeze(-1),
                torch.full((t_v.shape[0], 1), -1.0, device=probs.device, dtype=work_dtype),
            )
            probs.mul_(scale)  # [n_c, V]

            if need_z:
                grad_z_c = probs @ W_work  # [n_c, D]
                grad_z_flat[start:end].index_copy_(0, idx_local, grad_z_c)
            if need_w:
                grad_w_acc.addmm_(probs.t(), z_c)

        gz = grad_z_flat.reshape(z.shape).to(z.dtype) if need_z else None
        gw = grad_w_acc.to(weight.dtype) if need_w else None
        return gz, gw, None, None, None


_LIGER_FLCE_CACHE: Dict[int, object] = {}


def _liger_linear_ce(
    z: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, ignore_index: int
) -> torch.Tensor:
    if ignore_index not in _LIGER_FLCE_CACHE:
        mod = importlib.import_module("liger_kernel.transformers.fused_linear_cross_entropy")
        _LIGER_FLCE_CACHE[ignore_index] = mod.LigerFusedLinearCrossEntropyLoss(
            ignore_index=ignore_index, reduction="mean"
        )
    fn = _LIGER_FLCE_CACHE[ignore_index]
    return fn(weight, z.reshape(-1, z.size(-1)), targets.reshape(-1))


def linear_cross_entropy(
    z: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    backend: str = "chunked",
    ignore_index: int = IGNORE_INDEX,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Mean linear cross-entropy `CE(z @ weight.T, targets)` with pluggable backend."""
    if backend == "naive":
        work_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        logits = F.linear(z.to(work_dtype), weight.to(work_dtype))
        t_flat = targets.reshape(-1)
        if not bool((t_flat != ignore_index).any()):
            return (logits.sum() * 0.0)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            t_flat,
            ignore_index=ignore_index,
            reduction="mean",
        )
    if backend == "chunked":
        return _ChunkedLinearCEFunction.apply(z, weight, targets, ignore_index, int(chunk_size))
    if backend == "liger":
        # Liger requires matching dtypes for weight and z
        w_in = weight.to(z.dtype) if weight.dtype != z.dtype else weight
        return _liger_linear_ce(z, w_in, targets, ignore_index)
    raise ValueError(f"Unknown ce_backend: {backend!r}")


def build_preshifted_ntp_labels(
    input_ids: torch.Tensor,
    doc_ids: Optional[torch.Tensor] = None,
    loss_mask: Optional[torch.Tensor] = None,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Construct pre-shifted NTP labels where `labels[:, t]` is target `x_{t+1}` for position `t`.

    Respects packed document boundaries (`doc_ids[:, t] == doc_ids[:, t+1]`), padding
    (`doc_ids != -1`), and optional per-token supervision `loss_mask` (applied on target
    position `t+1`, matching standard SFT assistant-only masking).
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    labels = torch.full((bsz, seq_len), ignore_index, dtype=torch.long, device=device)
    if seq_len <= 1:
        return labels

    next_ids = input_ids[:, 1:]
    valid = torch.ones((bsz, seq_len - 1), dtype=torch.bool, device=device)
    if doc_ids is not None:
        valid = valid & (doc_ids[:, :-1] != -1) & (doc_ids[:, :-1] == doc_ids[:, 1:])
    if loss_mask is not None:
        valid = valid & loss_mask[:, 1:].bool()

    labels[:, :-1] = torch.where(valid, next_ids, torch.full_like(next_ids, ignore_index))
    return labels


def build_horizon_targets_and_mask(
    ntp_labels: torch.Tensor,
    k: int,
    doc_ids: Optional[torch.Tensor] = None,
    ignore_index: int = IGNORE_INDEX,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build horizon-k targets `[B, T-k]` and valid intersection mask `M_k [B, T-k]`.

    Anchor `t` at horizon `k` predicts `x_{t + 1 + k}`, which equals `ntp_labels[:, t + k]`.
    Enforces strict mask intersection:
      M_k[b, t] = (ntp_labels[b, t + k] != ignore_index)
                  AND (doc_ids[b, t] != -1)
                  AND (doc_ids[b, t] == doc_ids[b, t + k])
    so `M_k[b, t] => M_ntp[b, t + k]` ALWAYS holds and packed document boundaries are never crossed.
    """
    shifted_labels = ntp_labels[:, k:]  # [B, T - k]
    m_k = shifted_labels != ignore_index
    if doc_ids is not None:
        m_k = m_k & (doc_ids[:, :-k] != -1) & (doc_ids[:, :-k] == doc_ids[:, k:])
    y_k = torch.where(m_k, shifted_labels, torch.full_like(shifted_labels, ignore_index))
    return y_k, m_k


@dataclass
class MTPObjectiveOutput:
    total_loss: torch.Tensor
    ntp_loss: torch.Tensor
    mtp_loss_mean: torch.Tensor
    horizon_losses: List[torch.Tensor]
    horizon_kl_losses: Optional[List[torch.Tensor]]
    n_ntp_valid: int
    n_horizon_valid: List[int]


def compute_mtp_objective(
    z_ntp: torch.Tensor,
    z_drafts: Sequence[torch.Tensor],
    lm_head_weight: torch.Tensor,
    ntp_labels: torch.Tensor,
    *,
    doc_ids: Optional[torch.Tensor] = None,
    config: Optional[SoftMTPConfig] = None,
) -> MTPObjectiveOutput:
    """Compute NTP / Hard-MTP / Soft-MTP / Direct-KL scalar loss with exact gradient routing.

    Args:
        z_ntp: Post-norm target NTP hidden states `[B, T, D]`.
        z_drafts: Sequence of `K` post-norm draft readout hidden states `[z_1, ..., z_K]`,
            where `z_k` has shape `[B, T - k, D]` aligned with `z_ntp[:, k:]`.
        lm_head_weight: Shared output projection weight `W` of shape `[V, D]`.
        ntp_labels: Pre-shifted NTP labels `[B, T]` (`ntp_labels[:, t]` = target `x_{t+1}`).
        doc_ids: Optional `[B, T]` packed document IDs (`-1` for padding).
        config: `SoftMTPConfig` specifying objective, weights, FP32 routing, and CE backend.
    """
    cfg = SoftMTPConfig() if config is None else config
    ignore_idx = cfg.ignore_index
    K = len(z_drafts)
    m_ntp = ntp_labels != ignore_idx
    n_ntp_int = int(m_ntp.sum().item())

    # Precision for gradient routing: keep float64 untouched, optionally upcast bf16/fp16 -> fp32
    def _route_cast(t: torch.Tensor) -> torch.Tensor:
        if t.dtype == torch.float64:
            return t
        if cfg.fp32_routing and t.dtype in (torch.bfloat16, torch.float16):
            return t.float()
        return t

    if cfg.horizon_weights is not None:
        if len(cfg.horizon_weights) != K:
            raise ValueError(
                f"horizon_weights length ({len(cfg.horizon_weights)}) != K ({K})"
            )
        w_list = [float(w) for w in cfg.horizon_weights]
    else:
        w_list = [float(cfg.mtp_weight) / max(1, K)] * K

    # --- Pure NTP branch ---
    if cfg.objective == "ntp" or K == 0:
        z_ntp_r = _route_cast(z_ntp)
        ntp_loss = linear_cross_entropy(
            z_ntp_r,
            lm_head_weight,
            ntp_labels,
            backend=cfg.ce_backend,
            ignore_index=ignore_idx,
            chunk_size=cfg.ce_chunk_size,
        )
        return MTPObjectiveOutput(
            total_loss=ntp_loss,
            ntp_loss=ntp_loss.detach(),
            mtp_loss_mean=torch.zeros((), device=z_ntp.device, dtype=ntp_loss.dtype),
            horizon_losses=[],
            horizon_kl_losses=None,
            n_ntp_valid=n_ntp_int,
            n_horizon_valid=[],
        )

    # --- Direct detached-teacher KL branch (reference / validation) ---
    if cfg.objective == "direct_kl":
        work_dtype = torch.float64 if z_ntp.dtype == torch.float64 else torch.float32
        z_ntp_r = _route_cast(z_ntp)
        W_work = lm_head_weight.to(work_dtype)

        ntp_loss = (
            linear_cross_entropy(
                z_ntp_r,
                lm_head_weight,
                ntp_labels,
                backend=cfg.ce_backend,
                ignore_index=ignore_idx,
                chunk_size=cfg.ce_chunk_size,
            )
            if cfg.include_ntp_loss
            else torch.zeros((), device=z_ntp.device, dtype=work_dtype)
        )

        # Materialize detached teacher log-probs/probs for exact KL reference
        with torch.no_grad():
            teacher_logits = F.linear(z_ntp.to(work_dtype), W_work)
            teacher_logq = F.log_softmax(teacher_logits, dim=-1)
            teacher_q = teacher_logq.exp()

        horizon_ce_logs: List[torch.Tensor] = []
        horizon_kl_terms: List[torch.Tensor] = []
        n_valid_list: List[int] = []
        weighted_kl_sum = torch.zeros((), device=z_ntp.device, dtype=work_dtype)

        for d, z_k in enumerate(z_drafts):
            k = d + 1
            y_k, m_k = build_horizon_targets_and_mask(ntp_labels, k, doc_ids, ignore_idx)
            n_k = int(m_k.sum().item())
            n_valid_list.append(n_k)
            if n_k == 0:
                zero = torch.zeros((), device=z_ntp.device, dtype=work_dtype)
                horizon_ce_logs.append(zero)
                horizon_kl_terms.append(zero)
                continue

            student_logits = F.linear(z_k.to(work_dtype), W_work)
            student_logp = F.log_softmax(student_logits, dim=-1)
            t_logq = teacher_logq[:, k:]
            t_q = teacher_q[:, k:]
            # Forward KL D(q || p) = sum_v q * (log q - log p)
            kl_pos = (t_q * (t_logq - student_logp)).sum(dim=-1)  # [B, T-k]
            kl_mean = (kl_pos * m_k.to(work_dtype)).sum() / float(n_k)
            weighted_kl_sum = weighted_kl_sum + w_list[d] * kl_mean
            horizon_kl_terms.append(kl_mean.detach())
            with torch.no_grad():
                ce_log = F.cross_entropy(
                    student_logits.reshape(-1, student_logits.size(-1)),
                    y_k.reshape(-1),
                    ignore_index=ignore_idx,
                    reduction="mean",
                )
                horizon_ce_logs.append(ce_log.detach())

        total = ntp_loss + weighted_kl_sum
        mtp_mean_log = (
            torch.stack(horizon_ce_logs).mean()
            if horizon_ce_logs
            else torch.zeros((), device=z_ntp.device, dtype=work_dtype)
        )
        return MTPObjectiveOutput(
            total_loss=total,
            ntp_loss=ntp_loss.detach(),
            mtp_loss_mean=mtp_mean_log.detach(),
            horizon_losses=horizon_ce_logs,
            horizon_kl_losses=horizon_kl_terms,
            n_ntp_valid=n_ntp_int,
            n_horizon_valid=n_valid_list,
        )

    # --- Hard-MTP and Soft-MTP shared loop ---
    if cfg.objective not in ("hard_mtp", "soft_mtp"):
        raise ValueError(f"Unsupported objective: {cfg.objective!r}")

    is_soft = cfg.objective == "soft_mtp"
    if is_soft and not cfg.include_ntp_loss:
        # Soft-MTP requires running NTP CE on z_ntp_coupled to route teacher cancellation gradients!
        # Even when the backbone is frozen, z_ntp_coupled routes -(q_ntp - e_y)W back into z_k.
        pass

    z_ntp_base = _route_cast(z_ntp)
    # Accumulate straight-through deltas out-of-place (safe for autograd & gradient checkpointing)
    st_delta_acc = torch.zeros_like(z_ntp_base) if is_soft else None

    horizon_losses: List[torch.Tensor] = []
    n_valid_list = []
    weighted_mtp_sum = torch.zeros((), device=z_ntp.device, dtype=z_ntp_base.dtype)

    for d, z_k_raw in enumerate(z_drafts):
        k = d + 1
        y_k, m_k = build_horizon_targets_and_mask(ntp_labels, k, doc_ids, ignore_idx)
        n_k = int(m_k.sum().item())
        n_valid_list.append(n_k)

        if n_k == 0 or w_list[d] == 0.0:
            horizon_losses.append(torch.zeros((), device=z_ntp.device, dtype=z_ntp_base.dtype))
            continue

        z_k = _route_cast(z_k_raw)
        loss_k = linear_cross_entropy(
            z_k,
            lm_head_weight,
            y_k,
            backend=cfg.ce_backend,
            ignore_index=ignore_idx,
            chunk_size=cfg.ce_chunk_size,
        )
        horizon_losses.append(loss_k.detach())
        weighted_mtp_sum = weighted_mtp_sum + w_list[d] * loss_k

        if is_soft and n_ntp_int > 0:
            # Exact float64 scaling factor: undoes NTP's 1/N_ntp and applies horizon's w_k/N_k
            s_k = float(w_list[d]) * (float(n_ntp_int) / float(n_k))
            mask_f = m_k.unsqueeze(-1).to(dtype=z_k.dtype)
            # Numerically 0 in forward; backward routes -s_k * grad(z_ntp_coupled[:, k:]) into z_k!
            delta_k = s_k * (z_k.detach() - z_k) * mask_f
            # Pad leading k positions with zeros to add out-of-place onto st_delta_acc
            pad_left = torch.zeros(
                (z_ntp_base.shape[0], k, z_ntp_base.shape[2]),
                device=z_ntp_base.device,
                dtype=z_ntp_base.dtype,
            )
            st_delta_acc = st_delta_acc + torch.cat([pad_left, delta_k], dim=1)

    if is_soft:
        z_ntp_coupled = z_ntp_base + st_delta_acc
        ntp_loss = linear_cross_entropy(
            z_ntp_coupled,
            lm_head_weight,
            ntp_labels,
            backend=cfg.ce_backend,
            ignore_index=ignore_idx,
            chunk_size=cfg.ce_chunk_size,
        )
    elif cfg.include_ntp_loss:
        ntp_loss = linear_cross_entropy(
            z_ntp_base,
            lm_head_weight,
            ntp_labels,
            backend=cfg.ce_backend,
            ignore_index=ignore_idx,
            chunk_size=cfg.ce_chunk_size,
        )
    else:
        ntp_loss = torch.zeros((), device=z_ntp.device, dtype=z_ntp_base.dtype)

    total = ntp_loss + weighted_mtp_sum
    mtp_mean_log = (
        torch.stack(horizon_losses).mean()
        if horizon_losses
        else torch.zeros((), device=z_ntp.device, dtype=z_ntp_base.dtype)
    )
    return MTPObjectiveOutput(
        total_loss=total,
        ntp_loss=ntp_loss.detach(),
        mtp_loss_mean=mtp_mean_log.detach(),
        horizon_losses=horizon_losses,
        horizon_kl_losses=None,
        n_ntp_valid=n_ntp_int,
        n_horizon_valid=n_valid_list,
    )
