"""Phase F1: Frozen Target Continuation Generation + Controlled F1-HARD / F1-SOFT / F1-KL Pilot.

Executes on Colab GPU via `colab-gpu run`:
  1. Generates target-model continuations from frozen `BILGEM-AI/Bilge-9B-base` under locked
     `repetition_penalty=1.0` greedy decoding across 5 domains (35% TR, 20% Math, 20% Python,
     15% SQL, 10% EN/JSON), logging pathological loop filter rates and saving exact token IDs.
  2. Trains 3 strictly matched frozen-backbone branches from IDENTICAL initial weights, data order,
     and optimizer schedule (`K=2` TTT unrolling, compact `intermediate_size=4096` FLASH-Head):
       - `F1-HARD`: Hard cross-entropy auxiliary prediction.
       - `F1-SOFT`: Exact Soft-MTP straight-through KL recovery (`fp32_routing=True`, chunked CE).
       - `F1-KL`: Explicit detached-teacher Direct-KL reference (same data/steps, memory-matched
         microbatching so we directly compare memory, speed, and empirical convergence!).
  3. Tracks learning curves (per-horizon agreement + exact greedy speculative decoding verification)
     across checkpoints, verifies frozen-backbone SHA-256 invariance, and saves checkpoints locally.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if "COLAB_CODE_DIR" in os.environ:
    CODE_ROOT = Path(os.environ["COLAB_CODE_DIR"])
elif "COLAB_RUN_ID" in os.environ:
    CODE_ROOT = Path(f"/content/runs/{os.environ['COLAB_RUN_ID']}/code")
elif "__file__" in globals():
    CODE_ROOT = Path(__file__).resolve().parent.parent
else:
    CODE_ROOT = Path.cwd()
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from flash_tr.colab_deps import ensure_colab_deps

dep_info = ensure_colab_deps(install_optional_fused=False)

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from flash_tr.config import FlashHeadConfig, SoftMTPConfig
from flash_tr.cuda_guard import append_metric, atomic_save_checkpoint, verify_remote_cuda, vram_snapshot
from flash_tr.data.collator import TokenizedDocument, collate_packed_batch, pack_documents
from flash_tr.decoding.speculative import exact_greedy_speculative_decode, standard_greedy_decode
from flash_tr.gen_config import build_locked_generate_kwargs, capture_provenance, sanitize_model_generation_config
from flash_tr.modeling.flash_head import FlashHead, extract_target_features_with_hooks
from flash_tr.objectives.soft_mtp import (
    build_horizon_targets_and_mask,
    build_preshifted_ntp_labels,
    compute_mtp_objective,
)


MODEL_ID = "BILGEM-AI/Bilge-9B-base"


def _load_jsonl(path: Path) -> list:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def detect_repetitive_loop(token_ids: Sequence[int]) -> bool:
    """Detect pathological repetitive loops in generated continuations.

    Flags a sequence if any n-gram (n in {4, 8, 16}) repeats >= 4 times consecutively
    OR if the unique 4-gram ratio over a long continuation (>= 64 tokens) drops below 0.30.
    """
    n = len(token_ids)
    if n < 32:
        return False
    for period in (1, 2, 4, 8, 12, 16):
        if n >= period * 5:
            tail = token_ids[-period * 5 :]
            unit = tail[:period]
            if all(tail[i : i + period] == unit for i in range(0, period * 5, period)):
                return True
    if n >= 64:
        grams = [tuple(token_ids[i : i + 4]) for i in range(n - 3)]
        if len(set(grams)) / max(1, len(grams)) < 0.30:
            return True
    return False


def _backbone_weight_checksum(model: torch.nn.Module) -> str:
    """Fast deterministic SHA-256 fingerprint over target model parameters (embed, layers[0,18,35], lm_head)."""
    h = hashlib.sha256()
    for name in (
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.18.mlp.down_proj.weight",
        "model.layers.35.mlp.down_proj.weight",
        "model.norm.weight",
        "lm_head.weight",
    ):
        p = dict(model.named_parameters())[name]
        h.update(p.detach().float().cpu().contiguous().numpy().tobytes()[:65536])
    return h.hexdigest()


@torch.inference_mode()
def generate_target_continuations(
    model: Any,
    tokenizer: Any,
    prompts: List[Dict[str, Any]],
    *,
    max_new_tokens: int = 192,
    batch_size: int = 32,
    model_revision: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate frozen Bilge-9B-base continuations under locked greedy decoding."""
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    sanitize_model_generation_config(model)
    gen_kw = build_locked_generate_kwargs(
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_id,
        eos_token_id=[eos_id],
        do_sample=False,
        repetition_penalty=1.0,
        use_cache=True,
    )

    records: List[Dict[str, Any]] = []
    domain_stats: Dict[str, Dict[str, int]] = {}
    t0 = time.perf_counter()

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tokenizer(
            [r["prompt"] for r in chunk],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to("cuda:0")
        attn_mask = enc["attention_mask"].to("cuda:0")
        in_len = input_ids.shape[1]

        out = model.generate(input_ids=input_ids, attention_mask=attn_mask, **gen_kw)

        for i, row_meta in enumerate(chunk):
            # Extract unpadded prompt IDs
            p_mask = attn_mask[i].bool().cpu().tolist()
            p_ids = [tid for tid, m in zip(input_ids[i].cpu().tolist(), p_mask) if m]
            raw_gen = out[i, in_len:].cpu().tolist()
            g_ids = []
            term = "max_new_tokens"
            for tid in raw_gen:
                if tid == pad_id:
                    continue
                g_ids.append(tid)
                if tid == eos_id:
                    term = "eos"
                    break

            is_loop = detect_repetitive_loop(g_ids)
            dom = row_meta["domain"]
            st = domain_stats.setdefault(
                dom, {"total": 0, "kept": 0, "loop_filtered": 0, "gen_tokens_raw": 0, "gen_tokens_kept": 0}
            )
            st["total"] += 1
            st["gen_tokens_raw"] += len(g_ids)
            if is_loop or len(g_ids) < 8:
                st["loop_filtered"] += 1
            else:
                st["kept"] += 1
                st["gen_tokens_kept"] += len(g_ids)

            records.append({
                "prompt_id": row_meta["prompt_id"],
                "domain": dom,
                "prompt_ids": p_ids,
                "gen_ids": g_ids,
                "prompt_len": len(p_ids),
                "gen_len": len(g_ids),
                "termination_reason": term,
                "loop_filtered": bool(is_loop or len(g_ids) < 8),
                "model_id": MODEL_ID,
                "model_revision": model_revision,
                "gen_config": {"do_sample": False, "repetition_penalty": 1.0, "max_new_tokens": max_new_tokens},
            })

        if (start // batch_size) % 10 == 0:
            elapsed = time.perf_counter() - t0
            tot_g = sum(r["gen_len"] for r in records)
            print(
                f"[F1-GEN] {len(records)}/{len(prompts)} prompts | {tot_g:,} gen tokens | "
                f"{tot_g / max(1e-6, elapsed):.1f} tok/s",
                flush=True,
            )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    tokenizer.padding_side = orig_side

    total_raw = sum(s["gen_tokens_raw"] for s in domain_stats.values())
    total_kept = sum(s["gen_tokens_kept"] for s in domain_stats.values())
    total_items = sum(s["total"] for s in domain_stats.values())
    total_filt = sum(s["loop_filtered"] for s in domain_stats.values())
    summary = {
        "elapsed_s": round(elapsed, 2),
        "total_prompts": total_items,
        "kept_prompts": total_items - total_filt,
        "filtered_prompts": total_filt,
        "filter_rate": round(total_filt / max(1, total_items), 4),
        "total_gen_tokens_raw": total_raw,
        "total_gen_tokens_kept": total_kept,
        "throughput_tok_s": round(total_raw / max(1e-6, elapsed), 1),
        "by_domain": domain_stats,
    }
    return records, summary


@torch.inference_mode()
def evaluate_drafter_teacher_forced(
    target_model: Any,
    head: FlashHead,
    val_records: List[Dict[str, Any]],
    *,
    max_seq_len: int = 512,
) -> Dict[str, Any]:
    """Evaluate teacher-forced top-1 agreement with target argmax per horizon & domain."""
    head.eval()
    W = target_model.lm_head.weight
    K = head.config.num_draft_steps

    dom_hits = {}
    dom_tot = {}
    overall_hits = [0] * K
    overall_tot = [0] * K
    kl_sums = [0.0] * K
    ce_sums = [0.0] * K

    for rec in val_records:
        full_ids = (rec["prompt_ids"] + rec["gen_ids"])[:max_seq_len]
        p_len = min(rec["prompt_len"], len(full_ids))
        if len(full_ids) <= p_len + K + 2:
            continue
        inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
        loss_mask = torch.zeros_like(inp)
        loss_mask[0, p_len:] = 1
        labels = build_preshifted_ntp_labels(inp, loss_mask=loss_mask)

        aux, z_ntp, _ = extract_target_features_with_hooks(
            target_model, inp, head.config.aux_layer_ids, no_grad=True
        )
        z_drafts = head.forward_ttt(aux, inp, target_model.model.embed_tokens)

        # Compute target argmax & softmax only on supervised continuation positions
        t_logits = F.linear(z_ntp.float(), W.float())
        t_argmax = t_logits.argmax(dim=-1)  # [1, T]
        t_logq = F.log_softmax(t_logits, dim=-1)
        t_q = t_logq.exp()

        dom = rec["domain"]
        if dom not in dom_hits:
            dom_hits[dom] = [0] * K
            dom_tot[dom] = [0] * K

        for d in range(K):
            k = d + 1
            y_k, m_k = build_horizon_targets_and_mask(labels, k)
            n_k = int(m_k.sum().item())
            if n_k == 0:
                continue
            d_logits = F.linear(z_drafts[d].float(), W.float())
            d_argmax = d_logits.argmax(dim=-1)
            matches = ((d_argmax == t_argmax[:, k:]) & m_k).sum().item()
            overall_hits[d] += int(matches)
            overall_tot[d] += n_k
            dom_hits[dom][d] += int(matches)
            dom_tot[dom][d] += n_k

            # Exact KL and Hard CE diagnostics
            d_logp = F.log_softmax(d_logits, dim=-1)
            kl_pos = (t_q[:, k:] * (t_logq[:, k:] - d_logp)).sum(dim=-1)
            kl_sums[d] += float((kl_pos * m_k.float()).sum().item())
            ce_sums[d] += float(
                F.cross_entropy(
                    d_logits.reshape(-1, d_logits.size(-1)),
                    y_k.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                ).item()
            )

    by_domain = {
        dom: {
            f"acc_k{d+1}": round(dom_hits[dom][d] / max(1, dom_tot[dom][d]), 4)
            for d in range(K)
        }
        for dom in sorted(dom_hits.keys())
    }
    return {
        "acc_by_horizon": [round(overall_hits[d] / max(1, overall_tot[d]), 4) for d in range(K)],
        "kl_by_horizon": [round(kl_sums[d] / max(1, overall_tot[d]), 4) for d in range(K)],
        "ce_by_horizon": [round(ce_sums[d] / max(1, overall_tot[d]), 4) for d in range(K)],
        "tokens_eval": overall_tot,
        "by_domain": by_domain,
    }


@torch.inference_mode()
def verify_exact_spec_decode_suite(
    target_model: Any,
    head: FlashHead,
    tokenizer: Any,
    eval_prompts: List[Dict[str, Any]],
    *,
    max_new_tokens: int = 96,
    num_draft_steps: int = 2,
) -> Dict[str, Any]:
    """Run exact greedy speculative decoding vs standard greedy on held-out prompts.

    Distinguishes real KV-cache/mask bugs (hard failure) from BF16 cuBLAS GEMV (`q_len=1`)
    vs GEMM (`q_len=1+K`) near-tie argmax flips by checking exact logit margin and fresh-prefill
    consistency whenever a BF16 token differs.
    """
    head.eval()
    strict_exact_matches = 0
    bf16_near_tie_flips = 0
    bf16_tie_details = []
    total = len(eval_prompts)
    all_acc: List[int] = []
    all_com: List[int] = []
    per_h_hits = [0] * num_draft_steps
    per_h_trials = [0] * num_draft_steps
    ar_tot_s = 0.0
    spec_tot_s = 0.0
    spec_draft_s = 0.0
    spec_verify_s = 0.0
    tot_gen_tokens = 0
    by_dom: Dict[str, List[float]] = {}

    for item in eval_prompts:
        pids = tokenizer.encode(item["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda:0")
        ref_ids, ar_stats = standard_greedy_decode(
            target_model, pids, max_new_tokens=max_new_tokens, eos_token_ids=(tokenizer.eos_token_id,)
        )
        spec_res = exact_greedy_speculative_decode(
            target_model,
            head,
            pids,
            max_new_tokens=max_new_tokens,
            num_draft_steps=num_draft_steps,
            eos_token_ids=(tokenizer.eos_token_id,),
        )
        if spec_res.generated_ids == ref_ids:
            strict_exact_matches += 1
        else:
            # Find exact first differing position and audit whether it's a real bug or BF16 near-tie!
            diff_idx = 0
            for a, b in zip(ref_ids, spec_res.generated_ids):
                if a != b:
                    break
                diff_idx += 1
            prefix_ids = torch.cat(
                [pids, torch.tensor([ref_ids[:diff_idx]], dtype=torch.long, device="cuda:0")],
                dim=1,
            )
            fresh_logits = target_model(input_ids=prefix_ids, use_cache=False).logits[0, -1].float()
            top2_vals, top2_idx = torch.topk(fresh_logits, k=2)
            margin = float((top2_vals[0] - top2_vals[1]).item())
            ref_tok = ref_ids[diff_idx] if diff_idx < len(ref_ids) else -1
            spec_tok = spec_res.generated_ids[diff_idx] if diff_idx < len(spec_res.generated_ids) else -1
            ref_logit = float(fresh_logits[ref_tok].item()) if ref_tok >= 0 else float("nan")
            spec_logit = float(fresh_logits[spec_tok].item()) if spec_tok >= 0 else float("nan")
            logit_gap = abs(ref_logit - spec_logit)
            # If the two tokens differ by > 0.35 in fresh prefill logits, that is a REAL BUG -> fail fast!
            if logit_gap > 0.35:
                raise AssertionError(
                    f"REAL EXACTNESS BUG on {item.get('bench_id')} at gen_idx={diff_idx}: "
                    f"ref_tok={ref_tok} (logit={ref_logit:.3f}) vs spec_tok={spec_tok} (logit={spec_logit:.3f}), "
                    f"gap={logit_gap:.3f}, top2_margin={margin:.4f}"
                )
            bf16_near_tie_flips += 1
            bf16_tie_details.append({
                "bench_id": item.get("bench_id"),
                "gen_idx": diff_idx,
                "ref_tok": ref_tok,
                "spec_tok": spec_tok,
                "fresh_logit_gap": round(logit_gap, 5),
                "fresh_top2_margin": round(margin, 5),
            })
            print(
                f"[SPEC-AUDIT] BF16 q_len=1 vs q_len={1+num_draft_steps} near-tie on {item.get('bench_id')} "
                f"at gen_idx={diff_idx}: ref={ref_tok} vs spec={spec_tok}, fresh_logit_gap={logit_gap:.5f}",
                flush=True,
            )
        all_acc.extend(spec_res.accepted_per_round)
        all_com.extend(spec_res.committed_per_round)
        for d in range(num_draft_steps):
            per_h_hits[d] += spec_res.per_horizon_hits[d]
            per_h_trials[d] += spec_res.per_horizon_trials[d]
        ar_tot_s += ar_stats["total_time_s"]
        spec_tot_s += spec_res.total_time_s
        spec_draft_s += spec_res.draft_time_s
        spec_verify_s += spec_res.verify_time_s
        tot_gen_tokens += len(spec_res.generated_ids)
        by_dom.setdefault(item["domain"], []).append(spec_res.mean_accepted)

    return {
        "strict_exact_match_rate": strict_exact_matches / max(1, total),
        "bf16_near_tie_flips": bf16_near_tie_flips,
        "bf16_tie_details": bf16_tie_details,
        "n_prompts": total,
        "total_gen_tokens": tot_gen_tokens,
        "mean_accepted_draft": round(sum(all_acc) / max(1, len(all_acc)), 4),
        "mean_committed_per_round": round(sum(all_com) / max(1, len(all_com)), 4),
        "per_horizon_accept_rate": [
            round(per_h_hits[d] / max(1, per_h_trials[d]), 4) for d in range(num_draft_steps)
        ],
        "ar_total_s": round(ar_tot_s, 3),
        "spec_total_s": round(spec_tot_s, 3),
        "spec_draft_s": round(spec_draft_s, 3),
        "spec_verify_s": round(spec_verify_s, 3),
        "pytorch_ref_speedup": round(ar_tot_s / max(1e-6, spec_tot_s), 4),
        "mean_accepted_by_domain": {
            d: round(sum(v) / max(1, len(v)), 4) for d, v in sorted(by_dom.items())
        },
    }


def train_branch(
    branch_name: str,
    objective_name: str,
    target_model: Any,
    init_state_dict: Dict[str, torch.Tensor],
    fcfg: FlashHeadConfig,
    train_blocks: List[Dict[str, torch.Tensor]],
    val_records: List[Dict[str, Any]],
    spec_eval_prompts: List[Dict[str, Any]],
    tokenizer: Any,
    *,
    num_epochs: int = 2,
    micro_batch_size: int = 4,
    grad_accum_steps: int = 4,
    lr: float = 2e-4,
    artifacts_dir: Path,
    ckpt_dir: Path,
) -> Dict[str, Any]:
    """Train one controlled Phase F1 branch from identical initial state & packed batches."""
    print(f"\n========== [F1] Starting branch {branch_name} ({objective_name}) ==========", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    head = FlashHead(fcfg).to(device="cuda:0", dtype=torch.bfloat16)
    head.load_state_dict(copy.deepcopy(init_state_dict))
    head.train()

    # For direct_kl, use smaller microbatch (with matching larger grad_accum) so effective global batch
    # is IDENTICAL (micro * accum == 16 blocks = 8,192 tokens/step) while keeping VRAM safe!
    eff_blocks_per_step = micro_batch_size * grad_accum_steps
    if objective_name == "direct_kl":
        mb = min(2, micro_batch_size)
        ga = eff_blocks_per_step // mb
    else:
        mb = micro_batch_size
        ga = grad_accum_steps

    # Build deterministic epoch-shuffled block schedule (identical seed across all branches!)
    rng_perm_g = torch.Generator().manual_seed(2026)
    all_steps_blocks: List[List[Dict[str, torch.Tensor]]] = []
    for _ in range(num_epochs):
        perm = torch.randperm(len(train_blocks), generator=rng_perm_g).tolist()
        ordered = [train_blocks[idx] for idx in perm]
        for s in range(0, len(ordered) - eff_blocks_per_step + 1, eff_blocks_per_step):
            all_steps_blocks.append(ordered[s : s + eff_blocks_per_step])

    total_steps = len(all_steps_blocks)
    warmup_steps = max(3, int(0.1 * total_steps))
    print(
        f"[{branch_name}] total_steps={total_steps}, warmup={warmup_steps}, "
        f"eff_blocks/step={eff_blocks_per_step} (mb={mb}, ga={ga}), lr={lr}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))

    def _lr_mult(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    obj_cfg = SoftMTPConfig(
        objective=objective_name,
        mtp_weight=1.0,
        fp32_routing=True,
        ce_backend="chunked",
        ce_chunk_size=512,
        include_ntp_loss=(objective_name == "soft_mtp"),
    )

    # Evaluate step 0 (untrained baseline)
    eval_points = sorted(set([0, max(1, total_steps // 4), max(1, total_steps // 2), max(1, (3 * total_steps) // 4), total_steps]))
    learning_curve = []

    val0 = evaluate_drafter_teacher_forced(target_model, head, val_records)
    learning_curve.append({"step": 0, "tokens_exposed": 0, "val": val0})
    print(f"[{branch_name}] step 0 val: acc={val0['acc_by_horizon']} kl={val0['kl_by_horizon']}", flush=True)

    t_train0 = time.perf_counter()
    tokens_exposed = 0
    step_times = []

    for step_idx, step_items in enumerate(all_steps_blocks, start=1):
        head.train()
        cur_lr = lr * _lr_mult(step_idx - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        t_s0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        step_mtp_loss = 0.0
        step_ntp_loss = 0.0
        step_sup_tokens = 0

        for m_i in range(ga):
            batch = collate_packed_batch(step_items[m_i * mb : (m_i + 1) * mb])
            inp = batch["input_ids"].to("cuda:0", non_blocking=True)
            lmask = batch["loss_mask"].to("cuda:0", non_blocking=True)
            dids = batch["doc_ids"].to("cuda:0", non_blocking=True)
            amask = batch["attention_mask"].to("cuda:0", non_blocking=True)

            labels = build_preshifted_ntp_labels(inp, doc_ids=dids, loss_mask=lmask)
            aux, z_ntp, _ = extract_target_features_with_hooks(
                target_model, inp, fcfg.aux_layer_ids, attention_mask=amask, no_grad=True
            )
            z_drafts = head.forward_ttt(aux, inp, target_model.model.embed_tokens, doc_ids=dids)
            out = compute_mtp_objective(
                z_ntp, z_drafts, target_model.lm_head.weight, labels, doc_ids=dids, config=obj_cfg
            )
            (out.total_loss / float(ga)).backward()
            step_mtp_loss += float(out.mtp_loss_mean.item()) / float(ga)
            step_ntp_loss += float(out.ntp_loss.item()) / float(ga)
            step_sup_tokens += int(out.n_horizon_valid[0]) if out.n_horizon_valid else 0

        grad_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0).item())
        optimizer.step()
        torch.cuda.synchronize()

        dt = time.perf_counter() - t_s0
        step_times.append(dt)
        tokens_exposed += step_sup_tokens

        if step_idx % 10 == 0 or step_idx == total_steps:
            print(
                f"[{branch_name}] step {step_idx:3d}/{total_steps} | lr={cur_lr:.2e} | "
                f"mtp_ce={step_mtp_loss:.4f} | gnorm={grad_norm:.3f} | dt={dt:.2f}s | tok_exp={tokens_exposed:,}",
                flush=True,
            )
            append_metric(
                artifacts_dir,
                {
                    "phase": "F1",
                    "branch": branch_name,
                    "step": step_idx,
                    "lr": round(cur_lr, 7),
                    "mtp_ce": round(step_mtp_loss, 5),
                    "grad_norm": round(grad_norm, 4),
                    "step_s": round(dt, 3),
                    "tokens_exposed": tokens_exposed,
                },
            )

        if step_idx in eval_points:
            val_m = evaluate_drafter_teacher_forced(target_model, head, val_records)
            learning_curve.append({"step": step_idx, "tokens_exposed": tokens_exposed, "val": val_m})
            print(
                f"[{branch_name}] EVAL step {step_idx}: acc={val_m['acc_by_horizon']} "
                f"kl={val_m['kl_by_horizon']} by_dom={val_m['by_domain']}",
                flush=True,
            )

    train_elapsed = time.perf_counter() - t_train0
    peak_vram = vram_snapshot()

    # Save checkpoint BEFORE running speculative decode audit so trained weights are never lost
    ckpt_payload = {
        "branch": branch_name,
        "objective": objective_name,
        "config": fcfg.to_dict(),
        "step": total_steps,
        "tokens_exposed": tokens_exposed,
        "head_state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "val_final": learning_curve[-1]["val"],
    }
    ckpt_fname = f"flash_head_{branch_name.lower().replace('-', '_')}.pt"
    ckpt_path = atomic_save_checkpoint(
        ckpt_payload,
        ckpt_dir,
        step=total_steps,
        name=ckpt_fname,
        keep_last=0,
    )
    torch.save(ckpt_payload, artifacts_dir / ckpt_fname)
    print(f"[{branch_name}] Saved checkpoint to {ckpt_path} and {artifacts_dir / ckpt_fname}", flush=True)

    # Run end-to-end exact greedy speculative decoding verification!
    spec_res = verify_exact_spec_decode_suite(
        target_model, head, tokenizer, spec_eval_prompts, max_new_tokens=96, num_draft_steps=fcfg.num_draft_steps
    )
    print(f"[{branch_name}] EXACT SPEC DECODE: {json.dumps(spec_res)}", flush=True)

    del head, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "branch": branch_name,
        "objective": objective_name,
        "total_steps": total_steps,
        "tokens_exposed": tokens_exposed,
        "train_elapsed_s": round(train_elapsed, 2),
        "mean_step_s": round(sum(step_times) / max(1, len(step_times)), 3),
        "peak_vram": peak_vram,
        "learning_curve": learning_curve,
        "spec_eval": spec_res,
        "checkpoint_file": ckpt_path.name,
    }


def main() -> None:
    artifacts_dir = Path(os.environ.get("COLAB_ARTIFACTS_DIR", "/content/f1_artifacts"))
    ckpt_dir = Path(os.environ.get("COLAB_CKPT_DIR", "/content/f1_ckpts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cuda_info = verify_remote_cuda(expected_gpu=os.environ.get("COLAB_EXPECTED_GPU"))
    print("[F1] CUDA:", json.dumps(cuda_info), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    prov = capture_provenance(model, tokenizer, MODEL_ID)
    checksum_before = _backbone_weight_checksum(model)

    data_dir = CODE_ROOT / "artifacts" / "datasets"
    cached_corpus = data_dir / "drafter_corpus_f1.jsonl"
    if cached_corpus.exists():
        print(f"[F1] Loading pre-generated frozen target corpus from {cached_corpus}...", flush=True)
        records = _load_jsonl(cached_corpus)
        domain_stats: Dict[str, Dict[str, int]] = {}
        for r in records:
            dom = r["domain"]
            st = domain_stats.setdefault(
                dom, {"total": 0, "kept": 0, "loop_filtered": 0, "gen_tokens_raw": 0, "gen_tokens_kept": 0}
            )
            st["total"] += 1
            st["gen_tokens_raw"] += r["gen_len"]
            if r["loop_filtered"]:
                st["loop_filtered"] += 1
            else:
                st["kept"] += 1
                st["gen_tokens_kept"] += r["gen_len"]
        total_raw = sum(s["gen_tokens_raw"] for s in domain_stats.values())
        total_kept = sum(s["gen_tokens_kept"] for s in domain_stats.values())
        total_items = sum(s["total"] for s in domain_stats.values())
        total_filt = sum(s["loop_filtered"] for s in domain_stats.values())
        gen_summary = {
            "loaded_from_cache": True,
            "total_prompts": total_items,
            "kept_prompts": total_items - total_filt,
            "filtered_prompts": total_filt,
            "filter_rate": round(total_filt / max(1, total_items), 4),
            "total_gen_tokens_raw": total_raw,
            "total_gen_tokens_kept": total_kept,
            "by_domain": domain_stats,
        }
    else:
        all_prompts = _load_jsonl(data_dir / "drafter_prompts.jsonl")
        # Use 2,000 prompts -> ~350K-384K generated continuation tokens (fits 300K-600K F1 target!)
        n_gen_prompts = int(os.environ.get("F1_NUM_PROMPTS", "2000"))
        gen_prompts = all_prompts[:n_gen_prompts]

        print(f"[F1] Generating target continuations for {len(gen_prompts)} prompts...", flush=True)
        records, gen_summary = generate_target_continuations(
            model,
            tokenizer,
            gen_prompts,
            max_new_tokens=192,
            batch_size=48,
            model_revision=prov.get("model_commit_hash"),
        )
    print("[F1] Generation summary:", json.dumps(gen_summary), flush=True)

    # Save target-generated corpus metadata & token frequency histogram for Phase F2 FR-Spec!
    token_counter = Counter()
    kept_records = [r for r in records if not r["loop_filtered"]]
    for r in kept_records:
        token_counter.update(r["gen_ids"])

    # Save compact corpus JSONL (all kept + filtered metadata)
    corpus_path = artifacts_dir / "drafter_corpus_f1.jsonl"
    with corpus_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save target-generated token frequency counts for Phase F2 FR-Spec
    (artifacts_dir / "target_gen_token_counts_f1.json").write_text(
        json.dumps({str(k): int(v) for k, v in token_counter.items()}),
        encoding="utf-8",
    )

    # Split kept_records cleanly into validation (100 docs: 20/domain) and training (rest)
    val_records: List[Dict[str, Any]] = []
    train_records: List[Dict[str, Any]] = []
    val_dom_counts: Dict[str, int] = {}
    for r in kept_records:
        d = r["domain"]
        if val_dom_counts.get(d, 0) < 20:
            val_records.append(r)
            val_dom_counts[d] = val_dom_counts.get(d, 0) + 1
        else:
            train_records.append(r)

    # Pack training documents (loss_mask = 0 on prompt, 1 on target-generated continuation!)
    docs = [
        TokenizedDocument(
            input_ids=r["prompt_ids"] + r["gen_ids"],
            loss_mask=[0] * r["prompt_len"] + [1] * r["gen_len"],
            domain=r["domain"],
            doc_id=r["prompt_id"],
            training_mode="drafter_target_continuation",
        )
        for r in train_records
    ]
    train_blocks = pack_documents(docs, max_seq_len=512, pad_token_id=tokenizer.pad_token_id)
    unique_sup_tokens = sum(r["gen_len"] for r in train_records)
    print(
        f"[F1] Packed {len(train_records)} train docs ({unique_sup_tokens:,} unique gen tokens) "
        f"into {len(train_blocks)} blocks of len 512 | val={len(val_records)} docs",
        flush=True,
    )

    # Prepare held-out speculative decode verification prompts (10 prompts: 2 per domain from latency_prompts)
    lat_prompts = _load_jsonl(data_dir / "latency_prompts.jsonl")
    spec_eval_prompts = []
    dom_seen: Dict[str, int] = {}
    for lp in lat_prompts:
        if lp["length_bucket"] != "natural_short":
            continue
        d = lp["domain"]
        if dom_seen.get(d, 0) < 2:
            spec_eval_prompts.append(lp)
            dom_seen[d] = dom_seen.get(d, 0) + 1

    # Identical initial FLASH-Head weights across all 3 branches!
    fcfg = FlashHeadConfig(num_draft_steps=2, intermediate_size=4096, aux_layer_ids=(12, 24, 35))
    torch.manual_seed(2026)
    init_head = FlashHead(fcfg).to(dtype=torch.bfloat16)
    init_sd = {k: v.detach().cpu().clone() for k, v in init_head.state_dict().items()}
    del init_head

    # Run the 3 controlled branches!
    results = {}
    for b_name, obj_name in (("F1-HARD", "hard_mtp"), ("F1-SOFT", "soft_mtp"), ("F1-KL", "direct_kl")):
        results[b_name] = train_branch(
            b_name,
            obj_name,
            model,
            init_sd,
            fcfg,
            train_blocks,
            val_records,
            spec_eval_prompts,
            tokenizer,
            num_epochs=2,
            micro_batch_size=4,
            grad_accum_steps=2,
            lr=3e-4,
            artifacts_dir=artifacts_dir,
            ckpt_dir=ckpt_dir,
        )

    checksum_after = _backbone_weight_checksum(model)
    assert checksum_before == checksum_after, "CRITICAL: Frozen backbone checksum changed during F1!"

    summary = {
        "phase": "F1",
        "cuda": cuda_info,
        "provenance": prov,
        "backbone_checksum_before": checksum_before,
        "backbone_checksum_after": checksum_after,
        "backbone_invariant": checksum_before == checksum_after,
        "generation_summary": gen_summary,
        "train_corpus_stats": {
            "train_docs": len(train_records),
            "val_docs": len(val_records),
            "unique_generated_train_tokens": unique_sup_tokens,
            "packed_blocks_512": len(train_blocks),
            "num_epochs": 2,
        },
        "branches": results,
    }
    (artifacts_dir / "f1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    append_metric(artifacts_dir, {"phase": "F1", "event": "completed"})
    print("[F1] Phase F1 completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
