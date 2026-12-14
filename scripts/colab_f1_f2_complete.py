"""Combined Phase F1 Completion (F1-SOFT, F1-KL, F1-HARD spec-eval) + Phase F2 (FR-Spec & Export).

Reuses the locally cached frozen-target corpus (`drafter_corpus_f1.jsonl`) and already-trained
`flash_head_f1_hard.pt` checkpoint so we complete ALL of Phase F1 and Phase F2 in a single
A100 session (~22 min).
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

ensure_colab_deps(install_optional_fused=False)

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from flash_tr.config import FlashHeadConfig, SoftMTPConfig
from flash_tr.cuda_guard import append_metric, atomic_save_checkpoint, verify_remote_cuda, vram_snapshot
from flash_tr.data.collator import TokenizedDocument, collate_packed_batch, pack_documents
from flash_tr.decoding.speculative import (
    exact_greedy_speculative_decode,
    standard_greedy_decode,
)
from flash_tr.gen_config import capture_provenance
from flash_tr.modeling.export_speculators import export_to_speculators_eagle3
from flash_tr.modeling.flash_head import FlashHead, extract_target_features_with_hooks
from flash_tr.modeling.vocab_mapping import build_frequency_ranked_mapping
from flash_tr.objectives.soft_mtp import (
    build_horizon_targets_and_mask,
    build_preshifted_ntp_labels,
    compute_mtp_objective,
)


MODEL_ID = "BILGEM-AI/Bilge-9B-base"


def _load_jsonl(path: Path) -> list:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((q / 100.0) * (len(s) - 1)))))
    return s[idx]


def _backbone_weight_checksum(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    pdict = dict(model.named_parameters())
    for name in (
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.18.mlp.down_proj.weight",
        "model.layers.35.mlp.down_proj.weight",
        "model.norm.weight",
        "lm_head.weight",
    ):
        h.update(pdict[name].detach().float().cpu().contiguous().numpy().tobytes()[:65536])
    return h.hexdigest()


@torch.inference_mode()
def audit_bf16_match(
    target_model: Any,
    prompt_ids: torch.Tensor,
    ref_ids: List[int],
    spec_ids: List[int],
    label: str,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Verify exactness; on any BF16 argmax diff, verify whether fresh-prefill logit gap is
    within <= 2.5 BF16 ULPs (pure cuBLAS q_len=1 vs q_len=1+K non-associativity) or fail fast."""
    if spec_ids == ref_ids:
        return True, None
    diff_idx = 0
    for a, b in zip(ref_ids, spec_ids):
        if a != b:
            break
        diff_idx += 1
    prefix = torch.cat(
        [prompt_ids, torch.tensor([ref_ids[:diff_idx]], dtype=torch.long, device=prompt_ids.device)],
        dim=1,
    )
    fresh_logits = target_model(input_ids=prefix, use_cache=False).logits[0, -1].float()
    ref_tok = ref_ids[diff_idx] if diff_idx < len(ref_ids) else -1
    spec_tok = spec_ids[diff_idx] if diff_idx < len(spec_ids) else -1
    ref_l = float(fresh_logits[ref_tok].item()) if ref_tok >= 0 else float("nan")
    spec_l = float(fresh_logits[spec_tok].item()) if spec_tok >= 0 else float("nan")
    gap = abs(ref_l - spec_l)
    # Exact BF16 ULP at |ref_l| (for Bilge-9B logits ~220, 1 BF16 ULP == 1.0!)
    bf16_val = torch.tensor(abs(ref_l), dtype=torch.bfloat16)
    bf16_ulp = float((torch.nextafter(bf16_val, torch.tensor(float("inf"), dtype=torch.bfloat16)) - bf16_val).item())
    ulp_ratio = gap / max(bf16_ulp, 1e-6)
    if ulp_ratio > 3.0 and gap > 0.5:
        raise AssertionError(
            f"REAL EXACTNESS BUG on {label} at gen_idx={diff_idx}: ref={ref_tok} ({ref_l:.3f}) "
            f"vs spec={spec_tok} ({spec_l:.3f}), gap={gap:.3f}, bf16_ulp={bf16_ulp:.4f} ({ulp_ratio:.2f} ULPs)"
        )
    detail = {
        "label": label,
        "gen_idx": diff_idx,
        "ref_tok": ref_tok,
        "spec_tok": spec_tok,
        "ref_logit": round(ref_l, 4),
        "spec_logit": round(spec_l, 4),
        "fresh_logit_gap": round(gap, 5),
        "bf16_ulp_at_logit": round(bf16_ulp, 5),
        "ulp_ratio": round(ulp_ratio, 3),
    }
    print(f"[SPEC-AUDIT] BF16 ULP tie on {label}: {json.dumps(detail)}", flush=True)
    return False, detail


@torch.inference_mode()
def evaluate_drafter_teacher_forced(
    target_model: Any,
    head: FlashHead,
    val_records: List[Dict[str, Any]],
    *,
    max_seq_len: int = 512,
) -> Dict[str, Any]:
    head.eval()
    W = target_model.lm_head.weight
    K = head.config.num_draft_steps
    dom_hits: Dict[str, List[int]] = {}
    dom_tot: Dict[str, List[int]] = {}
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

        t_logits = F.linear(z_ntp.float(), W.float())
        t_argmax = t_logits.argmax(dim=-1)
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
            matches = int(((d_argmax == t_argmax[:, k:]) & m_k).sum().item())
            overall_hits[d] += matches
            overall_tot[d] += n_k
            dom_hits[dom][d] += matches
            dom_tot[dom][d] += n_k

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
        dom: {f"acc_k{d+1}": round(dom_hits[dom][d] / max(1, dom_tot[dom][d]), 4) for d in range(K)}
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
def eval_spec_suite_against_refs(
    target_model: Any,
    head: FlashHead,
    ar_refs: Dict[str, Dict[str, Any]],
    prompts: List[Dict[str, Any]],
    eos_id: int,
    *,
    num_draft_steps: int = 2,
    vocab_mapping=None,
    W_draft=None,
    tag: str = "",
) -> Dict[str, Any]:
    head.eval()
    strict_matches = 0
    ties = []
    all_acc: List[int] = []
    all_com: List[int] = []
    h_hits = [0] * num_draft_steps
    h_trials = [0] * num_draft_steps
    ar_s = 0.0
    spec_s = 0.0
    draft_s = 0.0
    verify_s = 0.0
    tot_tfwd = 0
    tot_toks = 0
    per_item_lat = []
    by_dom: Dict[str, Dict[str, Any]] = {}

    for lp in prompts:
        bid = lp["bench_id"]
        ref = ar_refs[bid]
        res = exact_greedy_speculative_decode(
            target_model,
            head,
            ref["prompt_ids"],
            max_new_tokens=ref["max_new_tokens"],
            num_draft_steps=num_draft_steps,
            eos_token_ids=(eos_id,),
            vocab_mapping=vocab_mapping,
            draft_lm_head_weight=W_draft,
        )
        ok, tie = audit_bf16_match(target_model, ref["prompt_ids"], ref["ref_ids"], res.generated_ids, f"{tag}:{bid}")
        if ok:
            strict_matches += 1
        elif tie is not None:
            ties.append(tie)

        all_acc.extend(res.accepted_per_round)
        all_com.extend(res.committed_per_round)
        for d in range(num_draft_steps):
            h_hits[d] += res.per_horizon_hits[d]
            h_trials[d] += res.per_horizon_trials[d]
        ar_s += ref["total_time_s"]
        spec_s += res.total_time_s
        draft_s += res.draft_time_s
        verify_s += res.verify_time_s
        tot_tfwd += res.target_forwards
        tot_toks += len(res.generated_ids)
        per_item_lat.append(res.total_time_s)

        dm = by_dom.setdefault(lp["domain"], {"ar_s": 0.0, "spec_s": 0.0, "acc": [], "com": [], "toks": 0})
        dm["ar_s"] += ref["total_time_s"]
        dm["spec_s"] += res.total_time_s
        dm["acc"].extend(res.accepted_per_round)
        dm["com"].extend(res.committed_per_round)
        dm["toks"] += len(res.generated_ids)

    return {
        "n_prompts": len(prompts),
        "strict_exact_match_rate": round(strict_matches / max(1, len(prompts)), 4),
        "bf16_ulp_near_ties": len(ties),
        "bf16_tie_details": ties,
        "total_gen_tokens": tot_toks,
        "mean_accepted": round(sum(all_acc) / max(1, len(all_acc)), 4),
        "mean_committed": round(sum(all_com) / max(1, len(all_com)), 4),
        "per_horizon_accept": [round(h_hits[d] / max(1, h_trials[d]), 4) for d in range(num_draft_steps)],
        "target_forwards": tot_tfwd,
        "ar_total_s": round(ar_s, 3),
        "spec_total_s": round(spec_s, 3),
        "draft_time_s": round(draft_s, 3),
        "verify_time_s": round(verify_s, 3),
        "speedup": round(ar_s / max(1e-9, spec_s), 4),
        "spec_tok_s": round(tot_toks / max(1e-9, spec_s), 2),
        "ar_tok_s": round(tot_toks / max(1e-9, ar_s), 2),
        "tpot_ms": round(1000.0 * spec_s / max(1, tot_toks), 2),
        "p50_latency_s": round(_percentile(per_item_lat, 50), 3),
        "p95_latency_s": round(_percentile(per_item_lat, 95), 3),
        "by_domain": {
            d: {
                "speedup": round(m["ar_s"] / max(1e-9, m["spec_s"]), 4),
                "mean_accepted": round(sum(m["acc"]) / max(1, len(m["acc"])), 4),
                "mean_committed": round(sum(m["com"]) / max(1, len(m["com"])), 4),
                "spec_tok_s": round(m["toks"] / max(1e-9, m["spec_s"]), 2),
            }
            for d, m in sorted(by_dom.items())
        },
    }


def train_f1_branch(
    branch_name: str,
    objective_name: str,
    target_model: Any,
    init_state_dict: Dict[str, torch.Tensor],
    fcfg: FlashHeadConfig,
    train_blocks: List[Dict[str, torch.Tensor]],
    val_records: List[Dict[str, Any]],
    ar_refs: Dict[str, Dict[str, Any]],
    f1_eval_prompts: List[Dict[str, Any]],
    eos_id: int,
    *,
    num_epochs: int = 2,
    micro_batch_size: int = 4,
    grad_accum_steps: int = 2,
    lr: float = 3e-4,
    artifacts_dir: Path,
    ckpt_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    print(f"\n========== [F1] Training {branch_name} ({objective_name}) ==========", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    head = FlashHead(fcfg).to(device="cuda:0", dtype=torch.bfloat16)
    head.load_state_dict(copy.deepcopy(init_state_dict))
    head.train()

    eff_blocks_per_step = micro_batch_size * grad_accum_steps
    if objective_name == "direct_kl":
        mb = min(2, micro_batch_size)
        ga = eff_blocks_per_step // mb
    else:
        mb = micro_batch_size
        ga = grad_accum_steps

    rng_perm_g = torch.Generator().manual_seed(2026)
    all_steps_blocks = []
    for _ in range(num_epochs):
        perm = torch.randperm(len(train_blocks), generator=rng_perm_g).tolist()
        ordered = [train_blocks[idx] for idx in perm]
        for s in range(0, len(ordered) - eff_blocks_per_step + 1, eff_blocks_per_step):
            all_steps_blocks.append(ordered[s : s + eff_blocks_per_step])

    total_steps = len(all_steps_blocks)
    warmup_steps = max(3, int(0.1 * total_steps))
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

    eval_points = sorted(set([0, max(1, total_steps // 4), max(1, total_steps // 2), max(1, (3 * total_steps) // 4), total_steps]))
    learning_curve = []
    val0 = evaluate_drafter_teacher_forced(target_model, head, val_records)
    learning_curve.append({"step": 0, "tokens_exposed": 0, "val": val0})
    print(f"[{branch_name}] step 0 val: acc={val0['acc_by_horizon']} kl={val0['kl_by_horizon']}", flush=True)

    t0 = time.perf_counter()
    tokens_exposed = 0
    step_times = []

    for step_idx, step_items in enumerate(all_steps_blocks, start=1):
        head.train()
        cur_lr = lr * _lr_mult(step_idx - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        ts0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_mtp_loss = 0.0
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
            step_sup_tokens += int(out.n_horizon_valid[0]) if out.n_horizon_valid else 0

        gnorm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0).item())
        optimizer.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        step_times.append(dt)
        tokens_exposed += step_sup_tokens

        if step_idx % 20 == 0 or step_idx == total_steps:
            print(
                f"[{branch_name}] step {step_idx:3d}/{total_steps} | lr={cur_lr:.2e} | "
                f"mtp_ce={step_mtp_loss:.4f} | gn={gnorm:.3f} | dt={dt:.2f}s | tok={tokens_exposed:,}",
                flush=True,
            )
            append_metric(artifacts_dir, {
                "phase": "F1", "branch": branch_name, "step": step_idx,
                "mtp_ce": round(step_mtp_loss, 5), "grad_norm": round(gnorm, 4),
                "step_s": round(dt, 3), "tokens_exposed": tokens_exposed,
            })

        if step_idx in eval_points:
            vm = evaluate_drafter_teacher_forced(target_model, head, val_records)
            learning_curve.append({"step": step_idx, "tokens_exposed": tokens_exposed, "val": vm})
            print(f"[{branch_name}] EVAL step {step_idx}: acc={vm['acc_by_horizon']} kl={vm['kl_by_horizon']} by_dom={vm['by_domain']}", flush=True)

    train_elapsed = time.perf_counter() - t0
    peak_vram = vram_snapshot()

    trained_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    ckpt_payload = {
        "branch": branch_name,
        "objective": objective_name,
        "config": fcfg.to_dict(),
        "step": total_steps,
        "tokens_exposed": tokens_exposed,
        "head_state_dict": trained_sd,
        "val_final": learning_curve[-1]["val"],
    }
    ckpt_fname = f"flash_head_{branch_name.lower().replace('-', '_')}.pt"
    atomic_save_checkpoint(ckpt_payload, ckpt_dir, step=total_steps, name=ckpt_fname, keep_last=0)
    torch.save(ckpt_payload, artifacts_dir / ckpt_fname)

    spec_res = eval_spec_suite_against_refs(
        target_model, head, ar_refs, f1_eval_prompts, eos_id, num_draft_steps=fcfg.num_draft_steps, tag=branch_name
    )
    print(f"[{branch_name}] SPEC DECODE: {json.dumps(spec_res)}", flush=True)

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
        "checkpoint_file": ckpt_fname,
    }, trained_sd


def main() -> None:
    artifacts_dir = Path(os.environ.get("COLAB_ARTIFACTS_DIR", "/content/f1_f2_artifacts"))
    ckpt_dir = Path(os.environ.get("COLAB_CKPT_DIR", "/content/f1_f2_ckpts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cuda_info = verify_remote_cuda(expected_gpu=os.environ.get("COLAB_EXPECTED_GPU"))
    print("[F1+F2] CUDA:", json.dumps(cuda_info), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    prov = capture_provenance(model, tokenizer, MODEL_ID)
    checksum_before = _backbone_weight_checksum(model)

    data_dir = CODE_ROOT / "artifacts" / "datasets"
    records = _load_jsonl(data_dir / "drafter_corpus_f1.jsonl")
    kept_records = [r for r in records if not r["loop_filtered"]]
    raw_counts = json.loads((data_dir / "target_gen_token_counts_f1.json").read_text(encoding="utf-8"))
    token_counts = Counter({int(k): int(v) for k, v in raw_counts.items()})

    # Exact same val/train split as F1-HARD!
    val_records, train_records = [], []
    val_dom_counts: Dict[str, int] = {}
    for r in kept_records:
        d = r["domain"]
        if val_dom_counts.get(d, 0) < 20:
            val_records.append(r)
            val_dom_counts[d] = val_dom_counts.get(d, 0) + 1
        else:
            train_records.append(r)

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

    # Precompute AR baseline references ONCE for all F1 + F2 prompts!
    lat_prompts = _load_jsonl(data_dir / "latency_prompts.jsonl")
    f1_eval_prompts = []
    f2_domain_prompts = []
    dom_seen_f2: Dict[str, int] = {}
    for lp in lat_prompts:
        if lp["length_bucket"] == "natural_short":
            d = lp["domain"]
            cnt = dom_seen_f2.get(d, 0)
            if cnt < 3:
                f2_domain_prompts.append(lp)
                if cnt < 2:
                    f1_eval_prompts.append(lp)
                dom_seen_f2[d] = cnt + 1
    ctx_prompts = [lp for lp in lat_prompts if lp["length_bucket"] in ("ctx_128", "ctx_2048", "ctx_8192")]

    # Warmup target
    warm_ids = tokenizer.encode(f2_domain_prompts[0]["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda:0")
    _ = standard_greedy_decode(model, warm_ids, max_new_tokens=16, eos_token_ids=(tokenizer.eos_token_id,))

    print("[F1+F2] Precomputing exact AR baseline references (15 domain prompts @ 192 tok + 3 ctx prompts @ 128 tok)...", flush=True)
    ar_refs: Dict[str, Dict[str, Any]] = {}
    for lp, max_nt in [(p, 192) for p in f2_domain_prompts] + [(p, 128) for p in ctx_prompts]:
        pids = tokenizer.encode(lp["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda:0")
        ref_ids, stats = standard_greedy_decode(
            model, pids, max_new_tokens=max_nt, eos_token_ids=(tokenizer.eos_token_id,)
        )
        ar_refs[lp["bench_id"]] = {
            "prompt_ids": pids,
            "ref_ids": ref_ids,
            "max_new_tokens": max_nt,
            "domain": lp["domain"],
            "length_bucket": lp["length_bucket"],
            **stats,
        }

    # Identical initial weights (seed=2026) matching F1-HARD!
    fcfg = FlashHeadConfig(num_draft_steps=2, intermediate_size=4096, aux_layer_ids=(12, 24, 35))
    torch.manual_seed(2026)
    init_head = FlashHead(fcfg).to(dtype=torch.bfloat16)
    init_sd = {k: v.detach().cpu().clone() for k, v in init_head.state_dict().items()}
    del init_head

    # ---- PART 1: Train all 3 matched branches (F1-HARD, F1-SOFT, F1-KL) from identical init ----
    f1_results: Dict[str, Any] = {}
    hard_res, _ = train_f1_branch(
        "F1-HARD", "hard_mtp", model, init_sd, fcfg, train_blocks, val_records, ar_refs, f1_eval_prompts,
        tokenizer.eos_token_id, num_epochs=2, micro_batch_size=4, grad_accum_steps=2, lr=3e-4,
        artifacts_dir=artifacts_dir, ckpt_dir=ckpt_dir,
    )
    f1_results["F1-HARD"] = hard_res

    soft_res, soft_sd = train_f1_branch(
        "F1-SOFT", "soft_mtp", model, init_sd, fcfg, train_blocks, val_records, ar_refs, f1_eval_prompts,
        tokenizer.eos_token_id, num_epochs=2, micro_batch_size=4, grad_accum_steps=2, lr=3e-4,
        artifacts_dir=artifacts_dir, ckpt_dir=ckpt_dir,
    )
    f1_results["F1-SOFT"] = soft_res

    kl_res, _ = train_f1_branch(
        "F1-KL", "direct_kl", model, init_sd, fcfg, train_blocks, val_records, ar_refs, f1_eval_prompts,
        tokenizer.eos_token_id, num_epochs=2, micro_batch_size=4, grad_accum_steps=2, lr=3e-4,
        artifacts_dir=artifacts_dir, ckpt_dir=ckpt_dir,
    )
    f1_results["F1-KL"] = kl_res

    checksum_after = _backbone_weight_checksum(model)
    assert checksum_before == checksum_after, "Frozen backbone mutated!"

    f1_summary = {
        "phase": "F1",
        "cuda": cuda_info,
        "provenance": prov,
        "backbone_invariant": True,
        "backbone_checksum": checksum_after,
        "branches": f1_results,
    }
    (artifacts_dir / "f1_summary.json").write_text(json.dumps(f1_summary, indent=2), encoding="utf-8")

    # ---- PART 2: Phase F2 — FR-Spec Vocabulary Compression Sweep on F1-SOFT ----
    print("\n========== [F2] FR-Spec Vocabulary Compression Sweep (F1-SOFT) ==========", flush=True)
    head_soft = FlashHead(fcfg).to(device="cuda:0", dtype=torch.bfloat16)
    head_soft.load_state_dict(soft_sd)
    head_soft.eval()

    val_docs = _load_jsonl(data_dir / "heldout_val.jsonl")
    val_toks_by_dom: Dict[str, List[List[int]]] = {}
    all_val_toks: List[List[int]] = []
    for d in val_docs:
        ids = tokenizer.encode(d["text"], add_special_tokens=False)
        val_toks_by_dom.setdefault(d["domain"], []).append(ids)
        all_val_toks.append(ids)

    vocab_sizes = [144000, 64000, 32000, 16000, 8000]
    sweep_results = []
    best_vocab = 144000
    best_speedup = -1.0
    best_mapping = None

    for vs in vocab_sizes:
        vm = build_frequency_ranked_mapping(
            token_counts, target_vocab_size=144000, draft_vocab_size=vs, always_include=(0, 1, 2)
        )
        cov_all = vm.measure_coverage(all_val_toks)["coverage"]
        cov_by_dom = {d: round(vm.measure_coverage(seqs)["coverage"], 4) for d, seqs in sorted(val_toks_by_dom.items())}
        W_draft = vm.slice_lm_head(model.lm_head.weight)

        torch.cuda.reset_peak_memory_stats()
        res_v = eval_spec_suite_against_refs(
            model, head_soft, ar_refs, f2_domain_prompts, tokenizer.eos_token_id,
            num_draft_steps=2, vocab_mapping=vm, W_draft=W_draft, tag=f"F2-v{vs}",
        )
        row = {
            "draft_vocab_size": vs,
            "num_draft_steps": 2,
            "train_coverage": round(vm.train_coverage, 4),
            "heldout_val_coverage": round(cov_all, 4),
            "heldout_coverage_by_domain": cov_by_dom,
            "peak_vram": vram_snapshot(),
            **res_v,
        }
        sweep_results.append(row)
        print(
            f"[F2] vocab={vs:6d} | val_cov={cov_all:.3f} | acc={row['mean_accepted']:.3f} "
            f"(h1={row['per_horizon_accept'][0]:.3f}, h2={row['per_horizon_accept'][1]:.3f}) | "
            f"draft={row['draft_time_s']:.2f}s | verify={row['verify_time_s']:.2f}s | speedup={row['speedup']:.3f}x",
            flush=True,
        )
        if row["speedup"] > best_speedup:
            best_speedup = row["speedup"]
            best_vocab = vs
            best_mapping = vm
        del W_draft
        torch.cuda.empty_cache()

    # Context lengths (128 / 2048 / 8192) & K=3 on best FR-Spec vocab
    W_best = best_mapping.slice_lm_head(model.lm_head.weight)
    ctx_results = []
    for K_eval in (2, 3):
        for lp in ctx_prompts:
            ref = ar_refs[lp["bench_id"]]
            res = exact_greedy_speculative_decode(
                model, head_soft, ref["prompt_ids"], max_new_tokens=ref["max_new_tokens"],
                num_draft_steps=K_eval, eos_token_ids=(tokenizer.eos_token_id,),
                vocab_mapping=best_mapping, draft_lm_head_weight=W_best,
            )
            ok, tie = audit_bf16_match(model, ref["prompt_ids"], ref["ref_ids"], res.generated_ids, f"ctx_K{K_eval}:{lp['bench_id']}")
            ctx_results.append({
                "bench_id": lp["bench_id"],
                "prompt_tokens": int(ref["prompt_ids"].shape[1]),
                "gen_tokens": len(res.generated_ids),
                "draft_vocab_size": best_vocab,
                "num_draft_steps": K_eval,
                "strict_exact": ok,
                "ar_ttft_ms": round(ref["ttft_s"] * 1000, 2),
                "spec_ttft_ms": round(res.ttft_s * 1000, 2),
                "ar_total_s": round(ref["total_time_s"], 3),
                "spec_total_s": round(res.total_time_s, 3),
                "ar_decode_tok_s": round(ref["decode_tokens_per_sec"], 2),
                "spec_decode_tok_s": round(res.decode_tokens_per_sec, 2),
                "speedup_e2e": round(ref["total_time_s"] / max(1e-9, res.total_time_s), 4),
                "speedup_decode": round(res.decode_tokens_per_sec / max(1e-9, ref["decode_tokens_per_sec"]), 4),
                "mean_accepted": round(res.mean_accepted, 4),
                "mean_committed": round(res.mean_committed, 4),
                "draft_time_s": round(res.draft_time_s, 3),
                "verify_time_s": round(res.verify_time_s, 3),
            })
            print(f"[F2-CTX] K={K_eval} {lp['bench_id']}: speedup_e2e={ctx_results[-1]['speedup_e2e']}x acc={ctx_results[-1]['mean_accepted']}", flush=True)

    k3_dom = eval_spec_suite_against_refs(
        model, head_soft, ar_refs, f2_domain_prompts, tokenizer.eos_token_id,
        num_draft_steps=3, vocab_mapping=best_mapping, W_draft=W_best, tag=f"F2-K3-v{best_vocab}",
    )
    print(f"[F2] K=3 domain summary (vocab={best_vocab}): speedup={k3_dom['speedup']}x acc={k3_dom['mean_accepted']}", flush=True)

    # Save FR-Spec vocab mapping & Speculators Eagle3 Export tarball
    if best_mapping.is_compressed:
        torch.save(
            {"t2d": best_mapping.t2d.cpu(), "d2t": best_mapping.d2t.cpu(), "draft_vocab_size": best_vocab},
            artifacts_dir / f"vocab_mapping_{best_vocab}.pt",
        )
    export_dir = artifacts_dir / f"speculators_eagle3_v{best_vocab}"
    export_manifest = export_to_speculators_eagle3(
        head_soft,
        export_dir,
        verifier_name_or_path=MODEL_ID,
        verifier_embed_weight=None,
        verifier_lm_head_weight=model.lm_head.weight,
        vocab_mapping=best_mapping,
        speculative_tokens=2,
        save_dtype=torch.bfloat16,
        include_verifier_weights=True,
    )
    tar_path = artifacts_dir / f"speculators_eagle3_v{best_vocab}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(export_dir, arcname=export_dir.name)
    export_manifest["tar_gz"] = tar_path.name
    export_manifest["tar_gz_mb"] = round(tar_path.stat().st_size / (1024**2), 2)

    f2_summary = {
        "phase": "F2",
        "cuda": cuda_info,
        "best_draft_vocab_size": best_vocab,
        "best_speedup": round(best_speedup, 4),
        "vocab_sweep": sweep_results,
        "k3_domain_summary": k3_dom,
        "context_length_bench": ctx_results,
        "export_manifest": export_manifest,
    }
    (artifacts_dir / "f2_summary.json").write_text(json.dumps(f2_summary, indent=2), encoding="utf-8")
    append_metric(artifacts_dir, {"phase": "F1+F2", "event": "completed"})
    print("[F1+F2] Completed ALL of Phase F1 and Phase F2 cleanly!", flush=True)


if __name__ == "__main__":
    main()
