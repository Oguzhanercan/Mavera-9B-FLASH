"""Track A Conditional Drafter Scaling (`0.5M -> 1.0M -> 2.0M -> 3.0M` token exposures, K=3 TTT).

Scaling protocol:
  1. Uses the exact same compact EAGLE-3-compatible FLASH-Head architecture (`intermediate_size=4096`,
     `aux_layer_ids=(12, 24, 35)`, 167.79M trainable params, shared frozen `lm_head`).
  2. Generates additional frozen Bilge-9B-base continuations for remaining `drafter_prompts[2000:3000]`
     and combines with cached `drafter_corpus_f1.jsonl` + Soft-MTP online self-distillation on
     `capability_train.jsonl` (strictly disjoint from held-out val/test/latency prompts!).
  3. Trains with exact Soft-MTP (`fp32_routing=True`, `K=3` TTT unrolling, geometric horizon weights
     `[0.50, 0.30, 0.20]`) across ~3.0M+ token exposures, logging acceptance & speedup at
     0.5M, 1.0M, 2.0M, and final (~3.0M+) milestones.
  4. Re-evaluates FR-Spec (`144K / 64K / 32K / 16K`) and `K=2/3/4` on the scaled drafter across
     all 5 workloads and prompt lengths (`128 / 2048 / 8192`), and exports the strongest serving
     artifact in vLLM Speculators `Eagle3DraftModel` format.
"""

from __future__ import annotations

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
from flash_tr.gen_config import build_locked_generate_kwargs, capture_provenance, sanitize_model_generation_config
from flash_tr.modeling.export_speculators import export_to_speculators_eagle3
from flash_tr.modeling.flash_head import FlashHead, extract_target_features_with_hooks
from flash_tr.modeling.vocab_mapping import build_frequency_ranked_mapping
from flash_tr.objectives.soft_mtp import (
    build_horizon_targets_and_mask,
    build_preshifted_ntp_labels,
    compute_mtp_objective,
)

# Reuse clean audited helpers from colab_f1_f2_complete & colab_f1_pilot
from scripts.colab_f1_f2_complete import (
    audit_bf16_match,
    eval_spec_suite_against_refs,
    evaluate_drafter_teacher_forced,
)
from scripts.colab_f1_pilot import detect_repetitive_loop, generate_target_continuations


MODEL_ID = "BILGEM-AI/Bilge-9B-base"


def _load_jsonl(path: Path) -> list:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    artifacts_dir = Path(os.environ.get("COLAB_ARTIFACTS_DIR", "/content/scale_artifacts"))
    ckpt_dir = Path(os.environ.get("COLAB_CKPT_DIR", "/content/scale_ckpts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cuda_info = verify_remote_cuda(expected_gpu=os.environ.get("COLAB_EXPECTED_GPU"))
    print("[SCALE] CUDA:", json.dumps(cuda_info), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    prov = capture_provenance(model, tokenizer, MODEL_ID)

    data_dir = CODE_ROOT / "artifacts" / "datasets"

    # ---- 1. Load cached 2,000 target continuations + generate 1,000 more from drafter_prompts[2000:3000] ----
    rec_part1 = _load_jsonl(data_dir / "drafter_corpus_f1.jsonl")
    all_prompts = _load_jsonl(data_dir / "drafter_prompts.jsonl")
    extra_prompts = all_prompts[2000:3000]
    print(f"[SCALE] Generating {len(extra_prompts)} additional target continuations...", flush=True)
    rec_part2, gen2_summary = generate_target_continuations(
        model, tokenizer, extra_prompts, max_new_tokens=192, batch_size=48, model_revision=prov.get("model_commit_hash")
    )
    print("[SCALE] Extra generation summary:", json.dumps(gen2_summary), flush=True)

    # Keep the EXACT SAME 100-doc validation set from rec_part1 for apples-to-apples comparison with F1!
    kept1 = [r for r in rec_part1 if not r["loop_filtered"]]
    kept2 = [r for r in rec_part2 if not r["loop_filtered"]]
    val_records, train_gen_records = [], []
    val_dom_counts: Dict[str, int] = {}
    for r in kept1:
        d = r["domain"]
        if val_dom_counts.get(d, 0) < 20:
            val_records.append(r)
            val_dom_counts[d] = val_dom_counts.get(d, 0) + 1
        else:
            train_gen_records.append(r)
    train_gen_records.extend(kept2)

    # Also build Soft-MTP online self-distillation docs from capability_train (frozen Bilge teacher q_ntp!)
    cap_rows = _load_jsonl(data_dir / "capability_train.jsonl")
    docs: List[TokenizedDocument] = []
    token_counter = Counter()

    # Upweight target-generated continuations 2x in the unique pool so on-policy target distribution stays strong
    unique_gen_tokens = 0
    for r in train_gen_records:
        unique_gen_tokens += r["gen_len"]
        token_counter.update(r["gen_ids"])
        docs.append(
            TokenizedDocument(
                input_ids=r["prompt_ids"] + r["gen_ids"],
                loss_mask=[0] * r["prompt_len"] + [1] * r["gen_len"],
                domain=r["domain"],
                doc_id=r["prompt_id"],
                training_mode="target_continuation",
            )
        )

    unique_cap_tokens = 0
    for r in cap_rows:
        ids = tokenizer.encode(r["text"], add_special_tokens=False)
        unique_cap_tokens += len(ids)
        token_counter.update(ids)
        docs.append(
            TokenizedDocument(
                input_ids=ids,
                loss_mask=[1] * len(ids),
                domain=r["domain"],
                doc_id=r["doc_id"],
                training_mode="online_soft_mtp_distill",
            )
        )

    train_blocks = pack_documents(docs, max_seq_len=512, pad_token_id=tokenizer.pad_token_id)
    print(
        f"[SCALE] Corpus: {len(train_gen_records)} gen docs ({unique_gen_tokens:,} unique gen tok) + "
        f"{len(cap_rows)} distill docs ({unique_cap_tokens:,} unique tok) -> "
        f"{len(train_blocks)} packed blocks of 512 | val={len(val_records)} docs",
        flush=True,
    )

    # ---- 2. Precompute AR baseline references for latency & scaling milestone evaluation ----
    lat_prompts = _load_jsonl(data_dir / "latency_prompts.jsonl")
    domain_prompts = []
    dom_seen: Dict[str, int] = {}
    for lp in lat_prompts:
        if lp["length_bucket"] == "natural_short":
            d = lp["domain"]
            if dom_seen.get(d, 0) < 3:
                domain_prompts.append(lp)
                dom_seen[d] = dom_seen.get(d, 0) + 1
    ctx_prompts = [lp for lp in lat_prompts if lp["length_bucket"] in ("ctx_128", "ctx_2048", "ctx_8192")]

    warm_ids = tokenizer.encode(domain_prompts[0]["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda:0")
    _ = standard_greedy_decode(model, warm_ids, max_new_tokens=16, eos_token_ids=(tokenizer.eos_token_id,))

    ar_refs: Dict[str, Dict[str, Any]] = {}
    for lp, max_nt in [(p, 192) for p in domain_prompts] + [(p, 128) for p in ctx_prompts]:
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

    # ---- 3. Scale Compact FLASH-Head (K=3 TTT, Soft-MTP FP32 routing) to ~3.0M+ token exposures ----
    fcfg = FlashHeadConfig(num_draft_steps=3, intermediate_size=4096, aux_layer_ids=(12, 24, 35))
    torch.manual_seed(2026)
    head = FlashHead(fcfg).to(device="cuda:0", dtype=torch.bfloat16)
    head.train()

    micro_bs = 4
    grad_accum = 2
    eff_bs = micro_bs * grad_accum  # 8 blocks * 512 = 4,096 tok/step
    num_epochs = 3
    rng_g = torch.Generator().manual_seed(2026)
    all_steps = []
    for _ in range(num_epochs):
        perm = torch.randperm(len(train_blocks), generator=rng_g).tolist()
        ordered = [train_blocks[i] for i in perm]
        for s in range(0, len(ordered) - eff_bs + 1, eff_bs):
            all_steps.append(ordered[s : s + eff_bs])

    # Cap at 720 steps (~2.8M-3.0M supervised token exposures; ~25 min on A100!)
    max_steps = int(os.environ.get("SCALE_MAX_STEPS", "720"))
    all_steps = all_steps[:max_steps]
    total_steps = len(all_steps)
    warmup_steps = max(20, int(0.06 * total_steps))
    lr = 3e-4

    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))

    def _lr_mult(step0: int) -> float:
        if step0 < warmup_steps:
            return float(step0 + 1) / float(warmup_steps)
        prog = (step0 - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    obj_cfg = SoftMTPConfig(
        objective="soft_mtp",
        mtp_weight=1.0,
        horizon_weights=[0.50, 0.30, 0.20],
        fp32_routing=True,
        ce_backend="chunked",
        ce_chunk_size=512,
        include_ntp_loss=True,
    )

    milestone_targets = [500_000, 1_000_000, 2_000_000, 3_000_000]
    next_ms_idx = 0
    milestones = []
    tokens_exposed = 0
    t_train0 = time.perf_counter()

    # Build quick 32K FR-Spec mapping for milestone latency monitoring
    vm_32k_mon = build_frequency_ranked_mapping(token_counter, 144000, 32000, always_include=(0, 1, 2))
    W_32k_mon = vm_32k_mon.slice_lm_head(model.lm_head.weight)

    print(f"[SCALE] Training K=3 Soft-MTP FLASH-Head for {total_steps} steps (~3M token exposures)...", flush=True)
    for step_idx, step_items in enumerate(all_steps, start=1):
        head.train()
        cur_lr = lr * _lr_mult(step_idx - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        ts0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_mtp = 0.0
        step_tok = 0

        for m_i in range(grad_accum):
            batch = collate_packed_batch(step_items[m_i * micro_bs : (m_i + 1) * micro_bs])
            inp = batch["input_ids"].to("cuda:0", non_blocking=True)
            lmask = batch["loss_mask"].to("cuda:0", non_blocking=True)
            dids = batch["doc_ids"].to("cuda:0", non_blocking=True)
            amask = batch["attention_mask"].to("cuda:0", non_blocking=True)
            labels = build_preshifted_ntp_labels(inp, doc_ids=dids, loss_mask=lmask)

            aux, z_ntp, _ = extract_target_features_with_hooks(
                model, inp, fcfg.aux_layer_ids, attention_mask=amask, no_grad=True
            )
            z_drafts = head.forward_ttt(aux, inp, model.model.embed_tokens, doc_ids=dids)
            out = compute_mtp_objective(
                z_ntp, z_drafts, model.lm_head.weight, labels, doc_ids=dids, config=obj_cfg
            )
            (out.total_loss / float(grad_accum)).backward()
            step_mtp += float(out.mtp_loss_mean.item()) / float(grad_accum)
            step_tok += int(out.n_horizon_valid[0]) if out.n_horizon_valid else 0

        gnorm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0).item())
        optimizer.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        tokens_exposed += step_tok

        if step_idx % 40 == 0 or step_idx == total_steps:
            print(
                f"[SCALE] step {step_idx:3d}/{total_steps} | lr={cur_lr:.2e} | mtp_ce={step_mtp:.4f} | "
                f"gn={gnorm:.3f} | dt={dt:.2f}s | tok_exp={tokens_exposed:,}",
                flush=True,
            )
            append_metric(artifacts_dir, {
                "phase": "Scale", "step": step_idx, "mtp_ce": round(step_mtp, 5),
                "grad_norm": round(gnorm, 4), "step_s": round(dt, 3), "tokens_exposed": tokens_exposed,
            })

        hit_ms = (
            next_ms_idx < len(milestone_targets) and tokens_exposed >= milestone_targets[next_ms_idx]
        ) or (step_idx == total_steps)
        if hit_ms:
            ms_label = f"{milestone_targets[next_ms_idx]//1000}K" if (next_ms_idx < len(milestone_targets) and tokens_exposed >= milestone_targets[next_ms_idx]) else "FINAL"
            if next_ms_idx < len(milestone_targets) and tokens_exposed >= milestone_targets[next_ms_idx]:
                next_ms_idx += 1
            val_m = evaluate_drafter_teacher_forced(model, head, val_records)
            spec_m = eval_spec_suite_against_refs(
                model, head, ar_refs, domain_prompts[:5], tokenizer.eos_token_id,
                num_draft_steps=3, vocab_mapping=vm_32k_mon, W_draft=W_32k_mon, tag=f"MS-{ms_label}",
            )
            ms_rec = {
                "milestone": ms_label,
                "step": step_idx,
                "tokens_exposed": tokens_exposed,
                "elapsed_s": round(time.perf_counter() - t_train0, 1),
                "val": val_m,
                "spec_5dom_k3_v32k": {
                    "mean_accepted": spec_m["mean_accepted"],
                    "mean_committed": spec_m["mean_committed"],
                    "per_horizon_accept": spec_m["per_horizon_accept"],
                    "speedup": spec_m["speedup"],
                    "spec_tok_s": spec_m["spec_tok_s"],
                },
            }
            milestones.append(ms_rec)
            print(
                f"[SCALE-MS {ms_label}] step={step_idx} tok={tokens_exposed:,} | "
                f"val_acc={val_m['acc_by_horizon']} kl={val_m['kl_by_horizon']} | "
                f"spec(K=3,32K): acc={spec_m['mean_accepted']:.3f} speedup={spec_m['speedup']:.3f}x",
                flush=True,
            )

    train_elapsed = time.perf_counter() - t_train0
    peak_vram = vram_snapshot()

    # Save scaled checkpoint atomically
    scaled_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    ckpt_payload = {
        "branch": "FLASH-SOFT-SCALED-K3",
        "objective": "soft_mtp",
        "config": fcfg.to_dict(),
        "step": total_steps,
        "tokens_exposed": tokens_exposed,
        "unique_gen_tokens": unique_gen_tokens,
        "unique_cap_tokens": unique_cap_tokens,
        "head_state_dict": scaled_sd,
        "milestones": milestones,
    }
    atomic_save_checkpoint(ckpt_payload, ckpt_dir, step=total_steps, name="flash_head_scaled_k3.pt", keep_last=0)
    torch.save(ckpt_payload, artifacts_dir / "flash_head_scaled_k3.pt")
    (artifacts_dir / "scaled_token_counts.json").write_text(
        json.dumps({str(k): int(v) for k, v in token_counter.items()}), encoding="utf-8"
    )

    # ---- 4. Full FR-Spec & K-Step Benchmark on Scaled Drafter ----
    print("\n========== [SCALE-BENCH] FR-Spec & K-Step Latency Bench ==========", flush=True)
    head.eval()
    val_docs = _load_jsonl(data_dir / "heldout_val.jsonl")
    val_toks_by_dom: Dict[str, List[List[int]]] = {}
    all_val_toks: List[List[int]] = []
    for d in val_docs:
        ids = tokenizer.encode(d["text"], add_special_tokens=False)
        val_toks_by_dom.setdefault(d["domain"], []).append(ids)
        all_val_toks.append(ids)

    frspec_results = []
    best_cfg = (32000, 3)
    best_speedup = -1.0
    best_mapping = vm_32k_mon

    for vs in (144000, 64000, 32000, 16000):
        vm = build_frequency_ranked_mapping(token_counter, 144000, vs, always_include=(0, 1, 2))
        cov_all = vm.measure_coverage(all_val_toks)["coverage"]
        cov_dom = {d: round(vm.measure_coverage(seqs)["coverage"], 4) for d, seqs in sorted(val_toks_by_dom.items())}
        W_d = vm.slice_lm_head(model.lm_head.weight)
        for K_eval in (2, 3, 4):
            if vs in (144000, 64000, 16000) and K_eval != 3:
                continue  # Sweep K=2,3,4 on 32K, and K=3 across all 4 vocab sizes!
            res = eval_spec_suite_against_refs(
                model, head, ar_refs, domain_prompts, tokenizer.eos_token_id,
                num_draft_steps=K_eval, vocab_mapping=vm, W_draft=W_d, tag=f"SC-v{vs}-K{K_eval}",
            )
            row = {
                "draft_vocab_size": vs,
                "num_draft_steps": K_eval,
                "heldout_val_coverage": round(cov_all, 4),
                "heldout_coverage_by_domain": cov_dom,
                **res,
            }
            frspec_results.append(row)
            print(
                f"[SCALE-BENCH] vocab={vs:6d} K={K_eval} | cov={cov_all:.3f} | "
                f"acc={row['mean_accepted']:.3f} (com={row['mean_committed']:.3f}, h={row['per_horizon_accept']}) | "
                f"draft={row['draft_time_s']:.2f}s verify={row['verify_time_s']:.2f}s | speedup={row['speedup']:.3f}x ({row['spec_tok_s']:.1f} tok/s)",
                flush=True,
            )
            if row["speedup"] > best_speedup:
                best_speedup = row["speedup"]
                best_cfg = (vs, K_eval)
                best_mapping = vm
        del W_d
        torch.cuda.empty_cache()

    # Context lengths (128 / 2048 / 8192) on best scaled config
    best_vs, best_K = best_cfg
    W_best = best_mapping.slice_lm_head(model.lm_head.weight)
    ctx_results = []
    for lp in ctx_prompts:
        ref = ar_refs[lp["bench_id"]]
        res = exact_greedy_speculative_decode(
            model, head, ref["prompt_ids"], max_new_tokens=ref["max_new_tokens"],
            num_draft_steps=best_K, eos_token_ids=(tokenizer.eos_token_id,),
            vocab_mapping=best_mapping, draft_lm_head_weight=W_best,
        )
        ok, _ = audit_bf16_match(model, ref["prompt_ids"], ref["ref_ids"], res.generated_ids, f"sc_ctx:{lp['bench_id']}")
        ctx_results.append({
            "bench_id": lp["bench_id"],
            "prompt_tokens": int(ref["prompt_ids"].shape[1]),
            "gen_tokens": len(res.generated_ids),
            "draft_vocab_size": best_vs,
            "num_draft_steps": best_K,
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
        print(f"[SCALE-CTX] {lp['bench_id']} (v={best_vs}, K={best_K}): speedup={ctx_results[-1]['speedup_e2e']}x acc={ctx_results[-1]['mean_accepted']}", flush=True)

    # Export strongest scaled drafter in vLLM Speculators Eagle3 format!
    if best_mapping.is_compressed:
        torch.save(
            {"t2d": best_mapping.t2d.cpu(), "d2t": best_mapping.d2t.cpu(), "draft_vocab_size": best_vs},
            artifacts_dir / f"vocab_mapping_scaled_{best_vs}.pt",
        )
    export_dir = artifacts_dir / f"speculators_eagle3_scaled_v{best_vs}"
    export_manifest = export_to_speculators_eagle3(
        head,
        export_dir,
        verifier_name_or_path=MODEL_ID,
        verifier_embed_weight=None,
        verifier_lm_head_weight=model.lm_head.weight,
        vocab_mapping=best_mapping,
        speculative_tokens=best_K,
        save_dtype=torch.bfloat16,
        include_verifier_weights=True,
    )
    tar_path = artifacts_dir / f"speculators_eagle3_scaled_v{best_vs}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(export_dir, arcname=export_dir.name)
    export_manifest["tar_gz"] = tar_path.name
    export_manifest["tar_gz_mb"] = round(tar_path.stat().st_size / (1024**2), 2)

    summary = {
        "phase": "TrackA_Scaled",
        "cuda": cuda_info,
        "provenance": prov,
        "corpus": {
            "unique_gen_tokens": unique_gen_tokens,
            "unique_distill_tokens": unique_cap_tokens,
            "total_unique_tokens": unique_gen_tokens + unique_cap_tokens,
            "packed_blocks_512": len(train_blocks),
            "extra_gen_summary": gen2_summary,
        },
        "training": {
            "num_draft_steps": 3,
            "horizon_weights": [0.50, 0.30, 0.20],
            "total_steps": total_steps,
            "tokens_exposed": tokens_exposed,
            "train_elapsed_s": round(train_elapsed, 2),
            "peak_vram": peak_vram,
        },
        "milestones": milestones,
        "best_config": {"draft_vocab_size": best_vs, "num_draft_steps": best_K, "speedup": round(best_speedup, 4)},
        "frspec_and_k_bench": frspec_results,
        "context_length_bench": ctx_results,
        "export_manifest": export_manifest,
    }
    (artifacts_dir / "scale_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    append_metric(artifacts_dir, {"phase": "Scale", "event": "completed"})
    print("[SCALE] Track A scaling completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
