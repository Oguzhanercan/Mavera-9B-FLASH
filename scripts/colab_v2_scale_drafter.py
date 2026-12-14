"""Priority P1: Controlled Drafter Scaling (1.22M -> 3.0M -> 5.0M+ Unique Tokens, Multi-Scale Long-Context).

Continues directly from the preserved Phase I checkpoint (`flash_head_scaled_k3.pt`,
167,788,800 params, K=3 TTT Soft-MTP, 1.22M unique / 2.11M exposed tokens) — NEVER restarts
from random initialization.

Pipeline:
  1. Sets up isolated pinned `/content/vllm_venv` (`vllm==0.35.0`) and generates fresh,
     strictly disjoint, balanced (45% TR NL+QA, 20% Math, 15% Python, 10% SQL, 10% EN+JSON)
     + genuine long-prefix (1K-7.2K) target continuations via batched vLLM (`vllm_target_gen.py`),
     measuring throughput first and filtering degenerate loops.
  2. Evaluates Milestone 0 (existing 1.22M checkpoint) on the 160-prompt independent V2 validation
     set (7 domains + 2K/4K genuine long-context) and a fast speculative acceptance probe.
  3. Trains Milestone 1 (1.22M -> ~3.0M unique tokens) with multi-scale 512 + 2048 + 4096 windows
     (genuine single-document long prefixes!), evaluates Track A Scaling Gate, and saves
     `flash_head_v2_3m.pt`.
  4. Continues to Milestone 2 (~3.0M -> ~5.0M+ unique tokens) including targeted 4K/8K long-context
     examples (if GPU VRAM supports 8K), evaluates independent validation & gate, saves
     `flash_head_v2_5m.pt`, and exports BOTH 32K and 16K vLLM-Speculators EAGLE-3 bundles
     with updated balanced Turkish-enriched vocabulary mappings!
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CODE_ROOT = Path(os.environ.get("FLASH_CODE_DIR", "/content/flash_v2/code"))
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
from flash_tr.decoding.adaptive import AdaptiveDraftConfig, adaptive_greedy_speculative_decode
from flash_tr.decoding.speculative import exact_greedy_speculative_decode, standard_greedy_decode
from flash_tr.gen_config import capture_provenance, sanitize_model_generation_config
from flash_tr.modeling.export_speculators import export_to_speculators_eagle3
from flash_tr.modeling.flash_head import FlashHead, extract_target_features_with_hooks
from flash_tr.modeling.vocab_mapping import build_frequency_ranked_mapping
from flash_tr.objectives.soft_mtp import (
    build_horizon_targets_and_mask,
    build_preshifted_ntp_labels,
    compute_mtp_objective,
)


MODEL_ID = "BILGEM-AI/Bilge-9B-base"
VLLM_VERSION = os.environ.get("FLASH_VLLM_VERSION", "0.35.0")
VENV_DIR = Path("/content/vllm_venv")

# Preserved Phase I accounting baseline
P1_UNIQUE_TOKENS = 1_222_193
P1_EXPOSED_TOKENS = 2_109_973
P1_OPT_STEPS = 720


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _ensure_vllm_venv() -> Path:
    vpy = VENV_DIR / "bin" / "python"
    if vpy.exists():
        chk = subprocess.run([str(vpy), "-c", "import vllm"], capture_output=True)
        if chk.returncode == 0:
            return vpy
    t0 = time.perf_counter()
    uv_bin = shutil.which("uv")
    if not uv_bin:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        uv_bin = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
    subprocess.run([uv_bin, "venv", str(VENV_DIR), "--python", sys.executable], check=True)
    subprocess.run([uv_bin, "pip", "install", "--python", str(vpy), f"vllm=={VLLM_VERSION}"], check=True)
    print(f"[SCALE-V2] Installed vllm=={VLLM_VERSION} venv in {time.perf_counter() - t0:.1f}s", flush=True)
    return vpy


@torch.inference_mode()
def evaluate_v2_independent_val(
    target_model: Any,
    head: FlashHead,
    val_records: List[Dict[str, Any]],
    *,
    max_seq_len: int = 4352,
) -> Dict[str, Any]:
    """Evaluate teacher-forced top-1 agreement & KL across all 7 domains + 2K/4K long-context."""
    head.eval()
    W = target_model.lm_head.weight
    K = head.config.num_draft_steps
    dom_hits: Dict[str, List[int]] = {}
    dom_tot: Dict[str, List[int]] = {}
    overall_hits = [0] * K
    overall_tot = [0] * K
    kl_sums = [0.0] * K

    for rec in val_records:
        if rec.get("loop_filtered", False) and not str(rec["domain"]).startswith("long_ctx"):
            continue
        full_ids = (rec["prompt_ids"] + rec["gen_ids"])[:max_seq_len]
        plen = min(rec["prompt_len"], len(full_ids))
        glen = len(full_ids) - plen
        if glen <= K + 1:
            continue
        lmask = [0] * plen + [1] * glen
        inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
        dids = torch.zeros_like(inp)
        lm = torch.tensor([lmask], dtype=torch.long, device="cuda:0")
        labels = build_preshifted_ntp_labels(inp, doc_ids=dids, loss_mask=lm)

        aux, z_ntp, _ = extract_target_features_with_hooks(
            target_model, inp, head.config.aux_layer_ids, no_grad=True
        )
        z_drafts = head.forward_ttt(aux, inp, target_model.model.embed_tokens, doc_ids=dids)

        # Compute teacher logits ONLY on supervised positions to keep 4K VRAM tiny!
        dom = rec["domain"]
        dom_hits.setdefault(dom, [0] * K)
        dom_tot.setdefault(dom, [0] * K)

        for d, z_k in enumerate(z_drafts):
            k = d + 1
            _, m_k = build_horizon_targets_and_mask(labels, k, dids)
            n_k = int(m_k.sum().item())
            if n_k == 0:
                continue
            z_k_sel = z_k[m_k].float()
            z_t_sel = z_ntp[:, k:][m_k].float()
            logits_s = F.linear(z_k_sel, W.float())
            logits_t = F.linear(z_t_sel, W.float())
            logp_s = F.log_softmax(logits_s, dim=-1)
            logq_t = F.log_softmax(logits_t, dim=-1)
            q_t = logq_t.exp()
            kl_sum = float((q_t * (logq_t - logp_s)).sum().item())
            hits = int((logits_s.argmax(dim=-1) == logits_t.argmax(dim=-1)).sum().item())

            overall_hits[d] += hits
            overall_tot[d] += n_k
            kl_sums[d] += kl_sum
            dom_hits[dom][d] += hits
            dom_tot[dom][d] += n_k

    acc_by_h = [round(h / max(1, t), 4) for h, t in zip(overall_hits, overall_tot)]
    kl_by_h = [round(ks / max(1, t), 4) for ks, t in zip(kl_sums, overall_tot)]
    by_dom = {
        dom: {
            "acc_by_horizon": [round(h / max(1, t), 4) for h, t in zip(dom_hits[dom], dom_tot[dom])],
            "n_tokens_k1": dom_tot[dom][0],
        }
        for dom in sorted(dom_hits.keys())
    }
    return {
        "acc_by_horizon": acc_by_h,
        "kl_by_horizon": kl_by_h,
        "total_val_tokens_k1": overall_tot[0],
        "by_domain": by_dom,
    }


def _build_single_long_item(rec: Dict[str, Any], max_len: int, pad_token_id: int) -> Optional[Dict[str, Any]]:
    """Build a single coherent long-context training sample (NO cross-doc packing!).

    Supervises the target-generated continuation PLUS up to the trailing 512 tokens of the
    coherent prefix under Soft-MTP (where frozen Bilge-9B supplies exact teacher distribution q_ntp),
    so the drafter receives strong gradient signal conditioned on genuine 1K-7K preceding context!
    """
    full = rec["prompt_ids"] + rec["gen_ids"]
    plen = rec["prompt_len"]
    glen = rec["gen_len"]
    if len(full) > max_len:
        # Keep the tail ending with full gen_ids so continuation is preserved intact
        excess = len(full) - max_len
        full = full[excess:]
        plen = max(0, plen - excess)
    if len(full) < 640 or glen < 16:
        return None
    # Supervise the trailing min(512, plen // 2) prefix tokens + all target gen tokens
    extra_sup = min(512, max(0, plen // 3))
    sup_start = max(128, plen - extra_sup)
    lmask = [0] * sup_start + [1] * (len(full) - sup_start)
    return {
        "input_ids": torch.tensor(full, dtype=torch.long),
        "loss_mask": torch.tensor(lmask, dtype=torch.long),
        "doc_ids": torch.zeros(len(full), dtype=torch.long),
        "attention_mask": torch.ones(len(full), dtype=torch.long),
    }


def _train_stage(
    stage_name: str,
    target_model: Any,
    head: FlashHead,
    fcfg: FlashHeadConfig,
    short_blocks_512: List[Dict[str, Any]],
    short_blocks_2048: List[Dict[str, Any]],
    long_items: List[Dict[str, Any]],
    *,
    num_steps: int,
    lr_start: float,
    lr_end: float,
    warmup_steps: int,
    step_offset: int,
    exposed_offset: int,
    seed: int,
    artifacts_dir: Path,
) -> Tuple[int, int, float]:
    """Run one controlled scaling stage mixing 512, 2048, and genuine long-context (2K-8K) batches."""
    head.train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr_start, weight_decay=0.01, betas=(0.9, 0.95))
    obj_cfg = SoftMTPConfig(
        objective="soft_mtp",
        mtp_weight=1.0,
        horizon_weights=[0.50, 0.30, 0.20],
        fp32_routing=True,
        ce_backend="chunked",
        ce_chunk_size=512,
        include_ntp_loss=True,
    )

    rng = random.Random(seed)
    idx_512 = list(range(len(short_blocks_512)))
    idx_2048 = list(range(len(short_blocks_2048)))
    idx_long = list(range(len(long_items)))
    rng.shuffle(idx_512)
    rng.shuffle(idx_2048)
    rng.shuffle(idx_long)
    p512 = 0
    p2048 = 0
    plong = 0

    def _next_512(k: int) -> List[Dict[str, Any]]:
        nonlocal p512
        out = []
        for _ in range(k):
            if p512 >= len(idx_512):
                rng.shuffle(idx_512)
                p512 = 0
            out.append(short_blocks_512[idx_512[p512]])
            p512 += 1
        return out

    def _next_2048(k: int) -> List[Dict[str, Any]]:
        nonlocal p2048
        out = []
        for _ in range(k):
            if p2048 >= len(idx_2048):
                rng.shuffle(idx_2048)
                p2048 = 0
            out.append(short_blocks_2048[idx_2048[p2048]])
            p2048 += 1
        return out

    def _next_long() -> Dict[str, Any]:
        nonlocal plong
        if plong >= len(idx_long):
            rng.shuffle(idx_long)
            plong = 0
        it = long_items[idx_long[plong]]
        plong += 1
        return it

    t0 = time.perf_counter()
    exposed = exposed_offset
    opt_steps = step_offset

    for local_step in range(1, num_steps + 1):
        opt_steps += 1
        if local_step <= warmup_steps:
            cur_lr = lr_start * (float(local_step) / float(max(1, warmup_steps)))
        else:
            prog = float(local_step - warmup_steps) / float(max(1, num_steps - warmup_steps))
            cur_lr = lr_end + (lr_start - lr_end) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        ts0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        # Multi-scale curriculum schedule:
        #   - 60% steps: 512 packed blocks (2 microbatches x bs=4 = 4,096 tok)
        #   - 20% steps: 2048 packed blocks (2 microbatches x bs=1 = 4,096 tok)
        #   - 20% steps: genuine single-doc long-context (2 microbatches x 1 doc of 1.5K-7.5K tok!)
        mod5 = local_step % 5
        if mod5 in (1, 2, 4) or not idx_long:
            kind = "512"
            micro_batches = [
                collate_packed_batch(_next_512(4)),
                collate_packed_batch(_next_512(4)),
            ]
        elif mod5 == 3 and idx_2048:
            kind = "2048"
            micro_batches = [
                collate_packed_batch(_next_2048(1)),
                collate_packed_batch(_next_2048(1)),
            ]
        else:
            kind = "long"
            micro_batches = [
                collate_packed_batch([_next_long()]),
                collate_packed_batch([_next_long()]),
            ]

        step_mtp = 0.0
        step_tok = 0
        n_mb = len(micro_batches)
        for batch in micro_batches:
            inp = batch["input_ids"].to("cuda:0", non_blocking=True)
            lmask = batch["loss_mask"].to("cuda:0", non_blocking=True)
            dids = batch["doc_ids"].to("cuda:0", non_blocking=True)
            amask = batch["attention_mask"].to("cuda:0", non_blocking=True)
            labels = build_preshifted_ntp_labels(inp, doc_ids=dids, loss_mask=lmask)

            try:
                aux, z_ntp, _ = extract_target_features_with_hooks(
                    target_model, inp, fcfg.aux_layer_ids, attention_mask=amask, no_grad=True
                )
                z_drafts = head.forward_ttt(aux, inp, target_model.model.embed_tokens, doc_ids=dids)
                out = compute_mtp_objective(
                    z_ntp, z_drafts, target_model.lm_head.weight, labels, doc_ids=dids, config=obj_cfg
                )
                (out.total_loss / float(n_mb)).backward()
                step_mtp += float(out.mtp_loss_mean.item()) / float(n_mb)
                step_tok += int(out.n_horizon_valid[0]) if out.n_horizon_valid else 0
                del aux, z_ntp, z_drafts, out
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                # Safe tail-crop fallback if an 8K sample spikes SDPA scratchpad
                T_safe = min(4096, inp.shape[1])
                inp_s = inp[:, -T_safe:]
                lmask_s = lmask[:, -T_safe:]
                dids_s = dids[:, -T_safe:]
                amask_s = amask[:, -T_safe:]
                labels_s = build_preshifted_ntp_labels(inp_s, doc_ids=dids_s, loss_mask=lmask_s)
                aux, z_ntp, _ = extract_target_features_with_hooks(
                    target_model, inp_s, fcfg.aux_layer_ids, attention_mask=amask_s, no_grad=True
                )
                z_drafts = head.forward_ttt(aux, inp_s, target_model.model.embed_tokens, doc_ids=dids_s)
                out = compute_mtp_objective(
                    z_ntp, z_drafts, target_model.lm_head.weight, labels_s, doc_ids=dids_s, config=obj_cfg
                )
                (out.total_loss / float(n_mb)).backward()
                step_mtp += float(out.mtp_loss_mean.item()) / float(n_mb)
                step_tok += int(out.n_horizon_valid[0]) if out.n_horizon_valid else 0
                del aux, z_ntp, z_drafts, out
            if kind == "long":
                torch.cuda.empty_cache()

        gnorm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0).item())
        optimizer.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        exposed += step_tok

        if local_step % 40 == 0 or local_step == num_steps:
            print(
                f"[SCALE-V2:{stage_name}] step {local_step:3d}/{num_steps} (tot={opt_steps}) | "
                f"kind={kind:4s} | lr={cur_lr:.2e} | mtp_ce={step_mtp:.4f} | gn={gnorm:.3f} | "
                f"dt={dt:.2f}s | exposed={exposed:,}",
                flush=True,
            )
            append_metric(artifacts_dir, {
                "phase": f"V2_Scale_{stage_name}",
                "local_step": local_step,
                "total_steps": opt_steps,
                "kind": kind,
                "mtp_ce": round(step_mtp, 5),
                "grad_norm": round(gnorm, 4),
                "step_s": round(dt, 3),
                "tokens_exposed": exposed,
            })

    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return opt_steps, exposed, time.perf_counter() - t0


def _fast_spec_gate_probe(
    model: Any,
    head: FlashHead,
    tokenizer: Any,
    lat_prompts: List[Dict[str, Any]],
    vm_32k: Any,
    W_32k: torch.Tensor,
    ar_cache: Dict[str, Any],
    tag: str,
) -> Dict[str, Any]:
    """Quick 14-prompt domain probe (2/domain) + 8K adaptive probe for Track A Scaling Gate."""
    head.eval()
    eos_id = tokenizer.eos_token_id
    dom_sub = []
    seen: Dict[str, int] = {}
    per_dom = int(os.environ.get("GATE_PER_DOMAIN", "2"))
    for p in lat_prompts:
        if p["length_bucket"] == "natural":
            d = p["domain"]
            if seen.get(d, 0) < per_dom:
                dom_sub.append(p)
                seen[d] = seen.get(d, 0) + 1
    ctx_8k = [p for p in lat_prompts if p["length_bucket"] == "ctx_8192"][:per_dom]

    by_dom: Dict[str, Dict[str, float]] = {}
    tot_ar_s = 0.0
    tot_sp_s = 0.0
    tot_acc = 0.0
    for p in dom_sub:
        bid = p["bench_id"]
        if bid not in ar_cache:
            pids = tokenizer.encode(p["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda:0")
            ref_ids, st = standard_greedy_decode(model, pids, max_new_tokens=160, eos_token_ids=(eos_id,))
            ar_cache[bid] = {"pids": pids, "ar_s": st["total_time_s"], "gen_len": len(ref_ids)}
        c = ar_cache[bid]
        res = exact_greedy_speculative_decode(
            model, head, c["pids"], max_new_tokens=160, num_draft_steps=3,
            eos_token_ids=(eos_id,), vocab_mapping=vm_32k, draft_lm_head_weight=W_32k,
        )
        tot_ar_s += c["ar_s"]
        tot_sp_s += res.total_time_s
        tot_acc += res.mean_accepted
        d = p["domain"]
        ds = by_dom.setdefault(d, {"ar_s": 0.0, "sp_s": 0.0, "acc_sum": 0.0, "n": 0})
        ds["ar_s"] += c["ar_s"]
        ds["sp_s"] += res.total_time_s
        ds["acc_sum"] += res.mean_accepted
        ds["n"] += 1

    dom_summary = {
        d: {
            "speedup": round(v["ar_s"] / max(1e-9, v["sp_s"]), 4),
            "mean_accepted": round(v["acc_sum"] / max(1, v["n"]), 4),
        }
        for d, v in sorted(by_dom.items())
    }

    ctx8_rows = []
    for p in ctx_8k:
        bid = p["bench_id"]
        if bid not in ar_cache:
            pids = tokenizer.encode(p["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda:0")
            ref_ids, st = standard_greedy_decode(model, pids, max_new_tokens=128, eos_token_ids=(eos_id,))
            ar_cache[bid] = {"pids": pids, "ar_s": st["total_time_s"], "gen_len": len(ref_ids)}
        c = ar_cache[bid]
        r_k3 = exact_greedy_speculative_decode(
            model, head, c["pids"], max_new_tokens=128, num_draft_steps=3,
            eos_token_ids=(eos_id,), vocab_mapping=vm_32k, draft_lm_head_weight=W_32k,
        )
        r_ad = adaptive_greedy_speculative_decode(
            model, head, c["pids"], max_new_tokens=128, policy_config=AdaptiveDraftConfig(max_k=4),
            eos_token_ids=(eos_id,), vocab_mapping=vm_32k, draft_lm_head_weight=W_32k,
        )
        ctx8_rows.append({
            "bench_id": bid,
            "k3_speedup": round(c["ar_s"] / max(1e-9, r_k3.total_time_s), 4),
            "k3_acc": round(r_k3.mean_accepted, 4),
            "adaptive_speedup": round(c["ar_s"] / max(1e-9, r_ad.total_time_s), 4),
            "adaptive_acc": round(r_ad.mean_accepted, 4),
            "adaptive_ar_fallbacks": r_ad.ar_fallback_steps,
        })

    out = {
        "tag": tag,
        "overall_14p_speedup": round(tot_ar_s / max(1e-9, tot_sp_s), 4),
        "overall_14p_mean_accepted": round(tot_acc / max(1, len(dom_sub)), 4),
        "by_domain": dom_summary,
        "ctx_8192": ctx8_rows,
    }
    print(f"[GATE:{tag}] overall={out['overall_14p_speedup']:.3f}x acc={out['overall_14p_mean_accepted']:.3f} | by_dom={json.dumps(dom_summary)}", flush=True)
    return out


def main() -> None:
    artifacts_dir = Path(os.environ.get("FLASH_ARTIFACTS_DIR", "/content/flash_v2/artifacts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_in_path = Path(os.environ.get("FLASH_CKPT_PATH", "/content/flash_v2/inputs/flash_head_scaled_k3.pt"))
    p1_counts_path = Path(os.environ.get("FLASH_COUNTS_PATH", "/content/flash_v2/inputs/scaled_token_counts.json"))
    v2_data_dir = CODE_ROOT / "artifacts" / "datasets_v2"
    gen_dir = Path("/content/v2_target_gens")
    gen_dir.mkdir(parents=True, exist_ok=True)

    cuda_info = verify_remote_cuda(expected_gpu=os.environ.get("COLAB_EXPECTED_GPU", "A100"))
    vram_total_gb = float(cuda_info.get("total_vram_gb", 40.0))
    max_long_train_len = 7680 if vram_total_gb >= 65.0 else 6144
    print(f"[SCALE-V2] CUDA: {json.dumps(cuda_info)} | max_long_train_len={max_long_train_len}", flush=True)

    # ---- Stage 1: Fast Batched Target Generation via vLLM ----
    vpy = _ensure_vllm_venv()
    gen_env = os.environ.copy()
    gen_env["VLLM_MODEL_ID"] = MODEL_ID
    gen_env["V2_DATA_DIR"] = str(v2_data_dir)
    gen_env["V2_GEN_OUT_DIR"] = str(gen_dir)
    gen_env["V2_GEN_N_SHORT"] = os.environ.get("V2_GEN_N_SHORT", "16000")
    gen_env["V2_GEN_N_LONG"] = os.environ.get("V2_GEN_N_LONG", "1180")
    gen_env["V2_SHORT_MAX_TOK"] = os.environ.get("V2_SHORT_MAX_TOK", "256")
    gen_env["V2_LONG_MAX_TOK"] = os.environ.get("V2_LONG_MAX_TOK", "256")
    if not (gen_dir / "v2_gen_summary.json").exists():
        print("[SCALE-V2] Running fast batched vLLM target generation...", flush=True)
        subprocess.run([str(vpy), str(CODE_ROOT / "scripts" / "vllm_target_gen.py")], env=gen_env, check=True)
    gen_summary = json.loads((gen_dir / "v2_gen_summary.json").read_text(encoding="utf-8"))
    shutil.copy2(gen_dir / "v2_gen_summary.json", artifacts_dir / "v2_gen_summary.json")

    # ---- Stage 2: Load Frozen Bilge-9B + Existing Phase I Scaled Drafter Checkpoint ----
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    sanitize_model_generation_config(model)
    prov = capture_provenance(model, tokenizer, MODEL_ID)

    ckpt0 = torch.load(ckpt_in_path, map_location="cpu", weights_only=False)
    fcfg = FlashHeadConfig.from_dict(ckpt0["config"])
    head = FlashHead(fcfg).to(device="cuda:0", dtype=torch.bfloat16)
    head.load_state_dict(ckpt0["head_state_dict"])
    print(
        f"[SCALE-V2] Loaded Phase I drafter checkpoint (step={ckpt0.get('step')}, "
        f"params={sum(p.numel() for p in head.parameters()):,}) — continuing training!",
        flush=True,
    )

    # Load generated datasets (clean non-looping prefixes retained via loop-onset trimming)
    val_recs = _load_jsonl(gen_dir / "v2_val_target_gens.jsonl")
    short_recs = [r for r in _load_jsonl(gen_dir / "v2_short_target_gens.jsonl") if not r["loop_filtered"] and r["gen_len"] >= 28]
    long_recs = [r for r in _load_jsonl(gen_dir / "v2_long_target_gens.jsonl") if not r["loop_filtered"] and r["gen_len"] >= 28]
    lat_prompts = _load_jsonl(v2_data_dir / "latency_suite_v2.jsonl")

    # Load strictly disjoint V2 online Soft-MTP distillation docs (rich Turkish + genuine 2K-4K docs!)
    distill_path = v2_data_dir / "v2_online_distill_docs.jsonl"
    distill_short_docs: List[TokenizedDocument] = []
    distill_long_items: List[Dict[str, Any]] = []
    distill_tok_counter = Counter()
    if distill_path.exists():
        for row in _load_jsonl(distill_path):
            ids = tokenizer.encode(row["text"], add_special_tokens=False)
            if len(ids) < 64:
                continue
            distill_tok_counter.update(ids)
            if row.get("is_long", False) and len(ids) >= 1200:
                ids_c = ids[:max_long_train_len]
                # Supervise last 1024 tokens conditioned on genuine 1K-5K preceding context!
                sup_start = max(256, len(ids_c) - 1024)
                lmask = [0] * sup_start + [1] * (len(ids_c) - sup_start)
                distill_long_items.append({
                    "input_ids": torch.tensor(ids_c, dtype=torch.long),
                    "loss_mask": torch.tensor(lmask, dtype=torch.long),
                    "doc_ids": torch.zeros(len(ids_c), dtype=torch.long),
                    "attention_mask": torch.ones(len(ids_c), dtype=torch.long),
                    "sup_tokens": len(ids_c) - sup_start,
                    "unique_tokens": len(ids_c),
                })
            else:
                distill_short_docs.append(
                    TokenizedDocument(
                        input_ids=ids,
                        loss_mask=[1] * len(ids),
                        domain=row["domain"],
                        doc_id=str(row["doc_id"]),
                        training_mode="v2_online_soft_mtp_distill",
                    )
                )

    # Merge token frequency counts (Phase I + V2 balanced target-gen + V2 Turkish-enriched distill!)
    p1_counts = json.loads(p1_counts_path.read_text(encoding="utf-8"))
    v2_counts = json.loads((gen_dir / "v2_gen_token_counts.json").read_text(encoding="utf-8"))
    merged_counter = Counter({int(k): int(v) for k, v in p1_counts.items()})
    for k, v in v2_counts.items():
        merged_counter[int(k)] += int(v)
    for k, v in distill_tok_counter.items():
        merged_counter[int(k)] += int(v)
    (artifacts_dir / "v2_merged_token_counts.json").write_text(
        json.dumps({str(k): int(v) for k, v in merged_counter.items()}), encoding="utf-8"
    )

    vm_32k = build_frequency_ranked_mapping(merged_counter, fcfg.vocab_size, 32000, always_include=(0, 1, 2))
    W_32k = vm_32k.slice_lm_head(model.lm_head.weight)

    # Partition fresh unique tokens cleanly into Milestone 1 (~3.0M unique) and Milestone 2 (~5.0M+ unique)
    rng_split = random.Random(2026)
    rng_split.shuffle(short_recs)
    rng_split.shuffle(long_recs)
    rng_split.shuffle(distill_short_docs)
    rng_split.shuffle(distill_long_items)

    def _recs_to_docs(recs: List[Dict[str, Any]]) -> List[TokenizedDocument]:
        return [
            TokenizedDocument(
                input_ids=r["prompt_ids"] + r["gen_ids"],
                loss_mask=[0] * r["prompt_len"] + [1] * r["gen_len"],
                domain=r["domain"],
                doc_id=str(r["prompt_id"]),
                training_mode="v2_target_continuation",
            )
            for r in recs
        ]

    # Split 50% of short target gens + 50% of distill docs into M1 (~1.8M new -> ~3.0M cum),
    # and remaining 50% into M2 (~2.0M+ new -> ~5.0M+ cum)!
    half_s = len(short_recs) // 2
    half_d = len(distill_short_docs) // 2
    half_l = len(long_recs) // 2
    half_dl = len(distill_long_items) // 2

    slice1_short, slice2_short = short_recs[:half_s], short_recs[half_s:]
    slice1_dist, slice2_dist = distill_short_docs[:half_d], distill_short_docs[half_d:]
    slice1_long, slice2_long = long_recs[:half_l], long_recs[half_l:]
    slice1_dlong, slice2_dlong = distill_long_items[:half_dl], distill_long_items[half_dl:]

    m1_new_gen_tok = sum(r["gen_len"] for r in slice1_short) + sum(r["gen_len"] for r in slice1_long)
    m1_new_dist_tok = sum(len(d.input_ids) for d in slice1_dist) + sum(x["unique_tokens"] for x in slice1_dlong)
    m2_new_gen_tok = sum(r["gen_len"] for r in slice2_short) + sum(r["gen_len"] for r in slice2_long)
    m2_new_dist_tok = sum(len(d.input_ids) for d in slice2_dist) + sum(x["unique_tokens"] for x in slice2_dlong)

    m1_cum_unique = P1_UNIQUE_TOKENS + m1_new_gen_tok + m1_new_dist_tok
    m2_cum_unique = m1_cum_unique + m2_new_gen_tok + m2_new_dist_tok
    print(
        f"[SCALE-V2] Unique token budget: P1={P1_UNIQUE_TOKENS:,} | "
        f"M1 (+{m1_new_gen_tok:,} gen + {m1_new_dist_tok:,} distill) -> {m1_cum_unique:,} | "
        f"M2 (+{m2_new_gen_tok:,} gen + {m2_new_dist_tok:,} distill) -> {m2_cum_unique:,}",
        flush=True,
    )

    # Build Milestone 1 blocks (512 + 2048 + genuine single-doc long up to 4096)
    m1_docs = _recs_to_docs(slice1_short) + slice1_dist
    rng_split.shuffle(m1_docs)
    m1_blocks_512 = pack_documents(m1_docs, max_seq_len=512, pad_token_id=tokenizer.pad_token_id)
    m1_blocks_2048 = pack_documents(m1_docs, max_seq_len=2048, pad_token_id=tokenizer.pad_token_id)
    m1_long_items = [
        x for x in (_build_single_long_item(r, min(4096, max_long_train_len), tokenizer.pad_token_id) for r in slice1_long)
        if x is not None
    ] + [
        {k: v for k, v in x.items() if k in ("input_ids", "loss_mask", "doc_ids", "attention_mask")}
        for x in slice1_dlong
    ]

    # Build Milestone 2 pool (Slice 2 + 25% replay of Slice 1 + full genuine long up to max_long_train_len!)
    m2_docs = _recs_to_docs(slice2_short + slice1_short[: len(slice1_short) // 4]) + slice2_dist + slice1_dist[: len(slice1_dist) // 4]
    rng_split.shuffle(m2_docs)
    m2_blocks_512 = pack_documents(m2_docs, max_seq_len=512, pad_token_id=tokenizer.pad_token_id)
    m2_blocks_2048 = pack_documents(m2_docs, max_seq_len=2048, pad_token_id=tokenizer.pad_token_id)
    m2_long_items = [
        x for x in (_build_single_long_item(r, max_long_train_len, tokenizer.pad_token_id) for r in (slice2_long + slice1_long))
        if x is not None
    ] + [
        {k: v for k, v in x.items() if k in ("input_ids", "loss_mask", "doc_ids", "attention_mask")}
        for x in (slice2_dlong + slice1_dlong)
    ]

    ar_cache: Dict[str, Any] = {}
    milestones: List[Dict[str, Any]] = []

    # ---- Milestone 0: Evaluate preserved Phase I 1.22M checkpoint on V2 Independent Val ----
    print("\n========== [MILESTONE 0] Evaluating 1.22M Phase I Baseline on V2 Independent Val ==========", flush=True)
    val_m0 = evaluate_v2_independent_val(model, head, val_recs)
    gate_m0 = _fast_spec_gate_probe(model, head, tokenizer, lat_prompts, vm_32k, W_32k, ar_cache, "M0_1.22M")
    milestones.append({
        "milestone": "M0_1.22M_Phase1",
        "unique_tokens": P1_UNIQUE_TOKENS,
        "exposed_tokens": P1_EXPOSED_TOKENS,
        "optimizer_steps": P1_OPT_STEPS,
        "val_independent": val_m0,
        "spec_gate": gate_m0,
    })
    print(f"[M0] val_acc={val_m0['acc_by_horizon']} kl={val_m0['kl_by_horizon']}", flush=True)

    # ---- Milestone 1: Train 1.22M -> 3.0M unique tokens ----
    m1_steps = int(os.environ.get("V2_M1_STEPS", "650"))
    print(f"\n========== [MILESTONE 1] Training to ~3.0M unique tokens ({m1_steps} steps) ==========", flush=True)
    cur_steps, cur_exposed, m1_elapsed = _train_stage(
        "M1_3M",
        model, head, fcfg, m1_blocks_512, m1_blocks_2048, m1_long_items,
        num_steps=m1_steps, lr_start=1.5e-4, lr_end=3.0e-5, warmup_steps=30,
        step_offset=P1_OPT_STEPS, exposed_offset=P1_EXPOSED_TOKENS,
        seed=20261, artifacts_dir=artifacts_dir,
    )
    val_m1 = evaluate_v2_independent_val(model, head, val_recs)
    gate_m1 = _fast_spec_gate_probe(model, head, tokenizer, lat_prompts, vm_32k, W_32k, ar_cache, "M1_3.0M")
    ms1 = {
        "milestone": "M1_3.0M_Unique",
        "unique_tokens": m1_cum_unique,
        "exposed_tokens": cur_exposed,
        "optimizer_steps": cur_steps,
        "stage_elapsed_s": round(m1_elapsed, 1),
        "val_independent": val_m1,
        "spec_gate": gate_m1,
    }
    milestones.append(ms1)
    print(f"[M1] val_acc={val_m1['acc_by_horizon']} kl={val_m1['kl_by_horizon']}", flush=True)

    m1_payload = {
        "branch": "FLASH-V2-SOFT-M1-3M",
        "config": fcfg.to_dict(),
        "step": cur_steps,
        "unique_tokens": m1_cum_unique,
        "exposed_tokens": cur_exposed,
        "head_state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "milestone": ms1,
    }
    torch.save(m1_payload, artifacts_dir / "flash_head_v2_3m.pt")

    # ---- Track A Scaling Gate Decision before Milestone 2 ----
    acc_gain = val_m1["acc_by_horizon"][0] - val_m0["acc_by_horizon"][0]
    sp_gain = gate_m1["overall_14p_speedup"] - gate_m0["overall_14p_speedup"]
    tr_gain = (
        val_m1["by_domain"].get("turkish_prose", {}).get("acc_by_horizon", [0])[0]
        - val_m0["by_domain"].get("turkish_prose", {}).get("acc_by_horizon", [0])[0]
    )
    gate_pass = (acc_gain > 0.005) or (sp_gain > 0.01) or (tr_gain > 0.01)
    print(
        f"[TRACK-A GATE @ 3M] acc_k1_delta={acc_gain:+.4f}, speedup_delta={sp_gain:+.4f}, "
        f"tr_prose_delta={tr_gain:+.4f} -> CONTINUE_TO_5M={gate_pass}",
        flush=True,
    )

    best_head_sd = m1_payload["head_state_dict"]
    best_label = "M1_3.0M"
    best_acc_k1 = val_m1["acc_by_horizon"][0]

    # ---- Milestone 2: Train 3.0M -> 5.0M+ unique tokens (if gate passes!) ----
    if gate_pass and len(slice2_short) > 100:
        m2_steps = int(os.environ.get("V2_M2_STEPS", "750"))
        print(f"\n========== [MILESTONE 2] Training to ~5.0M+ unique tokens ({m2_steps} steps) ==========", flush=True)
        cur_steps, cur_exposed, m2_elapsed = _train_stage(
            "M2_5M",
            model, head, fcfg, m2_blocks_512, m2_blocks_2048, m2_long_items,
            num_steps=m2_steps, lr_start=1.0e-4, lr_end=1.0e-5, warmup_steps=30,
            step_offset=cur_steps, exposed_offset=cur_exposed,
            seed=20262, artifacts_dir=artifacts_dir,
        )
        val_m2 = evaluate_v2_independent_val(model, head, val_recs)
        gate_m2 = _fast_spec_gate_probe(model, head, tokenizer, lat_prompts, vm_32k, W_32k, ar_cache, "M2_5.0M")
        ms2 = {
            "milestone": "M2_5.0M_Unique",
            "unique_tokens": m2_cum_unique,
            "exposed_tokens": cur_exposed,
            "optimizer_steps": cur_steps,
            "stage_elapsed_s": round(m2_elapsed, 1),
            "val_independent": val_m2,
            "spec_gate": gate_m2,
        }
        milestones.append(ms2)
        print(f"[M2] val_acc={val_m2['acc_by_horizon']} kl={val_m2['kl_by_horizon']}", flush=True)

        m2_payload = {
            "branch": "FLASH-V2-SOFT-M2-5M",
            "config": fcfg.to_dict(),
            "step": cur_steps,
            "unique_tokens": m2_cum_unique,
            "exposed_tokens": cur_exposed,
            "head_state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            "milestone": ms2,
        }
        torch.save(m2_payload, artifacts_dir / "flash_head_v2_5m.pt")
        if val_m2["acc_by_horizon"][0] >= best_acc_k1:
            best_head_sd = m2_payload["head_state_dict"]
            best_label = "M2_5.0M"
            best_acc_k1 = val_m2["acc_by_horizon"][0]

    # Load best checkpoint into head and export BOTH 32K and 16K Speculators EAGLE-3 packages!
    head.load_state_dict(best_head_sd)
    head.eval()

    # Measure heldout coverage of updated 32K and 16K mappings on locked heldout_val.jsonl
    val_docs = _load_jsonl(CODE_ROOT / "artifacts" / "datasets" / "heldout_val.jsonl")
    val_toks_by_dom: Dict[str, List[List[int]]] = {}
    all_val_toks: List[List[int]] = []
    for d in val_docs:
        ids = tokenizer.encode(d["text"], add_special_tokens=False)
        val_toks_by_dom.setdefault(d["domain"], []).append(ids)
        all_val_toks.append(ids)

    exports_root = Path("/content/v2_final_exports")
    exports_root.mkdir(parents=True, exist_ok=True)
    export_manifests = {}
    for vs in (32000, 16000):
        vm = build_frequency_ranked_mapping(merged_counter, fcfg.vocab_size, vs, always_include=(0, 1, 2))
        cov_all = round(vm.measure_coverage(all_val_toks)["coverage"], 4)
        cov_dom = {d: round(vm.measure_coverage(seqs)["coverage"], 4) for d, seqs in sorted(val_toks_by_dom.items())}
        torch.save(
            {"t2d": vm.t2d.cpu(), "d2t": vm.d2t.cpu(), "draft_vocab_size": vs, "heldout_coverage": cov_all, "coverage_by_domain": cov_dom},
            artifacts_dir / f"vocab_mapping_v2_final_{vs}.pt",
        )
        exp_dir = exports_root / f"speculators_eagle3_v2_final_v{vs}"
        man = export_to_speculators_eagle3(
            head,
            exp_dir,
            verifier_name_or_path=MODEL_ID,
            verifier_embed_weight=None,
            verifier_lm_head_weight=model.lm_head.weight,
            vocab_mapping=vm,
            speculative_tokens=3,
            save_dtype=torch.bfloat16,
            bilge_meta_dir=CODE_ROOT,
            include_verifier_weights=True,
        )
        tar_path = artifacts_dir / f"speculators_eagle3_v2_final_v{vs}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(exp_dir, arcname=exp_dir.name)
        man["tar_gz"] = tar_path.name
        man["tar_gz_mb"] = round(tar_path.stat().st_size / (1024**2), 2)
        man["heldout_coverage"] = cov_all
        man["heldout_coverage_by_domain"] = cov_dom
        export_manifests[str(vs)] = man
        print(f"[SCALE-V2] Exported {best_label} v{vs}: cov={cov_all} (TR={cov_dom.get('turkish')}) tar={man['tar_gz_mb']} MB", flush=True)

    summary = {
        "phase": "V2_TrackA_Controlled_Scaling",
        "cuda": cuda_info,
        "provenance": prov,
        "peak_vram": vram_snapshot(),
        "generation_summary": gen_summary,
        "best_checkpoint": best_label,
        "gate_at_3m_passed": gate_pass,
        "milestones": milestones,
        "exports": export_manifests,
    }
    (artifacts_dir / "v2_scale_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    append_metric(artifacts_dir, {"phase": "V2_Scale", "event": "completed"})
    print("[SCALE-V2] Controlled drafter scaling completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
