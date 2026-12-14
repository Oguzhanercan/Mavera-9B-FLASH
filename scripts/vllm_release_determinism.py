"""Phase A Worker: Numerical Determinism & VLLM_BATCH_INVARIANT Audit.

Runs a single isolated vLLM engine configuration inside `/content/vllm_venv/bin/python`
so environment variables (`VLLM_BATCH_INVARIANT`, `CUBLAS_WORKSPACE_CONFIG`,
`VLLM_ATTENTION_BACKEND`) are read cleanly prior to importing vLLM / CUDA kernels.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _select_prompts(all_prompts: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    if limit >= len(all_prompts):
        return all_prompts
    # Stratified deterministic selection across all 7 domains (balanced + covers early divergent prompts)
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for idx, p in enumerate(all_prompts):
        p2 = dict(p)
        p2["_orig_idx"] = idx
        by_dom.setdefault(p["domain"], []).append(p2)
    out: List[Dict[str, Any]] = []
    doms = sorted(by_dom.keys())
    round_i = 0
    while len(out) < limit:
        added = False
        for d in doms:
            if round_i < len(by_dom[d]) and len(out) < limit:
                out.append(by_dom[d][round_i])
                added = True
        if not added:
            break
        round_i += 1
    return out


def _extract_spec_metrics(llm: Any) -> Dict[str, float]:
    out: Dict[str, float] = {}
    try:
        for m in llm.get_metrics():
            name = getattr(m, "name", "")
            if "spec_decode" in name and hasattr(m, "value"):
                out[name] = float(m.value)
    except Exception:
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model-id", default="BILGEM-AI/Bilge-9B-base")
    ap.add_argument("--spec-model", default="")
    ap.add_argument("--num-spec-tokens", type=int, default=3)
    ap.add_argument("--prompts-jsonl", required=True)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--mode", choices=["sequential", "batched"], default="sequential")
    ap.add_argument("--torch-deterministic", action="store_true")
    ap.add_argument("--check-repeatability", type=int, default=0,
                    help="If >0, re-run the first N prompts a second time to verify run-to-run determinism.")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result: Dict[str, Any] = {
        "tag": args.tag,
        "model_id": args.model_id,
        "spec_model": args.spec_model or None,
        "num_spec_tokens": args.num_spec_tokens if args.spec_model else 0,
        "mode": args.mode,
        "limit": args.limit,
        "max_tokens": args.max_tokens,
        "env": {
            "VLLM_BATCH_INVARIANT": os.environ.get("VLLM_BATCH_INVARIANT", ""),
            "VLLM_ATTENTION_BACKEND": os.environ.get("VLLM_ATTENTION_BACKEND", ""),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
            "torch_deterministic": args.torch_deterministic,
        },
        "status": "starting",
        "error": None,
        "traceback": None,
    }

    try:
        import torch
        import vllm
        from vllm import LLM, SamplingParams

        if args.torch_deterministic:
            torch.set_float32_matmul_precision("highest")
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception as e:
                result["torch_det_warn"] = str(e)

        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        result["hardware"] = {
            "gpu_name": gpu_name,
            "compute_capability": f"{cap[0]}.{cap[1]}",
            "vllm_version": vllm.__version__,
            "torch_version": torch.__version__,
        }

        all_prompts = _load_jsonl(Path(args.prompts_jsonl))
        prompts = _select_prompts(all_prompts, args.limit)

        t_init0 = time.perf_counter()
        llm_kwargs: Dict[str, Any] = dict(
            model=args.model_id,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            enforce_eager=False,
            disable_log_stats=False,
            seed=2026,
        )
        if args.spec_model:
            llm_kwargs["speculative_config"] = {
                "method": "eagle3",
                "model": args.spec_model,
                "num_speculative_tokens": args.num_spec_tokens,
            }

        print(f"[DET:{args.tag}] Initializing vLLM (VLLM_BATCH_INVARIANT={os.environ.get('VLLM_BATCH_INVARIANT','')}, "
              f"backend={os.environ.get('VLLM_ATTENTION_BACKEND','default')}, spec={bool(args.spec_model)})...", flush=True)
        llm = LLM(**llm_kwargs)
        init_s = time.perf_counter() - t_init0

        # Warmup
        wsp = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=16, ignore_eos=False)
        _ = llm.generate([prompts[0]["prompt"]], wsp, use_tqdm=False)

        sp = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=args.max_tokens, ignore_eos=False)
        mb_all = _extract_spec_metrics(llm)
        records: List[Dict[str, Any]] = []
        t0_all = time.perf_counter()

        if args.mode == "sequential":
            for p in prompts:
                mb = _extract_spec_metrics(llm)
                t0 = time.perf_counter()
                res = llm.generate([p["prompt"]], sp, use_tqdm=False)[0]
                dt = time.perf_counter() - t0
                ma = _extract_spec_metrics(llm)
                gids = list(res.outputs[0].token_ids)
                d_dr = ma.get("vllm:spec_decode_num_drafts", 0.0) - mb.get("vllm:spec_decode_num_drafts", 0.0)
                d_ac = ma.get("vllm:spec_decode_num_accepted_tokens", 0.0) - mb.get("vllm:spec_decode_num_accepted_tokens", 0.0)
                records.append({
                    "audit_id": p["audit_id"],
                    "domain": p["domain"],
                    "prompt_tokens": len(res.prompt_token_ids),
                    "gen_tokens": len(gids),
                    "token_ids": gids,
                    "text": res.outputs[0].text,
                    "e2e_s": round(dt, 4),
                    "spec_drafts": int(round(d_dr)),
                    "spec_accepted": int(round(d_ac)),
                })
        else:
            texts_in = [p["prompt"] for p in prompts]
            outs = llm.generate(texts_in, sp, use_tqdm=False)
            dt_batch = time.perf_counter() - t0_all
            for p, res in zip(prompts, outs):
                gids = list(res.outputs[0].token_ids)
                records.append({
                    "audit_id": p["audit_id"],
                    "domain": p["domain"],
                    "prompt_tokens": len(res.prompt_token_ids),
                    "gen_tokens": len(gids),
                    "token_ids": gids,
                    "text": res.outputs[0].text,
                    "e2e_s": round(dt_batch / max(1, len(prompts)), 4),
                })

        total_s = time.perf_counter() - t0_all
        ma_all = _extract_spec_metrics(llm)
        tot_dr = ma_all.get("vllm:spec_decode_num_drafts", 0.0) - mb_all.get("vllm:spec_decode_num_drafts", 0.0)
        tot_ac = ma_all.get("vllm:spec_decode_num_accepted_tokens", 0.0) - mb_all.get("vllm:spec_decode_num_accepted_tokens", 0.0)
        tot_gen = sum(r["gen_tokens"] for r in records)

        # Optional run-to-run repeatability check (same mode twice)
        repeat_exact = None
        if args.check_repeatability > 0:
            n_rep = min(args.check_repeatability, len(prompts))
            matches = 0
            for idx in range(n_rep):
                res2 = llm.generate([prompts[idx]["prompt"]], sp, use_tqdm=False)[0]
                if list(res2.outputs[0].token_ids) == records[idx]["token_ids"]:
                    matches += 1
            repeat_exact = {"n_checked": n_rep, "exact_matches": matches, "rate": round(matches / n_rep, 4)}

        result.update({
            "status": "ok",
            "init_s": round(init_s, 2),
            "total_gen_s": round(total_s, 4),
            "total_gen_tokens": tot_gen,
            "throughput_tok_s": round(tot_gen / max(1e-9, total_s), 2),
            "spec_active": bool(tot_ac > 0),
            "spec_total_drafts": int(round(tot_dr)),
            "spec_total_accepted_tokens": int(round(tot_ac)),
            "spec_mean_accepted_per_draft": round(tot_ac / max(1.0, tot_dr), 4) if tot_dr > 0 else 0.0,
            "repeatability": repeat_exact,
            "records": records,
        })

        print(f"[DET:{args.tag}] OK | n={len(records)} | tok/s={result['throughput_tok_s']:.1f} | "
              f"spec_active={result['spec_active']} | accepted={result['spec_total_accepted_tokens']} | "
              f"mean_acc={result['spec_mean_accepted_per_draft']:.3f}", flush=True)

        # Persist result BEFORE engine teardown so shutdown latency never drops output!
        tmp_p = out_path.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_p.replace(out_path)

        try:
            if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
                llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        return

    except Exception as e:
        result["status"] = "failed"
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()[-3000:]
        print(f"[DET:{args.tag}] FAILED: {result['error']}", flush=True)

    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
