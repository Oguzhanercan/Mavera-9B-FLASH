"""Expanded Independent vLLM Production Latency Benchmark for FLASH-TR V2 Scaled Drafter.

Runs inside `/content/vllm_venv/bin/python` comparing Ordinary vLLM AR vs native EAGLE-3
(32K K=2/3/4 and 16K K=3) on the EXACT same engine, precision (BF16), hardware, and attention
implementation across:
  - 42 diverse independent domain prompts (7 domains x 6 prompts, max_tokens=192)
  - 12 controlled context-length prompts (128, 2048, 4096, 8192 x 3 prompts, max_tokens=128)
  - Output-length sweep (128, 512, 1024 across 7 domains)
  - Concurrency sweep (c=1 sequential vs c=4 and c=8 batched)
Reports paired prompt-level bootstrap 95% CIs, TTFT, TPOT, E2E, decode tok/s,
accepted auxiliary tokens, committed tokens per target forward, and loop-rate check.
"""

from __future__ import annotations

import gc
import json
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import transformers
import vllm
from vllm import LLM, SamplingParams


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def detect_repetitive_loop(token_ids: List[int], ngram: int = 8, min_repeats: int = 4) -> bool:
    if len(token_ids) < ngram * min_repeats:
        return False
    seen: Dict[tuple, int] = {}
    for i in range(0, len(token_ids) - ngram + 1):
        g = tuple(token_ids[i : i + ngram])
        c = seen.get(g, 0) + 1
        if c >= min_repeats:
            return True
        seen[g] = c
    return False


def _paired_bootstrap_speedup(ar_times: List[float], sp_times: List[float], n_boot: int = 2000, seed: int = 2026) -> Dict[str, float]:
    n = len(ar_times)
    rng = random.Random(seed)
    agg_s, mean_s = [], []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        agg_s.append(sum(ar_times[i] for i in idxs) / max(1e-9, sum(sp_times[i] for i in idxs)))
        mean_s.append(sum(ar_times[i] / max(1e-9, sp_times[i]) for i in idxs) / n)
    agg_s.sort()
    mean_s.sort()
    lo, hi = int(0.025 * n_boot), min(n_boot - 1, int(0.975 * n_boot))
    return {
        "agg_speedup": round(sum(ar_times) / max(1e-9, sum(sp_times)), 4),
        "agg_ci95_lo": round(agg_s[lo], 4),
        "agg_ci95_hi": round(agg_s[hi], 4),
        "mean_prompt_speedup": round(sum(a / max(1e-9, s) for a, s in zip(ar_times, sp_times)) / n, 4),
        "mean_prompt_ci95_lo": round(mean_s[lo], 4),
        "mean_prompt_ci95_hi": round(mean_s[hi], 4),
    }


def _extract_spec_metrics(llm: LLM) -> Dict[str, float]:
    out: Dict[str, float] = {}
    try:
        for m in llm.get_metrics():
            name = getattr(m, "name", "")
            if "spec_decode" in name and hasattr(m, "value"):
                out[name] = float(m.value)
    except Exception:
        pass
    return out


def _cleanup_llm(llm: LLM) -> None:
    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2.0)


def _eval_vllm_config(
    model_id: str,
    dom_prompts: List[Dict[str, Any]],
    ctx_prompts: List[Dict[str, Any]],
    outlen_prompts: List[Dict[str, Any]],
    *,
    speculative_config: Optional[Dict[str, Any]],
    tag: str,
    run_outlen_and_conc: bool = True,
) -> Dict[str, Any]:
    print(f"\n========== [VLLM-V2-EVAL] Launching {tag} ==========", flush=True)
    t_init0 = time.perf_counter()
    kwargs: Dict[str, Any] = dict(
        model=model_id,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=9216,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
        disable_log_stats=False,
        seed=2026,
    )
    if speculative_config is not None:
        kwargs["speculative_config"] = speculative_config
    llm = LLM(**kwargs)
    init_s = time.perf_counter() - t_init0

    # Warmup
    wsp = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=24, ignore_eos=False)
    _ = llm.generate([dom_prompts[0]["prompt"]], wsp, use_tqdm=False)
    _ = llm.generate([dom_prompts[1]["prompt"]], wsp, use_tqdm=False)

    def _run_seq(prompts: List[Dict[str, Any]], max_tok: int) -> List[Dict[str, Any]]:
        sp = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=max_tok, ignore_eos=False)
        sp1 = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=1, ignore_eos=False)
        rows = []
        for p in prompts:
            # Measure TTFT cleanly on ctx prompts via 1-token pass (for natural prompts we use e2e/tpot)
            ttft_ms = None
            if p["length_bucket"].startswith("ctx_"):
                t_f0 = time.perf_counter()
                _ = llm.generate([p["prompt"]], sp1, use_tqdm=False)
                ttft_ms = round((time.perf_counter() - t_f0) * 1000.0, 2)

            mb = _extract_spec_metrics(llm)
            t0 = time.perf_counter()
            res = llm.generate([p["prompt"]], sp, use_tqdm=False)[0]
            dt = time.perf_counter() - t0
            ma = _extract_spec_metrics(llm)

            gids = list(res.outputs[0].token_ids)
            d_dr = ma.get("vllm:spec_decode_num_drafts", 0.0) - mb.get("vllm:spec_decode_num_drafts", 0.0)
            d_ac = ma.get("vllm:spec_decode_num_accepted_tokens", 0.0) - mb.get("vllm:spec_decode_num_accepted_tokens", 0.0)
            rows.append({
                "bench_id": p["bench_id"],
                "domain": p["domain"],
                "length_bucket": p["length_bucket"],
                "prompt_tokens": len(res.prompt_token_ids),
                "gen_tokens": len(gids),
                "ttft_ms": ttft_ms,
                "e2e_s": round(dt, 4),
                "tok_per_s": round(len(gids) / max(1e-9, dt), 2),
                "tpot_ms": round(1000.0 * dt / max(1, len(gids)), 3),
                "spec_drafts": int(round(d_dr)),
                "spec_accepted_tokens": int(round(d_ac)),
                "mean_accepted": round(d_ac / max(1.0, d_dr), 4) if d_dr > 0 else 0.0,
                "mean_committed": round(1.0 + d_ac / max(1.0, d_dr), 4) if d_dr > 0 else 1.0,
                "loop_detected": detect_repetitive_loop(gids),
            })
        return rows

    dom_rows = _run_seq(dom_prompts, 192)
    ctx_rows = _run_seq(ctx_prompts, 128)

    outlen_data: Dict[str, Any] = {}
    conc_data: Dict[str, Any] = {}
    if run_outlen_and_conc:
        for olen in (128, 512, 1024):
            orows = _run_seq(outlen_prompts, olen)
            otok = sum(r["gen_tokens"] for r in orows)
            ot = sum(r["e2e_s"] for r in orows)
            odr = sum(r["spec_drafts"] for r in orows)
            oac = sum(r["spec_accepted_tokens"] for r in orows)
            outlen_data[str(olen)] = {
                "total_gen_tokens": otok,
                "total_e2e_s": round(ot, 4),
                "tok_per_s": round(otok / max(1e-9, ot), 2),
                "mean_accepted": round(oac / max(1, odr), 4) if odr > 0 else 0.0,
                "rows": orows,
            }

        sp_c = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=192, ignore_eos=False)
        for conc in (4, 8, 16):
            batch_p = [p["prompt"] for p in dom_prompts[:conc]]
            tc0 = time.perf_counter()
            outs = llm.generate(batch_p, sp_c, use_tqdm=False)
            dtc = time.perf_counter() - tc0
            gtoks = sum(len(o.outputs[0].token_ids) for o in outs)
            conc_data[f"c{conc}"] = {
                "concurrency": conc,
                "total_gen_tokens": gtoks,
                "wall_s": round(dtc, 4),
                "agg_tok_per_s": round(gtoks / max(1e-9, dtc), 2),
                "per_req_tok_per_s": round((gtoks / conc) / max(1e-9, dtc), 2),
            }

    _cleanup_llm(llm)

    tot_tok = sum(r["gen_tokens"] for r in dom_rows)
    tot_t = sum(r["e2e_s"] for r in dom_rows)
    tot_dr = sum(r["spec_drafts"] for r in dom_rows)
    tot_ac = sum(r["spec_accepted_tokens"] for r in dom_rows)
    print(
        f"[VLLM-V2-EVAL:{tag}] DOM42={tot_tok/max(1e-9,tot_t):.2f} tok/s "
        f"(acc={tot_ac/max(1,tot_dr) if tot_dr else 0:.3f}, loops={sum(1 for r in dom_rows if r['loop_detected'])}/{len(dom_rows)})",
        flush=True,
    )
    return {
        "tag": tag,
        "init_s": round(init_s, 2),
        "speculative_config": speculative_config,
        "dom42_summary": {
            "total_gen_tokens": tot_tok,
            "total_e2e_s": round(tot_t, 4),
            "overall_tok_per_s": round(tot_tok / max(1e-9, tot_t), 2),
            "overall_tpot_ms": round(1000.0 * tot_t / max(1, tot_tok), 3),
            "mean_accepted": round(tot_ac / max(1, tot_dr), 4) if tot_dr > 0 else 0.0,
            "mean_committed": round(1.0 + tot_ac / max(1, tot_dr), 4) if tot_dr > 0 else 1.0,
            "loop_count": sum(1 for r in dom_rows if r["loop_detected"]),
        },
        "dom42_rows": dom_rows,
        "ctx12_rows": ctx_rows,
        "outlen_sweep": outlen_data,
        "concurrency_sweep": conc_data,
    }


def main() -> None:
    model_id = os.environ.get("VLLM_MODEL_ID", "BILGEM-AI/Bilge-9B-base")
    exp_32k = os.environ["VLLM_EXPORT_32K"]
    exp_16k = os.environ["VLLM_EXPORT_16K"]
    prompts_path = Path(os.environ["VLLM_SUITE_V2_PATH"])
    out_json = Path(os.environ["VLLM_OUT_JSON"])

    lat_prompts = _load_jsonl(prompts_path)
    dom_prompts = [p for p in lat_prompts if p["length_bucket"] == "natural"]
    ctx_prompts = [p for p in lat_prompts if p["length_bucket"].startswith("ctx_")]
    outlen_prompts = []
    seen = set()
    for p in dom_prompts:
        if p["domain"] not in seen:
            seen.add(p["domain"])
            outlen_prompts.append(p)

    ar = _eval_vllm_config(model_id, dom_prompts, ctx_prompts, outlen_prompts, speculative_config=None, tag="vLLM-AR", run_outlen_and_conc=True)
    sp32_k3 = _eval_vllm_config(
        model_id, dom_prompts, ctx_prompts, outlen_prompts,
        speculative_config={"method": "eagle3", "model": exp_32k, "num_speculative_tokens": 3},
        tag="vLLM-V2-32K-K3", run_outlen_and_conc=True,
    )
    sp16_k3 = _eval_vllm_config(
        model_id, dom_prompts, ctx_prompts, outlen_prompts,
        speculative_config={"method": "eagle3", "model": exp_16k, "num_speculative_tokens": 3},
        tag="vLLM-V2-16K-K3", run_outlen_and_conc=True,
    )
    sp32_k4 = _eval_vllm_config(
        model_id, dom_prompts, ctx_prompts, outlen_prompts,
        speculative_config={"method": "eagle3", "model": exp_32k, "num_speculative_tokens": 4},
        tag="vLLM-V2-32K-K4", run_outlen_and_conc=False,
    )

    # Compute paired prompt-level speedups + 95% CIs vs AR
    ar_dom = ar["dom42_rows"]
    ar_ctx = ar["ctx12_rows"]
    non_loop_idxs = [i for i, r in enumerate(ar_dom) if not r["loop_detected"]]

    comparisons = {}
    for name, sp in (("32K_K3", sp32_k3), ("16K_K3", sp16_k3), ("32K_K4", sp32_k4)):
        sp_dom = sp["dom42_rows"]
        sp_ctx = sp["ctx12_rows"]
        by_dom = {}
        for dom in sorted({r["domain"] for r in ar_dom}):
            idxs = [i for i, r in enumerate(ar_dom) if r["domain"] == dom]
            ar_tps = sum(ar_dom[i]["gen_tokens"] for i in idxs) / max(1e-9, sum(ar_dom[i]["e2e_s"] for i in idxs))
            sp_tps = sum(sp_dom[i]["gen_tokens"] for i in idxs) / max(1e-9, sum(sp_dom[i]["e2e_s"] for i in idxs))
            d_dr = sum(sp_dom[i]["spec_drafts"] for i in idxs)
            d_ac = sum(sp_dom[i]["spec_accepted_tokens"] for i in idxs)
            by_dom[dom] = {
                **_paired_bootstrap_speedup([ar_dom[i]["e2e_s"] for i in idxs], [sp_dom[i]["e2e_s"] for i in idxs]),
                "ar_tok_per_s": round(ar_tps, 2),
                "spec_tok_per_s": round(sp_tps, 2),
                "tps_speedup": round(sp_tps / max(1e-9, ar_tps), 4),
                "mean_accepted": round(d_ac / max(1, d_dr), 4) if d_dr > 0 else 0.0,
            }
        by_ctx = {}
        for bkt in ("ctx_128", "ctx_2048", "ctx_4096", "ctx_8192"):
            idxs = [i for i, r in enumerate(ar_ctx) if r["length_bucket"] == bkt]
            ar_tps = sum(ar_ctx[i]["gen_tokens"] for i in idxs) / max(1e-9, sum(ar_ctx[i]["e2e_s"] for i in idxs))
            sp_tps = sum(sp_ctx[i]["gen_tokens"] for i in idxs) / max(1e-9, sum(sp_ctx[i]["e2e_s"] for i in idxs))
            d_dr = sum(sp_ctx[i]["spec_drafts"] for i in idxs)
            d_ac = sum(sp_ctx[i]["spec_accepted_tokens"] for i in idxs)
            by_ctx[bkt] = {
                **_paired_bootstrap_speedup([ar_ctx[i]["e2e_s"] for i in idxs], [sp_ctx[i]["e2e_s"] for i in idxs]),
                "ar_tok_per_s": round(ar_tps, 2),
                "spec_tok_per_s": round(sp_tps, 2),
                "tps_speedup": round(sp_tps / max(1e-9, ar_tps), 4),
                "mean_accepted": round(d_ac / max(1, d_dr), 4) if d_dr > 0 else 0.0,
                "ar_mean_ttft_ms": round(sum(ar_ctx[i]["ttft_ms"] for i in idxs) / len(idxs), 2),
                "spec_mean_ttft_ms": round(sum(sp_ctx[i]["ttft_ms"] for i in idxs) / len(idxs), 2),
            }
        outlen_cmp = {}
        for olen, sp_o in sp["outlen_sweep"].items():
            ar_o = ar["outlen_sweep"][olen]
            outlen_cmp[olen] = {
                **_paired_bootstrap_speedup([r["e2e_s"] for r in ar_o["rows"]], [r["e2e_s"] for r in sp_o["rows"]]),
                "ar_tok_per_s": ar_o["tok_per_s"],
                "spec_tok_per_s": sp_o["tok_per_s"],
                "tps_speedup": round(sp_o["tok_per_s"] / max(1e-9, ar_o["tok_per_s"]), 4),
                "mean_accepted": sp_o["mean_accepted"],
            }
        conc_cmp = {}
        for ck, sp_c in sp["concurrency_sweep"].items():
            ar_c = ar["concurrency_sweep"][ck]
            conc_cmp[ck] = {
                "ar_agg_tok_per_s": ar_c["agg_tok_per_s"],
                "spec_agg_tok_per_s": sp_c["agg_tok_per_s"],
                "speedup": round(sp_c["agg_tok_per_s"] / max(1e-9, ar_c["agg_tok_per_s"]), 4),
            }
        comparisons[name] = {
            "overall_dom42": _paired_bootstrap_speedup([r["e2e_s"] for r in ar_dom], [r["e2e_s"] for r in sp_dom]),
            "non_loop_dom42": {
                "n_prompts": len(non_loop_idxs),
                **_paired_bootstrap_speedup(
                    [ar_dom[i]["e2e_s"] for i in non_loop_idxs], [sp_dom[i]["e2e_s"] for i in non_loop_idxs]
                ),
            },
            "overall_tps_speedup": round(
                sp["dom42_summary"]["overall_tok_per_s"] / max(1e-9, ar["dom42_summary"]["overall_tok_per_s"]), 4
            ),
            "ar_tok_per_s": ar["dom42_summary"]["overall_tok_per_s"],
            "spec_tok_per_s": sp["dom42_summary"]["overall_tok_per_s"],
            "mean_accepted": sp["dom42_summary"]["mean_accepted"],
            "mean_committed": sp["dom42_summary"]["mean_committed"],
            "by_domain": by_dom,
            "by_context": by_ctx,
            "by_output_length": outlen_cmp,
            "by_concurrency": conc_cmp,
        }

    report = {
        "phase": "V2_Expanded_vLLM_Latency_Benchmark",
        "env_versions": {
            "vllm": vllm.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "gpu_name": torch.cuda.get_device_name(0),
        },
        "comparisons": comparisons,
        "raw_runs": {"ar": ar, "sp32_k3": sp32_k3, "sp16_k3": sp16_k3, "sp32_k4": sp32_k4},
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n========== [VLLM-V2-EVAL] SUMMARY ==========", flush=True)
    print(json.dumps(comparisons, indent=2), flush=True)


if __name__ == "__main__":
    main()
