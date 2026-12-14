"""Fast batched vLLM target-continuation generator for FLASH-TR V2 Controlled Drafter Scaling.

Runs inside `/content/vllm_venv/bin/python` using locked greedy decoding
(`temperature=0.0`, `repetition_penalty=1.0`, `BILGEM-AI/Bilge-9B-base`, `bfloat16`).
Measures actual generation throughput on a calibration slice FIRST, then generates
target continuations for short/medium balanced prompts AND genuine long-context prompts,
filtering degenerate greedy loops and recording full domain/length/repetition statistics.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import torch
from vllm import LLM, SamplingParams


def trim_before_loop(token_ids: List[int], ngram: int = 8, min_repeats: int = 3) -> tuple[List[int], bool]:
    """If an n-gram repeats `min_repeats` times, truncate strictly before the 2nd occurrence
    so ONLY clean non-repetitive target continuation tokens are retained."""
    if len(token_ids) < ngram * min_repeats:
        return token_ids, False
    positions: Dict[tuple, List[int]] = {}
    first_repeat_cut: int | None = None
    for i in range(0, len(token_ids) - ngram + 1):
        g = tuple(token_ids[i : i + ngram])
        lst = positions.setdefault(g, [])
        lst.append(i)
        if len(lst) >= min_repeats:
            # Cut right at the start of the 2nd occurrence of this repeating n-gram
            first_repeat_cut = lst[1]
            break
    if first_repeat_cut is None:
        return token_ids, False
    return token_ids[:first_repeat_cut], True


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _run_batch_gen(
    llm: LLM,
    prompts: List[Dict[str, Any]],
    *,
    max_tokens: int,
    chunk_size: int = 512,
    tag: str = "gen",
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    sp = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=max_tokens, ignore_eos=False)
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    raw_gen_tokens = 0
    kept_gen_tokens = 0
    loop_count = 0
    by_dom: Dict[str, Dict[str, int]] = {}

    for start in range(0, len(prompts), chunk_size):
        chunk = prompts[start : start + chunk_size]
        outs = llm.generate([r["prompt"] for r in chunk], sp, use_tqdm=False)
        for src, out in zip(chunk, outs):
            pids = list(out.prompt_token_ids)
            raw_gids = list(out.outputs[0].token_ids)
            clean_gids, had_loop = trim_before_loop(raw_gids)
            # Keep clean non-looping prefix if >= 28 tokens; otherwise filter out completely
            loop_filtered = had_loop and len(clean_gids) < 28
            gids = clean_gids if not loop_filtered else []
            raw_gen_tokens += len(raw_gids)
            if had_loop:
                loop_count += 1
            if not loop_filtered:
                kept_gen_tokens += len(gids)
            dom = src.get("domain", "unknown")
            ds = by_dom.setdefault(dom, {"total": 0, "kept": 0, "looped_raw": 0, "filtered_out": 0, "kept_gen_tokens": 0, "prompt_tokens": 0})
            ds["total"] += 1
            ds["prompt_tokens"] += len(pids)
            if had_loop:
                ds["looped_raw"] += 1
            if loop_filtered:
                ds["filtered_out"] += 1
            else:
                ds["kept"] += 1
                ds["kept_gen_tokens"] += len(gids)

            records.append({
                "prompt_id": src.get("prompt_id") or src.get("val_id"),
                "source_id": src.get("source_id"),
                "domain": dom,
                "macro_domain": src.get("macro_domain", dom),
                "target_ctx_bucket": src.get("target_ctx_bucket"),
                "prompt_ids": pids,
                "gen_ids": gids,
                "prompt_len": len(pids),
                "gen_len": len(gids),
                "had_loop_raw": had_loop,
                "loop_filtered": loop_filtered,
            })

        elapsed = time.perf_counter() - t0
        if (start + len(chunk)) % (chunk_size * 2) == 0 or (start + len(chunk)) == len(prompts):
            print(
                f"[VLLM-GEN:{tag}] {start + len(chunk)}/{len(prompts)} | "
                f"raw_tok={raw_gen_tokens:,} kept_tok={kept_gen_tokens:,} | "
                f"loop_rate={100.0*loop_count/max(1,len(records)):.1f}% | "
                f"throughput={raw_gen_tokens/max(1e-6,elapsed):.1f} tok/s ({elapsed:.1f}s)",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    summary = {
        "tag": tag,
        "n_prompts": len(prompts),
        "raw_gen_tokens": raw_gen_tokens,
        "kept_gen_tokens": kept_gen_tokens,
        "loop_count": loop_count,
        "loop_rate": round(loop_count / max(1, len(prompts)), 4),
        "elapsed_s": round(elapsed, 2),
        "raw_throughput_tok_s": round(raw_gen_tokens / max(1e-6, elapsed), 1),
        "kept_throughput_tok_s": round(kept_gen_tokens / max(1e-6, elapsed), 1),
        "by_domain": by_dom,
    }
    return records, summary


def main() -> None:
    model_id = os.environ.get("VLLM_MODEL_ID", "BILGEM-AI/Bilge-9B-base")
    data_dir = Path(os.environ["V2_DATA_DIR"])
    out_dir = Path(os.environ["V2_GEN_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    n_short = int(os.environ.get("V2_GEN_N_SHORT", "16000"))
    n_long = int(os.environ.get("V2_GEN_N_LONG", "1180"))
    short_max_tok = int(os.environ.get("V2_SHORT_MAX_TOK", "256"))
    long_max_tok = int(os.environ.get("V2_LONG_MAX_TOK", "256"))

    short_prompts = _load_jsonl(data_dir / "v2_drafter_prompts.jsonl")[:n_short]
    long_prompts = _load_jsonl(data_dir / "v2_long_context_prompts.jsonl")[:n_long]
    val_prompts = _load_jsonl(data_dir / "v2_drafter_val_independent.jsonl")

    print(
        f"[VLLM-GEN] Initializing vLLM ({model_id}, bfloat16, max_model_len=8704) for "
        f"{len(short_prompts)} short + {len(long_prompts)} long + {len(val_prompts)} val prompts...",
        flush=True,
    )
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=8704,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
        seed=2026,
    )

    # 1. Calibration throughput probe (first 128 short prompts) before full campaign
    calib_recs, calib_sum = _run_batch_gen(llm, short_prompts[:128], max_tokens=short_max_tok, chunk_size=128, tag="calib")
    est_short_s = (len(short_prompts) * short_max_tok) / max(1.0, calib_sum["raw_throughput_tok_s"])
    print(
        f"[VLLM-GEN] Measured calibration throughput: {calib_sum['raw_throughput_tok_s']:.1f} tok/s "
        f"(est. {est_short_s/60.0:.1f} min for {len(short_prompts)} short prompts)",
        flush=True,
    )

    # 2. Generate independent validation target continuations (160 prompts)
    val_recs, val_sum = _run_batch_gen(llm, val_prompts, max_tokens=192, chunk_size=160, tag="val_indep")
    _write_jsonl(out_dir / "v2_val_target_gens.jsonl", val_recs)

    # 3. Generate remaining short/medium balanced prompts
    rest_short_recs, rest_short_sum = _run_batch_gen(
        llm, short_prompts[128:], max_tokens=short_max_tok, chunk_size=1024, tag="short_main"
    )
    all_short_recs = calib_recs + rest_short_recs
    _write_jsonl(out_dir / "v2_short_target_gens.jsonl", all_short_recs)

    # 4. Generate genuine long-context target continuations (1K-7.2K prefixes)
    long_recs, long_sum = _run_batch_gen(
        llm, long_prompts, max_tokens=long_max_tok, chunk_size=128, tag="long_ctx"
    )
    _write_jsonl(out_dir / "v2_long_target_gens.jsonl", long_recs)

    # Aggregate token counts for balanced FR-Spec 32K / 16K vocab mapping
    tok_counts = Counter()
    for r in all_short_recs + long_recs:
        if not r["loop_filtered"]:
            tok_counts.update(r["gen_ids"])
    (out_dir / "v2_gen_token_counts.json").write_text(
        json.dumps({str(k): int(v) for k, v in tok_counts.items()}), encoding="utf-8"
    )

    total_kept_gen = sum(r["gen_len"] for r in all_short_recs + long_recs if not r["loop_filtered"])
    manifest = {
        "model_id": model_id,
        "calibration": calib_sum,
        "val_indep": val_sum,
        "short_main": rest_short_sum,
        "long_ctx": long_sum,
        "total_short_kept_gen_tokens": sum(r["gen_len"] for r in all_short_recs if not r["loop_filtered"]),
        "total_long_kept_gen_tokens": sum(r["gen_len"] for r in long_recs if not r["loop_filtered"]),
        "total_new_unique_target_gen_tokens": total_kept_gen,
        "total_long_kept_full_tokens": sum(r["prompt_len"] + r["gen_len"] for r in long_recs if not r["loop_filtered"]),
    }
    (out_dir / "v2_gen_summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[VLLM-GEN] COMPLETE! Summary:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
