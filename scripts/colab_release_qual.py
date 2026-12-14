"""FLASH-TR Same-Day Release Qualification Orchestrator (Colab A100).

Executes cleanly in isolated subprocesses (guaranteeing 100% GPU VRAM cleanup and
clean environment variables between configurations):

  Phase A (Hard cap <= 15-20 min): Numerical Determinism & VLLM_BATCH_INVARIANT=1 Audit
    - A: AR default BF16 (40 diverse prompts, sequential batch-1 + repeatability check)
    - B: FLASH-TR-16K K=3 default BF16 (same 40 prompts + repeatability check)
    - C: AR with VLLM_BATCH_INVARIANT=1 (and fallback check with VLLM_ATTENTION_BACKEND=TRITON_ATTN if default fails)
    - D: FLASH-TR-16K K=3 with VLLM_BATCH_INVARIANT=1
    - If C & D succeed AND improve AR-vs-FLASH exact match to >= 80%, expand C vs D to all 120 audit prompts!
    - Also runs quick PyTorch determinism control (CUBLAS_WORKSPACE_CONFIG=:4096:8 + torch.use_deterministic_algorithms)
      if VLLM_BATCH_INVARIANT fails or does not resolve AR-vs-FLASH divergence.

  Phase B (Primary Priority — Full Official Benchmark Suite, Batched Native vLLM):
    - Config 1: Original BILGEM-AI/Bilge-9B-base (AR, BF16, temp=0.0, rep_pen=1.0)
    - Config 2: Original BILGEM-AI/Bilge-9B-base + FLASH-TR-16K (K=3, BF16, temp=0.0, rep_pen=1.0)
    - Full official splits:
        * BILGEM-AI/GSM8K-TR          (test,       N=1,319)
        * BILGEM-AI/ARC-Challenge-TR  (test,       N=1,172) — Backbone log-lik + Active generative MC
        * BILGEM-AI/Hellaswag-TR      (validation, N=1,554) — Backbone log-lik + Active generative MC
        * BILGEM-AI/PIQA-TR           (validation, N=1,838) — Backbone log-lik + Active generative MC
        * openai/openai_humaneval     (test,       N=164)
        * google-research-datasets/mbpp (full/test, N=500)
        * SQL-Exec TR+EN              (N=60)
    - Config 3 (Conditional if elapsed < 65 min): FLASH-TR-32K (K=3) on GSM8K-TR, HumanEval, MBPP, SQL-Exec.
    - Computes exact paired statistics (both_correct, both_wrong, ar_only, flash_only,
      exact two-sided McNemar p, 5,000-sample paired bootstrap 95% CI, non-inferiority assessment).

  Phase C (~3 min): Verified Model-Card Serving & Offline Python Smoke Tests
    - Live `vllm serve` HTTP test (FLASH-TR-16K K=3) + offline Python test (FLASH-TR-32K K=3).
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CODE_ROOT = Path(os.environ.get("FLASH_CODE_DIR", "/content/flash_v2/code"))
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from flash_tr.cuda_guard import verify_remote_cuda


MODEL_ID = "BILGEM-AI/Bilge-9B-base"
VLLM_VERSION = os.environ.get("FLASH_VLLM_VERSION", "0.35.0")
VENV_DIR = Path("/content/vllm_venv")


def _ensure_vllm_venv() -> Path:
    vpy = VENV_DIR / "bin" / "python"
    if vpy.exists():
        chk = subprocess.run([str(vpy), "-c", "import vllm, datasets"], capture_output=True)
        if chk.returncode == 0:
            return vpy
    t0 = time.perf_counter()
    uv_bin = shutil.which("uv")
    if not uv_bin:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        uv_bin = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
    if not vpy.exists():
        subprocess.run([uv_bin, "venv", str(VENV_DIR), "--python", sys.executable], check=True)
    subprocess.run(
        [uv_bin, "pip", "install", "--python", str(vpy), f"vllm=={VLLM_VERSION}", "datasets"],
        check=True,
    )
    print(f"[REL-QUAL] Installed vllm=={VLLM_VERSION} + datasets venv in {time.perf_counter() - t0:.1f}s", flush=True)
    return vpy


def _extract_tar(tar_path: Path, dst_root: Path) -> Path:
    dst_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(dst_root)
    subdirs = [d for d in dst_root.iterdir() if d.is_dir()]
    return subdirs[0] if subdirs else dst_root


def _compare_det_runs(ref: Dict[str, Any], cand: Dict[str, Any]) -> Dict[str, Any]:
    if ref.get("status") != "ok" or cand.get("status") != "ok":
        return {"status": "unavailable", "ref_status": ref.get("status"), "cand_status": cand.get("status")}
    r_recs = ref["records"]
    c_recs = cand["records"]
    assert len(r_recs) == len(c_recs), "Mismatched record counts"
    n = len(r_recs)
    full_exact = 0
    total_tok_compared = 0
    total_tok_match = 0
    first_divs: List[int] = []
    per_domain: Dict[str, Dict[str, int]] = {}

    for rr, cr in zip(r_recs, c_recs):
        rt, ct = rr["token_ids"], cr["token_ids"]
        dom = rr["domain"]
        per_domain.setdefault(dom, {"n": 0, "exact": 0})
        per_domain[dom]["n"] += 1
        exact = (rt == ct)
        if exact:
            full_exact += 1
            per_domain[dom]["exact"] += 1
        mlen = min(len(rt), len(ct))
        max_len = max(len(rt), len(ct))
        total_tok_compared += max_len
        div_pos = None
        for idx in range(mlen):
            if rt[idx] == ct[idx]:
                total_tok_match += 1
            elif div_pos is None:
                div_pos = idx
        if div_pos is None and len(rt) != len(ct):
            div_pos = mlen
        if div_pos is not None:
            first_divs.append(div_pos)

    first_divs_sorted = sorted(first_divs)
    med_div = first_divs_sorted[len(first_divs_sorted) // 2] if first_divs_sorted else None
    mean_div = round(sum(first_divs) / len(first_divs), 2) if first_divs else None

    return {
        "status": "ok",
        "n_prompts": n,
        "full_seq_exact_matches": full_exact,
        "full_seq_exact_rate": round(full_exact / max(1, n), 4),
        "token_match_rate": round(total_tok_match / max(1, total_tok_compared), 4),
        "n_divergent": len(first_divs),
        "first_div_min": min(first_divs) if first_divs else None,
        "first_div_median": med_div,
        "first_div_mean": mean_div,
        "ref_tok_s": ref["throughput_tok_s"],
        "cand_tok_s": cand["throughput_tok_s"],
        "speed_ratio_cand_over_ref": round(cand["throughput_tok_s"] / max(1e-9, ref["throughput_tok_s"]), 4),
        "per_domain": {
            d: {"n": v["n"], "exact": v["exact"], "rate": round(v["exact"] / max(1, v["n"]), 4)}
            for d, v in sorted(per_domain.items())
        },
    }


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (b=AR-only, c=FLASH-only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) for X ~ Binomial(n, 0.5), two-sided = min(1, 2 * sum_{i=0..k} C(n, i) / 2^n)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _paired_bootstrap_delta_ci(
    ar_ok: List[int],
    fl_ok: List[int],
    n_boot: int = 5000,
    seed: int = 2026,
) -> Tuple[float, float]:
    """Paired bootstrap 95% CI for delta = (FLASH - AR) in percentage points."""
    n = len(ar_ok)
    if n == 0:
        return (0.0, 0.0)
    diffs = [fl_ok[i] - ar_ok[i] for i in range(n)]
    rng = random.Random(seed)
    boots: List[float] = []
    # Vectorize-free fast multinomial-like sampling over {-1, 0, +1} counts!
    # Wait: exact resampling from diffs is fast for n <= 2000; use counts of (-1, 0, +1) -> O(1) per sample?
    # Even simpler: direct list indexing for n=1838 * 5000 = 9M ops takes ~1.5s in Python.
    # Better yet: draw exact (b_s, c_s) via binomial/hypergeometric? No, direct loop over 5000 with count-based?
    # Direct loop on n=1838 takes ~1.2s, totally fine!
    for _ in range(n_boot):
        s = 0
        for _j in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(100.0 * s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return (round(lo, 3), round(hi, 3))


def _assess_non_inferiority(delta_pp: float, ci_lo: float, ci_hi: float, margin_pp: float = 2.0) -> str:
    if ci_lo >= -margin_pp:
        return f"demonstrated_non_inferiority (CI_low={ci_lo:+.2f}pp >= -{margin_pp:.1f}pp)"
    if ci_hi < -margin_pp:
        return f"material_regression (CI_high={ci_hi:+.2f}pp < -{margin_pp:.1f}pp)"
    if abs(delta_pp) < margin_pp:
        return f"no_observed_material_regression_insufficient_power (delta={delta_pp:+.2f}pp, CI=[{ci_lo:+.2f}, {ci_hi:+.2f}]pp)"
    return f"insufficient_evidence (delta={delta_pp:+.2f}pp, CI=[{ci_lo:+.2f}, {ci_hi:+.2f}]pp)"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _compute_paired_stats(
    bench_key: str,
    ar_jsonl: Path,
    fl_jsonl: Path,
    ar_meta: Dict[str, Any],
    fl_meta: Dict[str, Any],
    ni_margin_pp: float = 2.0,
) -> Dict[str, Any]:
    ar_recs = _load_jsonl(ar_jsonl)
    fl_recs = _load_jsonl(fl_jsonl)
    assert len(ar_recs) == len(fl_recs), f"Length mismatch on {bench_key}: {len(ar_recs)} vs {len(fl_recs)}"
    n = len(ar_recs)
    ar_ok = [int(bool(r["ok"])) for r in ar_recs]
    fl_ok = [int(bool(r["ok"])) for r in fl_recs]

    both_ok = sum(1 for a, f in zip(ar_ok, fl_ok) if a == 1 and f == 1)
    both_bad = sum(1 for a, f in zip(ar_ok, fl_ok) if a == 0 and f == 0)
    ar_only = sum(1 for a, f in zip(ar_ok, fl_ok) if a == 1 and f == 0)
    fl_only = sum(1 for a, f in zip(ar_ok, fl_ok) if a == 0 and f == 1)

    ar_acc = 100.0 * sum(ar_ok) / max(1, n)
    fl_acc = 100.0 * sum(fl_ok) / max(1, n)
    delta_pp = fl_acc - ar_acc
    p_mcnemar = _exact_mcnemar_p(ar_only, fl_only)
    ci_lo, ci_hi = _paired_bootstrap_delta_ci(ar_ok, fl_ok, n_boot=5000, seed=2026)

    # Also check exact text/prediction agreement if available
    exact_pred_agree = None
    if "output" in ar_recs[0] and "output" in fl_recs[0]:
        exact_pred_agree = round(
            sum(1 for a, f in zip(ar_recs, fl_recs) if a["output"] == f["output"]) / max(1, n), 4
        )
    elif "completion" in ar_recs[0] and "completion" in fl_recs[0]:
        exact_pred_agree = round(
            sum(1 for a, f in zip(ar_recs, fl_recs) if a["completion"] == f["completion"]) / max(1, n), 4
        )
    elif "pred_sql" in ar_recs[0] and "pred_sql" in fl_recs[0]:
        exact_pred_agree = round(
            sum(1 for a, f in zip(ar_recs, fl_recs) if a["pred_sql"] == f["pred_sql"]) / max(1, n), 4
        )
    elif "pred_norm" in ar_recs[0] and "pred_norm" in fl_recs[0]:
        exact_pred_agree = round(
            sum(1 for a, f in zip(ar_recs, fl_recs) if a["pred_norm"] == f["pred_norm"]) / max(1, n), 4
        )

    return {
        "benchmark": bench_key,
        "dataset": ar_meta.get("dataset"),
        "split": ar_meta.get("split"),
        "eval_type": ar_meta.get("eval_type"),
        "n": n,
        "ar_correct": sum(ar_ok),
        "ar_acc_pct": round(ar_acc, 3),
        "flash_correct": sum(fl_ok),
        "flash_acc_pct": round(fl_acc, 3),
        "delta_pp": round(delta_pp, 3),
        "paired_ci95_lo_pp": ci_lo,
        "paired_ci95_hi_pp": ci_hi,
        "both_correct": both_ok,
        "both_incorrect": both_bad,
        "ar_only_correct": ar_only,
        "flash_only_correct": fl_only,
        "mcnemar_exact_p": round(p_mcnemar, 6),
        "non_inferiority_margin_pp": ni_margin_pp,
        "non_inferiority_assessment": _assess_non_inferiority(delta_pp, ci_lo, ci_hi, ni_margin_pp),
        "exact_output_agreement": exact_pred_agree,
        "ar_mean_gen_tokens": ar_meta.get("mean_gen_tokens"),
        "flash_mean_gen_tokens": fl_meta.get("mean_gen_tokens"),
        "ar_truncation_rate": ar_meta.get("truncation_rate"),
        "flash_truncation_rate": fl_meta.get("truncation_rate"),
        "flash_spec_active": fl_meta.get("spec_active"),
        "flash_spec_drafts": fl_meta.get("spec_drafts"),
        "flash_spec_accepted_tokens": fl_meta.get("spec_accepted_tokens"),
        "flash_mean_accepted_per_draft": fl_meta.get("mean_accepted_per_draft"),
        "ar_timeouts": ar_meta.get("timeouts"),
        "flash_timeouts": fl_meta.get("timeouts"),
    }


def _run_det_worker(
    vpy: Path,
    tag: str,
    spec_model: str,
    prompts_jsonl: Path,
    out_json: Path,
    *,
    limit: int = 40,
    max_tokens: int = 128,
    mode: str = "sequential",
    extra_env: Optional[Dict[str, str]] = None,
    torch_det: bool = False,
    check_repeat: int = 0,
    timeout_s: int = 360,
) -> Dict[str, Any]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    cmd = [
        str(vpy),
        str(CODE_ROOT / "scripts" / "vllm_release_determinism.py"),
        "--tag", tag,
        "--model-id", MODEL_ID,
        "--prompts-jsonl", str(prompts_jsonl),
        "--limit", str(limit),
        "--max-tokens", str(max_tokens),
        "--mode", mode,
        "--out-json", str(out_json),
    ]
    if spec_model:
        cmd += ["--spec-model", spec_model, "--num-spec-tokens", "3"]
    if torch_det:
        cmd.append("--torch-deterministic")
    if check_repeat > 0:
        cmd += ["--check-repeatability", str(check_repeat)]
    try:
        subprocess.run(cmd, env=env, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return {"tag": tag, "status": "timeout", "error": f"Exceeded {timeout_s}s timeout"}
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    return {"tag": tag, "status": "crashed_no_output"}


def main() -> None:
    t_global0 = time.perf_counter()
    artifacts_dir = Path(os.environ.get("FLASH_ARTIFACTS_DIR", "/content/flash_v2/artifacts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = Path("/content/flash_v2/inputs")

    cuda_info = verify_remote_cuda(expected_gpu=os.environ.get("COLAB_EXPECTED_GPU", "A100"))
    print("[REL-QUAL] CUDA verified:", json.dumps(cuda_info), flush=True)

    exp_root = Path("/content/release_exports")
    exp_16k = _extract_tar(inputs_dir / "speculators_eagle3_v2_final_v16000.tar.gz", exp_root / "v16k")
    exp_32k = _extract_tar(inputs_dir / "speculators_eagle3_v2_final_v32000.tar.gz", exp_root / "v32k")
    print(f"[REL-QUAL] Extracted exports: 16K={exp_16k} | 32K={exp_32k}", flush=True)

    vpy = _ensure_vllm_venv()
    vllm_bin = VENV_DIR / "bin" / "vllm"

    # =========================================================================
    # PHASE A: Numerical Determinism & VLLM_BATCH_INVARIANT=1 Audit (<=15 min)
    # =========================================================================
    print("\n================ PHASE A: NUMERICAL DETERMINISM AUDIT ================", flush=True)
    t_det0 = time.perf_counter()
    det_dir = Path("/content/det_runs")
    det_dir.mkdir(parents=True, exist_ok=True)
    audit_prompts = CODE_ROOT / "artifacts" / "datasets_v2" / "exactness_audit_prompts.jsonl"

    run_a = _run_det_worker(
        vpy, "A_ar_default_bf16", "", audit_prompts, det_dir / "A.json",
        limit=40, max_tokens=128, mode="sequential", check_repeat=10, timeout_s=480,
    )
    run_b = _run_det_worker(
        vpy, "B_flash16k_default_bf16", str(exp_16k), audit_prompts, det_dir / "B.json",
        limit=40, max_tokens=128, mode="sequential", check_repeat=10, timeout_s=480,
    )

    # C: AR with VLLM_BATCH_INVARIANT=1
    run_c = _run_det_worker(
        vpy, "C_ar_batch_invariant", "", audit_prompts, det_dir / "C.json",
        limit=40, max_tokens=128, mode="sequential",
        extra_env={"VLLM_BATCH_INVARIANT": "1"}, timeout_s=480,
    )
    # If default attention backend failed under VLLM_BATCH_INVARIANT=1, test FLASH_ATTN / TRITON_ATTN once
    run_c_alt = None
    if run_c.get("status") != "ok" and (time.perf_counter() - t_det0) < 900:
        for bk in ["FLASH_ATTN", "TRITON_ATTN"]:
            print(f"[REL-QUAL] Retrying VLLM_BATCH_INVARIANT=1 with VLLM_ATTENTION_BACKEND={bk}...", flush=True)
            cand_c = _run_det_worker(
                vpy, f"C_ar_batch_invariant_{bk}", "", audit_prompts, det_dir / f"C_{bk}.json",
                limit=40, max_tokens=128, mode="sequential",
                extra_env={"VLLM_BATCH_INVARIANT": "1", "VLLM_ATTENTION_BACKEND": bk}, timeout_s=420,
            )
            run_c_alt = cand_c
            if cand_c.get("status") == "ok":
                run_c = cand_c
                break

    # D: FLASH-TR-16K with VLLM_BATCH_INVARIANT=1 (matching backend that worked for C, if any)
    bi_env = {"VLLM_BATCH_INVARIANT": "1"}
    if run_c.get("env", {}).get("VLLM_ATTENTION_BACKEND"):
        bi_env["VLLM_ATTENTION_BACKEND"] = run_c["env"]["VLLM_ATTENTION_BACKEND"]
    run_d = _run_det_worker(
        vpy, "D_flash16k_batch_invariant", str(exp_16k), audit_prompts, det_dir / "D.json",
        limit=40, max_tokens=128, mode="sequential",
        extra_env=bi_env, timeout_s=480,
    ) if (time.perf_counter() - t_det0) < 1100 else {"tag": "D", "status": "skipped_time_budget"}

    cmp_ab = _compare_det_runs(run_a, run_b)
    cmp_cd = _compare_det_runs(run_c, run_d)
    cmp_ac = _compare_det_runs(run_a, run_c)

    # Expand to all 120 prompts if C & D succeeded and improved exact match substantially (>= 0.80)
    expanded_120 = None
    if (
        cmp_cd.get("status") == "ok"
        and cmp_cd.get("full_seq_exact_rate", 0.0) >= 0.80
        and (time.perf_counter() - t_det0) < 1260
    ):
        print("[REL-QUAL] VLLM_BATCH_INVARIANT=1 improved equivalence (>=80%)! Expanding to all 120 prompts...", flush=True)
        run_c120 = _run_det_worker(
            vpy, "C120_ar_batch_invariant", "", audit_prompts, det_dir / "C120.json",
            limit=120, max_tokens=128, mode="batched", extra_env=bi_env, timeout_s=420,
        )
        run_d120 = _run_det_worker(
            vpy, "D120_flash16k_batch_invariant", str(exp_16k), audit_prompts, det_dir / "D120.json",
            limit=120, max_tokens=128, mode="batched", extra_env=bi_env, timeout_s=420,
        )
        expanded_120 = {
            "C120": {k: v for k, v in run_c120.items() if k != "records"},
            "D120": {k: v for k, v in run_d120.items() if k != "records"},
            "comparison_C120_vs_D120": _compare_det_runs(run_c120, run_d120),
        }

    # Quick PyTorch deterministic control check if VLLM_BATCH_INVARIANT did not resolve divergence (within budget)
    cublas_control = None
    if (
        (cmp_cd.get("status") != "ok" or cmp_cd.get("full_seq_exact_rate", 0.0) < 0.80)
        and (time.perf_counter() - t_det0) < 1140
    ):
        print("[REL-QUAL] Running quick CUBLAS_WORKSPACE_CONFIG + torch deterministic control (20 prompts)...", flush=True)
        env_det = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        run_e = _run_det_worker(
            vpy, "E_ar_cublas_det", "", audit_prompts, det_dir / "E.json",
            limit=20, max_tokens=128, mode="sequential", extra_env=env_det, torch_det=True, timeout_s=300,
        )
        run_f = _run_det_worker(
            vpy, "F_flash16k_cublas_det", str(exp_16k), audit_prompts, det_dir / "F.json",
            limit=20, max_tokens=128, mode="sequential", extra_env=env_det, torch_det=True, timeout_s=300,
        )
        cublas_control = {
            "E_ar": {k: v for k, v in run_e.items() if k != "records"},
            "F_flash16k": {k: v for k, v in run_f.items() if k != "records"},
            "comparison_E_vs_F": _compare_det_runs(run_e, run_f),
        }

    det_summary = {
        "phase_a_elapsed_s": round(time.perf_counter() - t_det0, 2),
        "A_ar_default": {k: v for k, v in run_a.items() if k != "records"},
        "B_flash16k_default": {k: v for k, v in run_b.items() if k != "records"},
        "C_ar_batch_invariant": {k: v for k, v in run_c.items() if k != "records"},
        "C_alt_attempt": {k: v for k, v in run_c_alt.items() if k != "records"} if run_c_alt else None,
        "D_flash16k_batch_invariant": {k: v for k, v in run_d.items() if k != "records"},
        "comparison_A_vs_B_default_bf16": cmp_ab,
        "comparison_C_vs_D_batch_invariant": cmp_cd,
        "comparison_A_vs_C_ar_overhead": cmp_ac,
        "expanded_120_batch_invariant": expanded_120,
        "cublas_deterministic_control": cublas_control,
    }
    (artifacts_dir / "determinism_audit_results.json").write_text(
        json.dumps(det_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[REL-QUAL] PHASE A DONE in {det_summary['phase_a_elapsed_s']}s | "
          f"A_vs_B exact={cmp_ab.get('full_seq_exact_rate')} | "
          f"C_vs_D status={cmp_cd.get('status')} exact={cmp_cd.get('full_seq_exact_rate')}", flush=True)

    # =========================================================================
    # PHASE B: Mandatory Full-Set Benchmarks (AR vs FLASH-TR-16K, + 32K if time)
    # =========================================================================
    print("\n================ PHASE B: FULL OFFICIAL BENCHMARK SUITE ================", flush=True)
    t_b0 = time.perf_counter()
    sql_path = CODE_ROOT / "artifacts" / "datasets" / "sql_exec_eval.jsonl"

    # 1. Original Bilge-9B-base AR
    subprocess.run(
        [
            str(vpy),
            str(CODE_ROOT / "scripts" / "vllm_release_benchmarks.py"),
            "--config-tag", "ar",
            "--out-dir", str(artifacts_dir),
            "--sql-path", str(sql_path),
            "--benchmarks", "gsm8k,arc,hellaswag,piqa,humaneval,mbpp,sql",
        ],
        check=True,
    )

    # 2. Original Bilge-9B-base + FLASH-TR-16K (K=3)
    subprocess.run(
        [
            str(vpy),
            str(CODE_ROOT / "scripts" / "vllm_release_benchmarks.py"),
            "--config-tag", "flash16k",
            "--spec-model", str(exp_16k),
            "--num-spec-tokens", "3",
            "--out-dir", str(artifacts_dir),
            "--sql-path", str(sql_path),
            "--benchmarks", "gsm8k,arc,hellaswag,piqa,humaneval,mbpp,sql",
        ],
        check=True,
    )

    # 3. Compute paired statistics (AR vs FLASH-TR-16K) immediately and save!
    sum_ar = json.loads((artifacts_dir / "summary_ar.json").read_text(encoding="utf-8"))
    sum_fl16 = json.loads((artifacts_dir / "summary_flash16k.json").read_text(encoding="utf-8"))

    bench_pairs = [
        ("gsm8k_tr", "per_item_gsm8k_tr_ar.jsonl", "per_item_gsm8k_tr_flash16k.jsonl", 2.0),
        ("arc_challenge_tr_loglik", "per_item_arc_challenge_tr_loglik_ar.jsonl", "per_item_arc_challenge_tr_loglik_flash16k.jsonl", 1.0),
        ("arc_challenge_tr_gen", "per_item_arc_challenge_tr_gen_ar.jsonl", "per_item_arc_challenge_tr_gen_flash16k.jsonl", 2.0),
        ("hellaswag_tr_loglik", "per_item_hellaswag_tr_loglik_ar.jsonl", "per_item_hellaswag_tr_loglik_flash16k.jsonl", 1.0),
        ("hellaswag_tr_gen", "per_item_hellaswag_tr_gen_ar.jsonl", "per_item_hellaswag_tr_gen_flash16k.jsonl", 2.0),
        ("piqa_tr_loglik", "per_item_piqa_tr_loglik_ar.jsonl", "per_item_piqa_tr_loglik_flash16k.jsonl", 1.0),
        ("piqa_tr_gen", "per_item_piqa_tr_gen_ar.jsonl", "per_item_piqa_tr_gen_flash16k.jsonl", 2.0),
        ("humaneval", "per_item_humaneval_ar.jsonl", "per_item_humaneval_flash16k.jsonl", 3.0),
        ("mbpp", "per_item_mbpp_ar.jsonl", "per_item_mbpp_flash16k.jsonl", 2.0),
        ("sql_exec_tr_en", "per_item_sql_exec_ar.jsonl", "per_item_sql_exec_flash16k.jsonl", 5.0),
    ]

    paired_16k: Dict[str, Any] = {}
    for bkey, fn_ar, fn_fl, margin in bench_pairs:
        p_ar = artifacts_dir / fn_ar
        p_fl = artifacts_dir / fn_fl
        if p_ar.exists() and p_fl.exists():
            paired_16k[bkey] = _compute_paired_stats(
                bkey,
                p_ar,
                p_fl,
                sum_ar["benchmarks"].get(bkey, {}),
                sum_fl16["benchmarks"].get(bkey, {}),
                ni_margin_pp=margin,
            )
            st = paired_16k[bkey]
            print(f"[PAIRED-16K] {bkey:26s} N={st['n']:4d} | AR={st['ar_acc_pct']:6.2f}% | "
                  f"FLASH16K={st['flash_acc_pct']:6.2f}% | d={st['delta_pp']:+6.2f}pp "
                  f"[{st['paired_ci95_lo_pp']:+.2f}, {st['paired_ci95_hi_pp']:+.2f}] | "
                  f"ARonly={st['ar_only_correct']} FLonly={st['flash_only_correct']} p={st['mcnemar_exact_p']:.4f}", flush=True)
        else:
            paired_16k[bkey] = {
                "benchmark": bkey,
                "status": "ar_only_or_unsupported",
                "ar_summary": sum_ar["benchmarks"].get(bkey),
                "flash_summary": sum_fl16["benchmarks"].get(bkey),
            }

    # 4. Conditional FLASH-TR-32K (K=3) evaluation on full generative benchmarks if total elapsed < 75 min
    paired_32k: Dict[str, Any] = {}
    if (time.perf_counter() - t_global0) < 4500:
        print("\n[REL-QUAL] Time permits — evaluating FLASH-TR-32K (K=3) on GSM8K-TR, HumanEval, MBPP, SQL-Exec...", flush=True)
        subprocess.run(
            [
                str(vpy),
                str(CODE_ROOT / "scripts" / "vllm_release_benchmarks.py"),
                "--config-tag", "flash32k",
                "--spec-model", str(exp_32k),
                "--num-spec-tokens", "3",
                "--out-dir", str(artifacts_dir),
                "--sql-path", str(sql_path),
                "--benchmarks", "gsm8k,humaneval,mbpp,sql",
                "--skip-loglik",
            ],
            check=True,
        )
        sum_fl32 = json.loads((artifacts_dir / "summary_flash32k.json").read_text(encoding="utf-8"))
        for bkey, fn_ar, fn_fl, margin in [
            ("gsm8k_tr", "per_item_gsm8k_tr_ar.jsonl", "per_item_gsm8k_tr_flash32k.jsonl", 2.0),
            ("humaneval", "per_item_humaneval_ar.jsonl", "per_item_humaneval_flash32k.jsonl", 3.0),
            ("mbpp", "per_item_mbpp_ar.jsonl", "per_item_mbpp_flash32k.jsonl", 2.0),
            ("sql_exec_tr_en", "per_item_sql_exec_ar.jsonl", "per_item_sql_exec_flash32k.jsonl", 5.0),
        ]:
            p_ar, p_fl = artifacts_dir / fn_ar, artifacts_dir / fn_fl
            if p_ar.exists() and p_fl.exists():
                paired_32k[bkey] = _compute_paired_stats(
                    bkey, p_ar, p_fl,
                    sum_ar["benchmarks"].get(bkey, {}),
                    sum_fl32["benchmarks"].get(bkey, {}),
                    ni_margin_pp=margin,
                )
                st = paired_32k[bkey]
                print(f"[PAIRED-32K] {bkey:26s} N={st['n']:4d} | AR={st['ar_acc_pct']:6.2f}% | "
                      f"FLASH32K={st['flash_acc_pct']:6.2f}% | d={st['delta_pp']:+6.2f}pp "
                      f"[{st['paired_ci95_lo_pp']:+.2f}, {st['paired_ci95_hi_pp']:+.2f}]", flush=True)

    # 4b. If VLLM_BATCH_INVARIANT=1 succeeded (>=80% exact match), also verify on 200-item GSM8K-TR subset!
    bi_gsm200 = None
    if (
        cmp_cd.get("status") == "ok"
        and cmp_cd.get("full_seq_exact_rate", 0.0) >= 0.80
        and (time.perf_counter() - t_global0) < 4800
    ):
        print("\n[REL-QUAL] Running VLLM_BATCH_INVARIANT=1 agreement check on 200-item GSM8K-TR subset...", flush=True)
        env_bi = os.environ.copy()
        env_bi.update(bi_env)
        subprocess.run(
            [
                str(vpy), str(CODE_ROOT / "scripts" / "vllm_release_benchmarks.py"),
                "--config-tag", "ar_bi_gsm200", "--out-dir", str(artifacts_dir),
                "--sql-path", str(sql_path), "--benchmarks", "gsm8k", "--limit-gsm8k", "200",
            ],
            env=env_bi, check=False,
        )
        subprocess.run(
            [
                str(vpy), str(CODE_ROOT / "scripts" / "vllm_release_benchmarks.py"),
                "--config-tag", "flash16k_bi_gsm200", "--spec-model", str(exp_16k), "--num-spec-tokens", "3",
                "--out-dir", str(artifacts_dir), "--sql-path", str(sql_path),
                "--benchmarks", "gsm8k", "--limit-gsm8k", "200",
            ],
            env=env_bi, check=False,
        )
        p_a200 = artifacts_dir / "per_item_gsm8k_tr_ar_bi_gsm200.jsonl"
        p_f200 = artifacts_dir / "per_item_gsm8k_tr_flash16k_bi_gsm200.jsonl"
        if p_a200.exists() and p_f200.exists():
            sa = json.loads((artifacts_dir / "summary_ar_bi_gsm200.json").read_text(encoding="utf-8"))
            sf = json.loads((artifacts_dir / "summary_flash16k_bi_gsm200.json").read_text(encoding="utf-8"))
            bi_gsm200 = _compute_paired_stats(
                "gsm8k_tr_200_batch_invariant", p_a200, p_f200,
                sa["benchmarks"].get("gsm8k_tr", {}), sf["benchmarks"].get("gsm8k_tr", {}),
                ni_margin_pp=2.0,
            )
            print(f"[BI-GSM200] exact_output_agree={bi_gsm200['exact_output_agreement']} | "
                  f"AR={bi_gsm200['ar_acc_pct']}% | FLASH16K={bi_gsm200['flash_acc_pct']}% | "
                  f"ARonly={bi_gsm200['ar_only_correct']} FLonly={bi_gsm200['flash_only_correct']}", flush=True)

    paired_out = {
        "hardware": sum_ar["hardware"],
        "phase_b_elapsed_s": round(time.perf_counter() - t_b0, 2),
        "paired_ar_vs_flash16k": paired_16k,
        "paired_ar_vs_flash32k": paired_32k,
        "batch_invariant_gsm8k_200": bi_gsm200,
    }
    (artifacts_dir / "paired_benchmark_summary.json").write_text(
        json.dumps(paired_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # PHASE C: Verified Serving & Offline Python Command Smoke Tests (~3 min)
    # =========================================================================
    print("\n================ PHASE C: MODEL-CARD SERVING COMMAND SMOKE TESTS ================", flush=True)
    subprocess.run(
        [
            str(vpy),
            str(CODE_ROOT / "scripts" / "vllm_smoke_commands.py"),
            "--vllm-bin", str(vllm_bin),
            "--export-16k", str(exp_16k),
            "--export-32k", str(exp_32k),
            "--out-json", str(artifacts_dir / "serving_commands_verification.json"),
        ],
        check=False,
    )

    print(f"\n[REL-QUAL] ALL PHASES COMPLETED CLEANLY in {(time.perf_counter() - t_global0) / 60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
