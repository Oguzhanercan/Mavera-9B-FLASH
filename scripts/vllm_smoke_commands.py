"""Phase C Worker: Empirically verify the exact Model Card / README serving & offline commands.

Tests:
  1. Live `vllm serve BILGEM-AI/Bilge-9B-base --speculative-config ...` (FLASH-TR-16K, K=3)
     on 127.0.0.1:8192, polls `/health`, sends a real `/v1/completions` Turkish request
     with `temperature=0.0`, verifies HTTP 200 and non-empty response, then cleanly stops server.
  2. Offline Python `LLM(...)` smoke verification for FLASH-TR-32K (K=3), verifying active
     speculative decoding counters (`vllm:spec_decode_num_accepted_tokens > 0`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict


MODEL_ID = "BILGEM-AI/Bilge-9B-base"


def _http_get(url: str, timeout: float = 3.0) -> int:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status)


def _http_post_json(url: str, payload: Dict[str, Any], timeout: float = 60.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-bin", required=True)
    ap.add_argument("--export-16k", required=True)
    ap.add_argument("--export-32k", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "model_id": MODEL_ID,
        "vllm_serve_flash16k": {},
        "offline_python_flash32k": {},
    }

    # 1. Test `vllm serve` CLI command exactly as documented in the model card
    spec_cfg_str = json.dumps({
        "method": "eagle3",
        "model": args.export_16k,
        "num_speculative_tokens": 3,
    })
    port = 8192
    cmd = [
        args.vllm_bin, "serve", MODEL_ID,
        "--dtype", "bfloat16",
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.85",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--speculative-config", spec_cfg_str,
    ]
    print("[SMOKE] Launching vllm serve (FLASH-TR-16K, K=3)...", flush=True)
    log_file = Path("/content/vllm_serve_smoke.log")
    t0 = time.perf_counter()
    with log_file.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        ready = False
        deadline = time.perf_counter() + 240.0
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                break
            try:
                if _http_get(f"http://127.0.0.1:{port}/health", timeout=2.0) == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(2.0)

        startup_s = round(time.perf_counter() - t0, 2)
        if not ready:
            tail = log_file.read_text(errors="replace")[-2000:] if log_file.exists() else ""
            report["vllm_serve_flash16k"] = {
                "status": "failed",
                "startup_s": startup_s,
                "returncode": proc.poll(),
                "log_tail": tail,
            }
            print(f"[SMOKE] vllm serve FAILED to become ready (rc={proc.poll()})", flush=True)
        else:
            t_req0 = time.perf_counter()
            resp = _http_post_json(
                f"http://127.0.0.1:{port}/v1/completions",
                {
                    "model": MODEL_ID,
                    "prompt": "Türkiye'nin başkenti Ankara hakkında kısa bilgi:",
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "repetition_penalty": 1.0,
                },
            )
            req_s = round(time.perf_counter() - t_req0, 3)
            gen_text = resp["choices"][0]["text"]
            usage = resp.get("usage", {})
            # Fetch Prometheus /metrics to confirm active spec decode in online server too!
            spec_metrics = {}
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5.0) as mr:
                    for line in mr.read().decode("utf-8", errors="replace").splitlines():
                        if line.startswith("vllm:spec_decode_num_"):
                            parts = line.split()
                            if len(parts) >= 2:
                                spec_metrics[parts[0].split("{")[0]] = float(parts[-1])
            except Exception:
                pass
            report["vllm_serve_flash16k"] = {
                "status": "ok",
                "startup_s": startup_s,
                "request_s": req_s,
                "usage": usage,
                "generated_text_preview": gen_text[:240],
                "spec_metrics": spec_metrics,
                "spec_active": spec_metrics.get("vllm:spec_decode_num_accepted_tokens", 0.0) > 0,
            }
            print(f"[SMOKE] vllm serve OK! startup={startup_s}s req={req_s}s spec_active={report['vllm_serve_flash16k']['spec_active']}", flush=True)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        time.sleep(3.0)

    # 2. Test offline Python LLM with FLASH-TR-32K (K=3)
    try:
        import torch
        from vllm import LLM, SamplingParams

        t1 = time.perf_counter()
        llm = LLM(
            model=MODEL_ID,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            disable_log_stats=False,
            speculative_config={
                "method": "eagle3",
                "model": args.export_32k,
                "num_speculative_tokens": 3,
            },
            seed=2026,
        )
        outs = llm.generate(
            ["def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"],
            SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=64),
            use_tqdm=False,
        )
        sm = {}
        for m in llm.get_metrics():
            name = getattr(m, "name", "")
            if "spec_decode" in name and hasattr(m, "value"):
                sm[name] = float(m.value)
        report["offline_python_flash32k"] = {
            "status": "ok",
            "elapsed_s": round(time.perf_counter() - t1, 2),
            "gen_tokens": len(outs[0].outputs[0].token_ids),
            "generated_text_preview": outs[0].outputs[0].text[:240],
            "spec_metrics": sm,
            "spec_active": sm.get("vllm:spec_decode_num_accepted_tokens", 0.0) > 0,
        }
        print(f"[SMOKE] offline Python FLASH-TR-32K OK! spec_active={report['offline_python_flash32k']['spec_active']}", flush=True)
        try:
            if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
                llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        report["offline_python_flash32k"] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        print(f"[SMOKE] offline Python FLASH-TR-32K FAILED: {e}", flush=True)

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
