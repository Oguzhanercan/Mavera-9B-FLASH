"""Direct Eager PyTorch vs Live vLLM 3-Tensor & First-Draft-Token Parity Probe.

Runs in-process inside `/content/vllm_venv/bin/python` with `VLLM_ENABLE_V1_MULTIPROCESSING=0`
and `enforce_eager=True` so we can attach a non-invasive forward hook directly to
`Eagle3Qwen3ForCausalLM.combine_hidden_states` and `compute_logits` on the live vLLM engine!

Captures at the EXACT last prompt token position:
  1. The 3 concatenated auxiliary hidden states `[h_12, h_24, h_35]` fed into the EAGLE-3 drafter.
  2. The first drafted token ID (`d_0`) and top-5 draft token IDs/logits from `compute_logits`.
  3. Target's first greedy token (`t_0`) and vLLM `spec_decode_num_accepted_tokens` delta.

Saves `/content/vllm_parity_probe.pt` for direct BF16 element-wise comparison against
eager PyTorch `extract_target_features_with_hooks` + `FlashHead` in Stage B!
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
from vllm import LLM, SamplingParams


PARITY_PROMPT = (
    "Türkiye Cumhuriyeti'nin başkenti Ankara'dır ve ülkenin siyasi, idari merkezi olarak "
    "önemli kurumlara ev sahipliği yapmaktadır. Cumhuriyetin ilanından sonra şehir hızla"
)


def _find_draft_model(llm: LLM):
    """Traverse in-process vLLM V1 engine -> model_runner -> drafter -> model."""
    ec = llm.llm_engine.engine_core.engine_core
    worker = ec.model_executor.driver_worker.worker
    mr = worker.model_runner
    for attr in ("drafter", "speculator"):
        obj = getattr(mr, attr, None)
        if obj is not None:
            for m_attr in ("model", "draft_model"):
                m = getattr(obj, m_attr, None)
                if m is not None and hasattr(m, "combine_hidden_states"):
                    return m
    return None


def main() -> None:
    model_id = os.environ.get("VLLM_MODEL_ID", "BILGEM-AI/Bilge-9B-base")
    exp_32k = os.environ["VLLM_EXPORT_32K"]
    out_pt = Path(os.environ.get("VLLM_PARITY_OUT", "/content/vllm_parity_probe.pt"))

    print("[PARITY-VLLM] Initializing in-process vLLM (enforce_eager=True) for 3-tensor hook capture...", flush=True)
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=2048,
        gpu_memory_utilization=0.85,
        enforce_eager=True,
        disable_log_stats=False,
        seed=2026,
        speculative_config={
            "method": "eagle3",
            "model": exp_32k,
            "num_speculative_tokens": 3,
        },
    )

    draft_model = _find_draft_model(llm)
    captured: Dict[str, Any] = {"hook_attached": draft_model is not None, "aux_calls": [], "logit_calls": []}

    handles = []
    if draft_model is not None:
        print(f"[PARITY-VLLM] Attached hooks to live draft model: {type(draft_model).__name__}", flush=True)
        orig_combine = draft_model.combine_hidden_states
        orig_logits = draft_model.compute_logits

        def _wrapped_combine(hidden_states: torch.Tensor):
            if len(captured["aux_calls"]) < 3:
                captured["aux_calls"].append(hidden_states.detach().cpu().clone())
            return orig_combine(hidden_states)

        def _wrapped_logits(hidden_states: torch.Tensor):
            out = orig_logits(hidden_states)
            if out is not None and len(captured["logit_calls"]) < 4:
                topv, topi = torch.topk(out[-1].float(), k=5)
                captured["logit_calls"].append({
                    "shape": list(out.shape),
                    "last_top5_ids": topi.detach().cpu().tolist(),
                    "last_top5_vals": [round(float(x), 4) for x in topv.detach().cpu().tolist()],
                })
            return out

        draft_model.combine_hidden_states = _wrapped_combine
        draft_model.compute_logits = _wrapped_logits
    else:
        print("[PARITY-VLLM] WARNING: Could not locate in-process draft_model; capturing output & metrics only.", flush=True)

    sp = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=24, ignore_eos=False)
    res = llm.generate([PARITY_PROMPT], sp, use_tqdm=False)[0]

    # Collect accepted draft metrics
    spec_metrics = {}
    try:
        for m in llm.get_metrics():
            name = getattr(m, "name", "")
            if "spec_decode" in name and hasattr(m, "value"):
                spec_metrics[name] = float(m.value)
    except Exception:
        pass

    payload = {
        "prompt": PARITY_PROMPT,
        "prompt_token_ids": list(res.prompt_token_ids),
        "generated_token_ids": list(res.outputs[0].token_ids),
        "hook_attached": captured["hook_attached"],
        "n_aux_calls": len(captured["aux_calls"]),
        # First call to combine_hidden_states receives prefill aux hidden states [P, 3*4096]!
        "prefill_aux_hidden_states": captured["aux_calls"][0] if captured["aux_calls"] else None,
        "logit_calls": captured["logit_calls"],
        "spec_metrics": spec_metrics,
    }
    torch.save(payload, out_pt)
    print(
        f"[PARITY-VLLM] Saved {out_pt}: hook={payload['hook_attached']}, "
        f"prefill_aux_shape={tuple(payload['prefill_aux_hidden_states'].shape) if payload['prefill_aux_hidden_states'] is not None else None}, "
        f"first_draft_top5={payload['logit_calls'][0]['last_top5_ids'] if payload['logit_calls'] else None}, "
        f"spec_metrics={spec_metrics}",
        flush=True,
    )

    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
