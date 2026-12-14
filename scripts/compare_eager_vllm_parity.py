"""Compare live vLLM captured `[h_12, h_24, h_35]` aux tensors & first draft token against Eager PyTorch."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

CODE_ROOT = Path(os.environ.get("FLASH_CODE_DIR", "/content/flash_v2/code"))
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from flash_tr.config import FlashHeadConfig
from flash_tr.modeling.flash_head import FlashHead, extract_target_features_with_hooks
from flash_tr.modeling.vocab_mapping import build_frequency_ranked_mapping


MODEL_ID = "BILGEM-AI/Bilge-9B-base"


def main() -> None:
    parity_pt = Path(os.environ["PARITY_PT"])
    ckpt_path = Path(os.environ["PARITY_CKPT"])
    counts_path = Path(os.environ["PARITY_COUNTS"])
    out_json = Path(os.environ["PARITY_OUT_JSON"])

    vp = torch.load(parity_pt, map_location="cpu", weights_only=False)
    t_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0").eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fcfg = FlashHeadConfig.from_dict(ckpt["config"])
    head = FlashHead(fcfg).to(device="cuda:0", dtype=torch.bfloat16).eval()
    head.load_state_dict(ckpt["head_state_dict"])

    raw_cnt = json.loads(counts_path.read_text(encoding="utf-8"))
    vm32 = build_frequency_ranked_mapping(
        Counter({int(k): int(v) for k, v in raw_cnt.items()}), fcfg.vocab_size, 32000, always_include=(0, 1, 2)
    )
    W32 = vm32.slice_lm_head(t_model.lm_head.weight)

    pids = torch.tensor([vp["prompt_token_ids"]], dtype=torch.long, device="cuda:0")
    P = pids.shape[1]
    with torch.inference_mode():
        pos = torch.arange(P, device="cuda:0", dtype=torch.long).unsqueeze(0)
        aux_e, z_ntp_e, _ = extract_target_features_with_hooks(
            t_model, pids, fcfg.aux_layer_ids, position_ids=pos, no_grad=True
        )
        t0_eager = int(F.linear(z_ntp_e[:, -1:, :], t_model.lm_head.weight)[0, 0].argmax().item())
        sync_ids = torch.tensor([vp["prompt_token_ids"][1:] + [t0_eager]], dtype=torch.long, device="cuda:0")
        sync_pos = torch.arange(1, P + 1, device="cuda:0", dtype=torch.long).unsqueeze(0)
        _, z_step, _ = head.step_decode(
            sync_ids, aux_e, t_model.model.embed_tokens, sync_pos, past_key_value=None, is_fused=False
        )
        d0_logits = F.linear(z_step[:, -1:, :], W32)[0, 0].float()
        topv_e, topi_e = torch.topk(d0_logits, k=5)
        top5_e_target = [int(vm32.draft_to_target(torch.tensor(i)).item()) for i in topi_e.cpu().tolist()]

    report = {
        "prompt": vp["prompt"],
        "prompt_len": P,
        "aux_layer_ids": list(fcfg.aux_layer_ids),
        "vllm_hook_attached": vp["hook_attached"],
        "vllm_first_target_token": vp["generated_token_ids"][0] if vp["generated_token_ids"] else None,
        "eager_first_target_token": t0_eager,
        "target_t0_exact_match": (vp["generated_token_ids"][0] == t0_eager) if vp["generated_token_ids"] else False,
        "eager_first_draft_top5_ids": top5_e_target,
        "eager_first_draft_top5_vals": [round(float(x), 4) for x in topv_e.cpu().tolist()],
        "vllm_logit_calls": vp["logit_calls"],
        "vllm_spec_metrics_on_probe": vp["spec_metrics"],
        "aux_tensor_comparison": None,
    }

    if vp["logit_calls"]:
        v_d0 = vp["logit_calls"][0]["last_top5_ids"][0]
        report["vllm_first_draft_d0"] = v_d0
        report["eager_first_draft_d0"] = top5_e_target[0]
        report["first_draft_d0_exact_match"] = v_d0 == top5_e_target[0]
        report["top5_overlap_count"] = len(set(top5_e_target) & set(vp["logit_calls"][0]["last_top5_ids"]))

    if vp["prefill_aux_hidden_states"] is not None:
        v_aux = vp["prefill_aux_hidden_states"].float()
        e_aux = aux_e[0].detach().cpu().float()
        v_last, e_last = v_aux[-1], e_aux[-1]
        per_layer = {}
        for idx_l, lid in enumerate(fcfg.aux_layer_ids):
            sl = slice(idx_l * 4096, (idx_l + 1) * 4096)
            vl, el = v_last[sl], e_last[sl]
            diff = (vl - el).abs()
            cos = float(F.cosine_similarity(vl.unsqueeze(0), el.unsqueeze(0)).item())
            rel_l2 = float((vl - el).norm().item() / max(1e-12, float(el.norm().item())))
            per_layer[f"layer_{lid}"] = {
                "max_abs_diff": round(float(diff.max().item()), 5),
                "mean_abs_diff": round(float(diff.mean().item()), 5),
                "rel_l2_diff": round(rel_l2, 6),
                "cosine_similarity": round(cos, 6),
                "vllm_norm": round(float(vl.norm().item()), 3),
                "eager_norm": round(float(el.norm().item()), 3),
            }
        report["aux_tensor_comparison"] = {
            "vllm_prefill_aux_shape": list(v_aux.shape),
            "eager_prefill_aux_shape": list(e_aux.shape),
            "position_compared": "last_prompt_token (-1)",
            "per_tap_layer": per_layer,
        }

    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[PARITY-COMPARE]", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
