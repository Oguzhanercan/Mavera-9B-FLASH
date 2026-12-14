"""Phase B Worker: Full Official Release Benchmark Suite in Batched Native vLLM.

Evaluates a single engine configuration (`ar`, `flash16k`, or `flash32k`) under
locked greedy settings (`temperature=0.0`, `repetition_penalty=1.0`, BF16,
`BILGEM-AI/Bilge-9B-base`) on the COMPLETE official test/validation sets:

  1. BILGEM-AI/GSM8K-TR          (split="test",       N=1,319) — Active generative + spec counters
  2. BILGEM-AI/ARC-Challenge-TR  (split="test",       N=1,172) — (A) Backbone log-lik acc_norm AND (B) Active generative MC
  3. BILGEM-AI/Hellaswag-TR      (split="validation", N=1,554) — (A) Backbone log-lik acc_norm AND (B) Active generative MC
  4. BILGEM-AI/PIQA-TR           (split="validation", N=1,838) — (A) Backbone log-lik acc_norm AND (B) Active generative MC
  5. openai/openai_humaneval     (split="test",       N=164)   — Active generative + sandboxed exec pass@1
  6. google-research-datasets/mbpp (config="full", split="test", N=500, 3-shot from split="prompt") — Active generative + sandboxed exec pass@1
  7. SQL-Exec TR+EN              (sql_exec_eval.jsonl, N=60)   — Active generative + SQLite exec accuracy

Persists every per-item JSONL and summary incrementally immediately after each benchmark.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import transformers
import vllm
from datasets import load_dataset
from vllm import LLM, SamplingParams


MODEL_ID = "BILGEM-AI/Bilge-9B-base"
LETTERS = ["A", "B", "C", "D", "E"]


# ---------------------------------------------------------------------------
# Few-shot templates (reproducible, identical across AR and FLASH-TR)
# ---------------------------------------------------------------------------

GSM8K_FEWSHOT_PREFIX = """Soru: Ali'nin 12 elması var. 5 tanesini yedi, sonra marketten 8 elma daha aldı. Ali'nin kaç elması var?
Çözüm: Ali'nin başlangıçta 12 elması vardı. 5 tanesini yiyince 12 - 5 = 7 elması kaldı. 8 elma daha alınca 7 + 8 = 15 elması oldu.
#### 15

Soru: Bir kitaplıkta 4 raf var ve her rafta 15 kitap bulunuyor. Toplam 18 kitap ödünç verilirse kitaplıkta kaç kitap kalır?
Çözüm: Başlangıçta 4 * 15 = 60 kitap vardır. 18 kitap ödünç verilince 60 - 18 = 42 kitap kalır.
#### 42

Soru: Bir mağazada tanesi 45 TL olan gömleklerden 3 tane alan Selin, kasiyere 200 TL veriyor. Kaç TL para üstü alır?
Çözüm: 3 gömleğin tutarı 3 * 45 = 135 TL'dir. Para üstü 200 - 135 = 65 TL olur.
#### 65

"""

ARC_GEN_FEWSHOT_PREFIX = """Aşağıdaki çoktan seçmeli soruların doğru şıkkını (A, B, C veya D) seçiniz.

Soru: Bitkilerin güneş ışığını kullanarak besin üretmesine ne ad verilir?
A) Solunum
B) Fotosentez
C) Buharlaşma
D) Sindirim
Doğru cevap: B

Soru: Suyun deniz seviyesinde kaynama noktası kaç santigrat derecedir?
A) 0
B) 50
C) 100
D) 212
Doğru cevap: C

Soru: Dünya'nın kendi ekseni etrafında bir tam dönüşü ne kadar sürer?
A) 24 saat
B) 7 gün
C) 30 gün
D) 365 gün
Doğru cevap: A

"""

HELLASWAG_GEN_FEWSHOT_PREFIX = """Aşağıdaki metnin en mantıklı devamını (A, B, C veya D) seçiniz.

Metin: Bir aşçı tencereye su koyup ocağı yakar. Su kaynamaya başlayınca
A) tencereyi buzdolabına kaldırır ve uyur.
B) makarnayı kaynayan suya ekler ve karıştırır.
C) tencereyi ters çevirip tezgaha vurur.
D) ocağın üstüne kitapları dizer.
En uygun devam: B

Metin: Çocuk okuldan eve döndüğünde ellerinin çamur içinde olduğunu görür. Hemen banyoya gider ve
A) ellerini sabun ve suyla iyice yıkar.
B) yatağın üzerine çamurlu elleriyle uzanır.
C) ayakkabılarını mutfak masasına koyar.
D) televizyon kumandasını pencereden atar.
En uygun devam: A

Metin: Kütüphanede sessizce ders çalışan öğrencilerden biri yüksek sesle konuşmaya başlar. Görevli yanına gelerek
A) yüksek sesle şarkı söylemeye başlar.
B) tüm ışıkları kapatıp kapıyı kilitler.
C) masadaki kitapları yere döker.
D) diğer öğrencileri rahatsız etmemesi için sessiz olmasını rica eder.
En uygun devam: D

"""

PIQA_GEN_FEWSHOT_PREFIX = """Aşağıdaki hedefe ulaşmak için en uygun çözümü (A veya B) seçiniz.

Hedef: Soğuk bir kış gününde ellerini ısıtmak.
A) Ellerini buzlu suya sokmak.
B) Kalın eldiven giymek veya ellerini birbirine sürtmek.
En uygun çözüm: B

Hedef: Bir kağıt sayfasını iki eşit parçaya bölmek.
A) Kağıdı ortadan katlayıp makasla kat izinden kesmek.
B) Kağıdı suya batırıp fırında kurutmak.
En uygun çözüm: A

Hedef: Kahveyi tatlandırmak.
A) Kahveye bir çay kaşığı tuz eklemek.
B) Kahveye bir çay kaşığı şeker ekleyip karıştırmak.
En uygun çözüm: B

"""


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _normalize_number(s: str) -> Optional[str]:
    s = s.strip().replace(",", "").replace(" ", "")
    s = re.sub(r"[^0-9.\-]", "", s)
    if not s or s in ("-", ".", "-."):
        return None
    try:
        val = float(s)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.6g}"
    except ValueError:
        return None


def score_gsm8k_answer(text: str, gold: Any) -> bool:
    gold_norm = _normalize_number(str(gold))
    if gold_norm is None:
        return False
    m = re.search(r"####\s*([\-0-9.,]+)", text)
    if m:
        pred = _normalize_number(m.group(1))
        if pred is not None:
            return pred == gold_norm
    nums = re.findall(r"[\-]?\d+(?:[.,]\d+)?", text)
    if nums:
        pred = _normalize_number(nums[-1])
        return pred == gold_norm
    return False


def extract_mc_letter(text: str, valid_letters: Sequence[str]) -> Optional[str]:
    s = text.strip()
    if not s:
        return None
    # First non-space token or letter followed by separator
    pat = r"\b([" + "".join(valid_letters) + r"])\b"
    m = re.match(r"^\s*(?:Cevap[:\s]*)?([" + "".join(valid_letters) + r"])(?:\)|\b|\.|:|$)", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(pat, s.upper())
    if m2:
        return m2.group(1).upper()
    return None


def extract_sql_query(text: str) -> str:
    m = re.search(r"(SELECT\b[^;]+;?)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        q = m.group(1).strip()
        if not q.endswith(";"):
            q += ";"
        return q
    return text.strip().split("\n\n")[0].strip()


def _run_python_sandbox(code: str, timeout_s: float = 5.0) -> Tuple[bool, bool, str]:
    """Execute Python code in an isolated subprocess with strict timeout & memory limit."""
    wrapper = (
        "import resource, signal\n"
        "try:\n"
        "    resource.setrlimit(resource.RLIMIT_AS, (1024*1024*1024, 1024*1024*1024))\n"
        "except Exception:\n"
        "    pass\n"
        + code
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(wrapper)
        fname = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", fname],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode == 0:
            return True, False, ""
        err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().splitlines()
        return False, False, (err[-1][:180] if err else f"rc={proc.returncode}")
    except subprocess.TimeoutExpired:
        return False, True, "timeout"
    except Exception as e:
        return False, False, f"runner_err:{str(e)[:120]}"
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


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


def _spec_delta(before: Dict[str, float], after: Dict[str, float]) -> Dict[str, Any]:
    dr = after.get("vllm:spec_decode_num_drafts", 0.0) - before.get("vllm:spec_decode_num_drafts", 0.0)
    dtok = after.get("vllm:spec_decode_num_draft_tokens", 0.0) - before.get("vllm:spec_decode_num_draft_tokens", 0.0)
    ac = after.get("vllm:spec_decode_num_accepted_tokens", 0.0) - before.get("vllm:spec_decode_num_accepted_tokens", 0.0)
    return {
        "spec_active": bool(ac > 0),
        "spec_drafts": int(round(dr)),
        "spec_draft_tokens": int(round(dtok)),
        "spec_accepted_tokens": int(round(ac)),
        "mean_accepted_per_draft": round(ac / max(1.0, dr), 4) if dr > 0 else 0.0,
        "mean_committed_per_pass": round(1.0 + ac / max(1.0, dr), 4) if dr > 0 else 1.0,
    }


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    tmp.replace(path)


def _save_summary(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Log-likelihood MC scoring via vLLM prompt_logprobs=1 (chunked)
# ---------------------------------------------------------------------------

def _score_mc_loglik_vllm(
    llm: LLM,
    tokenizer: Any,
    items: Sequence[Tuple[str, List[str], int]],
    *,
    chunk_size: int = 512,
) -> Dict[str, Any]:
    """Compute standard lm-eval acc_norm (char-normalized), acc_raw, and acc_tok_mean via vLLM prompt_logprobs."""
    flat_inputs: List[Dict[str, Any]] = []
    flat_meta: List[Tuple[int, int, int, int]] = []  # (item_i, choice_j, cont_start, char_len)

    for i, (ctx, choices, _) in enumerate(items):
        ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
        for j, ch in enumerate(choices):
            full_ids = tokenizer.encode(ctx + ch, add_special_tokens=False)
            cont_start = max(1, min(len(ctx_ids), len(full_ids) - 1))
            flat_inputs.append({"prompt_token_ids": full_ids})
            flat_meta.append((i, j, cont_start, max(1, len(ch.strip()))))

    sp = SamplingParams(
        temperature=0.0,
        repetition_penalty=1.0,
        max_tokens=1,
        prompt_logprobs=1,
        ignore_eos=False,
    )

    scores_raw: Dict[Tuple[int, int], float] = {}
    scores_norm: Dict[Tuple[int, int], float] = {}
    scores_tok: Dict[Tuple[int, int], float] = {}

    t0 = time.perf_counter()
    for start in range(0, len(flat_inputs), chunk_size):
        chunk_in = flat_inputs[start : start + chunk_size]
        chunk_meta = flat_meta[start : start + chunk_size]
        outs = llm.generate(chunk_in, sp, use_tqdm=False)
        for out, (item_i, choice_j, cont_start, char_len) in zip(outs, chunk_meta):
            pids = out.prompt_token_ids
            plps = out.prompt_logprobs
            if plps is None or len(pids) <= cont_start:
                s_lp = -1e9
                n_tok = 1
            else:
                s_lp = 0.0
                n_tok = 0
                for pos in range(cont_start, len(pids)):
                    d_pos = plps[pos]
                    if d_pos is None:
                        continue
                    tid = pids[pos]
                    entry = d_pos.get(tid)
                    if entry is None:
                        continue
                    lp_val = entry if isinstance(entry, float) else float(entry.logprob)
                    s_lp += lp_val
                    n_tok += 1
                if n_tok == 0:
                    s_lp = -1e9
                    n_tok = 1
            scores_raw[(item_i, choice_j)] = s_lp
            scores_norm[(item_i, choice_j)] = s_lp / char_len
            scores_tok[(item_i, choice_j)] = s_lp / n_tok
    elapsed = time.perf_counter() - t0

    records = []
    ok_norm = 0
    ok_raw = 0
    ok_tok = 0
    for i, (_, choices, gold_idx) in enumerate(items):
        pred_norm = max(range(len(choices)), key=lambda j: scores_norm[(i, j)])
        pred_raw = max(range(len(choices)), key=lambda j: scores_raw[(i, j)])
        pred_tok = max(range(len(choices)), key=lambda j: scores_tok[(i, j)])
        c_norm = pred_norm == gold_idx
        c_raw = pred_raw == gold_idx
        c_tok = pred_tok == gold_idx
        ok_norm += int(c_norm)
        ok_raw += int(c_raw)
        ok_tok += int(c_tok)
        records.append({
            "idx": i,
            "gold_idx": gold_idx,
            "pred_norm": pred_norm,
            "pred_raw": pred_raw,
            "pred_tok": pred_tok,
            "ok": c_norm,
            "ok_raw": c_raw,
            "ok_tok_mean": c_tok,
        })

    n = len(items)
    lo, hi = wilson_ci(ok_norm, n)
    return {
        "n_samples": n,
        "acc_norm": ok_norm / max(1, n),
        "acc_raw": ok_raw / max(1, n),
        "acc_tok_mean": ok_tok / max(1, n),
        "correct_norm": ok_norm,
        "ci95_low": lo,
        "ci95_high": hi,
        "elapsed_sec": round(elapsed, 2),
        "records": records,
    }


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------

def run_gsm8k_tr(llm: LLM, out_dir: Path, cfg_tag: str, limit: int = 0) -> Dict[str, Any]:
    ds = load_dataset("BILGEM-AI/GSM8K-TR", split="test")
    n = min(len(ds), limit) if limit > 0 else len(ds)
    prompts = [f"{GSM8K_FEWSHOT_PREFIX}Soru: {ds[i]['question translated'].strip()}\nÇözüm:" for i in range(n)]
    sp = SamplingParams(
        temperature=0.0,
        repetition_penalty=1.0,
        max_tokens=320,
        stop=["\nSoru:", "\n\nSoru:"],
        ignore_eos=False,
    )

    # First-batch throughput probe (first 100 items) before running remainder
    probe_n = min(100, n)
    mb_all = _extract_spec_metrics(llm)
    t_p0 = time.perf_counter()
    outs_probe = llm.generate(prompts[:probe_n], sp, use_tqdm=False)
    dt_probe = time.perf_counter() - t_p0
    probe_toks = sum(len(o.outputs[0].token_ids) for o in outs_probe)
    probe_tps = probe_toks / max(1e-9, dt_probe)
    est_rem_s = (n - probe_n) / probe_n * dt_probe
    print(f"[BENCH:{cfg_tag}] GSM8K-TR first-{probe_n} probe: {probe_toks} tok in {dt_probe:.1f}s "
          f"({probe_tps:.1f} tok/s) | Est. remaining {n - probe_n} items: {est_rem_s:.1f}s", flush=True)

    t_r0 = time.perf_counter()
    outs_rest = llm.generate(prompts[probe_n:], sp, use_tqdm=False) if n > probe_n else []
    dt_total = (time.perf_counter() - t_r0) + dt_probe
    ma_all = _extract_spec_metrics(llm)
    spec_info = _spec_delta(mb_all, ma_all)

    all_outs = list(outs_probe) + list(outs_rest)
    records = []
    correct = 0
    truncated = 0
    total_gen_toks = 0
    for i, out in enumerate(all_outs):
        text = out.outputs[0].text
        gids = list(out.outputs[0].token_ids)
        nt = len(gids)
        total_gen_toks += nt
        trunc = (out.outputs[0].finish_reason == "length") or (nt >= 320)
        truncated += int(trunc)
        cut = text.split("\nSoru:")[0].split("\n\nSoru:")[0]
        gold = ds[i]["gold_answer"]
        ok = score_gsm8k_answer(cut, gold)
        correct += int(ok)
        records.append({
            "idx": i,
            "gold": str(gold),
            "ok": ok,
            "gen_tokens": nt,
            "truncated": trunc,
            "finish_reason": out.outputs[0].finish_reason,
            "output": cut[:800],
        })

    _write_jsonl(out_dir / f"per_item_gsm8k_tr_{cfg_tag}.jsonl", records)
    lo, hi = wilson_ci(correct, n)
    res = {
        "benchmark": "gsm8k_tr",
        "dataset": "BILGEM-AI/GSM8K-TR",
        "split": "test",
        "eval_type": "generative_active_spec",
        "protocol": "bilge_3shot_tr_greedy_max320",
        "n_samples": n,
        "correct": correct,
        "score": round(correct / max(1, n), 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "mean_gen_tokens": round(total_gen_toks / max(1, n), 2),
        "truncation_rate": round(truncated / max(1, n), 6),
        "elapsed_sec": round(dt_total, 2),
        "throughput_tok_s": round(total_gen_toks / max(1e-9, dt_total), 2),
        "probe_100_tok_s": round(probe_tps, 2),
        **spec_info,
    }
    print(f"[BENCH:{cfg_tag}] GSM8K-TR DONE: {correct}/{n} ({100*res['score']:.2f}%) | "
          f"trunc={100*res['truncation_rate']:.2f}% | {dt_total:.1f}s ({res['throughput_tok_s']:.0f} tok/s) | "
          f"spec_acc={spec_info['spec_accepted_tokens']} (avg {spec_info['mean_accepted_per_draft']:.2f})", flush=True)
    return res


def run_mc_benchmark_pair(
    llm: LLM,
    tokenizer: Any,
    bench_key: str,
    dataset_id: str,
    split: str,
    ll_items: List[Tuple[str, List[str], int]],
    gen_prompts: List[str],
    gen_golds: List[str],
    valid_letters_list: List[List[str]],
    stop_seqs: List[str],
    out_dir: Path,
    cfg_tag: str,
    run_loglik: bool,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    # (A) Standard Backbone Log-Likelihood Evaluation (bypasses speculative decoding)
    ll_summary: Optional[Dict[str, Any]] = None
    if run_loglik:
        try:
            ll_res = _score_mc_loglik_vllm(llm, tokenizer, ll_items, chunk_size=512)
            _write_jsonl(out_dir / f"per_item_{bench_key}_loglik_{cfg_tag}.jsonl", ll_res["records"])
            ll_summary = {
                "benchmark": f"{bench_key}_loglik",
                "dataset": dataset_id,
                "split": split,
                "eval_type": "backbone_loglik_acc_norm",
                "protocol": "vllm_prompt_logprobs_char_acc_norm",
                "note": "Log-likelihood scoring bypasses speculative generation; verifies frozen backbone equivalence.",
                "n_samples": ll_res["n_samples"],
                "correct": ll_res["correct_norm"],
                "score": round(ll_res["acc_norm"], 6),
                "acc_raw": round(ll_res["acc_raw"], 6),
                "acc_tok_mean": round(ll_res["acc_tok_mean"], 6),
                "ci95_low": round(ll_res["ci95_low"], 6),
                "ci95_high": round(ll_res["ci95_high"], 6),
                "elapsed_sec": ll_res["elapsed_sec"],
            }
            print(f"[BENCH:{cfg_tag}] {bench_key} LOGLIK DONE: {ll_res['correct_norm']}/{ll_res['n_samples']} "
                  f"(acc_norm={100*ll_res['acc_norm']:.2f}%, acc_raw={100*ll_res['acc_raw']:.2f}%, "
                  f"acc_tok={100*ll_res['acc_tok_mean']:.2f}%) in {ll_res['elapsed_sec']:.1f}s", flush=True)
        except Exception as e:
            ll_summary = {
                "benchmark": f"{bench_key}_loglik",
                "dataset": dataset_id,
                "split": split,
                "eval_type": "backbone_loglik_acc_norm",
                "status": "unsupported_under_config",
                "error": f"{type(e).__name__}: {e}",
            }
            print(f"[BENCH:{cfg_tag}] {bench_key} LOGLIK skipped/unsupported: {ll_summary['error']}", flush=True)

    # (B) End-to-End Generated-Answer MC Evaluation WITH ACTIVE SPECULATIVE DECODING
    sp = SamplingParams(
        temperature=0.0,
        repetition_penalty=1.0,
        max_tokens=16,
        stop=stop_seqs,
        ignore_eos=False,
    )
    mb = _extract_spec_metrics(llm)
    t0 = time.perf_counter()
    outs = llm.generate(gen_prompts, sp, use_tqdm=False)
    dt = time.perf_counter() - t0
    ma = _extract_spec_metrics(llm)
    spec_info = _spec_delta(mb, ma)

    records = []
    correct = 0
    truncated = 0
    unparsed = 0
    total_tok = 0
    for i, (out, gold_let, vlets) in enumerate(zip(outs, gen_golds, valid_letters_list)):
        txt = out.outputs[0].text
        nt = len(out.outputs[0].token_ids)
        total_tok += nt
        trunc = (out.outputs[0].finish_reason == "length") or (nt >= 16)
        truncated += int(trunc)
        pred_let = extract_mc_letter(txt, vlets)
        if pred_let is None:
            unparsed += 1
        ok = (pred_let == gold_let)
        correct += int(ok)
        records.append({
            "idx": i,
            "gold": gold_let,
            "pred": pred_let,
            "ok": ok,
            "gen_tokens": nt,
            "truncated": trunc,
            "output": txt[:120],
        })

    n = len(gen_prompts)
    _write_jsonl(out_dir / f"per_item_{bench_key}_gen_{cfg_tag}.jsonl", records)
    lo, hi = wilson_ci(correct, n)
    gen_summary = {
        "benchmark": f"{bench_key}_gen",
        "dataset": dataset_id,
        "split": split,
        "eval_type": "generative_mc_active_spec",
        "protocol": "3shot_tr_letter_generation_max16",
        "n_samples": n,
        "correct": correct,
        "score": round(correct / max(1, n), 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "unparsed_rate": round(unparsed / max(1, n), 6),
        "mean_gen_tokens": round(total_tok / max(1, n), 2),
        "truncation_rate": round(truncated / max(1, n), 6),
        "elapsed_sec": round(dt, 2),
        "throughput_tok_s": round(total_tok / max(1e-9, dt), 2),
        **spec_info,
    }
    print(f"[BENCH:{cfg_tag}] {bench_key} GEN-MC DONE: {correct}/{n} ({100*gen_summary['score']:.2f}%) | "
          f"unparsed={unparsed} | {dt:.1f}s | spec_acc={spec_info['spec_accepted_tokens']} "
          f"(avg {spec_info['mean_accepted_per_draft']:.2f})", flush=True)
    return ll_summary, gen_summary


def run_humaneval(llm: LLM, out_dir: Path, cfg_tag: str) -> Dict[str, Any]:
    ds = load_dataset("openai/openai_humaneval", split="test")
    n = len(ds)
    prompts = [ds[i]["prompt"] for i in range(n)]
    sp = SamplingParams(
        temperature=0.0,
        repetition_penalty=1.0,
        max_tokens=384,
        stop=["\ndef ", "\nclass ", "\nif __name__", "\n#"],
        ignore_eos=False,
    )
    mb = _extract_spec_metrics(llm)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    dt_gen = time.perf_counter() - t0
    ma = _extract_spec_metrics(llm)
    spec_info = _spec_delta(mb, ma)

    # Execute tests in parallel sandboxed subprocesses (8 workers)
    t_ex0 = time.perf_counter()
    exec_jobs = []
    for i, out in enumerate(outs):
        comp = out.outputs[0].text
        for cut_tok in ("\nprint(", "\nassert "):
            if cut_tok in comp:
                comp = comp.split(cut_tok)[0]
        row = ds[i]
        full_code = row["prompt"] + comp + "\n\n" + row["test"] + f"\ncheck({row['entry_point']})\n"
        exec_jobs.append((i, row["task_id"], comp, out, full_code))

    def _eval_one(job: Tuple[int, str, str, Any, str]) -> Dict[str, Any]:
        idx, tid, comp, out, full_code = job
        ok, is_to, err = _run_python_sandbox(full_code, timeout_s=5.0)
        nt = len(out.outputs[0].token_ids)
        trunc = (out.outputs[0].finish_reason == "length") or (nt >= 384)
        return {
            "idx": idx,
            "task_id": tid,
            "ok": ok,
            "timeout": is_to,
            "error": err,
            "gen_tokens": nt,
            "truncated": trunc,
            "completion": comp[:1200],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        records = list(ex.map(_eval_one, exec_jobs))
    dt_exec = time.perf_counter() - t_ex0

    _write_jsonl(out_dir / f"per_item_humaneval_{cfg_tag}.jsonl", records)
    correct = sum(int(r["ok"]) for r in records)
    timeouts = sum(int(r["timeout"]) for r in records)
    truncated = sum(int(r["truncated"]) for r in records)
    total_tok = sum(r["gen_tokens"] for r in records)
    lo, hi = wilson_ci(correct, n)

    res = {
        "benchmark": "humaneval",
        "dataset": "openai/openai_humaneval",
        "split": "test",
        "eval_type": "generative_code_exec_active_spec",
        "protocol": "zero_shot_greedy_pass1_sandbox5s",
        "n_samples": n,
        "correct": correct,
        "score": round(correct / max(1, n), 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "failures": n - correct,
        "timeouts": timeouts,
        "mean_gen_tokens": round(total_tok / max(1, n), 2),
        "truncation_rate": round(truncated / max(1, n), 6),
        "elapsed_gen_sec": round(dt_gen, 2),
        "elapsed_exec_sec": round(dt_exec, 2),
        "throughput_tok_s": round(total_tok / max(1e-9, dt_gen), 2),
        **spec_info,
    }
    print(f"[BENCH:{cfg_tag}] HumanEval DONE: {correct}/{n} pass@1={100*res['score']:.2f}% | "
          f"timeouts={timeouts} | gen={dt_gen:.1f}s exec={dt_exec:.1f}s | "
          f"spec_acc={spec_info['spec_accepted_tokens']} (avg {spec_info['mean_accepted_per_draft']:.2f})", flush=True)
    return res


def run_mbpp(llm: LLM, out_dir: Path, cfg_tag: str) -> Dict[str, Any]:
    ds_prompt = load_dataset("google-research-datasets/mbpp", "full", split="prompt")
    ds_test = load_dataset("google-research-datasets/mbpp", "full", split="test")

    # Standard 3-shot prompt from official `prompt` split (indices 0, 1, 2; disjoint from `test`)
    fewshot_blocks = []
    for k in range(3):
        ex = ds_prompt[k]
        tests_str = "\n".join(ex["test_list"])
        fewshot_blocks.append(
            f"# Task: {ex['text'].strip()}\n"
            f"# Tests:\n{tests_str}\n"
            f"```python\n{ex['code'].strip()}\n```\n"
        )
    prefix = "\n".join(fewshot_blocks) + "\n"

    n = len(ds_test)
    prompts = []
    for i in range(n):
        row = ds_test[i]
        tests_str = "\n".join(row["test_list"])
        prompts.append(
            f"{prefix}# Task: {row['text'].strip()}\n"
            f"# Tests:\n{tests_str}\n"
            f"```python\n"
        )

    sp = SamplingParams(
        temperature=0.0,
        repetition_penalty=1.0,
        max_tokens=384,
        stop=["```", "\n# Task:"],
        ignore_eos=False,
    )
    mb = _extract_spec_metrics(llm)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    dt_gen = time.perf_counter() - t0
    ma = _extract_spec_metrics(llm)
    spec_info = _spec_delta(mb, ma)

    t_ex0 = time.perf_counter()
    exec_jobs = []
    for i, out in enumerate(outs):
        comp = out.outputs[0].text
        row = ds_test[i]
        setup = (row.get("test_setup_code") or "").strip()
        tests = "\n".join(row["test_list"])
        full_code = (setup + "\n" if setup else "") + comp + "\n\n" + tests + "\n"
        exec_jobs.append((i, int(row["task_id"]), comp, out, full_code))

    def _eval_one(job: Tuple[int, int, str, Any, str]) -> Dict[str, Any]:
        idx, tid, comp, out, full_code = job
        ok, is_to, err = _run_python_sandbox(full_code, timeout_s=5.0)
        nt = len(out.outputs[0].token_ids)
        trunc = (out.outputs[0].finish_reason == "length") or (nt >= 384)
        return {
            "idx": idx,
            "task_id": tid,
            "ok": ok,
            "timeout": is_to,
            "error": err,
            "gen_tokens": nt,
            "truncated": trunc,
            "completion": comp[:1200],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        records = list(ex.map(_eval_one, exec_jobs))
    dt_exec = time.perf_counter() - t_ex0

    _write_jsonl(out_dir / f"per_item_mbpp_{cfg_tag}.jsonl", records)
    correct = sum(int(r["ok"]) for r in records)
    timeouts = sum(int(r["timeout"]) for r in records)
    truncated = sum(int(r["truncated"]) for r in records)
    total_tok = sum(r["gen_tokens"] for r in records)
    lo, hi = wilson_ci(correct, n)

    res = {
        "benchmark": "mbpp",
        "dataset": "google-research-datasets/mbpp",
        "split": "full/test",
        "eval_type": "generative_code_exec_active_spec",
        "protocol": "3shot_prompt_split_greedy_pass1_sandbox5s",
        "n_samples": n,
        "correct": correct,
        "score": round(correct / max(1, n), 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "failures": n - correct,
        "timeouts": timeouts,
        "mean_gen_tokens": round(total_tok / max(1, n), 2),
        "truncation_rate": round(truncated / max(1, n), 6),
        "elapsed_gen_sec": round(dt_gen, 2),
        "elapsed_exec_sec": round(dt_exec, 2),
        "throughput_tok_s": round(total_tok / max(1e-9, dt_gen), 2),
        **spec_info,
    }
    print(f"[BENCH:{cfg_tag}] MBPP DONE: {correct}/{n} pass@1={100*res['score']:.2f}% | "
          f"timeouts={timeouts} | gen={dt_gen:.1f}s exec={dt_exec:.1f}s | "
          f"spec_acc={spec_info['spec_accepted_tokens']} (avg {spec_info['mean_accepted_per_draft']:.2f})", flush=True)
    return res


def run_sql_exec(llm: LLM, sql_path: Path, out_dir: Path, cfg_tag: str) -> Dict[str, Any]:
    with sql_path.open("r", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    n = len(tasks)
    prompts = [t["prompt"] for t in tasks]
    sp = SamplingParams(
        temperature=0.0,
        repetition_penalty=1.0,
        max_tokens=160,
        stop=["\n\n"],
        ignore_eos=False,
    )
    mb = _extract_spec_metrics(llm)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.perf_counter() - t0
    ma = _extract_spec_metrics(llm)
    spec_info = _spec_delta(mb, ma)

    records = []
    correct = 0
    exec_valid = 0
    truncated = 0
    total_tok = 0
    for i, (task, out) in enumerate(zip(tasks, outs)):
        txt = out.outputs[0].text
        nt = len(out.outputs[0].token_ids)
        total_tok += nt
        trunc = (out.outputs[0].finish_reason == "length") or (nt >= 160)
        truncated += int(trunc)
        pred_sql = extract_sql_query(txt)
        gold_sql = task["gold_sql"]
        ok = False
        valid = False
        err_msg = ""
        try:
            conn = sqlite3.connect(":memory:")
            conn.executescript(task["schema_and_data_sql"])
            gold_rows = sorted(map(tuple, conn.execute(gold_sql).fetchall()))
            try:
                pred_rows = sorted(map(tuple, conn.execute(pred_sql).fetchall()))
                valid = True
                ok = pred_rows == gold_rows
            except Exception as e:
                err_msg = str(e)[:120]
            conn.close()
        except Exception as e:
            err_msg = f"setup_err:{str(e)[:100]}"
        exec_valid += int(valid)
        correct += int(ok)
        records.append({
            "idx": i,
            "task_id": task["task_id"],
            "ok": ok,
            "exec_valid": valid,
            "pred_sql": pred_sql[:300],
            "gold_sql": gold_sql,
            "error": err_msg,
            "gen_tokens": nt,
            "truncated": trunc,
        })

    _write_jsonl(out_dir / f"per_item_sql_exec_{cfg_tag}.jsonl", records)
    lo, hi = wilson_ci(correct, n)
    res = {
        "benchmark": "sql_exec_tr_en",
        "dataset": "artifacts/datasets/sql_exec_eval.jsonl",
        "split": "eval",
        "eval_type": "generative_sql_exec_active_spec",
        "protocol": "sqlite_execution_accuracy_greedy_max160",
        "n_samples": n,
        "correct": correct,
        "score": round(correct / max(1, n), 6),
        "exec_valid_rate": round(exec_valid / max(1, n), 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "failures": n - correct,
        "timeouts": 0,
        "mean_gen_tokens": round(total_tok / max(1, n), 2),
        "truncation_rate": round(truncated / max(1, n), 6),
        "elapsed_sec": round(dt, 2),
        "throughput_tok_s": round(total_tok / max(1e-9, dt), 2),
        **spec_info,
    }
    print(f"[BENCH:{cfg_tag}] SQL-Exec DONE: {correct}/{n} ({100*res['score']:.2f}%) | "
          f"valid={100*res['exec_valid_rate']:.1f}% | {dt:.1f}s | "
          f"spec_acc={spec_info['spec_accepted_tokens']} (avg {spec_info['mean_accepted_per_draft']:.2f})", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-tag", required=True)
    ap.add_argument("--spec-model", default="")
    ap.add_argument("--num-spec-tokens", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sql-path", required=True)
    ap.add_argument("--benchmarks", default="gsm8k,arc,hellaswag,piqa,humaneval,mbpp,sql")
    ap.add_argument("--limit-gsm8k", type=int, default=0)
    ap.add_argument("--skip-loglik", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = {x.strip() for x in args.benchmarks.split(",") if x.strip()}

    t_init0 = time.perf_counter()
    llm_kwargs: Dict[str, Any] = dict(
        model=MODEL_ID,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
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

    print(f"\n========== [RELEASE-BENCH] Starting config '{args.config_tag}' (spec={bool(args.spec_model)}) ==========", flush=True)
    llm = LLM(**llm_kwargs)
    tok = llm.get_tokenizer()
    init_s = time.perf_counter() - t_init0

    # Warmup
    _ = llm.generate(["Merhaba, nasılsın?"], SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=16), use_tqdm=False)

    summary_path = out_dir / f"summary_{args.config_tag}.json"
    summary: Dict[str, Any] = {
        "config_tag": args.config_tag,
        "model_id": MODEL_ID,
        "spec_model": args.spec_model or None,
        "num_spec_tokens": args.num_spec_tokens if args.spec_model else 0,
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "vllm_version": vllm.__version__,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        },
        "locked_sampling": {"temperature": 0.0, "repetition_penalty": 1.0},
        "init_s": round(init_s, 2),
        "benchmarks": {},
    }
    _save_summary(summary_path, summary)

    # 1. GSM8K-TR (full 1,319 or limited subset for batch-invariance check)
    if "gsm8k" in selected:
        summary["benchmarks"]["gsm8k_tr"] = run_gsm8k_tr(llm, out_dir, args.config_tag, limit=args.limit_gsm8k)
        _save_summary(summary_path, summary)

    # 2. ARC-Challenge-TR (full 1,172)
    if "arc" in selected:
        ds_arc = load_dataset("BILGEM-AI/ARC-Challenge-TR", split="test")
        ll_items, gen_prompts, gen_golds, vlets_list = [], [], [], []
        for i in range(len(ds_arc)):
            row = ds_arc[i]
            q_raw = row["question translated"].strip()
            ch = row["choices translated"]
            texts = [" " + t.strip() for t in ch["text"]]
            gold_idx = ch["label"].index(row["answerKey"])
            ll_items.append((f"Soru: {q_raw}\nCevap:", texts, gold_idx))

            opts = "\n".join(f"{LETTERS[j]}) {t.strip()}" for j, t in enumerate(ch["text"]))
            gen_prompts.append(f"{ARC_GEN_FEWSHOT_PREFIX}Soru: {q_raw}\n{opts}\nDoğru cevap:")
            gen_golds.append(LETTERS[gold_idx])
            vlets_list.append(LETTERS[: len(ch["text"])])
        ll_s, gen_s = run_mc_benchmark_pair(
            llm, tok, "arc_challenge_tr", "BILGEM-AI/ARC-Challenge-TR", "test",
            ll_items, gen_prompts, gen_golds, vlets_list, ["\nSoru:", "\n\n"],
            out_dir, args.config_tag, run_loglik=(not args.skip_loglik),
        )
        if ll_s is not None:
            summary["benchmarks"]["arc_challenge_tr_loglik"] = ll_s
        summary["benchmarks"]["arc_challenge_tr_gen"] = gen_s
        _save_summary(summary_path, summary)

    # 3. HellaSwag-TR (full 1,554)
    if "hellaswag" in selected:
        ds_hs = load_dataset("BILGEM-AI/Hellaswag-TR", split="validation")
        ll_items, gen_prompts, gen_golds, vlets_list = [], [], [], []
        for i in range(len(ds_hs)):
            row = ds_hs[i]
            ctx = row["question"].strip()
            ch_list = row["choices"]
            labels = [c["label"] for c in ch_list]
            texts = [" " + c["text"].strip() for c in ch_list]
            gold_idx = labels.index(row["answer"])
            ll_items.append((ctx, texts, gold_idx))

            opts = "\n".join(f"{LETTERS[j]}) {c['text'].strip()}" for j, c in enumerate(ch_list))
            gen_prompts.append(f"{HELLASWAG_GEN_FEWSHOT_PREFIX}Metin: {ctx}\n{opts}\nEn uygun devam:")
            gen_golds.append(LETTERS[gold_idx])
            vlets_list.append(LETTERS[: len(ch_list)])
        ll_s, gen_s = run_mc_benchmark_pair(
            llm, tok, "hellaswag_tr", "BILGEM-AI/Hellaswag-TR", "validation",
            ll_items, gen_prompts, gen_golds, vlets_list, ["\nMetin:", "\n\n"],
            out_dir, args.config_tag, run_loglik=(not args.skip_loglik),
        )
        if ll_s is not None:
            summary["benchmarks"]["hellaswag_tr_loglik"] = ll_s
        summary["benchmarks"]["hellaswag_tr_gen"] = gen_s
        _save_summary(summary_path, summary)

    # 4. PIQA-TR (full 1,838)
    if "piqa" in selected:
        ds_piqa = load_dataset("BILGEM-AI/PIQA-TR", split="validation")
        ll_items, gen_prompts, gen_golds, vlets_list = [], [], [], []
        for i in range(len(ds_piqa)):
            row = ds_piqa[i]
            goal = row["goal_tr"].strip()
            s1, s2 = row["sol1_tr"].strip(), row["sol2_tr"].strip()
            gold_idx = int(row["label"])
            ll_items.append((f"Hedef: {goal}\nÇözüm:", [" " + s1, " " + s2], gold_idx))

            gen_prompts.append(f"{PIQA_GEN_FEWSHOT_PREFIX}Hedef: {goal}\nA) {s1}\nB) {s2}\nEn uygun çözüm:")
            gen_golds.append(LETTERS[gold_idx])
            vlets_list.append(["A", "B"])
        ll_s, gen_s = run_mc_benchmark_pair(
            llm, tok, "piqa_tr", "BILGEM-AI/PIQA-TR", "validation",
            ll_items, gen_prompts, gen_golds, vlets_list, ["\nHedef:", "\n\n"],
            out_dir, args.config_tag, run_loglik=(not args.skip_loglik),
        )
        if ll_s is not None:
            summary["benchmarks"]["piqa_tr_loglik"] = ll_s
        summary["benchmarks"]["piqa_tr_gen"] = gen_s
        _save_summary(summary_path, summary)

    # 5. HumanEval (full 164)
    if "humaneval" in selected:
        summary["benchmarks"]["humaneval"] = run_humaneval(llm, out_dir, args.config_tag)
        _save_summary(summary_path, summary)

    # 6. MBPP (full 500)
    if "mbpp" in selected:
        summary["benchmarks"]["mbpp"] = run_mbpp(llm, out_dir, args.config_tag)
        _save_summary(summary_path, summary)

    # 7. SQL-Exec TR+EN (full 60)
    if "sql" in selected:
        summary["benchmarks"]["sql_exec_tr_en"] = run_sql_exec(llm, Path(args.sql_path), out_dir, args.config_tag)
        _save_summary(summary_path, summary)

    summary["total_elapsed_sec"] = round(time.perf_counter() - t_init0, 2)
    _save_summary(summary_path, summary)
    print(f"[RELEASE-BENCH] Completed config '{args.config_tag}' in {summary['total_elapsed_sec']:.1f}s!", flush=True)

    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
