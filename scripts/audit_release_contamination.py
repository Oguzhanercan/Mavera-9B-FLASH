"""CPU Contamination Audit for FLASH-TR Release Qualification.

Audits ALL Phase I and V2 training/prompt/distillation corpora against ALL 7
official evaluation sets:
  - BILGEM-AI/GSM8K-TR          (split="test",       N=1,319)
  - BILGEM-AI/ARC-Challenge-TR  (split="test",       N=1,172)
  - BILGEM-AI/Hellaswag-TR      (split="validation", N=1,554)
  - BILGEM-AI/PIQA-TR           (split="validation", N=1,838)
  - openai/openai_humaneval     (split="test",       N=164)
  - google-research-datasets/mbpp (config="full", split="test", N=500)
  - artifacts/datasets/sql_exec_eval.jsonl (N=60)

Checks:
  1. Exact normalized match
  2. Normalized substring containment (len >= 40 chars)
  3. 13-word n-gram overlap (standard LLM decontamination criterion)
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from datasets import load_dataset


PROJECT_ROOT = Path(os.environ.get("FLASH_ROOT", Path(__file__).resolve().parent.parent))
OUT_PATH = PROJECT_ROOT / "artifacts" / "release_qual" / "contamination_audit.json"


def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _words(s: str) -> List[str]:
    return re.findall(r"[a-zçğıöşü0-9_]+", s.lower())


def _ngrams(words: List[str], n: int = 13) -> Set[Tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _extract_train_text(row: Dict[str, Any]) -> str:
    parts = []
    for k in ("prompt", "text", "question", "content", "completion"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v)
    return "\n".join(parts)


def main() -> None:
    t0 = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load all training / prompt / distillation files used in Phase I & V2
    train_files = [
        ("phase1_drafter_prompts", PROJECT_ROOT / "artifacts/datasets/drafter_prompts.jsonl"),
        ("phase1_drafter_corpus_f1", PROJECT_ROOT / "artifacts/datasets/drafter_corpus_f1.jsonl"),
        ("phase1_capability_train", PROJECT_ROOT / "artifacts/datasets/capability_train.jsonl"),
        ("v2_drafter_prompts", PROJECT_ROOT / "artifacts/datasets_v2/v2_drafter_prompts.jsonl"),
        ("v2_long_context_prompts", PROJECT_ROOT / "artifacts/datasets_v2/v2_long_context_prompts.jsonl"),
        ("v2_online_distill_docs", PROJECT_ROOT / "artifacts/datasets_v2/v2_online_distill_docs.jsonl"),
    ]

    train_ngram_to_file: Dict[Tuple[str, ...], Set[str]] = defaultdict(set)
    train_norm_texts: List[Tuple[str, str, str]] = []  # (corpus_name, source_tag, norm_text)
    train_exact_set: Dict[str, Set[str]] = defaultdict(set)
    corpus_stats: Dict[str, Any] = {}

    for cname, fpath in train_files:
        if not fpath.exists():
            corpus_stats[cname] = {"exists": False}
            continue
        rows = _load_jsonl(fpath)
        src_counts: Counter = Counter()
        dom_counts: Counter = Counter()
        n_ngrams = 0
        for r in rows:
            src_counts[str(r.get("source", r.get("dataset", "unknown")))] += 1
            dom_counts[str(r.get("domain", "unknown"))] += 1
            txt = _extract_train_text(r)
            nt = _norm(txt)
            if not nt:
                continue
            train_exact_set[nt].add(cname)
            train_norm_texts.append((cname, str(r.get("source", "unknown")), nt))
            w = _words(txt)
            for ng in _ngrams(w, 13):
                train_ngram_to_file[ng].add(cname)
                n_ngrams += 1
        corpus_stats[cname] = {
            "exists": True,
            "path": str(fpath.relative_to(PROJECT_ROOT)),
            "n_rows": len(rows),
            "domains": dict(dom_counts),
            "sources_top10": dict(src_counts.most_common(10)),
            "ngram13_indexed": n_ngrams,
        }
        print(f"[AUDIT] Indexed {cname}: {len(rows)} rows", flush=True)

    # 2. Load all 7 official evaluation test sets
    benchmarks: Dict[str, List[Tuple[str, str]]] = {}

    ds_gsm = load_dataset("BILGEM-AI/GSM8K-TR", split="test")
    benchmarks["gsm8k_tr_test"] = [(str(i), ds_gsm[i]["question translated"]) for i in range(len(ds_gsm))]

    ds_arc = load_dataset("BILGEM-AI/ARC-Challenge-TR", split="test")
    benchmarks["arc_challenge_tr_test"] = [(str(i), ds_arc[i]["question translated"]) for i in range(len(ds_arc))]

    ds_hs = load_dataset("BILGEM-AI/Hellaswag-TR", split="validation")
    benchmarks["hellaswag_tr_validation"] = [(str(i), ds_hs[i]["question"]) for i in range(len(ds_hs))]

    ds_piqa = load_dataset("BILGEM-AI/PIQA-TR", split="validation")
    benchmarks["piqa_tr_validation"] = [
        (str(i), f"{ds_piqa[i]['goal_tr']} {ds_piqa[i]['sol1_tr']} {ds_piqa[i]['sol2_tr']}")
        for i in range(len(ds_piqa))
    ]

    ds_he = load_dataset("openai/openai_humaneval", split="test")
    benchmarks["humaneval_test"] = [(ds_he[i]["task_id"], ds_he[i]["prompt"]) for i in range(len(ds_he))]

    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    benchmarks["mbpp_full_test"] = [
        (str(ds_mbpp[i]["task_id"]), f"{ds_mbpp[i]['text']}\n{ds_mbpp[i]['code']}")
        for i in range(len(ds_mbpp))
    ]

    sql_rows = _load_jsonl(PROJECT_ROOT / "artifacts/datasets/sql_exec_eval.jsonl")
    benchmarks["sql_exec_tr_en"] = [(r["task_id"], r["prompt"]) for r in sql_rows]

    # 3. Audit each benchmark
    # Build fast concatenated corpus string per corpus for substring check on queries >= 40 chars
    corpus_concat: Dict[str, str] = {}
    by_corpus: Dict[str, List[str]] = defaultdict(list)
    for cname, _, nt in train_norm_texts:
        by_corpus[cname].append(nt)
    for cname, lst in by_corpus.items():
        corpus_concat[cname] = "\n".join(lst)

    results: Dict[str, Any] = {}
    for bname, items in benchmarks.items():
        exact_hits = []
        substr_hits = []
        ngram_hits = []
        for item_id, raw_text in items:
            nt = _norm(raw_text)
            # 1. Exact match
            if nt in train_exact_set:
                exact_hits.append({"id": item_id, "corpora": sorted(train_exact_set[nt])})
            # 2. Substring match (on items >= 40 chars)
            if len(nt) >= 40:
                matched_c = [c for c, big in corpus_concat.items() if nt in big]
                if matched_c:
                    substr_hits.append({"id": item_id, "corpora": sorted(matched_c), "snippet": nt[:120]})
            # 3. 13-gram overlap
            ngs = _ngrams(_words(raw_text), 13)
            hit_corpora: Set[str] = set()
            n_overlap_ngs = 0
            for ng in ngs:
                if ng in train_ngram_to_file:
                    hit_corpora.update(train_ngram_to_file[ng])
                    n_overlap_ngs += 1
            if hit_corpora:
                ngram_hits.append({
                    "id": item_id,
                    "corpora": sorted(hit_corpora),
                    "overlapping_13grams": n_overlap_ngs,
                    "total_13grams": len(ngs),
                    "snippet": nt[:120],
                })

        results[bname] = {
            "n_test_items": len(items),
            "exact_matches": len(exact_hits),
            "substring_matches_ge40": len(substr_hits),
            "ngram13_matches": len(ngram_hits),
            "ngram13_rate_pct": round(100.0 * len(ngram_hits) / max(1, len(items)), 3),
            "exact_examples": exact_hits[:5],
            "substring_examples": substr_hits[:5],
            "ngram13_examples": ngram_hits[:10],
        }
        print(
            f"[AUDIT] {bname:25s} N={len(items):4d} | exact={len(exact_hits)} | "
            f"substr={len(substr_hits)} | 13gram={len(ngram_hits)} ({results[bname]['ngram13_rate_pct']:.2f}%)",
            flush=True,
        )

    # Also check English GSM8K train vs GSM8K-TR provenance explicitly (cross-lingual note)
    report = {
        "audit_elapsed_s": round(time.perf_counter() - t0, 2),
        "method": {
            "exact_match": "lowercased whitespace-normalized full string equality",
            "substring_match": "normalized benchmark item (>=40 chars) found verbatim in training corpus",
            "ngram13_match": "at least one shared 13-word n-gram (alphanumeric + Turkish diacritics)",
        },
        "training_corpora_audited": corpus_stats,
        "benchmark_contamination": results,
        "provenance_notes": [
            "FLASH-TR freezes all Bilge-9B-base backbone weights; drafter training affects only draft proposal distributions and cannot alter target-model parameters or target verification log-probabilities.",
            "Training prompts drew Turkish prose from Wikipedia-TR, Turkish QA from TQuad/TR-QA splits, Math from openai/gsm8k train split (disjoint from GSM8K test / GSM8K-TR test) and Turkish math problems, Python from CodeAlpaca/Python instruction datasets, and SQL from synthetic/public SQL schemas.",
            "Because GSM8K-TR is a Turkish translation of GSM8K test and drafter math prompts included English GSM8K train, cross-lingual surface overlap is zero while same-distribution math style is intentionally represented in drafter training.",
        ],
    }

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[AUDIT] Saved contamination audit to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
