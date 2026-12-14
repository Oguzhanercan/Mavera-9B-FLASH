"""CPU-only FLASH-TR V2 Dataset, Latency Suite, Exactness Audit & Long-Context Builder.

Preserves ALL Phase I datasets in `artifacts/datasets/` untouched and writes
strictly disjoint V2 datasets into `artifacts/datasets_v2/`:
  1. `exactness_audit_prompts.jsonl` (120 diverse prompts across 7 domains + edge cases)
  2. `latency_suite_v2.jsonl` (42 diverse prompts across 7 domains + 12 controlled ctx prompts at 128/2K/4K/8K)
  3. `v2_drafter_val_independent.jsonl` (140 independent domain val prompts + 20 genuine 2K-4K long-context val docs)
  4. `v2_drafter_prompts.jsonl` (18,000 balanced prompts: 45% TR NL+QA, 20% Math, 15% Python, 10% SQL, 10% EN+JSON)
  5. `v2_long_context_prompts.jsonl` (1,200 genuine long-prefix prompts across 512/2048/4096/8K windows)
  6. `f7_confirmation_eval.jsonl` (150 fresh confirmation held-out documents for P2 F7 experiment)
  7. `v2_dataset_manifest.json` (provenance, token distributions, and verified zero-overlap assertions)

ZERO overlap with ANY Phase I split (`drafter_prompts`, `capability_train`, `heldout_val`,
`heldout_test`, `latency_prompts`) and ZERO overlap between V2 training and V2 eval/audit splits.
"""

from __future__ import annotations

import hashlib
import json
import random
import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from datasets import load_dataset
from transformers import AutoTokenizer


ROOT = Path(os.environ.get("FLASH_ROOT", Path(__file__).resolve().parent.parent))
P1_DIR = ROOT / "artifacts" / "datasets"
OUT_DIR = ROOT / "artifacts" / "datasets_v2"
TOKENIZER_PATH = os.environ.get("BILGE_TOKENIZER", "BILGEM-AI/Bilge-9B-base")


def _sha(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()[:16]


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_phase1_exclusions() -> Tuple[Set[str], Set[str]]:
    """Collect every Phase I source_id and normalized text hash so V2 never overlaps."""
    ex_ids: Set[str] = set()
    ex_hashes: Set[str] = set()
    for fname in (
        "drafter_prompts.jsonl",
        "capability_train.jsonl",
        "heldout_val.jsonl",
        "heldout_test.jsonl",
        "latency_prompts.jsonl",
    ):
        p = P1_DIR / fname
        if not p.exists():
            continue
        for row in _load_jsonl(p):
            if "source_id" in row:
                ex_ids.add(str(row["source_id"]))
            txt = row.get("text") or row.get("prompt") or ""
            if txt:
                ex_hashes.add(_sha(txt[:300]))
                ex_hashes.add(_sha(txt))
    return ex_ids, ex_hashes


def _collect_wikipedia_v2(
    lang: str,
    n_short_needed: int,
    n_long_needed: int,
    ex_ids: Set[str],
    ex_hashes: Set[str],
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Stream disjoint short/medium articles AND genuine long single-topic articles."""
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    short_out: List[Dict[str, str]] = []
    long_out: List[Dict[str, str]] = []
    seen_hashes = set(ex_hashes)

    for row in ds:
        sid = f"wiki_{lang}_{row['id']}"
        if sid in ex_ids:
            continue
        txt = (row.get("text") or "").strip()
        title = (row.get("title") or "").strip()
        if not title or len(txt) < 550:
            continue
        h = _sha(txt[:300])
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        # Genuine long single-topic articles (>= 6,500 chars -> ~1,800-8,500 Bilge tokens!)
        if len(txt) >= 6500 and len(long_out) < n_long_needed:
            long_out.append({"source_id": sid, "title": title, "text": txt[:36000].strip()})
        elif len(short_out) < n_short_needed:
            short_out.append({"source_id": sid, "title": title, "text": txt[:2600].strip()})

        if len(short_out) >= n_short_needed and len(long_out) >= n_long_needed:
            break
    return short_out, long_out


def _collect_gsm8k_train_v2(n_needed: int, ex_ids: Set[str]) -> List[Dict[str, str]]:
    """Uses ONLY openai/gsm8k train split, skipping Phase I items."""
    ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
    out = []
    for idx, row in enumerate(ds):
        sid = f"gsm8k_train_{idx}"
        if sid in ex_ids:
            continue
        out.append({
            "source_id": sid,
            "question": row["question"].strip(),
            "answer": row["answer"].strip(),
        })
        if len(out) >= n_needed:
            break
    return out


def _make_procedural_tr_math_v2(n_items: int, seed: int = 202602) -> List[Dict[str, str]]:
    """Generate diverse Turkish multi-step math problems disjoint from Phase I."""
    rng = random.Random(seed)
    names = ["Kerem", "Defne", "Yusuf", "Ece", "Mert", "Nil", "Kaan", "Derya", "Ozan", "Sude", "Arda", "İrem"]
    items = ["roman", "cetvel", "çanta", "sandalye", "fincan", "lamba", "tişört", "dosya", "kulaklık", "termos"]
    cities = ["İstanbul", "Ankara", "İzmir", "Antalya", "Eskişehir", "Bursa", "Konya", "Trabzon"]
    out = []
    for i in range(n_items):
        nm = rng.choice(names)
        it = rng.choice(items)
        kind = i % 6
        if kind == 0:
            a, b, c, d = rng.randint(3, 18), rng.randint(15, 85), rng.randint(2, 9), rng.randint(10, 45)
            tot = a * b + c * d
            q = f"{nm}, tanesi {b} TL olan {a} adet {it} ile tanesi {d} TL olan {c} adet aksesuar satın aldı. Toplam ne kadar ödeme yapmıştır?"
            sol = f"İlk grup için {a} * {b} = {a*b} TL, ikinci grup için {c} * {d} = {c*d} TL ödenir. Toplam {a*b} + {c*d} = {tot} TL olur.\n#### {tot}"
        elif kind == 1:
            w, h = rng.randint(6, 35), rng.randint(4, 28)
            area = w * h
            perim = 2 * (w + h)
            q = f"Kenar uzunlukları {w} metre ve {h} metre olan dikdörtgen bir bahçenin alanı ve çevresinin toplamı sayısal olarak kaçtır?"
            sol = f"Alan = {w} * {h} = {area}. Çevre = 2 * ({w} + {h}) = {perim}. Toplam = {area} + {perim} = {area + perim}.\n#### {area + perim}"
        elif kind == 2:
            base = rng.randint(4, 40) * 20
            inc = rng.choice([10, 15, 20, 25])
            dec = rng.choice([10, 20])
            after1 = base + (base * inc) // 100
            after2 = after1 - (after1 * dec) // 100
            q = f"Bir mağazada {base} TL'ye satılan bir {it} önce %{inc} zamlandı, sonra yeni fiyat üzerinden %{dec} indirime girdi. Son satış fiyatı kaç TL olur?"
            sol = f"Zam sonrası fiyat: {base} + {(base*inc)//100} = {after1} TL. İndirim sonrası fiyat: {after1} - {(after1*dec)//100} = {after2} TL.\n#### {after2}"
        elif kind == 3:
            c1, c2 = rng.sample(cities, 2)
            v1, t1, v2, t2 = rng.randint(60, 110), rng.randint(2, 5), rng.randint(50, 95), rng.randint(1, 4)
            dist = v1 * t1 + v2 * t2
            q = f"{c1} ile {c2} arasında yolculuk yapan bir otobüs ilk {t1} saat saatte {v1} km, sonraki {t2} saat saatte {v2} km hızla ilerledi. Otobüs toplam kaç km yol katetmiştir?"
            sol = f"İlk bölüm: {v1} * {t1} = {v1*t1} km. İkinci bölüm: {v2} * {t2} = {v2*t2} km. Toplam: {dist} km.\n#### {dist}"
        elif kind == 4:
            x = rng.randint(5, 45)
            m = rng.randint(2, 7)
            k = rng.randint(4, 30)
            rhs = m * x + k
            q = f"Bir sayının {m} katının {k} fazlası {rhs} etmektedir. Bu sayı kaçtır?"
            sol = f"{m}x + {k} = {rhs} ise {m}x = {rhs - k} olur. Buradan x = {rhs - k} / {m} = {x} bulunur.\n#### {x}"
        else:
            n_workers = rng.randint(3, 10)
            per_day = rng.randint(12, 40)
            days = rng.randint(4, 12)
            defects = rng.randint(5, 35)
            good = n_workers * per_day * days - defects
            q = f"Bir atölyede {n_workers} usta günde kişi başı {per_day} adet {it} üretiyor. {days} gün sonunda toplam {defects} ürün kusurlu çıkarsa kaç sağlam ürün elde edilir?"
            sol = f"Toplam üretim: {n_workers} * {per_day} * {days} = {n_workers*per_day*days}. Kusurlular çıkarılınca {good} sağlam ürün kalır.\n#### {good}"
        out.append({"source_id": f"tr_math_v2_{i:05d}", "question": q, "answer": sol})
    return out


def _collect_python_v2(n_needed: int, ex_ids: Set[str], ex_hashes: Set[str]) -> List[Dict[str, str]]:
    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    out = []
    seen = set(ex_hashes)
    for idx, row in enumerate(ds):
        sid = f"py_alpaca_{idx}"
        if sid in ex_ids:
            continue
        inst = (row.get("instruction") or "").strip()
        code = (row.get("output") or "").strip()
        if len(inst) < 20 or len(code) < 50 or len(code) > 2800:
            continue
        h = _sha(inst + code[:120])
        if h in seen:
            continue
        seen.add(h)
        out.append({"source_id": sid, "instruction": inst, "code": code})
        if len(out) >= n_needed:
            break
    return out


def _collect_sql_v2(
    n_train_needed: int, n_eval_needed: int, ex_ids: Set[str], ex_hashes: Set[str]
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    seen = set(ex_hashes)
    train_out = []
    for row in load_dataset("gretelai/synthetic_text_to_sql", split="train", streaming=True):
        sid = f"gretel_tr_{row['id']}"
        if sid in ex_ids:
            continue
        ctx = (row.get("sql_context") or "").strip()
        prompt = (row.get("sql_prompt") or "").strip()
        sql = (row.get("sql") or "").strip()
        exp = (row.get("sql_explanation") or "").strip()
        if not ctx or not prompt or not sql:
            continue
        h = _sha(prompt + sql)
        if h in seen:
            continue
        seen.add(h)
        train_out.append({
            "source_id": sid, "context": ctx, "question": prompt, "sql": sql, "explanation": exp
        })
        if len(train_out) >= n_train_needed:
            break

    eval_out = []
    for row in load_dataset("gretelai/synthetic_text_to_sql", split="test", streaming=True):
        sid = f"gretel_te_{row['id']}"
        if sid in ex_ids:
            continue
        ctx = (row.get("sql_context") or "").strip()
        prompt = (row.get("sql_prompt") or "").strip()
        sql = (row.get("sql") or "").strip()
        exp = (row.get("sql_explanation") or "").strip()
        if not ctx or not prompt or not sql:
            continue
        h = _sha(prompt + sql)
        if h in seen:
            continue
        seen.add(h)
        eval_out.append({
            "source_id": sid, "context": ctx, "question": prompt, "sql": sql, "explanation": exp
        })
        if len(eval_out) >= n_eval_needed:
            break
    return train_out, eval_out


def _make_tr_prompt(r: Dict[str, str], i: int) -> Tuple[str, str]:
    """Create diverse Turkish NL & QA prompts avoiding repetitive degenerate base loops."""
    kind = i % 5
    title = r["title"]
    txt = r["text"]
    if kind == 0:
        # Natural document continuation with substantive prefix
        p = f"{title}\n\n{txt[:420]}"
        return p, "turkish_prose"
    elif kind == 1:
        # Grounded Turkish QA (context -> question -> answer)
        p = (
            f"Metin:\n{txt[:700]}\n\n"
            f"Soru: Yukarıdaki metne göre {title} konusundaki temel bilgileri ve öne çıkan noktaları özetleyiniz.\n"
            f"Cevap: "
        )
        return p, "turkish_qa"
    elif kind == 2:
        # Structured Turkish explanation
        p = f"Konu Başlığı: {title}\nAçıklama:\n{txt[:320]}"
        return p, "turkish_prose"
    elif kind == 3:
        # Turkish reading-comprehension bullet points
        p = (
            f"Aşağıdaki ansiklopedik parçayı inceleyerek üç maddelik Türkçe özet yazınız.\n\n"
            f"Başlık: {title}\nParça: {txt[:650]}\n\nÖzet:\n1."
        )
        return p, "turkish_qa"
    else:
        # Natural mid-article continuation
        p = f"Başlık: {title}\n\n{txt[:520]}"
        return p, "turkish_prose"


def _make_long_context_prompt(
    r: Dict[str, str], tok: Any, target_prefix_tokens: int, lang: str, idx: int
) -> Dict[str, Any]:
    """Build a genuine single-document long-prefix prompt where continuation depends on context."""
    full_text = f"{r['title']}\n\n{r['text']}"
    ids = tok.encode(full_text, add_special_tokens=False)
    # Keep at least 120 tokens of real continuation if available; or build grounded QA over prefix
    if lang == "tr" and idx % 3 == 0:
        # Grounded long-context Turkish QA / synthesis depending on full preceding article
        ctx_ids = ids[: max(256, target_prefix_tokens - 45)]
        ctx_txt = tok.decode(ctx_ids)
        prompt = (
            f"Belge Başlığı: {r['title']}\n\n"
            f"{ctx_txt}\n\n"
            f"Soru: Yukarıdaki uzun belgeye dayanarak {r['title']} hakkında kronolojik veya tematik bir değerlendirme yazınız.\n"
            f"Cevap:\n"
        )
        sub_domain = "turkish_qa"
    elif lang == "tr":
        ctx_ids = ids[:target_prefix_tokens]
        prompt = tok.decode(ctx_ids)
        sub_domain = "turkish_prose"
    else:
        if idx % 2 == 0:
            ctx_ids = ids[: max(256, target_prefix_tokens - 50)]
            ctx_txt = tok.decode(ctx_ids)
            prompt = (
                f"Document: {r['title']}\n\n{ctx_txt}\n\n"
                f"Task: Extract a structured JSON summary of key facts from the document above.\n"
                f"JSON:\n{{\"title\": \"{r['title']}\", "
            )
            sub_domain = "json"
        else:
            ctx_ids = ids[:target_prefix_tokens]
            prompt = tok.decode(ctx_ids)
            sub_domain = "english"
    ptoks = len(tok.encode(prompt, add_special_tokens=False))
    return {
        "source_id": r["source_id"],
        "domain": sub_domain,
        "target_ctx_bucket": target_prefix_tokens,
        "prompt": prompt,
        "prompt_tokens": ptoks,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH))
    rng = random.Random(202602)

    ex_ids, ex_hashes = _load_phase1_exclusions()
    print(f"[V2-DATA] Loaded {len(ex_ids):,} Phase I source_ids & {len(ex_hashes):,} hashes to exclude.", flush=True)

    # ---- Stream fresh disjoint pools ----
    print("[V2-DATA] Streaming disjoint Turkish Wikipedia (short + genuine long articles)...", flush=True)
    tr_short, tr_long = _collect_wikipedia_v2("tr", n_short_needed=8400, n_long_needed=900, ex_ids=ex_ids, ex_hashes=ex_hashes)
    print(f"[V2-DATA] Turkish wiki: short={len(tr_short)}, long={len(tr_long)}", flush=True)

    print("[V2-DATA] Streaming disjoint English Wikipedia (short + genuine long articles)...", flush=True)
    en_short, en_long = _collect_wikipedia_v2("en", n_short_needed=2100, n_long_needed=400, ex_ids=ex_ids, ex_hashes=ex_hashes)
    print(f"[V2-DATA] English wiki: short={len(en_short)}, long={len(en_long)}", flush=True)

    print("[V2-DATA] Streaming disjoint GSM8K-train + procedural TR math V2...", flush=True)
    gsm_tr = _collect_gsm8k_train_v2(2100, ex_ids)
    tr_math = _make_procedural_tr_math_v2(1900, seed=202602)

    print("[V2-DATA] Streaming disjoint Python & SQL pools...", flush=True)
    py_pool = _collect_python_v2(3000, ex_ids, ex_hashes)
    sql_tr_pool, sql_te_pool = _collect_sql_v2(2100, 300, ex_ids, ex_hashes)

    print(
        f"[V2-DATA] Collected: gsm={len(gsm_tr)}, tr_math={len(tr_math)}, py={len(py_pool)}, "
        f"sql_tr={len(sql_tr_pool)}, sql_te={len(sql_te_pool)}",
        flush=True,
    )

    # ---- STRICT DISJOINT PARTITIONING ----
    # Reserve evaluation/audit/val/confirmation pools FIRST from the tail, train from the head!
    # 1. Turkish short: [0:8100] train | [8100:8140] val (20 prose + 20 qa) | [8140:8152] lat_v2 (6 prose + 6 qa) | [8152:8192] audit (20 prose + 20 qa) | [8192:8222] f7_conf (30)
    tr_train = tr_short[0:8100]
    tr_val = tr_short[8100:8140]
    tr_lat = tr_short[8140:8152]
    tr_aud = tr_short[8152:8192]
    tr_f7 = tr_short[8192:8222]

    # Turkish long: [0:820] train_long | [820:840] val_long (20) | [840:860] lat_ctx_tr
    tr_long_train = tr_long[0:820]
    tr_long_val = tr_long[820:840]
    tr_long_lat = tr_long[840:860]

    # 2. Math: gsm [0:1800] + tr_math [0:1800] = 3600 train | val (10+10=20) | lat (3+3=6) | audit (10+10=20) | f7 (15+15=30)
    math_train = gsm_tr[0:1800] + tr_math[0:1800]
    math_val = gsm_tr[1800:1810] + tr_math[1800:1810]
    math_lat = gsm_tr[1810:1813] + tr_math[1810:1813]
    math_aud = gsm_tr[1813:1823] + tr_math[1813:1823]
    math_f7 = gsm_tr[1823:1838] + tr_math[1823:1838]

    # 3. Python: [0:2700] train | [2700:2720] val | [2720:2726] lat | [2726:2742] audit | [2742:2772] f7
    py_train = py_pool[0:2700]
    py_val = py_pool[2700:2720]
    py_lat = py_pool[2720:2726]
    py_aud = py_pool[2726:2742]
    py_f7 = py_pool[2742:2772]

    # 4. SQL: train from gretel train [0:1800]; val/lat/audit/f7 from gretel test!
    sql_train = sql_tr_pool[0:1800]
    sql_val = sql_te_pool[0:20]
    sql_lat = sql_te_pool[20:26]
    sql_aud = sql_te_pool[26:42]
    sql_f7 = sql_te_pool[42:72]

    # 5. English & JSON: [0:1800] train | [1800:1840] val (20 json + 20 en) | [1840:1852] lat (6 json + 6 en) | [1852:1880] audit (14 json + 14 en) | [1880:1910] f7 (30)
    en_train = en_short[0:1800]
    en_val = en_short[1800:1840]
    en_lat = en_short[1840:1852]
    en_aud = en_short[1852:1880]
    en_f7 = en_short[1880:1910]

    en_long_train = en_long[0:360]
    en_long_lat = en_long[360:380]

    # ---- Helper formatters ----
    def _fmt_math_prompt(r: Dict[str, str]) -> str:
        if r["source_id"].startswith("tr_math"):
            return f"Soru: {r['question']}\nAdım adım çözüm:\n"
        return f"Problem: {r['question']}\nStep-by-step solution:\n"

    def _fmt_py_prompt(r: Dict[str, str]) -> str:
        return f"# Task: {r['instruction']}\n```python\n"

    def _fmt_sql_prompt(r: Dict[str, str]) -> str:
        return f"-- Schema:\n{r['context']}\n-- Question: {r['question']}\n-- SQL Query:\n"

    def _fmt_json_prompt(r: Dict[str, str]) -> str:
        return (
            f"Extract a structured JSON summary from the following article.\n"
            f"Title: {r['title']}\n"
            f"Excerpt: {r['text'][:420]}\n\n"
            f"JSON:\n{{\"title\": \"{r['title']}\", "
        )

    def _fmt_en_prompt(r: Dict[str, str]) -> str:
        return f"{r['title']}\n\n{r['text'][:380]}"

    # ---- 1. Build 18,000 Balanced V2 Drafter Prompts (45/20/15/10/10%) ----
    v2_drafter_prompts: List[Dict[str, Any]] = []
    for i, r in enumerate(tr_train):
        p, sub = _make_tr_prompt(r, i)
        v2_drafter_prompts.append({
            "prompt_id": f"v2_tr_{i:05d}", "source_id": r["source_id"], "domain": sub, "macro_domain": "turkish", "prompt": p
        })
    for i, r in enumerate(math_train):
        v2_drafter_prompts.append({
            "prompt_id": f"v2_math_{i:05d}", "source_id": r["source_id"], "domain": "math", "macro_domain": "math", "prompt": _fmt_math_prompt(r)
        })
    for i, r in enumerate(py_train):
        v2_drafter_prompts.append({
            "prompt_id": f"v2_py_{i:05d}", "source_id": r["source_id"], "domain": "python", "macro_domain": "python", "prompt": _fmt_py_prompt(r)
        })
    for i, r in enumerate(sql_train):
        v2_drafter_prompts.append({
            "prompt_id": f"v2_sql_{i:05d}", "source_id": r["source_id"], "domain": "sql", "macro_domain": "sql", "prompt": _fmt_sql_prompt(r)
        })
    for i, r in enumerate(en_train):
        if i % 2 == 0:
            v2_drafter_prompts.append({
                "prompt_id": f"v2_json_{i:05d}", "source_id": r["source_id"], "domain": "json", "macro_domain": "english_json", "prompt": _fmt_json_prompt(r)
            })
        else:
            v2_drafter_prompts.append({
                "prompt_id": f"v2_en_{i:05d}", "source_id": r["source_id"], "domain": "english", "macro_domain": "english_json", "prompt": _fmt_en_prompt(r)
            })
    rng.shuffle(v2_drafter_prompts)

    # ---- 2. Build 1,180 Genuine Long-Context Prompts (512 / 2048 / 4096 / targeted 7500) ----
    v2_long_prompts: List[Dict[str, Any]] = []
    # Distribute across context buckets: 35% 1024-1800, 40% 2048-3600, 20% 4096, 5% ~7200
    buckets = [1024, 1536, 2048, 2560, 3584, 4096, 7200]
    bucket_weights = [15, 15, 25, 15, 15, 10, 5]
    for idx, r in enumerate(tr_long_train):
        tgt = rng.choices(buckets, weights=bucket_weights, k=1)[0]
        rec = _make_long_context_prompt(r, tok, tgt, "tr", idx)
        rec["prompt_id"] = f"v2_long_tr_{idx:04d}"
        rec["macro_domain"] = "turkish"
        v2_long_prompts.append(rec)
    for idx, r in enumerate(en_long_train):
        tgt = rng.choices(buckets, weights=bucket_weights, k=1)[0]
        rec = _make_long_context_prompt(r, tok, tgt, "en", idx)
        rec["prompt_id"] = f"v2_long_en_{idx:04d}"
        rec["macro_domain"] = "english_json"
        v2_long_prompts.append(rec)
    rng.shuffle(v2_long_prompts)

    # ---- 3. Build Independent Validation Set (140 domain prompts + 20 genuine long-context) ----
    val_indep: List[Dict[str, Any]] = []
    for i, r in enumerate(tr_val[:20]):
        val_indep.append({"val_id": f"val_trp_{i:02d}", "source_id": r["source_id"], "domain": "turkish_prose", "prompt": f"{r['title']}\n\n{r['text'][:420]}"})
    for i, r in enumerate(tr_val[20:40]):
        p, _ = _make_tr_prompt(r, 1)  # QA style
        val_indep.append({"val_id": f"val_trq_{i:02d}", "source_id": r["source_id"], "domain": "turkish_qa", "prompt": p})
    for i, r in enumerate(math_val):
        val_indep.append({"val_id": f"val_math_{i:02d}", "source_id": r["source_id"], "domain": "math", "prompt": _fmt_math_prompt(r)})
    for i, r in enumerate(py_val):
        val_indep.append({"val_id": f"val_py_{i:02d}", "source_id": r["source_id"], "domain": "python", "prompt": _fmt_py_prompt(r)})
    for i, r in enumerate(sql_val):
        val_indep.append({"val_id": f"val_sql_{i:02d}", "source_id": r["source_id"], "domain": "sql", "prompt": _fmt_sql_prompt(r)})
    for i, r in enumerate(en_val[:20]):
        val_indep.append({"val_id": f"val_json_{i:02d}", "source_id": r["source_id"], "domain": "json", "prompt": _fmt_json_prompt(r)})
    for i, r in enumerate(en_val[20:40]):
        val_indep.append({"val_id": f"val_en_{i:02d}", "source_id": r["source_id"], "domain": "english", "prompt": _fmt_en_prompt(r)})
    for i, r in enumerate(tr_long_val):
        tgt = 2048 if i < 10 else 4096
        rec = _make_long_context_prompt(r, tok, tgt, "tr", i)
        rec["val_id"] = f"val_long_{tgt}_{i:02d}"
        rec["domain"] = f"long_ctx_{tgt}"
        val_indep.append(rec)

    # ---- 4. Build Expanded Independent Latency Suite (42 domain + 12 controlled ctx 128/2K/4K/8K) ----
    lat_v2: List[Dict[str, Any]] = []
    for i, r in enumerate(tr_lat[:6]):
        p = f"{r['title']}\n\n{r['text'][:420]}"
        lat_v2.append({"bench_id": f"v2lat_tr_prose_{i}", "source_id": r["source_id"], "domain": "turkish_prose", "length_bucket": "natural", "prompt": p, "prompt_tokens": len(tok.encode(p, add_special_tokens=False))})
    for i, r in enumerate(tr_lat[6:12]):
        p, _ = _make_tr_prompt(r, 1)
        lat_v2.append({"bench_id": f"v2lat_tr_qa_{i}", "source_id": r["source_id"], "domain": "turkish_qa", "length_bucket": "natural", "prompt": p, "prompt_tokens": len(tok.encode(p, add_special_tokens=False))})
    for i, r in enumerate(math_lat):
        p = _fmt_math_prompt(r)
        lat_v2.append({"bench_id": f"v2lat_math_{i}", "source_id": r["source_id"], "domain": "math", "length_bucket": "natural", "prompt": p, "prompt_tokens": len(tok.encode(p, add_special_tokens=False))})
    for i, r in enumerate(py_lat):
        p = _fmt_py_prompt(r)
        lat_v2.append({"bench_id": f"v2lat_python_{i}", "source_id": r["source_id"], "domain": "python", "length_bucket": "natural", "prompt": p, "prompt_tokens": len(tok.encode(p, add_special_tokens=False))})
    for i, r in enumerate(sql_lat):
        p = _fmt_sql_prompt(r)
        lat_v2.append({"bench_id": f"v2lat_sql_{i}", "source_id": r["source_id"], "domain": "sql", "length_bucket": "natural", "prompt": p, "prompt_tokens": len(tok.encode(p, add_special_tokens=False))})
    for i, r in enumerate(en_lat[:6]):
        p = _fmt_json_prompt(r)
        lat_v2.append({"bench_id": f"v2lat_json_{i}", "source_id": r["source_id"], "domain": "json", "length_bucket": "natural", "prompt": p, "prompt_tokens": len(tok.encode(p, add_special_tokens=False))})
    for i, r in enumerate(en_lat[6:12]):
        p = _fmt_en_prompt(r)
        lat_v2.append({"bench_id": f"v2lat_english_{i}", "source_id": r["source_id"], "domain": "english", "length_bucket": "natural", "prompt": p, "prompt_tokens": len(tok.encode(p, add_special_tokens=False))})

    # Controlled context lengths (128, 2048, 4096, 8192) x 3 distinct long-context types:
    #   slot 0: Turkish long document continuation (single/coherent articles)
    #   slot 1: Turkish grounded QA over long document
    #   slot 2: English technical/encyclopedia long document
    tr_long_blob_0 = "\n\n".join(f"{r['title']}\n\n{r['text']}" for r in tr_long_lat[0:10])
    tr_long_blob_1 = "\n\n".join(f"{r['title']}\n\n{r['text']}" for r in tr_long_lat[10:20])
    en_long_blob = "\n\n".join(f"{r['title']}\n\n{r['text']}" for r in en_long_lat[0:15])
    tr_ids_0 = tok.encode(tr_long_blob_0, add_special_tokens=False)
    tr_ids_1 = tok.encode(tr_long_blob_1, add_special_tokens=False)
    en_ids_0 = tok.encode(en_long_blob, add_special_tokens=False)

    for ctx_len in (128, 2048, 4096, 8192):
        p0 = tok.decode(tr_ids_0[:ctx_len])
        lat_v2.append({
            "bench_id": f"v2lat_ctx_{ctx_len}_tr_doc",
            "source_id": f"ctx_tr_doc_{ctx_len}",
            "domain": "turkish_prose",
            "length_bucket": f"ctx_{ctx_len}",
            "prompt": p0,
            "prompt_tokens": len(tok.encode(p0, add_special_tokens=False)),
        })
        qa_suffix = "\n\nSoru: Yukarıdaki metinlerde ele alınan temel konuları ve önemli kavramları özetleyiniz.\nCevap: "
        suf_len = len(tok.encode(qa_suffix, add_special_tokens=False))
        p1 = tok.decode(tr_ids_1[: max(32, ctx_len - suf_len)]) + qa_suffix
        lat_v2.append({
            "bench_id": f"v2lat_ctx_{ctx_len}_tr_qa",
            "source_id": f"ctx_tr_qa_{ctx_len}",
            "domain": "turkish_qa",
            "length_bucket": f"ctx_{ctx_len}",
            "prompt": p1,
            "prompt_tokens": len(tok.encode(p1, add_special_tokens=False)),
        })
        p2 = tok.decode(en_ids_0[:ctx_len])
        lat_v2.append({
            "bench_id": f"v2lat_ctx_{ctx_len}_en_doc",
            "source_id": f"ctx_en_doc_{ctx_len}",
            "domain": "english",
            "length_bucket": f"ctx_{ctx_len}",
            "prompt": p2,
            "prompt_tokens": len(tok.encode(p2, add_special_tokens=False)),
        })

    # ---- 5. Build 120-Prompt Exactness & Numerical Audit Suite ----
    audit_prompts: List[Dict[str, Any]] = []
    for i, r in enumerate(tr_aud[:20]):
        audit_prompts.append({"audit_id": f"aud_trp_{i:02d}", "source_id": r["source_id"], "domain": "turkish_prose", "prompt": f"{r['title']}\n\n{r['text'][:380]}"})
    for i, r in enumerate(tr_aud[20:40]):
        p, _ = _make_tr_prompt(r, 1)
        audit_prompts.append({"audit_id": f"aud_trq_{i:02d}", "source_id": r["source_id"], "domain": "turkish_qa", "prompt": p})
    for i, r in enumerate(math_aud):
        audit_prompts.append({"audit_id": f"aud_math_{i:02d}", "source_id": r["source_id"], "domain": "math", "prompt": _fmt_math_prompt(r)})
    for i, r in enumerate(py_aud):
        audit_prompts.append({"audit_id": f"aud_py_{i:02d}", "source_id": r["source_id"], "domain": "python", "prompt": _fmt_py_prompt(r)})
    for i, r in enumerate(sql_aud):
        audit_prompts.append({"audit_id": f"aud_sql_{i:02d}", "source_id": r["source_id"], "domain": "sql", "prompt": _fmt_sql_prompt(r)})
    for i, r in enumerate(en_aud[:14]):
        audit_prompts.append({"audit_id": f"aud_json_{i:02d}", "source_id": r["source_id"], "domain": "json", "prompt": _fmt_json_prompt(r)})
    for i, r in enumerate(en_aud[14:28]):
        audit_prompts.append({"audit_id": f"aud_en_{i:02d}", "source_id": r["source_id"], "domain": "english", "prompt": _fmt_en_prompt(r)})
    assert len(audit_prompts) == 120

    # ---- 6. Build 150-Doc Fresh Confirmation Dataset for P2 F7 ----
    f7_conf: List[Dict[str, Any]] = []
    for i, r in enumerate(tr_f7):
        f7_conf.append({"doc_id": f"f7conf_tr_{i:02d}", "source_id": r["source_id"], "domain": "turkish", "text": f"{r['title']}\n\n{r['text']}"})
    for i, r in enumerate(math_f7):
        txt = f"Soru: {r['question']}\nÇözüm: {r['answer']}" if r["source_id"].startswith("tr_math") else f"Problem: {r['question']}\nSolution: {r['answer']}"
        f7_conf.append({"doc_id": f"f7conf_math_{i:02d}", "source_id": r["source_id"], "domain": "math", "text": txt})
    for i, r in enumerate(py_f7):
        f7_conf.append({"doc_id": f"f7conf_py_{i:02d}", "source_id": r["source_id"], "domain": "python", "text": f"# Task: {r['instruction']}\n```python\n{r['code']}\n```"})
    for i, r in enumerate(sql_f7):
        f7_conf.append({"doc_id": f"f7conf_sql_{i:02d}", "source_id": r["source_id"], "domain": "sql", "text": f"-- Schema:\n{r['context']}\n-- Question: {r['question']}\n-- SQL:\n{r['sql']}\n-- Explanation: {r['explanation']}"})
    for i, r in enumerate(en_f7):
        f7_conf.append({"doc_id": f"f7conf_en_{i:02d}", "source_id": r["source_id"], "domain": "english_json", "text": f"{r['title']}\n\n{r['text']}"})
    assert len(f7_conf) == 150

    # ---- STRICT ZERO-OVERLAP VERIFICATION ----
    sets = {
        "phase1": ex_ids,
        "v2_train_short": {r["source_id"] for r in v2_drafter_prompts},
        "v2_train_long": {r["source_id"] for r in v2_long_prompts},
        "v2_val_indep": {r["source_id"] for r in val_indep},
        "v2_latency": {r["source_id"] for r in lat_v2},
        "v2_audit": {r["source_id"] for r in audit_prompts},
        "f7_conf": {r["source_id"] for r in f7_conf},
    }
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = sets[names[i]] & sets[names[j]]
            assert len(ov) == 0, f"DATA LEAKAGE between {names[i]} and {names[j]}: {len(ov)} shared IDs!"

    # Save all V2 files
    _write_jsonl(OUT_DIR / "v2_drafter_prompts.jsonl", v2_drafter_prompts)
    _write_jsonl(OUT_DIR / "v2_long_context_prompts.jsonl", v2_long_prompts)
    _write_jsonl(OUT_DIR / "v2_drafter_val_independent.jsonl", val_indep)
    _write_jsonl(OUT_DIR / "latency_suite_v2.jsonl", lat_v2)
    _write_jsonl(OUT_DIR / "exactness_audit_prompts.jsonl", audit_prompts)
    _write_jsonl(OUT_DIR / "f7_confirmation_eval.jsonl", f7_conf)

    # Manifest summary
    def _dom_counts(rows: List[Dict[str, Any]], key: str = "domain") -> Dict[str, int]:
        c: Dict[str, int] = {}
        for r in rows:
            d = r.get(key, "unknown")
            c[d] = c.get(d, 0) + 1
        return dict(sorted(c.items()))

    manifest = {
        "zero_overlap_verified": True,
        "phase1_excluded_source_ids": len(ex_ids),
        "splits": {
            "v2_drafter_prompts": {
                "count": len(v2_drafter_prompts),
                "by_macro_domain": _dom_counts(v2_drafter_prompts, "macro_domain"),
                "by_domain": _dom_counts(v2_drafter_prompts, "domain"),
            },
            "v2_long_context_prompts": {
                "count": len(v2_long_prompts),
                "by_domain": _dom_counts(v2_long_prompts, "domain"),
                "by_ctx_bucket": _dom_counts(v2_long_prompts, "target_ctx_bucket"),
                "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in v2_long_prompts) / max(1, len(v2_long_prompts)), 1),
            },
            "v2_drafter_val_independent": {"count": len(val_indep), "by_domain": _dom_counts(val_indep)},
            "latency_suite_v2": {"count": len(lat_v2), "by_domain": _dom_counts(lat_v2), "by_bucket": _dom_counts(lat_v2, "length_bucket")},
            "exactness_audit_prompts": {"count": len(audit_prompts), "by_domain": _dom_counts(audit_prompts)},
            "f7_confirmation_eval": {"count": len(f7_conf), "by_domain": _dom_counts(f7_conf)},
        },
    }
    (OUT_DIR / "v2_dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[V2-DATA] COMPLETE! Manifest:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
