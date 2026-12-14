# Reproducibility

The release was produced on single NVIDIA A100 GPUs (40 GB and 80 GB) in BF16. The scripts in `scripts/` are the scripts that were run. Their default paths assume a scratch layout under `/content/`; override them with the environment variables listed below.

## Environment

| Component | Version |
|---|---|
| Python | 3.12 |
| torch | 2.14.0+cu130 (training ran on 2.14.1+cu130) |
| transformers | 5.25.1 |
| vllm | 0.35.0 (separate virtual environment for serving and evaluation) |
| Target | `BILGEM-AI/Bilge-9B-base` @ `80a1afcddd45b33cebad7924d3233316d33dde88` |

Pin the target revision when you reproduce. The training and evaluation scripts load the default branch, which matched this revision at the time.

## 1. Data preparation (CPU)

```bash
export FLASH_ROOT=$PWD                # outputs go to $FLASH_ROOT/artifacts/
python scripts/prepare_datasets.py            # Phase I prompts, distillation text, held-out splits, 60-task SQL eval
python scripts/prepare_v2_datasets.py         # V2 prompts, long-context prompts, independent validation, latency suite
python scripts/prepare_v2_distill_docs.py     # V2 online-distillation documents
```

Sources: `wikimedia/wikipedia` (20231101.tr/en, CC BY-SA 3.0), `openai/gsm8k` train split (MIT), `iamtarun/python_code_instructions_18k_alpaca` (no license declared on its card), `gretelai/synthetic_text_to_sql` (Apache-2.0), plus procedurally generated Turkish math and SQL tasks. Generated data is not included in this repository.

## 2. Training lineage of the released checkpoint

| Stage | Script | Init | Steps (cumulative) | Training pool |
|---|---|---|---:|---|
| Target continuations (Phase I) | `colab_f1_pilot.py` | – | – | Bilge-9B-base greedy continuations of drafter prompts |
| M0 | `colab_scale_drafter.py` | random (seed 2026) | 720 | 1.22M tokens |
| M1 → M2 | `colab_v2_scale_drafter.py` (calls `vllm_target_gen.py`) | M0 | 1,270 → 1,920 | 2.93M → 4.65M tokens |

Shared settings: K=3 training-time-test unrolling, Soft-MTP with horizon weights 0.5/0.3/0.2, FP32 gradient routing, chunked linear cross-entropy, AdamW (β=0.9/0.95, wd 0.01), cosine LR (M1 1.5e-4→3e-5, M2 1e-4→1e-5), gradient clipping 1.0. Each optimizer step uses 2 micro-batches. The target model is frozen (`requires_grad=False`, features extracted under `no_grad`).

The "training pool" counts every token in the training documents, including long-context prefixes that are only used as context. Cumulative supervised horizon-1 positions for M2 are 4.63M.

`colab_v2_scale_drafter.py` exports both vocabularies in vLLM speculators Eagle3 format through `flash_tr/modeling/export_speculators.py`. The 16K/32K vocabularies are frequency-ranked over Phase I + V2 target continuations + distillation text, with token ids 0–2 always included.

`colab_f1_f2_complete.py` contains the small Soft-MTP vs direct-KL vs hard-MTP ablation (198 steps, K=2, one seed).

### Exact commands

The exact settings are in `configs/release_training.env`. Note that the release run used `V2_M1_STEPS=550` and `V2_M2_STEPS=650`, not the script defaults. Run from the repository root; data from step 1 must be in `artifacts/datasets*/`.

```bash
set -a; source configs/release_training.env; set +a
export COLAB_CODE_DIR=$PWD

# Phase I target continuations (writes drafter_corpus_f1.jsonl), then M0
COLAB_ARTIFACTS_DIR=out/f1 COLAB_CKPT_DIR=out/f1_ckpt python scripts/colab_f1_pilot.py
cp out/f1/drafter_corpus_f1.jsonl artifacts/datasets/
COLAB_ARTIFACTS_DIR=out/m0 COLAB_CKPT_DIR=out/m0_ckpt python scripts/colab_scale_drafter.py
#   -> out/m0/flash_head_scaled_k3.pt, out/m0/scaled_token_counts.json

# V2: vLLM target generation (inside the script), M1, M2, and 16K/32K Eagle3 exports
FLASH_CODE_DIR=$PWD FLASH_ARTIFACTS_DIR=out/v2 \
FLASH_CKPT_PATH=out/m0/flash_head_scaled_k3.pt FLASH_COUNTS_PATH=out/m0/scaled_token_counts.json \
python scripts/colab_v2_scale_drafter.py
#   -> out/v2/flash_head_v2_5m.pt (M2), speculators_eagle3_v2_final_v{16000,32000}.tar.gz
```

Notes:

- `colab_v2_scale_drafter.py` creates a separate vLLM 0.35.0 environment under `/content/vllm_venv` for target generation. Edit `_ensure_vllm_venv` if `/content` is not writable.
- The scripts check for an A100 (`COLAB_EXPECTED_GPU`).
- Training is not bit-reproducible across hardware or library versions. The released weights are the reference artifact.

## 3. Evaluation (vLLM environment)

| What | Script |
|---|---|
| Task scores, AR vs FLASH (full sets) | `vllm_release_benchmarks.py --config-tag ar ...` and `--spec-model <export> --num-spec-tokens 3` |
| Single-request / context / concurrency latency | `vllm_expanded_bench.py` (`VLLM_MODEL_ID`, `VLLM_EXPORT_16K`, `VLLM_EXPORT_32K`, `VLLM_SUITE_V2_PATH`, `VLLM_OUT_JSON`) |
| Default vs batch-invariant exactness | `vllm_release_determinism.py` (run once per `VLLM_BATCH_INVARIANT` setting) |
| `vllm serve` / offline smoke test | `vllm_smoke_commands.py` |
| Training-vs-vLLM feature parity | `vllm_parity_probe.py` then `compare_eager_vllm_parity.py` |
| Benchmark/training n-gram overlap | `audit_release_contamination.py` |
| Orchestration of the release evaluation | `colab_release_qual.py` |

Dataset revisions used for the reported results: `BILGEM-AI/GSM8K-TR@5d316a3`, `BILGEM-AI/ARC-Challenge-TR@c861177`, `BILGEM-AI/Hellaswag-TR@55e4ac2`, `BILGEM-AI/PIQA-TR@2f8e3fe`, `openai/openai_humaneval@7dce605`, `google-research-datasets/mbpp@4bb6404`. The scripts do not pin these revisions; pin them yourself when you reproduce.

HumanEval and MBPP execute model-generated code in a subprocess with a 5 s timeout. Run them only in an isolated environment.
