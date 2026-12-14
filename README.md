<p align="center">
  <img src="assets/mavera-banner.png" alt="Mavera" width="100%">
</p>

<h1 align="center">Mavera-9B-FLASH</h1>

<p align="center">An EAGLE-3-compatible speculative decoding accelerator for Bilge-9B-base</p>

<p align="center">
  <a href="https://huggingface.co/oguzhanercan/Mavera-9B-FLASH">Model Weights</a> ·
  <a href="https://github.com/Oguzhanercan/Mavera-9B-FLASH">GitHub</a> ·
  <a href="https://oguzhanercan.github.io/">Author Website</a>
</p>

<p align="center">
  <a href="https://bilge.gov.tr/license">Built with Bilge</a> ·
  upstream model: <a href="https://huggingface.co/BILGEM-AI/Bilge-9B-base">BILGEM-AI/Bilge-9B-base</a>
</p>

Mavera-9B-FLASH is a draft model for speculative decoding. It speeds up inference of [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) and cannot generate text on its own; Bilge-9B-base verifies every token. This repository contains the code used to train, export and evaluate the drafter. The weights and the serving guide are on [Hugging Face](https://huggingface.co/oguzhanercan/Mavera-9B-FLASH).

The drafter derives from Bilge-9B-base, developed by TÜBİTAK BİLGEM. It is an independent project and is not endorsed, approved, tested, certified or validated by TÜBİTAK or TÜBİTAK BİLGEM.

## Overview

```
Bilge-9B-base (frozen)                      Mavera-9B-FLASH drafter (167.79M params)
  layers 12, 24, 35  ── h12 ⊕ h24 ⊕ h35 ──▶  fc (3×4096 → 4096)
  token embeddings   ── e(x_t+1) ────────▶  1 decoder block, run K=3 times recurrently
                                            frequency-ranked head (16K or 32K rows of Bilge's lm_head)
                         ◀── 3 proposed tokens; one target forward pass verifies them ──
```

- **Training:** Soft-MTP KL-gradient recovery through the target's shared, frozen output head, with EAGLE-3 training-time-test unrolling. Bilge-9B-base stays frozen.
- **Serving:** native vLLM 0.35.0 (`method: eagle3`, `num_speculative_tokens: 3`).
- **Measured speed:** A100-80GB, BF16, concurrency 1, 42 prompts × 192 tokens.
  - 1.73× aggregate end-to-end speedup;
  - 1.71× on the 38 prompts without training-data overlap;
  - by domain, from about 1.4× (Turkish prose/QA, JSON) to about 2.2× (math).
- **Where it helps less:**
  - prompts of 4K–8K tokens: about 1.06×;
  - high concurrency: 1.16× aggregate at c=16;
  - batch-invariant batched serving: 0.74×.
- **Numerical behaviour:** default BF16 serving is not bit-identical to autoregressive decoding. `VLLM_BATCH_INVARIANT=1` gave identical greedy outputs in all 360 tests on an A100.

## Mavera model family

The two models are separate research artifacts. There is no merged, accelerated multimodal model.

- **Mavera-9B-FLASH** (this repository): inference acceleration for text generation with Bilge-9B-base.
- **[Mavera-9B-VLM](https://huggingface.co/oguzhanercan/Mavera-9B-VLM):** a multimodal research preview built on Bilge-9B-base and SigLIP 2.

Speculative decoding, EAGLE-3, Soft-MTP and FR-Spec are prior work (see [References](#references)). This project adapts and integrates them for Bilge-9B-base, and engineers and evaluates the result.

## Repository layout

```
flash_tr/
  config.py                    drafter / objective configuration
  modeling/flash_head.py       drafter, TTT unrolling, target feature hooks
  modeling/vocab_mapping.py    frequency-ranked vocabulary (t2d / d2t)
  modeling/export_speculators.py  export to the vLLM speculators Eagle3 format
  objectives/soft_mtp.py       Soft-MTP / hard-MTP / direct-KL objectives, chunked linear CE
  decoding/speculative.py      reference greedy speculative decoder (PyTorch, batch size 1)
  decoding/adaptive.py         experimental adaptive-K reference decoder (not used for serving)
  data/collator.py             document packing with per-document masks
scripts/                       data preparation, training, export and vLLM evaluation (see REPRODUCIBILITY.md)
tests/                         CPU correctness tests on tiny random models
configs/flash_head_bilge9b.json
results/benchmarks.json        aggregate results of the release evaluation
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training and evaluation need a CUDA GPU with BF16 support. The release was produced on A100 40/80 GB. The CPU tests run anywhere:

```bash
python -m pytest -q tests
```

## Serving the released drafter

```bash
pip install vllm==0.35.0
hf download oguzhanercan/Mavera-9B-FLASH --include "16k/*" --local-dir ./Mavera-9B-FLASH-weights
vllm serve BILGEM-AI/Bilge-9B-base --dtype bfloat16 --max-model-len 8192 \
  --speculative-config '{"method": "eagle3", "model": "./Mavera-9B-FLASH-weights/16k", "num_speculative_tokens": 3}'
```

Set `VLLM_BATCH_INVARIANT=1` if you need greedy output that is bit-identical to autoregressive vLLM. This mode is slower; see [LIMITATIONS.md](LIMITATIONS.md).

## Documentation

- [REPRODUCIBILITY.md](REPRODUCIBILITY.md): data, training lineage, export, environment.
- [EVALUATION.md](EVALUATION.md): protocols and results.
- [LIMITATIONS.md](LIMITATIONS.md): numerical behaviour, scope and known caveats.

## References

- Y. Leviathan, M. Kalman, Y. Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023. arXiv:2211.17192
- C. Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling.* 2023. arXiv:2302.01318
- Y. Li, F. Wei, C. Zhang, H. Zhang. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty.* 2024. arXiv:2401.15077
- Y. Li, F. Wei, C. Zhang, H. Zhang. *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test.* 2025. arXiv:2503.01840
- J. Teoh. *Multi-Token Prediction Done Right.* 2026. arXiv:2610.38331 (Soft-MTP / KL gradient recovery)
- W. Zhao et al. *FR-Spec: Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling.* 2025. arXiv:2502.14856
- Thinking Machines Lab. *Defeating Nondeterminism in LLM Inference.* 2025; vLLM batch invariance documentation.
- vLLM and `vllm-project/speculators` (Eagle3 checkpoint format).

## License

The code in this repository is licensed under Apache-2.0 (see [LICENSE](LICENSE)). The drafter **weights** are a derivative of Bilge-9B-base and are distributed separately under the TÜBİTAK Bilge Community License Agreement. Training and evaluation datasets are not redistributed here; each keeps its own license.
