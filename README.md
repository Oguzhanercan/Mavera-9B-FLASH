# Mavera-FLASH-9B

> **Built with Bilge** — https://bilge.gov.tr/license
> The released drafter is derived from Bilge-9B-base, developed by TÜBİTAK BİLGEM. This is an independent project, not endorsed, approved, tested, certified or validated by TÜBİTAK or TÜBİTAK BİLGEM.

Mavera-FLASH-9B is a speculative decoding drafter for [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base). It makes inference faster and is not a new language model. This repository contains the research code used to train, export and evaluate it. The weights are published separately on Hugging Face: [`oguzhanercan/Mavera-FLASH-9B`](https://huggingface.co/oguzhanercan/Mavera-FLASH-9B).

In short:

- **Drafter:** an EAGLE-3-compatible drafter (167.79M trainable parameters). It reads layers 12, 24 and 35 of the frozen target.
- **Training objective:** Soft-MTP KL-gradient recovery through the target's shared, frozen output head.
- **Vocabulary:** frequency-ranked draft vocabularies (16K / 32K), FR-Spec style.
- **Serving:** native serving in vLLM 0.35.0 with `num_speculative_tokens=3`.
- **Speed:** 1.73× aggregate end-to-end speedup at concurrency 1 on an A100-80GB. Results vary by workload; see [EVALUATION.md](EVALUATION.md).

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
hf download oguzhanercan/Mavera-FLASH-9B --include "16k/*" --local-dir ./Mavera-FLASH-9B
vllm serve BILGEM-AI/Bilge-9B-base --dtype bfloat16 --max-model-len 8192 \
  --speculative-config '{"method": "eagle3", "model": "./Mavera-FLASH-9B/16k", "num_speculative_tokens": 3}'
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
