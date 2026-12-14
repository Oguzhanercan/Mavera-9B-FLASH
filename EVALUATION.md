# Evaluation

All runs use vLLM 0.35.0, BF16, greedy decoding (`temperature=0`, `repetition_penalty=1.0`) and `num_speculative_tokens=3`. Machine-readable results are in `results/benchmarks.json`.

## Latency (A100-SXM4-80GB, concurrency 1)

Protocol:

- 42 natural prompts (7 domains × 6), up to 192 output tokens, CUDA graphs enabled.
- Two short warm-up generations per engine, then one timed run per prompt.
- AR and FLASH run as separate engine instances on the same GPU.

**Speedup** = Σ AR end-to-end time ÷ Σ FLASH end-to-end time over the paired prompts, including prefill. The 95% CI is a paired prompt-level bootstrap (2,000 resamples). For reference, the token-throughput ratio is 1.71× and the mean of per-prompt ratios is 1.87×.

| Workload | 16K speedup [95% CI] | 32K speedup |
|---|---:|---:|
| All 42 prompts | 1.729× [1.592, 1.895] | 1.700× |
| Math | 2.238× | 2.200× |
| Python | 2.148× | 2.120× |
| SQL | 2.041× | 2.002× |
| English | 1.808× | 1.775× |
| Turkish prose | 1.386× | 1.361× |
| Turkish QA | 1.384× | 1.360× |
| JSON | 1.382× | 1.359× |

The domain rows have only 6 prompts each.

**Training-data overlap.** One prompt is an exact copy of a training prompt (`v2lat_math_3`), and three are meaningful near-duplicates (`v2lat_math_4`, `v2lat_math_5`, `v2lat_python_3`). Excluding them gives:

- 16K: 1.706× [1.567, 1.862] (n=38);
- 32K: 1.677×;
- the remaining math prompts: 2.17×.

Per-prompt details are in `results/latency42_overlap.json`.

Further results:

- **Output length (7 prompts):** 1.65× at 128 tokens, 1.79× at 512, 1.85× at 1024.
- **Prompt length (3 prompts each, 128 output tokens):** 1.57× at 128, 1.35× at 2K, 1.06× at 4K, 1.07× at 8K. These prompts overlap the online-distillation training documents, so the numbers are optimistic.
- **Concurrency (aggregate throughput):** 1.28× at c=4, 1.25× at c=8, 1.16× at c=16.
- **K=4 (32K vocabulary):** 1.68×. It accepts more tokens per round (0.91 vs 0.84) but is slower overall than K=3.

## Task scores with speculative decoding active (A100-SXM4-40GB)

Full test/validation sets, batched offline generation. Speculative decoding was confirmed active through vLLM's `spec_decode` accepted-token counters.

| Benchmark | N | AR | FLASH 16K | FLASH 32K |
|---|---:|---:|---:|---:|
| GSM8K-TR (3-shot, max 320 tokens) | 1,319 | 65.88 | 65.35 | 65.50 |
| ARC-Challenge-TR, letter generation | 1,172 | 73.46 | 73.46 | – |
| HellaSwag-TR, letter generation | 1,554 | 68.60 | 68.53 | – |
| PIQA-TR, letter generation | 1,838 | 69.37 | 69.42 | – |
| HumanEval pass@1 | 164 | 31.10 | 29.88 | 31.10 |
| MBPP pass@1 (3-shot) | 500 | 28.80 | 30.20 | 29.20 |
| SQL execution (60 synthetic tasks) | 60 | 76.67 | 81.67 | 81.67 |

How to read these numbers:

- **Non-inferiority:** GSM8K-TR 16K Δ = −0.53 pp, paired 95% CI [−1.90, +0.91], against a −2 pp margin. No other task has a formal non-inferiority claim.
- **Differences are noise:** the target weights are unchanged, so differences come only from BF16 numerical divergence. They are not capability changes.
- **Letter-generation tasks** produce about 2 tokens per item. They use generated answer letters rather than the usual log-likelihood scoring, and exercise speculative decoding only lightly.
- **Truncation:** 29/164 HumanEval outputs hit the token cap in both modes.

## Log-likelihood scores (speculation not exercised)

Multiple-choice log-likelihood scoring uses `prompt_logprobs` with `max_tokens=1`, so it does not run speculative decoding. These rows only confirm that the target's scores are unchanged.

| Benchmark | N | AR acc_norm | FLASH acc_norm |
|---|---:|---:|---:|
| ARC-Challenge-TR | 1,172 | 43.60 | 43.69 |
| HellaSwag-TR | 1,554 | 64.16 | 64.16 |
| PIQA-TR | 1,838 | 70.24 | 70.24 |

## Exactness (A100-SXM4-40GB)

| Setting | Prompts | Identical to AR | FLASH vs AR speed |
|---|---:|---:|---:|
| Default BF16, sequential, 128 tokens | 40 | 10/40 | 1.59× |
| `VLLM_BATCH_INVARIANT=1`, sequential | 40 | 40/40 (token ids) | 1.64× (43.34 vs 26.37 tok/s) |
| `VLLM_BATCH_INVARIANT=1`, batched | 120 | 120/120 (token ids) | 0.74× |
| `VLLM_BATCH_INVARIANT=1`, GSM8K-TR batched | 200 | 200/200 (decoded text + length) | 1.23× |

## Drafter validation (teacher-forced top-1 agreement with the target)

Measured on 160 independent prompts (14,266 horizon-1 positions), horizons 1/2/3. This set was also used to choose between M1 and M2.

| Checkpoint | Training pool | h1 | h2 | h3 |
|---|---:|---:|---:|---:|
| M0 | 1.22M | 41.57 | 31.99 | 27.77 |
| M1 | 2.93M | 48.51 | 38.83 | 33.95 |
| M2 (released) | 4.65M | 50.01 | 40.52 | 35.52 |
