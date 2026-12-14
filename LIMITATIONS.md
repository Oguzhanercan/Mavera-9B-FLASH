# Limitations

## Numerical behaviour

- **Exact equivalence only holds in exact arithmetic.** In exact arithmetic, greedy speculative decoding returns the same tokens as greedy autoregressive decoding. In BF16 on GPUs, verification uses batched kernels with a different floating-point reduction order, so near-tied logits can flip and generations can diverge. In default mode, 10 of 40 test prompts were identical to AR at 128 tokens. GSM8K-TR outputs were identical for 535 of 1,319 items. Default vLLM AR is itself not fully run-to-run deterministic.
- **`VLLM_BATCH_INVARIANT=1` restores identical greedy outputs** in our tests: 360/360 prompts on A100 with vLLM 0.35.0. This mode is about 2.5× slower in absolute terms. In a batched 120-prompt run, speculation was slower than batch-invariant AR (0.74×).
- **Other settings are untested.** Exactness was not tested on other GPUs, vLLM versions, tensor-parallel setups or with `temperature > 0`. Stochastic sampling was not evaluated.

## Performance scope

- **Workload dependence:** the speedup ranges from about 1.4× (Turkish prose/QA, JSON) to about 2.2× (math). Domain estimates use 6 prompts each.
- **Long prompts:** the benefit shrinks with prompt length, to about 1.06× at 4K–8K tokens. Those prompts overlap the drafter's training documents, so real long-context gains may be lower.
- **Concurrency:** the benefit shrinks with concurrency (1.16× aggregate throughput at c=16).
- **Repetitive outputs:** 14 of 42 latency prompts produced repetitive AR output, which is easy to draft. The non-looping subset gives a similar speedup (1.74×).
- **Tested configuration:** NVIDIA A100 (sm_80), BF16, vLLM 0.35.0. Quantized targets and other engines are untested.

## Evaluation caveats

- **Seeds:** single-seed training and evaluation.
- **Statistics:** only GSM8K-TR has a formal non-inferiority test, and it passes narrowly. HumanEval (N=164) is underpowered.
- **Task formats:** the letter-generation multiple-choice protocol differs from standard log-likelihood scoring.
- **Dataset revisions:** these are not pinned inside the evaluation scripts.
- **Overlap with training data:**
  - 42 latency prompts vs drafter training data (prompts, target continuations, distillation and long-context text):
    - **1 exact match**: `v2lat_math_3` appears verbatim in the V2 drafter prompts.
    - **3 meaningful near-duplicates**: `v2lat_math_4` and `v2lat_math_5` come from the same Turkish math template generator as training prompts and differ only in numbers; `v2lat_python_3` paraphrases a training task whose solution appears in the distillation documents.
    - Excluding all 4 gives 1.706× [1.567, 1.862] on 38 prompts (16K), vs 1.729× on all 42. The remaining prompts share only the prompt format with training items, not content.
  - Small 13-gram overlaps exist between drafter training text and HellaSwag-TR (4 items) and MBPP (11 items). These can only affect draft acceptance, not target answers.
- **Checkpoint selection:** the validation set used to report drafter agreement was also used to choose the checkpoint.

## Model scope

- The drafter does not change the target. Bilge-9B-base is a raw base model: it is not instruction- or safety-tuned for chat and can loop under greedy decoding.
- The adaptive-K decoder in `flash_tr/decoding/adaptive.py` is an experimental reference implementation and is not part of the released serving configuration.
