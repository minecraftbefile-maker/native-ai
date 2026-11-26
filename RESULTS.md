# NativeAI 3.2.0 — verified answer-quality fixes

# NativeAI 3.2.0 — output quality report

## What was wrong

The retrieval engine could select a document because of a small lexical overlap and then assemble sentences from several candidate records. That could return a fluent sentence that did not answer the user's question. For example, a question about quantum physics could receive an unrelated plate-tectonics sentence because both queries contained a generic word such as “explain” or “their”.

The neural GPT checkpoint has a separate, larger limitation: it is a 256-byte-token, 504,480-parameter experimental model trained on a small bilingual dataset. Its generated text remains repetitive and incoherent. Sampling controls do not fix that underlying learning/tokenization limitation.

## Changes in 3.2.0

1. Exact question matches return the curated answer verbatim.
2. Non-exact matches require query-term coverage and at least one meaningful match in the stored question.
3. One-term queries must match the stored question, not merely a word in an unrelated answer.
4. Weak matches are rejected with an explicit “not enough information” response.
5. Sentence-level cross-document splicing was removed. The system returns one coherent answer record instead.
6. English query wrappers are treated as stopwords, improving natural paraphrases.
7. Arabic question punctuation is normalized.

## Verification

Release build: successful.

CTest: **24/24 passed in the final CPU-only verification (including GPU-backend policy and CLI-version tests).**.

Dedicated answer-quality regression checks:

- `Explain photosynthesis` → relevant curated photosynthesis answer.
- `Tell me about plate tectonics` → relevant curated plate-tectonics answer.
- `ما هو الذكاء الاصطناعي؟` → relevant Arabic answer.
- `Explain quantum physics` → explicit abstention; no unrelated answer is fabricated.

Additional manual checks against the bundled 132-record database confirmed correct answers for photosynthesis, plate tectonics, and artificial intelligence in English and Arabic, plus abstention for the unsupported quantum-physics question.

## What this does not claim

- The GPT model was not retrained in this release; its checkpoint is unchanged.
- Neural text generation is still not coherent enough for a dependable open-ended chatbot.
- Retrieval is not neural generation. The reliable factual answer path uses the stored knowledge database.
- The bundled database contains 132 curated bilingual records; it is not a comprehensive encyclopedia.

## Main remaining causes of poor neural generation

- GPT still uses a fixed 256-symbol byte vocabulary.
- The existing byte-level BPE tokenizer is used by the retrieval engine but is not integrated into GPT embeddings, training sequences, generation, or checkpoints.
- The context window is 128 bytes, which is very short for natural-language examples.
- The neural training corpus is too small and narrow for broad language competence.

A genuine neural-quality upgrade therefore requires a tokenizer-aware GPT vocabulary/checkpoint format, longer token-based context, larger licensed/curated corpora, and held-out generation benchmarks—not merely more epochs or a larger parameter count.

--- Historical training and model results ---

# NativeAI 2.9.0 — training correctness, speed and loss experiments

## Implemented

- Reworked linear backward propagation for CPU SIMD: input-gradient dot products now use FP32 vector reductions; weight gradients accumulate over contiguous output channels rather than strided per-weight reductions.
- Replaced scalar double-precision attention dot loops with SIMD-friendly FP32 dot products in training, backward recomputation, and inference.
- Retained finite-gradient/loss guards, token-exact accumulation, and Q4/Q2 residual feedback.
- Added optional deterministic per-epoch cosine learning-rate decay (`--cosine-lr`). Constant LR is the default because the measured validation set favored it.
- Scheduler choice is stored in `NAITR29` training states; `NAITR28` and `NAITR25` remain readable. Resume-equivalence now tests the scheduled path.
- Changed default CLI learning rate from 0.0003 to 0.001 based on the bundled dataset sweep; explicit LR values remain supported.
- Fixed the already-completed-resume path to evaluate and report current checkpoint loss rather than printing uninitialized zero metrics.

## Controlled NativeAI 2.8 vs 2.9 speed comparison

Both source versions were cleanly built in Release mode on the same Linux x86-64 virtual CPU environment. Both runs used the same dataset, validation file, model initialization seed, model shape, Q4 precision, optimizer, learning rate, context, gradient accumulation, and thread count.

- Training: `data/real_world_training.jsonl` (112 records)
- Validation: `data/real_world_validation.jsonl` (20 held-out records)
- Model: 170,304 parameters; 2 layers; width 64; 4 heads; context 96
- Precision: Q4; epochs: 3; LR: 0.0003; accumulation: 2; `NATIVEAI_THREADS=2`

| Measurement | NativeAI 2.8 | NativeAI 2.9 |
|---|---:|---:|
| Training time | 21.4499 s | 10.5460 s |
| Throughput | 3,018.76 byte-tokens/s | 6,139.98 byte-tokens/s |
| Initial training loss | 6.15439 | 6.15439 |
| Final training loss | 2.22520 | 2.22776 |
| Initial validation loss | 6.15349 | 6.15349 |
| Final validation loss | 2.33924 | 2.33610 |

Measured speedup: **2.03×**. Training loss differs by 0.00256 nats/byte-token and validation loss improves by 0.00314; this indicates the speed change did not materially degrade the tested training result. It is a small-model CPU benchmark, not a universal speed claim.

## Learning-rate sweep and actual trained Q4 checkpoints

All sweep runs used the same 170,304-parameter Q4 model initialization, real-information training corpus, held-out validation corpus, 2 layers, width 64, 4 heads, context 96, gradient accumulation 2, and 6 epochs unless noted.

| Learning rate / schedule | Epochs | Training loss | Validation loss | Time |
|---|---:|---:|---:|---:|
| 0.00015 constant | 6 | 2.22339 | 2.34076 | 20.50 s |
| 0.0005 constant | 6 | 1.82250 | 2.12379 | 21.63 s |
| 0.001 constant | 6 | 1.75431 | 2.11822 | 22.62 s |
| 0.002 constant | 6 | 1.76910 | 2.11236 | 21.90 s |
| 0.003 constant | 6 | 1.79367 | 2.10873 | 22.72 s |
| 0.005 constant | 6 | 1.89590 | 2.05552 | 20.52 s |
| 0.008 constant | 6 | 2.01364 | 2.08583 | 21.71 s |
| 0.003 constant | 8 | **1.73944** | 2.13957 | 27.77 s |
| 0.005 constant | 8 | 1.86301 | **2.06794** | 27.31 s |
| 0.0003 cosine | 8 | 2.02764 | 2.20022 | 27.27 s |
| 0.003 constant | 12 | **1.61146** | 2.23770 | resumed run; final 2 epochs took 7.50 s |

The best training loss and best validation loss differ. The 0.003/8-epoch checkpoint fits the training corpus most closely; the 0.005/8-epoch checkpoint has the best held-out validation loss in this sweep. The default LR of 0.001 is a compromise and not claimed to be universally optimal.

Included trained checkpoints:

- `models/nativeai-real-world-q4-8ep.naigpt` — 170,304 parameters, Q4, 8 epochs, LR 0.003.
- `models/nativeai-real-world-q4-generalizing.naigpt` — 170,304 parameters, Q4, 8 epochs, LR 0.005.
- `models/nativeai-real-world-q4-low-train-loss.naigpt` — 170,304 parameters, Q4, 12 epochs, LR 0.003; training loss fell further while validation loss rose, exposing overfitting.

Both were reloaded and evaluated with the NativeAI evaluator. Text generation is still not coherent enough for assistant use: the model is tiny, byte-level (256 symbols), and trained on a small corpus. Loss reduction is not equivalent to language competence.

## Build and verification

Release build command:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DNATIVEAI_USE_OPENMP=ON -DNATIVEAI_NATIVE_ARCH=ON -DNATIVEAI_ENABLE_LTO=OFF
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

- C++20 Release build: PASS.
- Compiler warnings: 0.
- Test environment: AMD EPYC 9V74 virtual CPU, 3 visible CPUs with a 2-CPU cgroup quota, 4 GiB cgroup memory limit; these are not the user laptop benchmarks.
- CTest: **18/18 PASS**.
- Resume equivalence: PASS with cosine scheduler serialized/restored.
- CLI cosine schedule selection: PASS.
- Q4/Q2 training and checkpoint reload: PASS.
- Parameter-split training, merge, warm start and branch resume: PASS.
- Fresh extracted-package Release build and CTest: PASS (18/18).

## Limits

- No billion-parameter model was trained in this release.
- The 1B Q4 split-training figures remain preflight estimates from 2.8; this release improves compute throughput but does not change the fact that all model weights and full-model activations are required for each parameter shard.
- The 2.03× speedup was measured on a small 170K-parameter Q4 model in a virtual CPU environment. It must not be represented as a benchmark on the user's Dell laptop or as a speedup for 1B training.
- NativeAI remains an experimental FP32-gradient, byte-tokenized CPU Transformer. No BPE, GPU training, distributed training, or production-scale language quality is claimed.

---

# NativeAI 2.8.0 — parameter-split training verification

## Implemented behavior

- `nativeai-gpt-split-train` defaults to 10 parameter branches and 2 merge rounds; supports 2–64 branches and 1–100 rounds.
- Each branch trains on the **complete same corpus**, but only owns the tensors whose global tensor index modulo branch count equals its branch index.
- Frozen tensors still participate in forward propagation and in the backward pass for input gradients. Their weight gradients, Adafactor state, and Q4/Q2 FP16 error-feedback residuals are not allocated.
- Branches execute sequentially. In each round they all start from the same base checkpoint; the merger assembles each tensor from its owning branch. The merged model becomes the base for the next round.
- `--init-from` supports warm-starting all branches from a user checkpoint. Training optimizer statistics start fresh; resumable `.trainstate` files preserve optimizer statistics and shard identity.
- New `NAITR28` state files store shard index/count. The loader remains compatible with legacy `NAITR25` unsharded state files.
- Branch fingerprints include corpus, base checkpoint, architecture, precision, round, and branch identity. Completed branches are skipped on restart; interrupted branch training resumes through its `.trainstate`.
- `nativeai-gpt-merge --sharded` assembles tensor ownership. The default merger mode remains arithmetic weight averaging for generic same-initialization model-soup experiments.
- `fp32`, `q4`, and `q2` are selectable before initialization. `nativeai-gpt-init` now creates FP32, Q4, or Q2 inference checkpoints.

## Build and tests

Release build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DNATIVEAI_USE_OPENMP=ON -DNATIVEAI_NATIVE_ARCH=ON -DNATIVEAI_ENABLE_LTO=OFF
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

Results:

- C++20 Release build: PASS.
- Compiler warnings in final build log: 0.
- CTest: **18/18 PASS**.
- Split smoke covers Q4 and Q2 parameter shards, two merge rounds, branch-resume skipping, merged inference, direct warm-start training, and split warm-start from an existing checkpoint.
- CLI resume test now also creates and resumes a nonzero parameter shard, validating that shard identity is stored and restored.
- New 1B memory regression test confirms all ten branches receive valid tensor ownership and that the estimated peak is materially lower than full-parameter training.
- ASan + UBSan builds completed for trainer, runner, merger, split trainer, evaluator, initializer, and memory test. The full split smoke (Q4/Q2, merge, two rounds, warm-start) passed with leak detection and halt-on-error enabled; the 1B shard-memory test also passed under sanitizers.

## 1.008B Q4 training-memory comparison

Configuration: 15 Transformer layers, width 2048, 16 heads, context 128, 1,008,007,168 parameters, Q4 weights.

| Training configuration | Estimated peak |
|---|---:|
| One branch owning all parameters | **6.54468 GiB** |
| Ten-way branch 0 | 1.56875 GiB |
| Ten-way branch 1 | 1.49695 GiB |
| Ten-way branch 2 | 1.42516 GiB |
| Ten-way branch 3 | 1.35774 GiB |
| Ten-way branch 4 | 1.37826 GiB |
| Ten-way branch 5 | 1.37826 GiB |
| Ten-way branch 6 | 1.44859 GiB |
| Ten-way branch 7 | 1.51893 GiB |
| Ten-way branch 8 | **1.58927 GiB** |
| Ten-way branch 9 | 1.56581 GiB |

The tested ten-way range is **1.35774–1.58927 GiB**, around 4.1–4.8× below the full-parameter estimate. Estimates include full Q4 weights, full-model activation/dequantization workspace, and only the current branch's gradients, optimizer state and quantized error feedback. They are preflight estimates, not measured 1B training RSS.

A real 1B Q4 parameter-branch training attempt was started in the CPU test environment but did not finish within the five-minute execution limit. No trained 1B checkpoint was produced. The 1B figures above are memory estimates verified by regression tests, not evidence of completed billion-parameter training. CPU compute time remains a major practical limitation.

## Real-information parameter-split training run

Dataset:

- `data/real_world_training.jsonl`: 112 bilingual science/technology records.
- `data/real_world_validation.jsonl`: 20 held-out records.

Experiment:

- 34,912 parameters; 1 layer; width 32; 4 heads; context 64.
- Q4 selected before initialization.
- 10 parameter branches, 2 merge rounds.
- Each branch trained on the complete training corpus for 2 local epochs per round.
- Branches ran sequentially and the merged checkpoint was evaluated after each round.

| Model state | Validation cross-entropy |
|---|---:|
| Random initialization | 6.15909 |
| After parameter-shard round 1 | 5.17983 |
| After parameter-shard round 2 | **4.39131** |
| Single Q4 model, full corpus, 2 epochs | **2.58566** |

The parameter-split model improves over initialization, and the second round improves over the first. However, it remains behind ordinary full-model training on this small dataset. The split mode is a memory-saving block-coordinate approach; it does not guarantee identical convergence or validation quality. More rounds, better shard scheduling, and optimizer-state coordination may improve results.

The merged 10-way Q4 model, its deterministic base checkpoint, all 20 branch checkpoints/metadata files, and the full-model baseline are included in `models/split-training/`.

Text generation from this small byte-level model remains incoherent. Loss reduction on a small corpus is not evidence of broad language ability.

## Memory and quality boundaries

- Parameter splitting reduces gradient, optimizer, and Q4/Q2 error-feedback allocations. It does **not** split or remove the full model weights, full-model forward/backward activations, or layer dequantization workspace.
- The estimated 1B Q4 peak falls from 6.54 GiB to approximately 1.36–1.59 GiB per branch, but actual peak RAM, operating-system overhead, and CPU runtime must be measured on the target device.
- Branch checkpoints must be created from the same base within a round. The split trainer guarantees this. The standalone `--sharded` merger checks architecture/precision but cannot independently prove common ancestry.
- The 1B Q4 checkpoint was not trained in this release. No production-grade 1B language model or PyTorch superiority is claimed.

## Commands

Ten-way Q4 split training (two rounds by default):

```bash
./build/nativeai-gpt-split-train data/real_world_training.jsonl models/split-q4.naigpt \
  10 15 2048 16 128 1 0.0001 1 0 1.0 q4 data/real_world_validation.jsonl
```

Set five rounds:

```bash
./build/nativeai-gpt-split-train corpus.jsonl models/split-q4.naigpt \
  10 15 2048 16 128 1 0.0001 1 0 1.0 q4 validation.jsonl --rounds 5
```

Warm-start from an existing checkpoint:

```bash
./build/nativeai-gpt-split-train corpus.jsonl models/split-q4.naigpt \
  10 15 2048 16 128 1 0.0001 1 0 1.0 q4 validation.jsonl \
  --init-from models/base-q4.naigpt --rounds 3
```

# NativeAI 3.1.0 — generation controls and knowledge-model sweep

- Added top-k sampling, top-p nucleus filtering, repetition penalty, and deterministic seed control to `nativeai-gpt-run`.
- Added CLI validation for token count, temperature, top-k, top-p, and repetition penalty.
- Added `tests/gpt_generation_sampling.sh`; verifies repeatability with a fixed seed, exact output byte count, top-k=1, and rejection of invalid top-p.
- Added `scripts/train_knowledge_model.sh` to run five learning rates and select the lowest held-out validation loss without overwriting the bundled model.
- Full sweep validation losses: 0.001 → 2.12824; 0.002 → 2.14061; 0.003 → 2.09291; 0.005 → 2.13616; 0.008 → 2.26690 nats/byte-token.
- The best candidate's SHA-256 exactly matched the bundled 504,480-parameter checkpoint. The release retains the same best model rather than replacing it with a worse candidate.
- 0.003 for 8 epochs scored 2.16722 validation despite lower training loss (1.67960), showing overfitting; more epochs are not automatically better.
- Generation remains incoherent in smoke tests. Sampling improvements are decoding controls, not a claim of improved language understanding.
- Full regression suite: 20/20 tests passed after the changes.
