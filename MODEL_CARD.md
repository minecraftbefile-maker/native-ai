# NativeAI Knowledge Model — Model Card

## Identity

- Checkpoint: `models/nativeai-knowledge-500k-best-validation.naigpt`
- Parameters: 504,480
- Architecture: decoder-only Transformer, 3 layers, width 96, 4 attention heads
- Context: 128 byte tokens
- Weights: FP32
- Initialization: random, seed recorded by the training run
- Optimizer: Adafactor
- Training implementation: NativeAI C++20 only

## Data

- 106 bilingual question/answer records for training
- 26 disjoint held-out validation records
- 132 total records in the educational knowledge set
- Data covers introductory computing, science, mathematics and general knowledge
- The corpus is small and is not a general web-scale language dataset

## Measured baseline

- Initial validation cross-entropy: 6.19868 nats/byte-token
- Selected checkpoint validation cross-entropy: 2.09291 nats/byte-token
- Training: 4 epochs, learning rate 0.003, gradient accumulation 2

Additional experiments on the same split:

| Learning rate | Epochs | Train loss | Validation loss | Wall time |
|---:|---:|---:|---:|---:|
| 0.003 | 8 | 1.67960 | 2.16722 | 31.84 s |
| 0.005 | 4 | 1.96403 | 2.13616 | 15.76 s |
| 0.008 | 4 | 2.14329 | 2.26690 | 16.54 s |

These runs used the current virtual execution environment, not the user's laptop. The existing 4-epoch checkpoint remains the best validation result among the recorded runs.

## Intended use

- Testing NativeAI's independent C++ Transformer training and checkpoint pipeline
- Educational experiments with small bilingual byte-level corpora
- Regression tests for loss evaluation and sampling

## Not intended for

- Production chat or factual question answering
- Medical, legal, financial or safety-critical decisions
- Claims of broad reasoning, robust multilingual understanding, or ChatGPT-level ability

## Known limitations

- Byte-level vocabulary makes Arabic and English text inefficiently tokenized.
- Context length is only 128 bytes.
- The dataset is tiny relative to model capacity and has limited topical coverage.
- The neural checkpoint does not reliably generate coherent answers. A low validation loss is evidence of next-byte prediction learning, not proof of factual knowledge or reasoning.
- Reliable factual answers in the current demo come from the separate retrieval database, not from neural generation.

## Reproduction

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNATIVEAI_USE_OPENMP=ON -DNATIVEAI_NATIVE_ARCH=ON
cmake --build build -j2
ctest --test-dir build --output-on-failure
./scripts/train_knowledge_model.sh models/knowledge-sweep
```
