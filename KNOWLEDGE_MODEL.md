# NativeAI 3.0 — bilingual knowledge-model experiment

This release contains two distinct components. They are deliberately described separately so that retrieval is not misrepresented as neural generation.

## 1. Independently trained neural checkpoint

`models/nativeai-knowledge-500k-best-validation.naigpt` is a real decoder-only Transformer initialized from random weights and trained by NativeAI's own C++20 training engine. No pretrained weights were imported, and PyTorch/TensorFlow were not used.

| Property | Value |
|---|---:|
| Parameters | 504,480 |
| Layers / width / heads | 3 / 96 / 4 |
| Context | 128 byte tokens |
| Weights | FP32 |
| Optimizer | Adafactor |
| Training examples | 106 bilingual Q&A records |
| Held-out validation examples | 26 |
| Epochs | 4 |
| Initial validation loss | 6.19868 nats/byte-token |
| Final validation loss | 2.09291 nats/byte-token |
| Training time | 24.86 seconds in the current virtual build environment |

A longer 8-epoch experiment on the earlier, pre-ID-normalization split reached training loss 1.68803 while validation loss rose to 2.05697. That run is not included in this release because the final split was rebuilt with globally unique IDs. The bundled 4-epoch checkpoint is the reproducible baseline for the current split.

**Important limitation:** the checkpoint loads and performs neural inference, but its generated answers are not coherent enough to call it a usable conversational language model. Smoke prompts produced repetitive/garbled text. A lower loss alone does not prove factual understanding. The checkpoint is a genuine training artifact and an honest baseline, not a ChatGPT-like assistant.

## 2. Grounded bilingual knowledge database

`knowledge/nativeai-core-knowledge.naidb` contains 132 Arabic/English records sourced from `data/core_knowledge.jsonl` and `data/curated_facts.jsonl`. It is used by the existing NativeAI C++ retrieval engine. Exact smoke checks confirm it can retrieve the Solar System planet-count fact in both English and Arabic.

This retrieval component is what currently provides reliable factual answers. It is not the neural checkpoint generating those sentences. Keeping the distinction explicit avoids claiming that the small Transformer has learned facts it does not yet reliably reproduce.

## Reproduction

From this directory:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNATIVEAI_USE_OPENMP=ON -DNATIVEAI_NATIVE_ARCH=ON
cmake --build build -j2
ctest --test-dir build --output-on-failure

# Re-train the 504,480-parameter FP32 model from scratch:
./build/nativeai-gpt-train data/knowledge_training.jsonl models/retrained.naigpt \
  3 96 4 128 4 0.003 2 0 1.0 fp32 data/knowledge_validation.jsonl

# Evaluate the bundled neural checkpoint:
./build/nativeai-gpt-eval models/nativeai-knowledge-500k-best-validation.naigpt \
  data/knowledge_validation.jsonl

# Query the grounded knowledge database:
./scripts/build_knowledge.sh
./build/nativeai ask knowledge/nativeai-core-knowledge.naidb \
  'How many planets are in the Solar System?'
```

The training and validation split is disjoint by record ID. The validation records are not passed to the trainer.

## NativeAI 3.1 calibration and inference update

The 3.1 release adds top-k, top-p, repetition penalty, and fixed-seed generation controls. A reproducible five-rate sweep selected the same 504,480-parameter checkpoint already bundled in this release: learning rate 0.003 for four epochs, validation loss 2.09291. Its SHA-256 matched the existing checkpoint exactly, confirming deterministic reproduction in this environment.

The other tested rates scored 2.12824 (0.001), 2.14061 (0.002), 2.13616 (0.005), and 2.26690 (0.008). Training for eight epochs at 0.003 reduced training loss to 1.67960 but worsened validation loss to 2.16722, consistent with overfitting on the small corpus.

The updated sampler makes decoding controls reproducible and avoids unrestricted full-vocabulary sampling, but it does **not** solve the model's language-quality limitation. A fixed-seed 80-byte generation smoke still produced garbled text. The model should not be represented as a coherent chatbot.
