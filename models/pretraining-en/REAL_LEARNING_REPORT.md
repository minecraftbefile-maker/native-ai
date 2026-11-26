# NativeAI English language-model training experiment

## What this is

This experiment trains NativeAI's own C++20 decoder-only Transformer using causal next-token prediction. During training, the model receives a token sequence and updates its weights by backpropagation and the Adafactor optimizer to predict the next token. At inference, `nativeai-gpt-run` generates tokens from the learned Transformer weights. It does **not** query the `.naidb` retrieval database.

## Dataset

- Source: NativeAI's existing English general-knowledge question/answer records (`data/pretraining-en/qa-split/`).
- Split: 163 training records and 41 validation records.
- Split rule: all records with identical answer text are assigned to the same side using a deterministic checksum, reducing answer-family leakage.
- Training prompt format: `User: ...` followed by `Assistant: ...`.
- Tokenizer: NativeAI byte-level BPE, 512 vocabulary entries.
- This is a small experimental dataset, not a foundation-model corpus.

## Model and actual training run

- Architecture: decoder-only Transformer, 2 layers, width 128, 4 attention heads, context 128.
- Parameters: 672,384.
- Precision: FP32.
- Optimizer: Adafactor.
- Epochs: 2.
- Learning rate: 0.0008.
- Tokens processed: 23,526.
- Optimizer steps: 184.
- Training loss: 6.71227 initial evaluation; 4.18715 final evaluation.
- Validation loss: 6.69510 initial; 5.14201 final (nats/token).
- Training duration: 10.0076 seconds in the current build environment.
- Checkpoint: `nativeai-en-qa-2L128-vocab512-2ep.naigpt`.

The lower validation loss indicates the model learned some statistical structure from held-out data, but the value remains high and does not establish useful answer quality.

## Actual autoregressive output

Prompt:

`User: What is astronomy?\nAssistant:`

Generated output (64 tokens):

```text
 sty il comiy g  comig in ney bky usigency and dyes of the ber dyes and dyease bes and gan and dyes and dyes and and nyes of
```

This output is not coherent. The checkpoint is therefore an experimental training artifact, **not a usable chatbot model**. The model is learning weights through gradient descent, but the current data volume, tokenization, and model scale are far too limited for reliable language generation.

## Reproduction

From the project root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target nativeai-gpt-train nativeai-gpt-run nativeai-gpt-eval -j1
scripts/train_language_model_en.sh
```

Optional environment variables: `NATIVEAI_EPOCHS`, `NATIVEAI_LR`, `NATIVEAI_BPE_VOCAB`, `NATIVEAI_THREADS`, and `NATIVEAI_BUILD_DIR`.

## Important distinction

- `.naidb` + `nativeai ask`: retrieval/search over stored facts.
- `.naigpt` + `nativeai-gpt-run`: autoregressive Transformer generation from trained weights.

The `.naigpt` route is the genuine learning path requested, but this experiment does not yet meet the quality bar for a useful general assistant. A much larger, high-quality, legally usable English text corpus and substantially more training compute are required. Increasing epochs on this tiny dataset only risks memorization and overfitting.
