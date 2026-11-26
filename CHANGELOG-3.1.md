# NativeAI 3.1.0

## GPT inference sampling and knowledge-model calibration

- Added top-k sampling to decoder-Transformer generation.
- Added nucleus (top-p) sampling after top-k filtering.
- Added repetition penalty over the active context window.
- Added explicit deterministic seed control to `nativeai-gpt-run`.
- Validates generation settings and caps the requested output length.
- Added a regression test for deterministic generation, top-k=1, top-p validation, and output length.
- Added `scripts/train_knowledge_model.sh`, a reproducible five-rate validation sweep for the 504,480-parameter bilingual knowledge model.
- Re-ran controlled FP32 training experiments at learning rates 0.003 (8 epochs), 0.005 (4 epochs), and 0.008 (4 epochs). None beat the bundled 4-epoch baseline on held-out validation; the original checkpoint remains selected.
- No pretrained weights, PyTorch, or TensorFlow are used by the NativeAI Transformer trainer/runtime.

## Known limitations

- GPT remains byte-level (256-token vocabulary); the separate BPE tokenizer is not yet integrated into GPT checkpoint/training paths.
- The 132-record knowledge corpus is far too small for broad language competence.
- Sampling controls improve decoding behavior but cannot make an undertrained model fluent. Generated answers remain incoherent in the current smoke test.
- Retrieval answers are produced by the knowledge database, not by the neural checkpoint.
