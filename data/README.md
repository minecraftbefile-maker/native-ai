# NativeAI training data

- `core_knowledge.jsonl`: compact bilingual project, computing and science starter examples.
- `curated_facts.jsonl`: 72 short Arabic/English factual Q&A examples with per-record source URLs.
- `real_world_training.jsonl`: 112 records used for the NativeAI 2.5 quantized training runs (60 core records plus 52 curated facts).
- `real_world_validation.jsonl`: 20 held-out records from the curated set. These are not included in the training file.
- `SOURCES.md`: references used to verify the curated facts.

JSONL records use `question`, `answer`, and optional metadata such as `id` and `source`. The trainer extracts only question and answer when both fields are present, so source URLs and IDs are not learned as answer text.

This is a small educational corpus, not a general-purpose pretraining dataset. The model is still byte-tokenized; the 256-symbol vocabulary and small corpus limit language quality.

## NativeAI 3.0 knowledge experiment

- `knowledge_all.jsonl`: 132 combined bilingual starter records.
- `knowledge_training.jsonl`: 106 training records.
- `knowledge_validation.jsonl`: 26 held-out validation records; IDs do not overlap training IDs.
- The local retrieval database is generated from `knowledge_all.jsonl` with `../scripts/build_knowledge.sh`; generated `.naidb` files are not committed.
- `../models/nativeai-knowledge-500k-best-validation.naigpt`: independently initialized and trained 504,480-parameter FP32 Transformer checkpoint. See `../KNOWLEDGE_MODEL.md` for measurements and generation limitations.
