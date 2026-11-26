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
