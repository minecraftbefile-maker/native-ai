#!/usr/bin/env bash
set -euo pipefail
TRAINER="$1"
RUNNER="$2"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cat >"$TMP/corpus.txt" <<'TEXT'
NativeAI is a native C++ transformer. Byte pair encoding combines repeated byte sequences into subword tokens. العربية لغة جميلة. NativeAI learns token sequences and predicts the next token.
NativeAI is a native C++ transformer. Byte pair encoding combines repeated byte sequences into subword tokens. العربية لغة جميلة. NativeAI learns token sequences and predicts the next token.
TEXT
"$TRAINER" "$TMP/corpus.txt" "$TMP/model.naigpt" 1 32 4 32 1 0.001 1 0 1.0 fp32 "$TMP/corpus.txt" --bpe-vocab 300 >"$TMP/train.log"
grep -q 'Native BPE tokenizer trained: vocabulary=300' "$TMP/train.log"
grep -q 'tokens_this_run:' "$TMP/train.log"
[[ "$(head -c 8 "$TMP/model.naigpt")" == 'NAIGPT33' ]]
text="$("$RUNNER" "$TMP/model.naigpt" generate 'NativeAI' 8 0.8 8 0.9 1.1 42)"
[[ -n "$text" ]]
echo 'GPT BPE integration: PASS (trained tokenizer, token-level Transformer training/evaluation, serialized tokenizer, reload and generation)'
