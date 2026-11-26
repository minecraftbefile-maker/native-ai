#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
./build/nativeai-train data/core_knowledge.jsonl "$TMP/tokenizer.naimodel" >/dev/null
EN="$(./build/nativeai-run "$TMP/tokenizer.naimodel" tokenize 'NativeAI tokenizer test')"
AR="$(./build/nativeai-run "$TMP/tokenizer.naimodel" tokenize 'مرحبا NativeAI')"
grep -Fq 'Decoded: NativeAI tokenizer test' <<<"$EN"
grep -Fq 'Decoded: مرحبا NativeAI' <<<"$AR"
grep -Fq 'Vocabulary: 1117' <<<"$AR"
echo 'PASS | byte-BPE English/Arabic round-trip and persisted model vocabulary'
