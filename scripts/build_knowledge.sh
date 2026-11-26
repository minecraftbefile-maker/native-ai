#!/usr/bin/env bash
# Build the local retrieval database from the checked-in JSONL knowledge pack.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${NATIVEAI_BUILD_DIR:-$ROOT/build}"
OUT="${1:-$ROOT/knowledge/nativeai-core-knowledge.naidb}"
if [[ ! -x "$BUILD/nativeai" ]]; then
  echo "Missing $BUILD/nativeai. Configure and build NativeAI first." >&2
  exit 2
fi
mkdir -p "$(dirname "$OUT")"
"$BUILD/nativeai" ingest "$ROOT/data/knowledge_all.jsonl" "$OUT"
