#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
"$ROOT/build/nativeai" ingest "$ROOT/data/core_knowledge.jsonl" "$TMP/nativeai.naidb" >/dev/null
"$ROOT/build/nativeai_bench" "$TMP/nativeai.naidb" 10000
