#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Different JSONL schemas and root types: standard QA, custom nested object,
# arrays, a JSON string, a number, a boolean, plus a >30 KB record.
cat > "$TMP/mixed.jsonl" <<'JSONL'
{"question":"What is a comet?","answer":"A small icy body orbiting the Sun."}
{"prompt":"Explain a database","completion":"An organized collection of information.","metadata":{"source":"custom","tags":["storage","records"],"rank":2}}
{"instruction":"Describe photosynthesis","output":"Plants convert light into chemical energy.","extra":[{"language":"en","quality":true}]}
["array record",{"nested_field":"nested value"},42]
"A standalone JSON string is also training data."
123456
true
null
{}
[]
JSONL
printf '{"unusual_custom_field":"' >> "$TMP/mixed.jsonl"
head -c 30050 /dev/zero | tr '\0' 'x' >> "$TMP/mixed.jsonl"
printf '"}\n' >> "$TMP/mixed.jsonl"
printf '{broken json\n' >> "$TMP/mixed.jsonl"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build --target nativeai-neural-train nativeai-neural-run -j2 >/dev/null
./build/nativeai-neural-train "$TMP/mixed.jsonl" "$TMP/mixed.nainet" 1 0.01 1 8 > "$TMP/train.log" 2> "$TMP/train.err"
grep -F 'Records: 11 | supervised pairs: 3 | rejected: 1' "$TMP/train.log"
grep -Eq 'Training bytes: 3[0-9]{4,}' "$TMP/train.log"
test -s "$TMP/mixed.nainet"
./build/nativeai-neural-run "$TMP/mixed.nainet" generate 'custom dataset' --tokens 8 > "$TMP/out"
test -s "$TMP/out"
echo 'PASS | arbitrary JSONL roots, nested schemas, custom fields, invalid-line reporting, >30KB corpus, train/save/load/generate'
