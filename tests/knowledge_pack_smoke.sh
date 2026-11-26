#!/usr/bin/env bash
set -euo pipefail
NATIVEAI="$1"
EVAL="$2"
MODEL="$3"
DATA="$4"
DB="$5"
[[ "$(wc -l < "$DATA/knowledge_all.jsonl")" -eq 132 ]]
[[ "$(wc -l < "$DATA/knowledge_training.jsonl")" -eq 106 ]]
[[ "$(wc -l < "$DATA/knowledge_validation.jsonl")" -eq 26 ]]
if comm -12 <(jq -r '.id' "$DATA/knowledge_training.jsonl" | sort) <(jq -r '.id' "$DATA/knowledge_validation.jsonl" | sort) | grep -q .; then
  echo "Training/validation IDs overlap" >&2
  exit 1
fi
TMP="${DB}.test.$$"
trap 'rm -f "$TMP"' EXIT
"$NATIVEAI" ingest "$DATA/knowledge_all.jsonl" "$TMP" >/dev/null
stats="$("$NATIVEAI" stats "$TMP")"
grep -q 'Documents: 132' <<<"$stats"
answer="$("$NATIVEAI" ask "$TMP" 'How many planets are in the Solar System?')"
grep -qi 'eight planets' <<<"$answer"
answer_ar="$("$NATIVEAI" ask "$TMP" 'كم عدد كواكب النظام الشمسي؟')"
grep -q 'ثمانية كواكب' <<<"$answer_ar"
eval_output="$("$EVAL" "$MODEL" "$DATA/knowledge_validation.jsonl")"
grep -q 'Validation cross-entropy:' <<<"$eval_output"
echo 'NativeAI knowledge pack: 132 records indexed; Arabic/English retrieval and trained-checkpoint evaluation PASS'
