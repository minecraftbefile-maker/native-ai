#!/usr/bin/env bash
set -euo pipefail
ROOT="$1"
TRAIN="$ROOT/data/real_world_training.jsonl"
VALID="$ROOT/data/real_world_validation.jsonl"
for file in "$TRAIN" "$VALID"; do
  test -s "$file"
  while IFS= read -r line; do
    test -n "$line"
    printf '%s\n' "$line" | jq -e 'type == "object" and (.id|type == "string" and length > 0) and (.question|type == "string" and length > 0) and (.answer|type == "string" and length > 0) and (.source == null or (.source|type == "string" and startswith("https://")))' >/dev/null
  done < "$file"
done
train_ids="$(jq -r '.id' "$TRAIN" | sort)"
valid_ids="$(jq -r '.id' "$VALID" | sort)"
if comm -12 <(printf '%s\n' "$train_ids") <(printf '%s\n' "$valid_ids") | grep -q .; then
  echo "Training and validation IDs overlap." >&2
  exit 1
fi
echo "Sourced JSONL corpus integrity: PASS ($(wc -l < "$TRAIN") train, $(wc -l < "$VALID") validation records; no ID overlap)"
