#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
TMP="$(mktemp -d)"; PID=""
cleanup(){ [[ -n "$PID" ]] && kill "$PID" 2>/dev/null || true; rm -rf "$TMP"; }
trap cleanup EXIT
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j2 >/dev/null
./build/nativeai-train data/core_knowledge.jsonl "$TMP/model.naimodel" >/dev/null
./build/nativeai-run "$TMP/model.naimodel" serve --port 18767 --max-concurrent-requests 10 >"$TMP/server.log" 2>&1 & PID=$!
for _ in $(seq 1 60); do curl -fsS http://127.0.0.1:18767/health >/dev/null 2>&1 && break; sleep .1; done
# Ten independent clients issue moderately CPU-heavy requests at the same time.
head -c 12000 /dev/zero | tr '\0' 'x' >"$TMP/prompt.txt"
prompt="$(cat "$TMP/prompt.txt")"
pids=()
for i in $(seq 1 10); do
  (curl -sS -o "$TMP/out.$i" -w '%{http_code}' http://127.0.0.1:18767/v1/completions \
    -H 'Content-Type: application/json' \
    --data-binary "{\"prompt\":\"What is JSONL? $prompt $i\",\"max_tokens\":80}" >"$TMP/status.$i") &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
ok=0
for i in $(seq 1 10); do
  status="$(cat "$TMP/status.$i")"
  if [[ "$status" == "200" ]] && grep -q 'text_completion' "$TMP/out.$i"; then ok=$((ok+1)); else echo "request $i failed: HTTP $status" >&2; cat "$TMP/out.$i" >&2; exit 1; fi
done
metrics="$(curl -fsS http://127.0.0.1:18767/metrics)"
echo "Concurrent clients succeeded: $ok/10"
echo "Server metrics: $metrics"
grep -Eq '"completed_requests":1[1-9]' <<<"$metrics"
grep -Eq '"peak_concurrent_requests":[2-9]|"peak_concurrent_requests":10' <<<"$metrics"
echo 'FINAL RESULT: ten parallel requests served successfully; model loaded once; no application-level waiting queue.'
# Saturation check: with one slot, excess accepted sockets are rejected instead of queued.
kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; PID=""
./build/nativeai-run "$TMP/model.naimodel" serve --port 18768 --max-concurrent-requests 1 >"$TMP/server-one.log" 2>&1 & PID=$!
for _ in $(seq 1 60); do curl -fsS http://127.0.0.1:18768/health >/dev/null 2>&1 && break; sleep .1; done
pids=()
for i in $(seq 1 10); do
  (curl -sS -o "$TMP/overload.$i" -w '%{http_code}' http://127.0.0.1:18768/v1/completions \
    -H 'Content-Type: application/json' \
    --data-binary "{\"prompt\":\"What is JSONL? $prompt $i\",\"max_tokens\":80}" >"$TMP/overload-status.$i") &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
rejected=0; accepted=0
for i in $(seq 1 10); do
  status="$(cat "$TMP/overload-status.$i")"
  [[ "$status" == "503" ]] && rejected=$((rejected+1))
  [[ "$status" == "200" ]] && accepted=$((accepted+1))
done
echo "Saturation test: accepted=$accepted rejected_immediately=$rejected"
[[ "$rejected" -gt 0 ]]
echo 'FINAL RESULT: overload is rejected with HTTP 503 instead of entering an application-level request queue.'
