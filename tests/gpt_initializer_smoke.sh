#!/usr/bin/env bash
set -euo pipefail
initializer="$1"
runner="$2"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
"$initializer" "$tmp/tiny-q4.naigpt" 1 16 4 8 12345 4 >/dev/null
test -s "$tmp/tiny-q4.naigpt"
"$runner" "$tmp/tiny-q4.naigpt" generate A 1 0.8 >"$tmp/output.bin"
test -s "$tmp/output.bin"
"$initializer" "$tmp/tiny-q2.naigpt" 1 16 4 8 12345 q2 >/dev/null
"$runner" "$tmp/tiny-q2.naigpt" generate A 1 0.8 >"$tmp/output-q2.bin"
test -s "$tmp/output-q2.bin"
"$initializer" "$tmp/tiny-fp32.naigpt" 1 16 4 8 12345 fp32 >/dev/null
"$runner" "$tmp/tiny-fp32.naigpt" generate A 1 0.8 >"$tmp/output-fp32.bin"
test -s "$tmp/output-fp32.bin"
