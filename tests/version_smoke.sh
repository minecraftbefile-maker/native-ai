#!/usr/bin/env bash
set -euo pipefail
actual="$("$1" --version)"
[[ "$actual" == "NativeAI 3.2.0" ]]
printf '%s\n' "$actual"
