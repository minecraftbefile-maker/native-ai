#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/build/nativeai"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
DB="$TMP/test.naidb"

"$BIN" ingest "$ROOT/data/core_knowledge.jsonl" "$DB" | grep -F 'Imported: 60 | Rejected: 0 | Total: 60'

pass=0
check_answer() {
  local question="$1" expected="$2" output
  output="$("$BIN" ask "$DB" "$question")"
  if grep -Fq "$expected" <<<"$output"; then
    printf 'PASS | %s\n' "$question"
    pass=$((pass+1))
  else
    printf 'FAIL | %s\nExpected substring: %s\nActual: %s\n' "$question" "$expected" "$output" >&2
    exit 1
  fi
}
check_answer 'ما اسمك؟' 'اسمي NativeAI'
check_answer 'كيف حالك؟' 'أنا بخير'
check_answer 'مرحبا' 'مرحباً'
check_answer 'السلام عليكم' 'وعليكم السلام'
check_answer 'متى تم إنشاء NativeAI؟' '25 نوفمبر 2026'
check_answer 'ما هو JSONL؟' 'تنسيق نصي'
check_answer 'ما هي ذاكرة RAM؟' 'مساحة عمل سريعة ومؤقتة'
check_answer 'ما هو المعالج؟' 'وحدة المعالجة المركزية'
check_answer 'لماذا السماء زرقاء؟' 'تشتت الأطوال الموجية الزرقاء'
check_answer 'من اخترع الهاتف؟' 'ألكسندر غراهام بيل'
check_answer 'What is your name?' 'My name is NativeAI'
check_answer 'How are you?' "I'm doing well"
check_answer 'What is JSONL?' 'JSONL is a text format'
check_answer 'What is RAM?' 'RAM is fast temporary working memory'
check_answer 'Why is the sky blue?' 'Sunlight contains many colors'
check_answer 'Who invented telephone?' 'Alexander Graham Bell'
check_answer 'What is artificial intelligence?' 'Artificial intelligence is the field'
check_answer 'What is C++?' 'C++ is a general-purpose programming language'

unknown="$("$BIN" ask "$DB" 'ما سبب ارتفاع حرارة الكمبيوتر؟')"
grep -Fq 'لا أملك معلومات كافية' <<<"$unknown"
printf 'PASS | unknown question abstention\n'
pass=$((pass+1))

"$BIN" stats "$DB" | grep -Fq 'Documents: 60'
printf 'PASS | database reload and persistence\n'
pass=$((pass+1))
printf '\nRESULT: %d/%d checks passed\n' "$pass" "$pass"

cat > "$TMP/extra.jsonl" <<'JSONL'
{"id":"extra-test","question":"What is a test record?","answer":"A test record confirms that incremental JSONL import works."}
not valid json
{"id":"empty"}
JSONL
add_output="$("$BIN" add "$DB" "$TMP/extra.jsonl")"
grep -Fq 'Added: 1 | Rejected: 2 | Total: 61' <<<"$add_output"
extra_answer="$("$BIN" ask "$DB" 'What is a test record?')"
grep -Fq 'incremental JSONL import works' <<<"$extra_answer"
printf 'PASS | incremental import and malformed-line rejection\n'
pass=$((pass+1))
printf '\nFINAL RESULT: %d/%d checks passed\n' "$pass" "$pass"
