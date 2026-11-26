#!/usr/bin/env bash
# fetch_gsm8k.sh: GSM8K test/train (openai/grade-school-math, MIT) into scripts/inkq/data/, sha256-checked.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)/inkq/data; mkdir -p "$D"
U=https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data
for f in test train; do curl -fsSL -o "$D/gsm8k_$f.jsonl" "$U/$f.jsonl"; done
(cd "$D" && sha256sum -c - <<'SUMS'
3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14  gsm8k_test.jsonl
17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465  gsm8k_train.jsonl
SUMS
)
