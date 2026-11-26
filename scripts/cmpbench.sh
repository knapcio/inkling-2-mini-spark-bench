#!/usr/bin/env bash
# cmpbench.sh LABEL URL MODEL CONTAINER [MAXCTX_K]: same-harness measurement of one recipe (client on the Spark itself).
# Order: speedbench full -> thinking c1 / c24 (Q295R settings) -> decode table prose,code c1/c8/c24 ->
#        longctx prefill 8K/32K(/128K) cold + cached, decode at 32K(/128K) -> needle 128K (-> 240K if MAXCTX_K>=256)
#        -> quality guard (30 items). MemAvailable every 2 s; container stopped if MemAvailable < 3.5 GiB.
# Steps can be selected with STEPS="sbf think dt lc needle guard" (default: all).
set -uo pipefail
L=$1; URL=$2; MODEL=$3; CT=$4; MAXK=${5:-262}
B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # this scripts/ directory
C=${BENCH_ROOT:-$HOME/spark-bench}; SB=${SPEEDBENCH:-$C/speedbench}   # work dir; speedbench checkout (e95a638)
OUT=$C/results/$L; mkdir -p "$OUT"
STEPS=${STEPS:-"sbf think dt lc needle guard"}
META=(--hardware "1x DGX Spark (GB10)" --clock-policy "host cap 2200 MHz (unchanged)" --notes "compare-20261126 $L" --engine "${ENGINE_NAME:-unknown}")
( while true; do m=$(awk '/MemAvailable/ {printf "%.2f", $2/1048576}' /proc/meminfo); echo -e "$(date -Is)\t$m" >> "$OUT/mem.tsv"
    if awk -v m="$m" 'BEGIN{exit !(m<3.5)}'; then echo "$(date -Is) MEMGUARD MemAvailable $m < 3.5 GiB: stopping $CT" >> "$OUT/MEMGUARD"; docker stop -t 5 "$CT"; fi
    sleep 2; done ) &
MEMPID=$!; trap 'kill $MEMPID 2>/dev/null' EXIT
step() { echo "== $(date -Is) $*" | tee -a "$OUT/steps.log" >&2; }
has() { [[ " $STEPS " == *" $1 "* ]]; }
alive() { curl -fsS --max-time 10 "$URL/v1/models" >/dev/null 2>&1 || { step "SERVER DOWN"; exit 3; }; }
alive
if has sbf; then step speedbench full
  (cd "$SB" && python3 -m speedbench run --url "$URL" --model "$MODEL" --mode full --label "$L" --metrics --out "$OUT/speedbench.json" "${META[@]}" --quiet) > "$OUT/sbf.log" 2>&1; tail -3 "$OUT/sbf.log"; alive; fi
if has think; then step thinking load
  python3 "$B/think_load.py" --url "$URL" --model "$MODEL" --concurrency 1 --requests 3 --max-tokens 2048 --label "$L-c1" >> "$OUT/think.jsonl" 2>>"$OUT/think.err"; alive
  python3 "$B/think_load.py" --url "$URL" --model "$MODEL" --concurrency 8 --requests 16 --max-tokens 4096 --label "$L-c8" >> "$OUT/think.jsonl" 2>>"$OUT/think.err"; alive
  if [[ ${THINK_C:-24} != 8 ]]; then python3 "$B/think_load.py" --url "$URL" --model "$MODEL" --concurrency ${THINK_C:-24} --requests $(( 2*${THINK_C:-24} )) --max-tokens 4096 --label "$L-c${THINK_C:-24}" >> "$OUT/think.jsonl" 2>>"$OUT/think.err"; fi; cat "$OUT/think.jsonl"; alive; fi
if has dt; then step decode table
  python3 "$B/decode_table.py" --url "$URL" --model "$MODEL" --prompts "$SB/prompts/speedbench-v1.json" --types prose,code --conc ${DT_CONC:-1,8,24} --label "$L" --out "$OUT/decode.json" > "$OUT/dt.log" 2>&1; tail -8 "$OUT/dt.log"; alive; fi
if has lc; then step longctx
  if (( MAXK >= 130 )); then ctxs=8k,32k,128k; dctx=32k,128k; else ctxs=8k,32k; dctx=32k; fi
  (cd "$SB" && python3 -m speedbench longctx --url "$URL" --model "$MODEL" --label "$L" --contexts $ctxs --decode-contexts $dctx --reps 2 --out "$OUT/longctx.json" "${META[@]}" --quiet) > "$OUT/lc.log" 2>&1; tail -3 "$OUT/lc.log"; alive; fi
if has needle; then step needle
  python3 "$B/sanity.py" needle --url "$URL" --model "$MODEL" --tokens ${NEEDLE_TOK:-128000} --out "$OUT/needle128k.json" > "$OUT/needle128k.log" 2>&1; tail -3 "$OUT/needle128k.log"; alive
  if (( MAXK >= 256 )); then python3 "$B/sanity.py" needle --url "$URL" --model "$MODEL" --tokens 240000 --out "$OUT/needle240k.json" > "$OUT/needle240k.log" 2>&1; tail -3 "$OUT/needle240k.log"; alive; fi; fi
if has guard; then step quality guard
  (cd "$SB" && python3 -m speedbench run --url "$URL" --model "$MODEL" --mode quick --label "$L-guard" --quality-guard --out "$OUT/guard.json" "${META[@]}" --quiet) > "$OUT/guard.log" 2>&1; tail -4 "$OUT/guard.log"; fi
if has quality; then step quality inkqc
  for sd in 1 2 3; do python3 $B/inkqc.py --url "$URL" --model "$MODEL" --seed $sd --conc ${QCONC:-${THINK_C:-24}} --label "$L" --out "$OUT/inkqc" >> "$OUT/inkqc.log" 2>&1; alive; done; cat "$OUT/inkqc.log"; fi
if has xh; then step cross-harness
  python3 $B/effprobe.py "$URL" "$MODEL" "$OUT/effprobe.json" > "$OUT/effprobe.log" 2>&1; cat "$OUT/effprobe.log"; alive
  # tonyd2wild's own bench (bench/bench_inkling.py @2fe0eb57): thinking off, T=0, 1,024 tokens, 8 types x 5 prompts, c1
  python3 $C/src/tony/bench/bench_inkling.py "$URL" "$MODEL" "$L" --parts types --levels 1 --out "$OUT/tonybench" > "$OUT/tonybench.log" 2>&1; tail -15 "$OUT/tonybench.log"; alive
  # warm second pass of speedbench full (first-run-after-start check)
  (cd "$SB" && python3 -m speedbench run --url "$URL" --model "$MODEL" --mode full --label "$L-warm2" --metrics --out "$OUT/speedbench-warm2.json" "${META[@]}" --quiet) > "$OUT/sbf2.log" 2>&1; tail -2 "$OUT/sbf2.log"; fi
step done; sort -t$'\t' -k2 -n "$OUT/mem.tsv" | head -1 | sed 's/^/worst MemAvailable: /'
