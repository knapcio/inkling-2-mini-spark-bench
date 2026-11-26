#!/usr/bin/env bash
# waitready.sh URL MODEL CONTAINER T0_EPOCH OUTFILE: wait until a 1-token chat completion succeeds; record seconds since T0.
URL=$1; MODEL=$2; CT=$3; T0=$4; OF=$5
for i in $(seq 1 1800); do
  docker ps --format '{{.Names}}' | grep -qx "$CT" || { echo "container $CT exited" | tee -a "$OF"; exit 2; }
  if curl -fsS --max-time 30 "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" >/dev/null 2>&1; then
    echo "ready_s $(( $(date +%s) - T0 ))" | tee -a "$OF"; grep MemAvailable /proc/meminfo | tee -a "$OF"; exit 0; fi
  sleep 2
done
echo "timeout" | tee -a "$OF"; exit 1
