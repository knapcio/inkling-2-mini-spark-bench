# KindlingAI: gr8 EXLR8

- [kindlingai/inkling-2-mini-exlr8-1x-spark](https://github.com/kindlingai/inkling-2-mini-exlr8-1x-spark) @ `fa7464c3`,
  `compose.yaml` + `.env.example` defaults (`VARIANT=bit325`, `CAP=147456`, `SESSIONS=8`, `MTP=7`), run as the equivalent
  `docker run` with the same security options. Engine image `ghcr.io/kindlingai/gr8@sha256:63465222330e8b938da2a5b6543912e2ddcd0fbb280b932eb5e7485df16b991c`
  (gr8 `6b874803`). Weights `kindlingai/inkling-2-mini-exlr8-k2-k3-k4` @ `3037e66b` (32.7 GB pack; every file's sha256
  checked against the Hub).
- Deviations: `HOST=127.0.0.1` (default `0.0.0.0`), `--restart no` (default `on-failure`).
- LOSSY: the expert weights are re-quantised to EXLR8 at 3.25 bits per weight on average (the README's mean KL against
  BF16 is 0.015 for `bit325`). It has 8 sessions and a 147,456-token cap per session, so the 240K needle does not apply.
- Optimised for: high code / math decode from fewer weight bytes, fast boot.

## Launch command as run

```bash
docker run -d --name inkling-2-mini-1x-spark --restart no --network host --pid host --gpus all --ulimit memlock=-1 --ulimit core=0 --cap-drop ALL --cap-add IPC_LOCK --security-opt no-new-privileges:true --read-only --tmpfs /tmp:size=2g,mode=1777 --oom-score-adj 1000 --init -e MODEL_DIR=/models/inkling-2-mini-exlr8-k2-k3-k4 -e WORK_DIR=/tmp/ink2-gr8 -e ENGINE_ROOT=/opt/gr8 -e PY=/usr/bin/python3 -e CAP=147456 -e SESSIONS=8 -e VARIANT=bit325 -e MTP=7 -e PREFILL=4096 -e PORT=8100 -e CHUNK=8 -e HOST=127.0.0.1 -e REASONING_EFFORT=none -e GR8_INK2_DF2_Q8=0 -e GR8_INK2_PF_MX8_MOE=2 -e GR8_INK2_MX8_DENSE=2 -e GR8_INK2_MX8_LM_HEAD=0 -v $BENCH_ROOT/src/kindling/serve.sh:/recipe/serve.sh:ro -v $BENCH_ROOT/models/inkling-2-mini-exlr8-k2-k3-k4:/models/inkling-2-mini-exlr8-k2-k3-k4:ro --entrypoint /bin/bash ghcr.io/kindlingai/gr8@sha256:63465222330e8b938da2a5b6543912e2ddcd0fbb280b932eb5e7485df16b991c /recipe/serve.sh
```
