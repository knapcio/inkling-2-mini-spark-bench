# KindlingAI: gr8 EXLR8 bit225 fast (LOSSY)

- [kindlingai/recipes](https://github.com/kindlingai/recipes) @ `41aa2322`,
  `inkling-2-mini/dgx-spark/1x/exlr8-gr8`, README's **bit225 fast** preset. Credit: KindlingAI and gr8 contributors.
- Image `ghcr.io/kindlingai/gr8@sha256:63465222330e8b938da2a5b6543912e2ddcd0fbb280b932eb5e7485df16b991c`
  (gr8 `6b874803`, ARM64), the same image as the [bit325 row](kindlingai-gr8-exlr8.md).
  Weights `kindlingai/inkling-2-mini-exlr8-k2-k3-k4` @ `3037e66b3f01003ddf2c62b7e1d9469c59104609`,
  including the bundled DFlash drafter; all 313 files verified against Hub SHA256 before the run; no new download.
- Preset: defaults plus `VARIANT=bit225 GR8_INK2_MX8_DENSE=1 GR8_INK2_MX8_LM_HEAD=1 GR8_S2_ADAPT=1`
  and `GR8_INK2_S2_COST=14.0,2.5,2.0,0.4,0.0,0.0`.
- Deviations: `HOST=127.0.0.1` instead of the public bind default; `--restart no`; equivalent `docker run` retaining
  Compose's read-only rootfs, cap-drop / IPC_LOCK and no-new-privileges settings. Host paths below use generic variables.
- **LOSSY:** expert weights re-quantised to 2.25 bpw, with the preset's MXFP8 dense / LM-head path.
- Optimised for: high single-stream code / prose decode and fast boot, accepting re-quantised target weights.
- Eight sessions, 147,456 tokens per session; 128K needle PASS, 240K not applicable. Pool: 1,179,648 rows,
  explicitly reported in [`server.log`](../results/kbit225-boxA/server.log) (not `startup.txt`).
  `REUSE_PREFIX=0` remains the default; cached-32K TTFT is 11.21 s.
- The bit325 recipe in this recipes-repo revision is byte-identical to the previously measured recipe; its row is retained.

## Launch command as run

```bash
KM=$BENCH_ROOT/models/inkling-2-mini-exlr8-k2-k3-k4
docker run -d --name inkling-2-mini-1x-spark --restart no --network host --pid host --gpus all \
  --ulimit memlock=-1 --ulimit core=0 --cap-drop ALL --cap-add IPC_LOCK --security-opt no-new-privileges:true \
  --read-only --tmpfs /tmp:size=2g,mode=1777 --oom-score-adj 1000 --init \
  -e MODEL_DIR=/models/inkling-2-mini-exlr8-k2-k3-k4 -e WORK_DIR=/tmp/ink2-gr8 -e ENGINE_ROOT=/opt/gr8 -e PY=/usr/bin/python3 \
  -e CAP=147456 -e SESSIONS=8 -e VARIANT=bit225 -e MTP=7 -e PREFILL=4096 -e PORT=8100 -e CHUNK=8 -e HOST=127.0.0.1 \
  -e REASONING_EFFORT=none -e GR8_INK2_DF2_Q8=0 -e GR8_INK2_PF_MX8_MOE=2 -e GR8_INK2_MX8_DENSE=1 -e GR8_INK2_MX8_LM_HEAD=1 \
  -e GR8_S2_ADAPT=1 -e GR8_INK2_S2_COST=14.0,2.5,2.0,0.4,0.0,0.0 \
  -v $BENCH_ROOT/src/kbit225/inkling-2-mini/dgx-spark/1x/exlr8-gr8/serve.sh:/recipe/serve.sh:ro -v $KM:/models/inkling-2-mini-exlr8-k2-k3-k4:ro \
  --entrypoint /bin/bash ghcr.io/kindlingai/gr8@sha256:63465222330e8b938da2a5b6543912e2ddcd0fbb280b932eb5e7485df16b991c /recipe/serve.sh
```

Results: [`results/kbit225-boxA/`](../results/kbit225-boxA/), 2026-11-27, box A.
Quality seeds 1 / 2 / 3: 280 / 282 / 289 (mean 283.7). Decode-table effort-none cells are not reported:
streaming failed on 18 code requests; speedbench effort-low and thinking effort-high completed without failures.
