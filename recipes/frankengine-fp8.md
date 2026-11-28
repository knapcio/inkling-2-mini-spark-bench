# Alexintosh: Frankengine TP=1 FP8 profile (LOSSY)

- [Alexintosh/Frankengine](https://github.com/Alexintosh/Frankengine) @ `7c263dfca8f3` (Apache-2.0), TP=1.
  Credit: Alexintosh and Frankengine contributors; the engine uses DFlash2 / DSpark speculation.
- Built offline on an ARM64 Mac VM (`--network none`) in pinned CUDA 13.0.1-devel image
  `nvidia/cuda@sha256:7d2f6a8c2071d911524f95061a0db363e24d27aa51ec831fcccf9e76eb72bc92`,
  with CMake 3.28, `sm_121a`, TP=1, no RDMA. The same image runs the prebuilt binaries on the Spark.
- Official weights `thinkingmachines/Inkling-2-Mini` @ `ed40e7da`; drafter
  `incoai/Inkling-2-Mini-DFlash2` @ `4f9088ea`, the same files as the other official-weight rows.
- Deviations: offline local build rather than a downloaded binary; binaries, scripts and both model directories mounted
  read-only; only the state directory is writable; no credentials; `--restart no`. Vision stays on (recipe default).
- Limits: 32 slots at 32K context, 262,144 tokens for a solo request. Both 128K and 240K needles passed.
  KV pool tokens: **unknown** (not stated in the saved result logs; do not infer a pool from slot count).
- Profile: recipe defaults (`DENSE_FP8=1 KV_FP8=1 HEAD_NVFP4=1`, NVFP4 draft).
- **LOSSY:** FP8 KV and dense projections, plus an NVFP4 target LM-head copy.
- Optimised for: single-stream decode and fast startup, accepting lossy target numerics; 24 concurrent thinking requests.

## Launch command as run

Host bind-mount roots are expressed as `$BENCH_ROOT`, `$MODEL_DIR`, `$DRAFT_DIR`; all flags are as run.
The pinned source tree must contain the offline-built `engine/native/build-121a` binaries.

```bash
FEENV=()
mkdir -p $BENCH_ROOT/cache/fe-state
docker run -d --name frankengine-tp1 --restart no --gpus all --network host --ipc host \
  --ulimit memlock=-1 -v $BENCH_ROOT/src/frankengine:/fe:ro -v $MODEL_DIR:/models/Inkling-2-Mini:ro \
  -v $DRAFT_DIR:/models/Inkling-2-Mini-DFlash2:ro -v $BENCH_ROOT/cache/fe-state:/state \
  -e BUILD_DIR=/fe/engine/native/build-121a -e HEAD_MODEL_DIR=/models/Inkling-2-Mini -e DFLASH2_DIR=/models/Inkling-2-Mini-DFlash2 \
  -e STATE_DIR=/state -e LOG_DIR=/state/logs -e HOST=127.0.0.1 -e PORT=8834 "${FEENV[@]}" --entrypoint bash nvidia/cuda@sha256:7d2f6a8c2071d911524f95061a0db363e24d27aa51ec831fcccf9e76eb72bc92 /fe/scripts/serve_tp1.sh
```

Results: [`results/fe-fp8-boxA/`](../results/fe-fp8-boxA/), update cohort 2026-11-27, box A.
The three quality runs scored 284 / 285 / 285. Cached-32K TTFT is 8.00 s; this workload did not show prompt-cache reuse.
