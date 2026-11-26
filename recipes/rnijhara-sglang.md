# rnijhara: SGLang

- [rnijhara/inkling-2-mini-dgx-spark](https://github.com/rnijhara/inkling-2-mini-dgx-spark) @ `cdafb460`,
  `docker-compose.yml` with `.env.example` (`MEM_FRACTION=0.75`, `CONTEXT_LENGTH=1048576`, `127.0.0.1:8000`), run as the
  equivalent `docker run`.
- Image `lmsysorg/sglang@sha256:efac853b…` (the same image as the knapcio recipe and the cookbook cell); five bind-mounted patch files, DSpark with block size 4,
  W4A16 NVFP4 copies of the draft proposer (draft only), six DSpark runtime flags, CPU pinning to the Cortex-X925 cores.
- Deviations: the model directory mounted read-only instead of the whole `~/.cache/huggingface` (which can hold a token),
  `--restart no` instead of `unless-stopped`.
- Optimised for: 1M context on one box and short agent turns at low reasoning effort.

## Launch command as run

```bash
docker run -d --name inkling2-mini-sglang --restart no --network host --ipc host --cpuset-cpus 5-9,15-19 --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 --gpus all -v $HOME/models/Inkling-2-Mini:/model:ro -v $BENCH_ROOT/cache/rnijhara-flashinfer:/root/.cache/flashinfer -v $BENCH_ROOT/src/rnijhara/patches/inkling2_mtp.py:/sgl-workspace/sglang/python/sglang/srt/models/inkling2_mtp.py:ro -v $BENCH_ROOT/src/rnijhara/patches/inkling2_grouped_sm120.py:/sgl-workspace/sglang/python/sglang/kernels/ops/gemm/inkling2_grouped_sm120.py:ro -v $BENCH_ROOT/src/rnijhara/patches/inkling2_route.py:/sgl-workspace/sglang/python/sglang/kernels/ops/moe/inkling2_route.py:ro -v $BENCH_ROOT/src/rnijhara/patches/inkling2_moe_kernel.py:/sgl-workspace/sglang/python/sglang/kernels/ops/moe/inkling2_moe.py:ro -v $BENCH_ROOT/src/rnijhara/patches/inkling2_moe.py:/sgl-workspace/sglang/python/sglang/srt/models/inkling_common/inkling2_moe.py:ro -e HF_HUB_OFFLINE=1 -e MAX_JOBS=4 -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 -e SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 -e SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 -e SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 -e SGLANG_DSPARK_FUSED_ACCEPT_TAIL=1 -e SGLANG_OPT_DSV41_DSPARK_POST_FOLD=1 -e SGLANG_OPT_DSV41_BLOCKWISE_REJECTION=1 -e SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH=1 -e SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED=1 -e SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES=8 -e SGLANG_INKLING2_NVFP4_DRAFT=1 lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de python3 -m sglang.launch_server --model-path /model --served-model-name inkling-2-mini --tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 --page-size 128 --speculative-algorithm DSPARK --speculative-dspark-block-size 3 --speculative-num-draft-tokens 4 --mem-fraction-static 0.75 --context-length 1048576 --grammar-backend xgrammar --enable-multimodal --reasoning-parser inkling --tool-call-parser inkling2 --host 127.0.0.1 --port 8000
```
