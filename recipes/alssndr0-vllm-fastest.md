# Alssndr0: vLLM `fastest`

- [Alssndr0/inkling-2-mini-dgx-spark](https://github.com/Alssndr0/inkling-2-mini-dgx-spark) @ `37886a3`, `./serve.sh` (default
  profile `fastest`), image `vllm/vllm-openai@sha256:c2dc759f…`, every overlay sha256-checked by the script, KV pool 64 GiB,
  `--gpu-memory-utilization 0.85`, 262,144 context, BF16 KV, 127.0.0.1.
- LOSSY by its own description: `fastest` adds INT8 attention and LM-head weights for decode and two rounding-level kernel
  changes (its `lossless` profile was not run). Its README reports a quality battery with no measurable loss.
- Optimised for: single-user agentic coding (its decode kernels act on up to 2 concurrent requests) and prefill.

## Launch command as run

```bash
MODEL_DIR=$MODEL_DIR CACHE_DIR=$BENCH_ROOT/cache/alssndr0 BIND=127.0.0.1 ./serve.sh fastest
# serve.sh checks every overlay against patches/SHA256SUMS, mounts them read-only over
# vllm/vllm-openai@sha256:c2dc759f..., and runs --moe-backend humming --kv-cache-memory-bytes 64G
# --gpu-memory-utilization 0.85 --max-num-batched-tokens 8192 --max-model-len 262144 with the DSpark draft (7 tokens).
# KV pool at start: 654,225 tokens.
```
