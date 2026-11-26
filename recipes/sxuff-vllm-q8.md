# sxuff: vLLM q8

- [sxuff/inkling-2-mini-spark](https://github.com/sxuff/inkling-2-mini-spark) @ `35a4fd83`, `scripts/serve.sh q8` (default).
- Image `vllm/vllm-openai@sha256:ecdf0ccc663d86332459f5a50a38c30861a5079bc3924aa08fdc657ef10dd648`; Humming NVFP4 experts,
  INT8 copies of the draft head, Markov fold and draft layers (draft only), wider BF16 GEMV tiles (bit-identical),
  `--gpu-memory-utilization 0.61`, `--max-num-seqs 8`, 262,144 context, BF16 KV, bound to 127.0.0.1 by the script.
- Deviation: `CACHE_DIR` in a scratch directory instead of `~/.cache/inkling2-mini-vllm`.
- With `--max-num-seqs 8`, vLLM queues requests above 8, so the c24 cells measure 8 running streams.
- Optimised for: single-stream decode with 39 GiB of host memory left for a desktop session; 45 s warm start.

## Launch command as run

```bash
MODEL_DIR=$MODEL_DIR CACHE_DIR=$BENCH_ROOT/cache/sxuff scripts/serve.sh q8
# serve.sh checks the three overlay files' sha256, then runs vllm/vllm-openai@sha256:ecdf0ccc... in the foreground with
# --moe-backend humming, INKLING2_DRAFT_QUANT=int8, INKLING2_DRAFT_QUANT_LAYERS=1, --gpu-memory-utilization 0.61,
# --max-num-seqs 8, --max-num-batched-tokens 4096, --max-model-len 262144, --host 127.0.0.1 --port 8020
# (see the script in the recipe repository for the full command)
```
