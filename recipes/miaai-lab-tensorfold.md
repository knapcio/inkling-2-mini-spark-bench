# Mia's AI Lab: TensorFold

- [MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) @ `9e3cf20b`,
  `./start.sh` with its defaults. Engine: [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart and contributors, at
  Jürgen Schmied's PR #4441 head `dc2ca8a1`, plus the recipe's patches 0001-0018 (0018 = the DFlash2 drafter, after tonyd2wild's patch).
- Image built locally by the recipe's `scripts/prepare.sh` (`tensorfold-inkling2:c4-dc2ca8a`, image id
  `sha256:207c5c300bac…`, arm64), on `nvcr.io/nvidia/pytorch:26.07-py3` (`sha256:2140e699b3be…`). Its checkpoint check
  confirmed the same weights as the other official-weight recipes (shard sha256 `65e60f51…`, MTP `7c3b6513…`, DFlash2 `217980ab…`).
- Settings: `PARALLEL=8`, `CONTEXT=262144`, `KV_DTYPE=fp8`, `TF_INKLING2_ATTN_FP8=1`, `TF_INKLING2_PREFILL_TC=1`, vision on.
  Deviation: `HOST=127.0.0.1` (default `0.0.0.0`); `MODEL_DIR` / `DRAFTER_DIR` pointed at the already downloaded, identical files.
- LOSSY by its own description: FP8 KV, FP8 attention projections, and NVFP4 / MXFP8 quantised prefill activations (the
  README gives teacher-forced top-1 agreement of 98.26 % for the FP8 projections and 96.3 % for the tensor-core prefill, and
  lists `KV_DTYPE=bf16 TF_INKLING2_ATTN_FP8=0 TF_INKLING2_PREFILL_TC=0` as the exact mode).
- Optimised for: low time to first token, a fixed 8 streams with a full 262K window each, vision, structured output.
  It has 8 slots and rejects (does not queue) a ninth request, so its concurrent cells are at c8, not c24.

### Second run: the documented exact switches

The same image and script with `KV_DTYPE=bf16 TF_INKLING2_ATTN_FP8=0 TF_INKLING2_PREFILL_TC=0` (the README's list for exact
serving; `PARALLEL=8` kept). With BF16 KV each of the 8 slots takes 8.86 GiB, which leaves a 7.6 GiB prompt cache (20 GiB
with the defaults). This row serves the official weights with a BF16 KV cache and is listed as not lossy.

### Images

`scripts/prepare.sh` builds the image locally from pinned sources; the two boxes' builds have different image ids
(`sha256:207c5c300bac...` on box A, `sha256:86275b6a2c92...` on box B) because local builds are not byte-reproducible. Both
came from the same commit, patches and base image.

## Launch command as run

```bash
./scripts/prepare.sh   # image build from the pinned TensorFold commit + patches, checkpoint sha256 checks (run once per box)
HOST=127.0.0.1 MODEL_DIR=$MODEL_DIR DRAFTER_DIR=$DRAFT_DIR MODEL_FETCH=0 DRAFTER_FETCH=0 ./start.sh
#   start.sh runs, inside the container (TF_INKLING2_ATTN_FP8=1 TF_INKLING2_PREFILL_TC=1 by default):
#   tensorfold-native serve /models/ink --name Inkling-2-Mini --host 127.0.0.1 --port 8888 --context 262144 --parallel 8 --max-tokens 32768 --temperature 1.0 --top-p 1.0 --top-k 0 --thinking --drafter /models/draft --vision --kv-cache fp8 
# exact switches:
HOST=127.0.0.1 MODEL_DIR=$MODEL_DIR DRAFTER_DIR=$DRAFT_DIR MODEL_FETCH=0 DRAFTER_FETCH=0 \
  KV_DTYPE=bf16 TF_INKLING2_ATTN_FP8=0 TF_INKLING2_PREFILL_TC=0 ./start.sh
#   tensorfold-native serve /models/ink --name Inkling-2-Mini --host 127.0.0.1 --port 8888 --context 262144 --parallel 8 --max-tokens 32768 --temperature 1.0 --top-p 1.0 --top-k 0 --thinking --drafter /models/draft --vision 
```
