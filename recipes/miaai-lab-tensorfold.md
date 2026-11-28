# Mia's AI Lab: TensorFold defaults (updated 2026-11-27)

- [MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold)
  @ `c3badf7299203dbd3c9dfda1e552e3c15a477af5`, patches 0001-0030 (including the new prefill fusions and 8192-row chunks).
  Credit: MiaAI-Lab; [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart and contributors;
  Jürgen Schmied's Inkling CUDA engine; DFlash2 after tonyd2wild's patch.
- TensorFold `dc2ca8a1785d` from `jschmied/TensorFold`, Zig 0.17.0, patch-set hash `4ce725819088`;
  built by `scripts/prepare.sh`. ARM64 image `tensorfold-inkling2:c4-dc2ca8a`, recorded image ID
  `sha256:380464c5215fc9beb0274a7f63208e29de4827b88eddc075a91fd65d87f63c76`.
  Base: `nvcr.io/nvidia/pytorch:26.07-py3` (`sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c`).
- Official `thinkingmachines/Inkling-2-Mini` @ `ed40e7da`, drafter `incoai/Inkling-2-Mini-DFlash2` @ `4f9088ea`;
  existing local files, no fetch. Settings: `PARALLEL=8 CONTEXT=262144 KV_DTYPE=fp8`, vision on,
  `TF_INKLING2_ATTN_FP8=1 TF_INKLING2_PREFILL_TC=1 TF_INKLING2_ATTN_FP8_TC=1` (defaults).
- Deviations: `HOST=127.0.0.1`; local identical model / drafter files with `MODEL_FETCH=0 DRAFTER_FETCH=0`.
- **LOSSY:** FP8 KV, FP8 attention projections and FP8 tensor-core prompt attention, FP4 / MXFP8 prefill activations.
- Optimised for: short-prompt time to first token, eight full-context streams, vision and structured output.
  Saved logs show 8 streams, 262,144-token windows and a 16.0 GiB prompt cache. KV pool tokens: **unknown**;
  no total is inferred from slots or cache bytes. Both needles passed. See the [exact profile](miaai-lab-tensorfold-exact.md).

## Launch command as run

Host model paths are expressed as generic variables; flags and build steps are as measured.

```bash
HOST=127.0.0.1 MODEL_DIR=$MODEL_DIR DRAFTER_DIR=$DRAFT_DIR MODEL_FETCH=0 DRAFTER_FETCH=0 ./scripts/prepare.sh
HOST=127.0.0.1 MODEL_DIR=$MODEL_DIR DRAFTER_DIR=$DRAFT_DIR MODEL_FETCH=0 DRAFTER_FETCH=0 ./start.sh
# container command:
# tensorfold-native serve /models/ink --name Inkling-2-Mini --host 127.0.0.1 --port 8888 --context 262144 --parallel 8 --max-tokens 32768 --temperature 1.0 --top-p 1.0 --top-k 0 --thinking --drafter /models/draft --vision --kv-cache fp8
```

Results: [`results/miaink-default-boxA/`](../results/miaink-default-boxA/), box A. This is the 2026-11-27 update cohort;
raw timestamps run from 2026-11-27 23:14 to 2026-11-28 00:16 (Europe/Warsaw). Quality: 287 / 290 / 289,
mean 288.7. Startup 66 s; cached-32K TTFT 2.47 s.

## Previous measurements (2026-11-26)

Recipe `9e3cf20b`, TensorFold `dc2ca8a1` plus patches 0001-0018, same official weights. The defaults and exact rows
below preserve the previous numbers; their raw results remain in `mia-boxA`, `mia-boxB-qx` (default quality), and
`mia-exact-boxA`. Both old profiles used eight slots; the old exact switches were
`KV_DTYPE=bf16 TF_INKLING2_ATTN_FP8=0 TF_INKLING2_PREFILL_TC=0`. Old image IDs: `sha256:207c5c300bac...` (A),
`sha256:86275b6a2c92...` (B). New rows above replace these in the README.

| recipe | box | engine | weights | KV | LOSSY? (why) | all-73 c1 | prose c1 | code c1 | thinking c1 | thinking c8 agg | thinking c24 agg | max concurrency | prefill 8K / 32K / 128K tok/s | cached-32K TTFT s | max context, needle | KV pool tokens | startup s | worst MemAvailable GiB | quality /295 (3 runs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [MiaAI-Lab TensorFold](miaai-lab-tensorfold.md) defaults | A | TensorFold, DFlash2 | official | FP8 | **yes**: FP8 KV, FP8 attention projections, FP4 / MXFP8 prefill activations | 58.08 | 54.95 | 66.91 | 66.3 | 189.9 | n/a (8 slots) | 8 (rejects above) | 3,240 / 2,972 / 2,226 | 1.61 | 262,144, 128K PASS, 240K PASS | 8 x 262,144 + 20 GiB prompt cache | 63 | 35.0 | 284.3 (284-285) |
| [MiaAI-Lab TensorFold](miaai-lab-tensorfold.md) exact switches | A | TensorFold, DFlash2 | official | BF16 | no | 50.40 | 46.04 | 59.99 | 60.2 | 186.9 | n/a (8 slots) | 8 (rejects above) | 3,038 / 2,930 / 2,456 | 6.45 | 262,144, 128K PASS, 240K PASS | 8 x 262,144 + 7.6 GiB prompt cache | 63 | 12.8 | 285.7 (284-287) |

| recipe | box | decode prose c1 / c8 / c24 | decode code c1 / c8 / c24 | decode at 32K / 128K | tokens per step (speedbench) | thinking c24 per request | quality gsm8k /200 | quality qeval /75 | quality lc /20 | speedbench guard |
|---|---|---|---|---|---|---|---|---|---|---|
| [MiaAI-Lab TensorFold](miaai-lab-tensorfold.md) defaults | A | 58.5 / 152.8 / - | 65.8 / 160.6 / - | 62.1 / 46.3 | 1.89 | - | 194.7 (194-196) | 69.7 (69-70) | 20.0 (20-20) | 30/30 |
| [MiaAI-Lab TensorFold](miaai-lab-tensorfold.md) exact switches | A | 50.1 / 149.2 / - | 54.0 / 151.9 / - | 46.2 / 38.1 | 1.93 | - | 194.7 (194-195) | 71.0 (69-72) | 20.0 (20-20) | 30/30 |
