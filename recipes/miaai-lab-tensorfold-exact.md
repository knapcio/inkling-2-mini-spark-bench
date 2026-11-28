# Mia's AI Lab: TensorFold exact (updated 2026-11-27)

- [MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold)
  @ `c3badf7299203dbd3c9dfda1e552e3c15a477af5`. Same ARM64 TensorFold `dc2ca8a1785d`, Zig 0.17.0,
  patches 0001-0030 and locally built image as the [default profile](miaai-lab-tensorfold.md):
  `tensorfold-inkling2:c4-dc2ca8a` / `sha256:380464c5215fc9beb0274a7f63208e29de4827b88eddc075a91fd65d87f63c76`.
- Credit: MiaAI-Lab, Ash Hart and TensorFold contributors, Jürgen Schmied, and tonyd2wild's DFlash2 work.
- Official weights @ `ed40e7da`, DFlash2 @ `4f9088ea`; unchanged local files. Documented exact switches:
  `KV_DTYPE=bf16 PARALLEL=4 TF_INKLING2_ATTN_FP8=0 TF_INKLING2_PREFILL_TC=0 TF_INKLING2_ATTN_FP8_TC=0`.
- **LOSSY: no.** Official target weights and BF16 KV; all three documented lossy compute switches disabled.
- Deviations: loopback bind, local files / no fetch, as for the default profile. Four slots are the documented exact mode.
- Optimised for: lossless serving, low short-prompt TTFT, vision and structured output, with four full 262K windows.
  Saved logs show four streams, 9.48 GiB per stream and a 16.1 GiB prompt cache. KV pool tokens: **unknown**.
- The harness still offered c8 for thinking / decode / quality, with four slots serving and the rest queued;
  thinking c8 aggregate 158.0 tok/s, median TTFT 81.03 s. This is not a c4 measurement. There is no c24 run.
  Both 128K and 240K needles passed.

## Launch command as run

After the same `scripts/prepare.sh` build described on the default-profile page:

```bash
HOST=127.0.0.1 MODEL_DIR=$MODEL_DIR DRAFTER_DIR=$DRAFT_DIR MODEL_FETCH=0 DRAFTER_FETCH=0 \
  KV_DTYPE=bf16 PARALLEL=4 TF_INKLING2_ATTN_FP8=0 TF_INKLING2_PREFILL_TC=0 TF_INKLING2_ATTN_FP8_TC=0 ./start.sh
# tensorfold-native serve /models/ink --name Inkling-2-Mini --host 127.0.0.1 --port 8888 --context 262144 --parallel 4 --max-tokens 32768 --temperature 1.0 --top-p 1.0 --top-k 0 --thinking --drafter /models/draft --vision
```

Results: [`results/miaink-exact-boxA/`](../results/miaink-exact-boxA/), box A, 2026-11-27 update cohort.
The raw run starts 2026-11-28 00:16 and ends 01:38 Europe/Warsaw. Quality: 284 / 287 / 286 (mean 285.7).
Startup 66 s; cached-32K TTFT 6.64 s. [Previous measurements](miaai-lab-tensorfold.md#previous-measurements-2026-11-26)
retain the old eight-slot exact result.
