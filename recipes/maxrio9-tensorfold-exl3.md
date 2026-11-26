# Maxrio9: TensorFold EXL3

- [Maxrio9/inkling-2-mini-exl3-recipes](https://github.com/Maxrio9/inkling-2-mini-exl3-recipes) @ `c6d98797`, the
  `configs/dgx-spark.toml` preset (`parallel = 8`, `kv-cache = "fp8"`, context 1,048,576 after its planner's admission check).
- Engine: prebuilt `tensorfold-1.3.4-linux-aarch64.tar.gz` from the
  [`inkling2-mini-exl3-v2` release](https://github.com/Maxrio9/TensorFold/releases/tag/inkling2-mini-exl3-v2), sha256
  `87952ebc87445dc250c5538c37ef841c9a72421f5caeb16fe70c5ffcb2cd67f6` = the release's `SHA256SUMS`. Weights
  `Maxrio/Inkling-2-Mini-exl3` branch `4.0bpw` @ `68e1b126`; drafter `Maxrio/Inkling-2-Mini-DFlash2-FP8` @ `ccf7a049` (what the
  launcher picks on Blackwell); both checked against their `SHA256SUMS`.
- Deviation: its `start.sh` runs the binary on the host; here the same planner and `serve` commands ran inside a throwaway
  container (`nvcr.io/nvidia/pytorch@sha256:2140e699b3be…` as the CUDA runtime), non-root, read-only root filesystem, all
  capabilities dropped, only the engine, weights and drafter mounted read-only plus one scratch directory, port on 127.0.0.1.
- LOSSY: EXL3 4.0 bpw re-quantised weights (the model card gives a KL of 0.0084 nats against the official checkpoint) and FP8 KV.
- Optimised for: the largest KV pool and 1M context per request on one box.
