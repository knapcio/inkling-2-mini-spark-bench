# tonyd2wild: vLLM + DFlash2 tier

- [tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark) @ `2fe0eb57`,
  `launch_dflash2.sh` (the README's fastest vLLM tier) after `prepare_dflash2.sh` (stock and patched file sha256 all matched).
- Image `vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e`; 262,144 context,
  `--gpu-memory-utilization 0.80`, BF16 KV, DFlash2 with 7 draft tokens.
- Deviations: the launcher's optional `sudo drop_caches` was skipped (no sudo), and the port was published on 127.0.0.1
  only (`-p 127.0.0.1:18120:8000`); every other flag is the script's.
- tonyd2wild's TensorFold DFlash2 patch is the same code as Mia's patch 0018, so it is covered by the Mia row.
- Optimised for: a large BF16 KV pool with 20 GiB of host headroom; its other tiers reach 1M context.

## Launch command as run

```bash
./prepare_dflash2.sh    # builds the 4 patched vLLM files from the image, sha256-checked
docker run -d --name inkling2mini --gpus all --ipc=host --restart no -p 127.0.0.1:18120:8000 -v $HOME/models/Inkling-2-Mini:/models/Inkling-2-Mini:ro -v $HOME/models/Inkling-2-Mini-DFlash2:/models/dflash2:ro -v $BENCH_ROOT/src/tony/dflash2/qwen3_dflash.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/models/qwen3_dflash.py:ro -v $BENCH_ROOT/src/tony/dflash2/qwen3_dflash2.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/models/qwen3_dflash2.py:ro -v $BENCH_ROOT/src/tony/dflash2/dflash2_speculator.py:/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py:ro -v $BENCH_ROOT/src/tony/dflash2/eagle3_utils.py:/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:ro vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e /models/Inkling-2-Mini --served-model-name inkling-2-mini-nvfp4 inkling-2-mini --tensor-parallel-size 1 --max-model-len 262144 --gpu-memory-utilization 0.80 --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling --speculative-config '{"method":"dflash","model":"/models/dflash2","num_speculative_tokens":7}'
```
