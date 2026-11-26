# SGLang cookbook cell (stock)

- SGLang's Inkling-2-Mini cookbook, `dgx-spark` + DSpark cell (`docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx`):
  `--tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 --page-size 128 --mem-fraction-static 0.45 --grammar-backend xgrammar
  --enable-multimodal --reasoning-parser inkling --tool-call-parser inkling2 --speculative-algorithm DSPARK
  --speculative-num-draft-tokens 8`, env `MAX_JOBS=4` and the four `SGLANG_OPT_*` DSpark flags, context = model default (1M).
- Image `lmsysorg/sglang@sha256:efac853b…`. Deviations: local weights read-only, `--host 127.0.0.1`, `--enable-metrics`.
- This is the baseline that most SGLang recipes start from.

## Launch command as run

```bash
docker run -d --name sglang-cookbook --restart no --gpus all --ipc host --network host --shm-size 16g -v $HOME/models/Inkling-2-Mini:/model:ro -v $BENCH_ROOT/cache/stock:/root/.cache -e HF_HUB_OFFLINE=1 -e MAX_JOBS=4 -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 -e SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 -e SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 -e SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de python3 -m sglang.launch_server --model-path /model --served-model-name inkling-2-mini --tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 --page-size 128 --mem-fraction-static 0.45 --grammar-backend xgrammar --enable-multimodal --reasoning-parser inkling --tool-call-parser inkling2 --speculative-algorithm DSPARK --speculative-num-draft-tokens 8 --enable-metrics --host 127.0.0.1 --port 8000
```
