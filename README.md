# Inkling-2-Mini on one DGX Spark: public recipes, one harness

A same-harness comparison of the public recipes for serving
[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on a single NVIDIA DGX Spark
(GB10, 128 GB unified memory), measured in the 2026-11-26 and 2026-11-27 cohorts (Mia runs finish on 2026-11-28 Warsaw time).

- Every recipe ran with its own documented default (or its documented fastest tier), from a fresh container, on one of two
  identical Sparks ("box A", "box B"), with the same client scripts running on the same box over loopback. The new
  Frankengine, KindlingAI bit225 and updated Mia rows ran on box A with the same harness.
- Each row says whether the recipe is **lossy**: re-quantised weights beyond the official release (NVFP4 / MXFP8 experts,
  BF16 dense), a lossily quantised KV cache (FP8 / INT8), or other lossy numerics the recipe documents.
- The benchmark author also wrote one of the recipes (knapcio v2.9.8). It ran on both boxes as the reference. See
  [METHOD.md](METHOD.md) for the disclosure, the settings and the fairness audit.
- Numbers that the authors publish from their own harnesses are in [Author-claimed numbers](#author-claimed-numbers) and are
  not mixed into the tables.

**2026-11-27 update: added Frankengine and KindlingAI bit225; MiaAI-Lab updated; knapcio v2.9.8**.
See [CHANGELOG.md](CHANGELOG.md). knapcio's v2.9.8 text path is unchanged from v2.9.7 (`MM=0` default), so its numbers
are retained. KindlingAI bit325 is also unchanged: the new recipe repo's bit325 is byte-identical.

![Same-harness recipe comparison, 2026-11-27 update](docs/table-20261127.png)

## At a glance

Decode tok/s with reasoning on (speedbench full, 73 prompts, c1), aggregate thinking throughput, and the small quality
test. Two-box rows are averaged; every column and both boxes are in [Full results](#full-results).

| recipe | lossy? | all-73 c1 | prose c1 | code c1 | thinking c24 (agg) | quality /295 |
|---|---|---:|---:|---:|---:|---:|
| [KindlingAI gr8 bit225 fast](recipes/kindlingai-gr8-bit225.md) | **yes** (2.25 bpw, MXFP8 dense / head) | **86.9** | **80.4** | **101.3** | 8 slots | 283.7 |
| [Frankengine TP=1 FP8](recipes/frankengine-fp8.md) | **yes** (FP8 KV + dense, NVFP4 head) | 85.3 | 75.3 | 97.1 | 394 | 284.7 |
| [Frankengine TP=1 exact](recipes/frankengine-exact.md) | no | 76.8 | 67.5 | 90.7 | 370 | 286.7 |
| [knapcio v2.9.8](recipes/knapcio-v2.9.8.md) (author's) | no | 73.5 | 65.6 | 82.2 | **538** | 287.3 |
| [Maxrio9 TensorFold EXL3](recipes/maxrio9-tensorfold-exl3.md) | **yes** (EXL3 4.0 bpw, FP8 KV) | 63.8 | 57.5 | 72.3 | 8 slots | 284.3 |
| [MiaAI-Lab TensorFold](recipes/miaai-lab-tensorfold.md) defaults | **yes** (FP8 KV + attention) | 58.6 | 54.5 | 66.8 | 8 slots | 288.7 |
| [KindlingAI gr8 EXLR8](recipes/kindlingai-gr8-exlr8.md) bit325 | **yes** (3.25 bpw re-quant) | 58.0 | 52.3 | 68.1 | 8 slots | 287.0 |
| [Alssndr0 vLLM fastest](recipes/alssndr0-vllm-fastest.md) | **yes** (INT8 decode weights) | 53.7 | 42.8 | 66.9 | 404 | 283.7 |
| [MiaAI-Lab TensorFold exact](recipes/miaai-lab-tensorfold-exact.md) | no | 51.9 | 47.5 | 62.0 | 4 slots | 285.7 |
| [tonyd2wild vLLM DFlash2](recipes/tonyd2wild-vllm-dflash2.md) | no | 51.5 | 45.1 | 59.2 | 385 | 284.7 |
| [rnijhara SGLang](recipes/rnijhara-sglang.md) | no | 51.2 | 44.6 | 58.0 | 371 | 285.3 |
| [sxuff vLLM q8](recipes/sxuff-vllm-q8.md) | no | 45.2 | 36.3 | 52.9 | 234 (8 running) | 286.7 |
| [SGLang cookbook cell](recipes/sglang-cookbook-stock.md) (stock) | no | 39.3 | 31.6 | 46.5 | 362 | 284.3 |

In the original November 26 cross-harness check, on tonyd2wild's harness (reasoning off, 1,024 tokens) the same servers score higher, in the same order: knapcio 112.0,
Mia defaults 100.5, tonyd2wild 87.2 (mean of 8 prompt types). See [Why the authors' own numbers are higher](#why-the-authors-own-numbers-are-higher).

## Full results

Speed metrics are single runs (they swing by a few %); quality is the mean and the min-max of three runs. Definitions are
in [METHOD.md](METHOD.md#harness). Recipes with 8 or 4 request slots have no c24 cells.
The updated Mia exact c8 cells are an eight-request offered load over four serving slots (queued), not c4.
KV pools are **unknown** unless explicitly stated in a saved result file.

| recipe | box | engine | weights | KV | LOSSY? (why) | all-73 c1 | prose c1 | code c1 | thinking c1 | thinking c8 agg | thinking c24 agg | max concurrency | prefill 8K / 32K / 128K tok/s | cached-32K TTFT s | max context, needle | KV pool tokens | startup s | worst MemAvailable GiB | quality /295 (3 runs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [KindlingAI gr8 bit225 fast](recipes/kindlingai-gr8-bit225.md) | A | gr8, DFlash | EXLR8 2.25 bpw re-quant | not stated | **yes**: 2.25 bpw re-quantised weights, MXFP8 dense / LM head | 86.90 | 80.40 | 101.34 | 74.5 | 161.7 | n/a (8 slots) | 8 | 3,233 / 2,913 / 2,004 | 11.21 | 147,456, 128K PASS | 1,179,648 | 15 | 9.7 | 283.7 (280-289) |
| [Frankengine TP=1 FP8](recipes/frankengine-fp8.md) | A | Frankengine, DFlash2 / DSpark | official + FP8 dense / NVFP4 head copies | FP8 | **yes**: FP8 KV + dense, NVFP4 head | 85.32 | 75.29 | 97.09 | 82.9 | 197.2 | 393.5 | 32 (32K per slot; 262K solo) | 4,666 / 4,644 / 3,773 | 8.00 | 262,144, 128K PASS, 240K PASS | unknown | 15 | 59.4 | 284.7 (284-285) |
| [Frankengine TP=1 exact](recipes/frankengine-exact.md) | A | Frankengine, DFlash2 / DSpark | official, PICO12 + CERT_HEAD | BF16 | no | 76.77 | 67.47 | 90.72 | 75.6 | 190.6 | 369.6 | 32 (32K per slot; 262K solo) | 4,089 / 3,926 / 2,850 | 9.47 | 262,144, 128K PASS, 240K PASS | unknown | 15 | 38.0 | 286.7 (286-288) |
| [knapcio v2.9.8](recipes/knapcio-v2.9.8.md) (author's) | B | SGLang + overlays, DFlash2 | official | packed 12-bit global KV, bit-exact | no | 73.70 | 65.78 | 82.43 | 79.4 | - | 528.2 | 48 | 5,722 / 5,307 / 3,862 | 0.27 | 262,144 default (1M with `CTX=1048576`: needle PASS at 999,296 tokens), 128K PASS, 240K PASS | 2,338,048 | 128 | 4.7 | 287.3 (287-288) |
| [knapcio v2.9.8](recipes/knapcio-v2.9.8.md) (author's), 2nd box | A | same | official | same | no | 73.33 | 65.38 | 82.03 | 85.8 | 268.3 | 547.5 | 48 | 5,715 / 5,255 / 3,856 | 0.26 | 262,144, 128K PASS, 240K PASS | 2,338,048 | 130 | 3.9 | 287.3 (287-288) |
| [MiaAI-Lab TensorFold](recipes/miaai-lab-tensorfold.md) defaults | A | TensorFold, DFlash2 | official | FP8 | **yes**: FP8 KV, FP8 attention projections and prompt attention, FP4 / MXFP8 prefill activations | 58.60 | 54.51 | 66.84 | 64.4 | 217.8 | n/a (8 slots) | 8 | 3,915 / 3,682 / 2,941 | 2.47 | 262,144, 128K PASS, 240K PASS | unknown | 66 | 33.1 | 288.7 (287-290) |
| [MiaAI-Lab TensorFold exact](recipes/miaai-lab-tensorfold-exact.md) | A | TensorFold, DFlash2 | official | BF16 | no | 51.86 | 47.48 | 62.02 | 57.0 | 158.0 | n/a (4 slots) | 4 | 3,247 / 3,125 / 2,642 | 6.64 | 262,144, 128K PASS, 240K PASS | unknown | 66 | 35.3 | 285.7 (284-287) |
| [tonyd2wild vLLM DFlash2](recipes/tonyd2wild-vllm-dflash2.md) | B | vLLM, DFlash2 | official | BF16 | no | 51.50 | 45.07 | 59.17 | 57.7 | 188.0 | 385.0 | vLLM default (>= 24) | 1,737 / 2,395 / 1,946 | 0.26 | 262,144, 128K PASS, 240K PASS | 1,514,439 | 377 | 20.4 | 284.7 (283-288) |
| [sxuff vLLM q8](recipes/sxuff-vllm-q8.md) | B | vLLM, DSpark (INT8 draft copies) | official | BF16 | no | 45.24 | 36.33 | 52.94 | 62.7 | 218.0 | 234.3 | 8 (queues above) | 2,770 / 3,363 / 2,552 | 0.24 | 262,144, 128K PASS, 240K PASS | 722,238 | 149 | 40.8 | 286.7 (286-288) |
| [rnijhara SGLang](recipes/rnijhara-sglang.md) | A | SGLang + patches, DSpark block 4 | official | BF16 | no | 51.18 | 44.58 | 58.03 | 62.5 | 206.9 | 370.5 | 48 | 3,336 / 3,119 / 2,367 | 0.21 | 1,048,576, 128K PASS, 240K PASS | 1,048,192 | 369 | 24.7 | 285.3 (284-288) |
| [SGLang cookbook cell](recipes/sglang-cookbook-stock.md) (stock) | B | SGLang, DSpark | official | BF16 | no | 39.33 | 31.59 | 46.48 | 53.8 | 193.2 | 361.7 | 48 | 3,434 / 3,230 / 2,427 | 0.27 | 1,048,576, 128K PASS, 240K PASS | 501,888 | 406 | 54.8 | 284.3 (282-288) |
| [Alssndr0 vLLM fastest](recipes/alssndr0-vllm-fastest.md) | B | vLLM + overlays, DSpark | official + INT8 decode copies | BF16 | **yes**: INT8 attention / LM-head decode weights, two rounding-level kernels | 53.65 | 42.79 | 66.89 | 76.5 | 229.8 | 404.1 | vLLM default (>= 24) | 3,339 / 4,309 / 3,253 | 0.21 | 262,144, 128K PASS, 240K PASS | 654,225 (64 GiB cap) | 241 | 19.6 | 283.7 (281-286) |
| [KindlingAI gr8 EXLR8](recipes/kindlingai-gr8-exlr8.md) bit325 | A | gr8, DFlash | EXLR8 3.25 bpw re-quant | not stated | **yes**: re-quantised weights | 57.98 | 52.29 | 68.07 | 56.3 | 141.3 | n/a (8 slots) | 8 | 3,205 / 2,912 / 2,005 | 11.22 | 147,456, 128K PASS | 8 x 147,456 = 1,179,648 | 15 | 8.2 | 287.0 (285-288) |
| [Maxrio9 TensorFold EXL3](recipes/maxrio9-tensorfold-exl3.md) | A | TensorFold 1.3.4, DFlash2 (FP8) | EXL3 4.0 bpw re-quant | FP8 | **yes**: re-quantised weights, FP8 KV | 63.81 | 57.46 | 72.29 | 60.9 | 104.4 | n/a (8 slots) | 8 | 901 / 865 / 778 | 0.23 | 1,048,576, 128K PASS, 240K PASS | 5,337,088 | 32 | 8.8 | 284.3 (282-286) |

More detail:

| recipe | box | decode prose c1 / c8 / c24 | decode code c1 / c8 / c24 | decode at 32K / 128K | tokens per step (speedbench) | thinking c24 per request | quality gsm8k /200 | quality qeval /75 | quality lc /20 | speedbench guard |
|---|---|---|---|---|---|---|---|---|---|---|
| [KindlingAI gr8 bit225 fast](recipes/kindlingai-gr8-bit225.md) | A | n/a (see notes) | n/a (see notes) | 49.7 / 25.7 | 2.63 | - | 195.3 (193-198) | 68.3 (67-71) | 20.0 (20-20) | 30/30 |
| [Frankengine TP=1 FP8](recipes/frankengine-fp8.md) | A | 75.2 / 162.6 / 321.4 | 81.3 / 159.8 / 323.4 | 81.6 / 58.8 | 2.83 | 19.9 | 195.7 (195-196) | 69.0 (69-69) | 20.0 (20-20) | 30/30 |
| [Frankengine TP=1 exact](recipes/frankengine-exact.md) | A | 66.1 / 153.9 / 312.9 | 73.9 / 159.3 / 316.8 | 68.3 / 43.8 | 2.80 | 19.0 | 196.3 (196-197) | 70.3 (69-72) | 20.0 (20-20) | 30/30 |
| [knapcio v2.9.8](recipes/knapcio-v2.9.8.md) (author's) | B | 66.5 / 205.3 / 375.6 | 79.3 / 207.7 / 408.5 | 70.2 / 49.2 | 2.74 | 26.1 | 197.0 (197-197) | 70.3 (70-71) | 20.0 (20-20) | 30/30 |
| [knapcio v2.9.8](recipes/knapcio-v2.9.8.md) (author's), 2nd box | A | 67.0 / 201.7 / 383.2 | 79.7 / 213.7 / 395.2 | 63.2 / 47.3 | 2.74 | 25.6 | 197.0 (197-197) | 70.3 (70-71) | 20.0 (20-20) | 30/30 |
| [MiaAI-Lab TensorFold](recipes/miaai-lab-tensorfold.md) defaults | A | 59.3 / 172.8 / - | 63.9 / 171.6 / - | 56.6 / 54.0 | 1.86 | - | 196.3 (195-197) | 72.3 (72-73) | 20.0 (20-20) | 30/30 |
| [MiaAI-Lab TensorFold exact](recipes/miaai-lab-tensorfold-exact.md) | A | 49.0 / 106.6 / - | 55.7 / 115.0 / - | 48.8 / 37.4 | 1.88 | - | 194.7 (194-195) | 71.0 (69-72) | 20.0 (20-20) | 30/30 |
| [tonyd2wild vLLM DFlash2](recipes/tonyd2wild-vllm-dflash2.md) | B | 43.1 / 165.6 / 338.1 | 47.0 / 165.2 / 350.9 | 43.0 / 33.3 | 2.97 | 19.8 | 195.7 (194-197) | 69.0 (67-71) | 20.0 (20-20) | 30/30 |
| [sxuff vLLM q8](recipes/sxuff-vllm-q8.md) | B | 35.9 / 122.5 / 131.5 | 42.5 / 133.9 / 154.6 | 60.2 / 36.5 | 2.38 | 30.6 | 197.3 (197-198) | 69.3 (68-71) | 20.0 (20-20) | 30/30 |
| [rnijhara SGLang](recipes/rnijhara-sglang.md) | A | 44.4 / 152.2 / 291.2 | 54.4 / 159.7 / 310.4 | 55.5 / 39.9 | 2.20 | 17.9 | 196.3 (195-198) | 69.0 (68-70) | 20.0 (20-20) | 30/30 |
| [SGLang cookbook cell](recipes/sglang-cookbook-stock.md) (stock) | B | 32.1 / 116.2 / 242.9 | 42.3 / 137.0 / 286.1 | 48.1 / 36.4 | 2.45 | 17.3 | 196.7 (195-198) | 67.7 (66-70) | 20.0 (20-20) | 30/30 |
| [Alssndr0 vLLM fastest](recipes/alssndr0-vllm-fastest.md) | B | 44.9 / 129.8 / 274.8 | 59.0 / 158.0 / 305.7 | 65.7 / 40.2 | 2.43 | 20.4 | 195.3 (193-197) | 68.3 (67-70) | 20.0 (20-20) | 30/30 |
| [KindlingAI gr8 EXLR8](recipes/kindlingai-gr8-exlr8.md) bit325 | A | n/a (see notes) | n/a (see notes) | 33.4 / 16.7 | 3.04 | - | 196.3 (196-197) | 70.7 (69-72) | 20.0 (20-20) | 30/30 |
| [Maxrio9 TensorFold EXL3](recipes/maxrio9-tensorfold-exl3.md) | A | 59.7 / 112.0 / - | 63.2 / 112.7 / - | 51.2 / 43.3 | 2.77 | - | 196.0 (195-197) | 68.3 (67-70) | 20.0 (20-20) | 30/30 |

Notes:
- KindlingAI bit325 decode-table cells are not reported: at reasoning effort `none` its frontend does not stream
  incrementally (the first token arrives after 3-11 s, then the text arrives in bursts, and 19 of 32 requests streamed
  no text), so the per-stream timing is meaningless. bit225 also failed to stream on 18 code requests; its decode cells
  are omitted too. Both recipes' speedbench and thinking cells (effort low / high) stream normally.
- Mia's previous `9e3cf20b` numbers are retained in [Previous measurements](recipes/miaai-lab-tensorfold.md#previous-measurements-2026-11-26); its new rows use `c3badf72`.
- The quality test was added to the harness during the day: for knapcio v2.9.8 (box A), Mia's previous defaults (box B) and
  tonyd2wild (box B) it ran in a second start of the same recipe, after the speed runs; for the others in the same start.
  Mia's image was built on each box from the same pinned sources.
- Updated rows belong to the 2026-11-27 cohort; the raw Mia timestamps cross midnight into November 28.
- knapcio v2.9.8's box-B run has no thinking-c8 cell (the c8 step was added to the harness after that run); its box-A run has one.
- "Cached-32K TTFT" is the time to first token for a second question on a 32K-token document that the server has just
  prefilled. KindlingAI keeps no prefix cache by default (`REUSE_PREFIX=0`); the updated Mia profiles have 16.0 / 16.1 GiB prompt caches.
  Frankengine's cached-32K requests took 8.00 / 9.47 s, about the same as cold requests in this workload.

## Key findings

1. **Single stream with reasoning on (speedbench all-73, c1):** KindlingAI bit225 fast 86.9 tok/s (lossy), Frankengine
   FP8 85.3 (lossy), Frankengine exact 76.8 (lossless), knapcio v2.9.8 73.3-73.7 (two boxes, retained v2.9.7 text results).
   Updated Mia defaults / exact: 58.6 / 51.9. Single runs can swing by a few percent.
2. **Many concurrent thinking streams (c24, 48 x 4,096 tokens):** knapcio 528-548 tok/s aggregate, Alssndr0 404,
   Frankengine FP8 394 / exact 370, tonyd2wild 385, rnijhara 371, stock SGLang 362, sxuff 234 (8 running).
   KindlingAI bit225 / bit325 and Mia defaults have 8 slots; Mia exact has 4. Their c8 offered-load aggregates are
   162 / 141 / 218 / 158 tok/s respectively; the last queues over four slots. Maxrio9 c8: 104.
3. **Prefill:** knapcio 5.7K / 5.3K / 3.9K tok/s at 8K / 32K / 128K; Frankengine FP8 4.7K / 4.6K / 3.8K,
   exact 4.1K / 3.9K / 2.8K; updated Mia defaults 3.9K / 3.7K / 2.9K, exact 3.2K / 3.1K / 2.6K.
   Frankengine's short-prompt median TTFT is 50 / 54 ms; Mia's is 69 / 77 ms (speedbench).
4. **Context and KV:** Maxrio9 has the largest reported pool (5.34M FP8 tokens, 1M per request); knapcio 2.34M bit-exact
   tokens, KindlingAI bit225 / bit325 1.18M. Frankengine and updated Mia pool totals are unknown.
   All 128K needles passed; all applicable 240K needles passed. KindlingAI caps a request at 147,456 tokens.
5. **Quality (small test, 295 items x 3 runs):** new per-run totals range from 280 to 290; the highest new mean is Mia
   defaults 288.7 and the lowest bit225 283.7. The original ~4-item detection limit describes the November 26 sample;
   bit225's 280 / 282 / 289 spread needs more repeats for a precise comparison. These results rule out gross breakage,
   and do not establish equal quality or small quality differences.
6. **Memory and startup:** Frankengine FP8 / exact and both KindlingAI profiles start in 15 s, Maxrio9 in 32 s,
   updated Mia in 66 s. knapcio retains the smallest observed free-memory margin (3.9-4.7 GiB); new-row minima are
   9.7-59.4 GiB. No memory guard fired.
7. **The authors' own numbers reproduce on these boxes with their own harness** (tonyd2wild within 1-3 %); they are higher than
   the speedbench column because that harness turns reasoning off. On tonyd2wild's harness the order of the three servers
   tested was the same as on speedbench (next section, original November 26 versions).

## Why the authors' own numbers are higher

This cross-harness check retains the original 2026-11-26 versions, including Mia `9e3cf20b` and knapcio v2.9.7.

Several authors report higher single-stream numbers than the speedbench column above (for example tonyd2wild: 95 tok/s on
code, Mia's AI Lab: 106.7 tok/s on code). To check whether the harness or the hardware explains it, tonyd2wild's own
benchmark (`bench/bench_inkling.py` from its repository: thinking off, temperature 0, 1,024 tokens, 8 prompt types x 5
prompts, c1 only) was run on these boxes against tonyd2wild's server, Mia's server and the knapcio server. Mia's own
benchmark script (`tools/bench_streams.py`) imports a `tools/bench.py` that is not in its repository, so it could not be run
as published; tonyd2wild has measured Mia's engine with its bench, which makes it the common reference. tonyd2wild's and
knapcio's rows ran on box B for both harnesses; Mia's tonyd2wild-bench row ran on box B and its speedbench row on box A
(a second speedbench pass on box B gave 57.98).

| server | tonyd2wild's bench, c1, thinking off: mean of 8 types / coding / prose (tok/s) | speedbench full, c1, effort low: all-73 / code / prose (tok/s) | the authors' own figure |
|---|---|---|---|
| tonyd2wild vLLM DFlash2 | 87.2 / 94.6 / 72.4 | 51.50 / 59.17 / 45.07 | mean 88, coding 95 (its README) |
| MiaAI-Lab TensorFold defaults | 100.5 / 97.2 / 84.9 | 58.08 / 66.91 / 54.95 | 105.5 mean (tonyd2wild's README, same bench); 106.7 code, own harness |
| knapcio v2.9.7 | 112.0 / 114.5 / 102.5 | 73.70 / 82.43 / 65.78 | speedbench all-73 73.36 (its README) |

- tonyd2wild's published numbers reproduce on these boxes within 1-3 % on its own benchmark (per type: coding 94.6 vs 95,
  math 81.3 vs 82, json 90.2 vs 91, html 82.7 vs 84, prose 72.4 vs 73, narrative 71.1 vs 72, summary 75.0 vs 77, counting
  130.4 vs 132). Mia's TensorFold measured 100.5 here against the 105.5 tonyd2wild published for the same engine. Mia's
  106.7 is from its own prompts, which are not published.
- The difference between the two harnesses is the reasoning: tonyd2wild's benchmark turns thinking off and generates
  answers (code, JSON, counting) that drafts predict well; speedbench keeps the model's default reasoning on (effort low),
  and about two thirds of its decode tokens are reasoning prose, which drafts predict less well. Speedbench numbers are
  therefore lower for every recipe; the order of the recipes is the same on both harnesses.
- Reasoning effort was honoured by every engine (METHOD.md, fairness audit), and a second warm pass changed no result by
  more than 0.2 %.

## Not run

| candidate | why not run |
|---|---|
| [alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) | targets one RTX 3090 (x86 Linux / Windows, CUDA or HIP); no GB10 / aarch64 build is documented |
| [dedene/Inkling-2-Mini-DGX-Spark](https://github.com/dedene/Inkling-2-Mini-DGX-Spark) | Docker Compose around the stock vLLM image and DSpark with a 32 GiB KV cap; close to the stock vLLM recipe; time |
| [muratangin187/inkling-dgx-spark](https://github.com/muratangin187/inkling-dgx-spark) | stock SGLang image and DSpark with `--max-running-requests 1` (one request at a time), close to the cookbook cell; time |
| [sfxnz/Inkling-2-Mini-TensorFold-DGX-Spark](https://github.com/sfxnz/Inkling-2-Mini-TensorFold-DGX-Spark) | a second TensorFold recipe (FP8 KV, FP8 projections on by default), published the same day; time |
| pico (Picom-code, author of pico-dgx-ds4) | no public Inkling-2-Mini recipe found (GitHub, Hugging Face, 2026-11-26) |
| MiaAI-Lab, other Inkling repos | the RTX PRO 6000 and RTX 5090 TensorFold variants are not for the Spark |
| NVIDIA DGX Spark playbooks, TensorRT-LLM, llama.cpp | no Inkling-2-Mini Spark recipe published as of 2026-11-26 (llama.cpp support was still in open pull requests) |
| official vLLM recipe (`vllm/vllm-openai:nightly`) | represented by tonyd2wild's and sxuff's pinned vLLM images; not run separately |
| KindlingAI `k2`, Alssndr0 `lossless` | alternative tiers not run; KindlingAI bit225 fast is now measured above |

## Author-claimed numbers

From each recipe's README on 2026-11-26, each from its own harness, prompts and settings. Not comparable with the tables
above or with each other.

| recipe | claim (author's harness) |
|---|---|
| knapcio v2.9.7 | speedbench full all-73 73.36, prose 65.54, code 82.20; thinking c24 515.5 (v2.8) |
| MiaAI-Lab TensorFold | DFlash2, T=0.7, 512 tokens, thinking on: x1 prose 52.1 / code 74.3, x8 168.1 / 237.5; greedy, thinking off, 1,024 tokens: code 106.7, prose 65.1; prefill 8K / 32K / 128K 3,344 / 3,072 / 2,267 tok/s |
| tonyd2wild vLLM DFlash2 | thinking off, T=0, 1,024 tokens: coding / math / json / html 95 / 82 / 91 / 84, prose / narrative / summary / counting 73 / 72 / 77 / 132, mean of 8 types 88, 6 users 227 aggregate; prefill 2.1-2.8K tok/s |
| sxuff vLLM q8 | 66.7 tok/s median single stream (code 73.3, prose 45.6) on 9 greedy 160-token requests; 80 tok/s on a 1,500-token code answer |
| rnijhara SGLang | greedy 57.4, T=1 effort low 61.2, c4 101.4 aggregate; coding effort low 74.6, effort high 69.7 (2,048 tokens) |
| SGLang cookbook cell | GSM8K 93.93 (no speed claim) |
| Alssndr0 vLLM fastest | agentic replay 81.5; coding 1 stream 81.0, 4 streams 144.2; prose 1 stream 47.0; prefill 4K / 32K / 128K 4,265 / 4,508 / 3,532 |
| KindlingAI EXLR8 bit325 | code 90.6, math 105.2, prose 49.5, C=6 mixed 160.0; 8K prefill 3,484; boot 9.95 s |
| Maxrio9 EXL3 4.0bpw | 8,192-token prompt, 400 greedy tokens: 1 code 85.49, 1 prose 50.29, 8 mixed 96.38 |

## How to reproduce

```bash
git clone https://github.com/knapcio/inkling-2-mini-spark-bench && cd inkling-2-mini-spark-bench
export BENCH_ROOT=$HOME/spark-bench MODEL_DIR=$HOME/models/Inkling-2-Mini DRAFT_DIR=$HOME/models/Inkling-2-Mini-DFlash2
git clone https://github.com/knapcio/speedbench $BENCH_ROOT/speedbench && git -C $BENCH_ROOT/speedbench checkout e95a638
scripts/fetch_gsm8k.sh                                   # GSM8K for the quality test, sha256-checked
# clone each recipe at the commit in recipes/<name>.md into $BENCH_ROOT/src/<name> (knapcio, mia, tony, sxuff, rnijhara,
# alssndr0, kindling, kbit225 (kindlingai/recipes), frankengine, maxrio) and fetch its weights as its README says (pinned revisions in recipes/<name>.md)
scripts/run-recipe.sh tony tony-boxB                     # start, wait, measure everything, stop; results in $BENCH_ROOT/results/
python3 scripts/summarize.py $BENCH_ROOT/results && python3 scripts/mktable.py $BENCH_ROOT/results
```

`scripts/run-recipe.sh` holds the exact start command of every recipe; `scripts/cmpbench.sh` runs the measurements in a
fixed order (speedbench, thinking load, decode table, long context, needles, guard, quality); a label ending in `-qx` runs
only the quality test and the cross-harness step. One recipe at a time per Spark: unified memory is shared by the GPU and
the host.

## Results files

`results/<label>/`: speedbench JSON, thinking-load JSON lines, decode table, long-context JSON, needles, guard, the three
quality runs (`inkqc/`), the MemAvailable trace (`mem.tsv`), start-up and launch logs and the server log (gzipped). Labels
end in `-boxA` / `-boxB`. The five new result sets use this same layout. Hostnames and local path roots are replaced
with box labels and generic variables; measurement values and responses are retained. Server logs are checked and
sanitised as needed. bit225's explicit pool count is in its `server.log`; Frankengine and updated Mia totals are unknown.

## Credits

Thinking Machines Lab for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini); Inco AI for
[DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2); the recipe authors:
[Alexintosh](https://github.com/Alexintosh/Frankengine) (Frankengine),
[MiaAI-Lab](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) (with
[TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart and contributors, Jürgen Schmied's Inkling 2 Mini CUDA engine),
[tonyd2wild](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark),
[sxuff](https://github.com/sxuff/inkling-2-mini-spark),
[rnijhara](https://github.com/rnijhara/inkling-2-mini-dgx-spark),
[Alssndr0](https://github.com/Alssndr0/inkling-2-mini-dgx-spark),
[KindlingAI](https://github.com/kindlingai/inkling-2-mini-exlr8-1x-spark) ([gr8](https://github.com/kindlingai/gr8), [recipes](https://github.com/kindlingai/recipes)),
[Maxrio9](https://github.com/Maxrio9/inkling-2-mini-exl3-recipes),
the [SGLang](https://github.com/sgl-project/sglang) cookbook and [vLLM](https://github.com/vllm-project/vllm) projects, and
[knapcio](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark). GSM8K: [openai/grade-school-math](https://github.com/openai/grade-school-math) (MIT).

MIT licence for this repository's scripts and documents ([LICENSE](LICENSE)).
