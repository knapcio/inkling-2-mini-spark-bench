# Method

## Disclosure

The benchmark was designed and run by the author of one of the compared recipes
([knapcio/Inkling-2-Mini-1x-DGX-Spark](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark), "this author's recipe" below).
The client scripts are the ones that recipe uses for its own release qualification, so its numbers on them are not a
surprise to its author. To limit that bias, every other recipe was run with its own documented default (or fastest
documented) profile, a second harness written by another recipe author was run against both sides (see the cross-harness
check in the README), and all raw results are in `results/`.

## Hardware and software

- Two identical NVIDIA DGX Spark systems ("box A" and "box B"): GB10 (sm_121), 121.6 GiB unified memory (MemTotal 127,600,812
  kB), DGX OS 7.5.0 (OTA 7.6.0), kernel 6.17.0-1032-nvidia, driver 580.178.04, Docker 29.6.2.
- GPU clock capped at 2200 MHz by the host's own timer on both boxes, unchanged during all runs (no recipe changed clocks).
  `vm.compaction_proactiveness` was 0 on both boxes (a prerequisite of the KindlingAI recipe).
- One server per box at a time. Before every recipe: no other model container, GPU idle, MemAvailable at least 100 GiB.
  After every recipe: container stopped and removed, port free.
- The client ran on the same box as the server, over 127.0.0.1, for every recipe. Total client concurrency never exceeded 24.

The 2026-11-27 update adds five runs on box A using the same client harness. Mia's runs cross midnight into
2026-11-28 Europe/Warsaw; the result timestamps are retained. knapcio v2.9.8 reuses the v2.9.7 text measurements because
`MM=0` leaves the text path unchanged. Historical fairness / cross-harness checks below refer to the November 26 versions.

## Harness

| metric | tool and settings |
|---|---|
| prose / all-73 / code c1 | [speedbench](https://github.com/knapcio/speedbench) 0.3.0 full mode. Prompt files used (md5): `speedbench-v1.json` `f463319e3cb71d1dbc9ddaf2566edbfc`, `speedbench-guard-v1.json` `7858060ecbf070a40a5224a54075d3ce`, identical to the public repository at `e95a638`. 73 frozen prompts in six categories, c1, temperature 0, 256 output tokens, reasoning effort `low` sent as `chat_template_kwargs.reasoning_effort`. Decode tok/s = (completion tokens - 1) / (last - first streamed token), geometric mean per category. The model always reasons, and reasoning tokens count as decode tokens (about two thirds of them on every engine) |
| speedbench warm-up | `--prime` (one request per prompt shape before timing), an 8K-token prefill warm-up, and 4 sentinel prompts repeated at the start and the end of the run |
| thinking c1 / c8 / c24 | `scripts/think_load.py`: seeded arithmetic puzzles, reasoning effort high, T=0.8, per-request seed, streamed. c1 = 3 requests x 2,048 max tokens, median per-request decode tok/s; c8 = 16 x 4,096; c24 = 48 x 4,096; aggregate tok/s = all completion tokens / wall time |
| decode table | `scripts/decode_table.py`: speedbench's prose and code prompts, T=0, 256 tokens, effort none, closed-loop streams at c1 / c8 / c24 |
| prefill, cached TTFT, long-context decode | speedbench `longctx`: per size 2 documents with a unique salt (cold prefill tok/s = prompt tokens / TTFT) and the same documents with a new question (cached TTFT); 512 decode tokens at 32K and 128K |
| needle | `scripts/sanity.py needle`: a passphrase at 128,023 prompt tokens for every recipe; at 240,104 tokens where the recipe's per-request limit allows it |
| startup | from the start command to the first successful 1-token chat completion; caches warm where the recipe keeps them (Mia's and the KindlingAI image builds/downloads are not included) |
| memory | MemAvailable every 2 s from the end of start-up to the end of the quality runs; a watchdog would stop the container below 3.5 GiB (it never fired) |
| KV pool | explicitly stated in a saved result log; otherwise unknown. bit225: `server.log`, 1,179,648 rows |

Each speed metric ran once per recipe; single runs swing by a few % (this author's recipe on box A vs box B: all-73 73.33 vs
73.70, thinking c24 547.5 vs 528.2). Recipes with 8 request slots (Mia defaults, KindlingAI, Maxrio9) reject or queue requests
above 8, so their concurrent cells stop at c8; sxuff's recipe runs at most 8 sequences and queues the rest, so its c24 cells
measure 8 running streams. Updated Mia exact has 4 slots; its c8 thinking / decode / quality requests queue over
four slots (not a measured c4 run), and no c24 cell was run. Frankengine serves 32 slots at 32K or one 262K request.

## Fairness audit

| check | result |
|---|---|
| (a) reasoning effort | `scripts/effprobe.py` sent 3 fixed prompts at effort none / low / high through `chat_template_kwargs` and through the top-level OpenAI field. SGLang (this author's recipe) and vLLM (tonyd2wild) honour both fields identically (completion tokens over the 3 prompts, none / low / high: SGLang 553 / 622 / 1,726, vLLM 726 / 590 / 1,437); TensorFold (Mia) 576 / 598 / 1,745. In every speedbench run, on every engine (gr8 and the prebuilt TensorFold included), the share of reasoning characters in the output is 0.71-0.76 and the reasoning token share 0.65-0.68 where the engine reports it, so all engines reasoned at a similar effort |
| (b) warm-up | speedbench's sentinel prompts run first and last; their speed at the end differed from the start by -5.7 % to +1.5 % (Maxrio9 +1.5 %, KindlingAI +0.1 %, this author's recipe -0.6 / +0.1 %, all others negative), so no recipe lost more than 1.5 % to a cold start. A second, warm speedbench pass on the same server gave tonyd2wild 51.68 vs 51.50, this author's recipe 73.82 vs 73.70, and Mia's defaults 57.98 (box B) vs 58.08 (box A) |
| (c) recommended settings | every recipe ran its documented default, or its documented fastest lossless tier (tonyd2wild: `launch_dflash2.sh`). At the original November 26 audit, KindlingAI `bit225` / `k2` were not run (bit225 fast was added November 27); Alssndr0 none (`fastest` is the default and was run), Mia none (its defaults already enable its lossy speed switches). Draft settings were each recipe's own (DSpark 7 or DFlash2 7 tokens; rnijhara block 4) |
| (d) client | loopback on the serving box for every recipe; same Python scripts; no proxy |

## Quality test

`scripts/inkqc.py` (frozen before its first run; item list sha256
`341bde518a20fe6c9700c1dcbcbbb33e525d7dc327aa4e1b2b09069e8dc8becd`, `python3 scripts/inkqc.py --list`):

- 200 GSM8K test items (0-199), 10-shot chain of thought, max 2,048 tokens, graded on the final number;
- 75 auto-graded tasks: 25 code (run against hidden asserts in an isolated interpreter), 8 JSON, 14 math, 16 reasoning,
  7 format, 5 prose (length / degeneration), each behind a fixed ~1.1K-token preamble, max tokens = task budget + 1,536;
- 20 long-context lookups (5 each at about 4K / 8K / 16K / 32K tokens; single and two-hop), max 1,024 tokens.

Every recipe: reasoning effort low, temperature 0.6, top_p 1, the same max tokens, three runs with seeds 1, 2, 3 (each
request's seed = 1,000,003 x run seed + item index), all 295 items in one pool at c24 (c8 offered load for recipes with 8 slots and the updated four-slot Mia exact profile).
Every engine honoured the seed: between two runs of the same server, 61-75 of the 295 replies were identical.

What it can and cannot show. The detection limit below is the smallest difference between two recipes' 3-run means that
the observed run-to-run spread can resolve at 95 % (pooled within-recipe standard deviation of the recipes that serve the
official weights with BF16-exact KV, t-distribution, 3 runs per side). GSM8K at this size sits near its ceiling (193-198
of 200 for every recipe), and the long-context lookups were 20 / 20 everywhere, so the test catches gross degradation
(broken KV, a bad re-quantisation, a parser that drops answers), not differences of 1-2 %. It is a small sample: in this run the limit was about 4 of 295 items (1.3 %) for
the total, 2 items for GSM8K and 3 for the 75 tasks.

Detection limits from this run (`scripts/qstats.py`):

```
q_total: 6 recipes, pooled SD 2.16 items (df 12) -> 95 % detection limit for a difference of two 3-run means 3.8 items; knapcio v2.9.7 alone: SD 0.58 -> 2.0
q_gsm8k: 6 recipes, pooled SD 1.13 items (df 12) -> 95 % detection limit for a difference of two 3-run means 2.0 items; knapcio v2.9.7 alone: SD 0.00 -> 0.0
q_qeval: 6 recipes, pooled SD 1.58 items (df 12) -> 95 % detection limit for a difference of two 3-run means 2.8 items; knapcio v2.9.7 alone: SD 0.58 -> 2.0
q_lc: 6 recipes, pooled SD 0.00 items (df 12) -> 95 % detection limit for a difference of two 3-run means 0.0 items; knapcio v2.9.7 alone: SD 0.00 -> 0.0
```
