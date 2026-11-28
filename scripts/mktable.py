#!/usr/bin/env python3
"""mktable.py RESULTS_DIR: the README tables from summarize.py's summary.json (one speed run + one quality set per row)."""
import json, os, statistics, sys

base = sys.argv[1]
rows = {r["label"]: r for r in json.load(open(os.path.join(base, "summary.json")))}

# speed label, quality label, recipe (link), engine, weights, KV, LOSSY (why), max concurrency, KV pool, max context
META = [
    ("kbit225-boxA", "kbit225-boxA", "[KindlingAI gr8 bit225 fast](recipes/kindlingai-gr8-bit225.md)", "gr8, DFlash",
     "EXLR8 2.25 bpw re-quant", "not stated", "**yes**: 2.25 bpw re-quantised weights, MXFP8 dense / LM head", "8", "1,179,648", 147456),
    ("fe-fp8-boxA", "fe-fp8-boxA", "[Frankengine TP=1 FP8](recipes/frankengine-fp8.md)", "Frankengine, DFlash2 / DSpark",
     "official + FP8 dense / NVFP4 head copies", "FP8", "**yes**: FP8 KV + dense, NVFP4 head", "32 (32K per slot; 262K solo)", "unknown", 262144),
    ("fe-exact-boxA", "fe-exact-boxA", "[Frankengine TP=1 exact](recipes/frankengine-exact.md)", "Frankengine, DFlash2 / DSpark",
     "official, PICO12 + CERT_HEAD", "BF16", "no", "32 (32K per slot; 262K solo)", "unknown", 262144),
    ("knapcio-boxB", "knapcio-boxA-q", "[knapcio v2.9.8](recipes/knapcio-v2.9.8.md) (author's)", "SGLang + overlays, DFlash2",
     "official", "packed 12-bit global KV, bit-exact", "no", "48", "2,338,048", 262144),
    ("knapcio-boxA", "knapcio-boxA-q", "[knapcio v2.9.8](recipes/knapcio-v2.9.8.md) (author's), 2nd box", "same", "official", "same", "no",
     "48", "2,338,048", 262144),
    ("miaink-default-boxA", "miaink-default-boxA", "[MiaAI-Lab TensorFold](recipes/miaai-lab-tensorfold.md) defaults", "TensorFold, DFlash2",
     "official", "FP8", "**yes**: FP8 KV, FP8 attention projections and prompt attention, FP4 / MXFP8 prefill activations",
     "8", "unknown", 262144),
    ("miaink-exact-boxA", "miaink-exact-boxA", "[MiaAI-Lab TensorFold exact](recipes/miaai-lab-tensorfold-exact.md)",
     "TensorFold, DFlash2", "official", "BF16", "no", "4", "unknown", 262144),
    ("tony-boxB", "tony-boxB-qx", "[tonyd2wild vLLM DFlash2](recipes/tonyd2wild-vllm-dflash2.md)", "vLLM, DFlash2", "official",
     "BF16", "no", "vLLM default (>= 24)", "1,514,439", 262144),
    ("sxuff-boxB", "sxuff-boxB", "[sxuff vLLM q8](recipes/sxuff-vllm-q8.md)", "vLLM, DSpark (INT8 draft copies)", "official",
     "BF16", "no", "8 (queues above)", "722,238", 262144),
    ("rnijhara-boxA", "rnijhara-boxA", "[rnijhara SGLang](recipes/rnijhara-sglang.md)", "SGLang + patches, DSpark block 4",
     "official", "BF16", "no", "48", "1,048,192", 1048576),
    ("stock-boxB", "stock-boxB", "[SGLang cookbook cell](recipes/sglang-cookbook-stock.md) (stock)", "SGLang, DSpark", "official",
     "BF16", "no", "48", "501,888", 1048576),
    ("alssndr0-boxB", "alssndr0-boxB", "[Alssndr0 vLLM fastest](recipes/alssndr0-vllm-fastest.md)", "vLLM + overlays, DSpark",
     "official + INT8 decode copies", "BF16", "**yes**: INT8 attention / LM-head decode weights, two rounding-level kernels",
     "vLLM default (>= 24)", "654,225 (64 GiB cap)", 262144),
    ("kindling-boxA", "kindling-boxA", "[KindlingAI gr8 EXLR8](recipes/kindlingai-gr8-exlr8.md) bit325", "gr8, DFlash",
     "EXLR8 3.25 bpw re-quant", "not stated", "**yes**: re-quantised weights", "8", "8 x 147,456 = 1,179,648", 147456),
    ("maxrio-boxA", "maxrio-boxA", "[Maxrio9 TensorFold EXL3](recipes/maxrio9-tensorfold-exl3.md)", "TensorFold 1.3.4, DFlash2 (FP8)",
     "EXL3 4.0 bpw re-quant", "FP8", "**yes**: re-quantised weights, FP8 KV", "8", "5,337,088", 1048576),
]
POOLS = {"ALS_POOL": os.environ.get("ALS_POOL", "64 GiB")}


def f(x, nd=1):
    return "-" if x is None else (f"{x:,.{nd}f}" if isinstance(x, (int, float)) else str(x))


def q(r, key="q_total"):
    if not r or not r.get(key):
        return "-"
    t = r[key]
    return f"{statistics.mean(t):.1f} ({min(t)}-{max(t)})"


def needles(r):
    a = "128K " + ("PASS" if str(r.get("needle128k", "")).startswith("PASS") else r.get("needle128k", "-"))
    if r.get("needle240k"):
        a += ", 240K " + ("PASS" if r["needle240k"].startswith("PASS") else r["needle240k"])
    return a


hdr = ["recipe", "box", "engine", "weights", "KV", "LOSSY? (why)", "all-73 c1", "prose c1", "code c1", "thinking c1",
       "thinking c8 agg", "thinking c24 agg", "max concurrency", "prefill 8K / 32K / 128K tok/s", "cached-32K TTFT s",
       "max context, needle", "KV pool tokens", "startup s", "worst MemAvailable GiB", "quality /295 (3 runs)"]
print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
for lab, ql, name, eng, w, kv, lossy, mc, pool, ctx in META:
    r = rows.get(lab)
    if not r or "sb_ALL" not in r:
        continue
    box = "A" if lab.endswith("boxA") else "B"
    pf = " / ".join(f(r.get(k), 0) for k in ("pf_8k", "pf_32k", "pf_128k"))
    print(f"| {name} | {box} | {eng} | {w} | {kv} | {lossy} | {f(r.get('sb_ALL'), 2)} | {f(r.get('sb_prose'), 2)} | "
          f"{f(r.get('sb_code'), 2)} | {f(r.get('think_c1_med'))} | {f(r.get('think_c8_agg'))} | "
          f"{f(r.get('think_c24_agg')) if r.get('think_c24_agg') else ('n/a (4 slots)' if lab == 'miaink-exact-boxA' else 'n/a (8 slots)')} | {mc} | {pf} | "
          f"{f(r.get('ttft_cached_32k'), 2)} | {ctx:,}, {needles(r)} | {POOLS.get(pool, pool)} | {f(r.get('ready_s'), 0)} | "
          f"{f(r.get('mem_worst_gib'), 1)} | {q(rows.get(ql))} |")

print()
hdr2 = ["recipe", "box", "decode prose c1 / c8 / c24", "decode code c1 / c8 / c24", "decode at 32K / 128K",
        "tokens per step (speedbench)", "thinking c24 per request", "quality gsm8k /200", "quality qeval /75",
        "quality lc /20", "speedbench guard"]
print("| " + " | ".join(hdr2) + " |"); print("|" + "---|" * len(hdr2))
for lab, ql, name, *_ in META:
    r = rows.get(lab)
    if not r or "sb_ALL" not in r:
        continue
    qr = rows.get(ql) or {}
    box = "A" if lab.endswith("boxA") else "B"
    pr = " / ".join(f(r.get(f"dt_prose_c{c}")) for c in (1, 8, 24))
    co = " / ".join(f(r.get(f"dt_code_c{c}")) for c in (1, 8, 24))
    if lab.startswith(("kindling", "kbit225")):
        pr = co = "n/a (see notes)"
    print(f"| {name} | {box} | {pr} | {co} | {f(r.get('dec_32k'))} / {f(r.get('dec_128k'))} | {f(r.get('sb_tps'), 2)} | "
          f"{f(r.get('think_c24_med'))} | {q(qr, 'q_gsm8k')} | {q(qr, 'q_qeval')} | {q(qr, 'q_lc')} | {r.get('guard', '-')} |")
