#!/usr/bin/env python3
"""summarize.py RESULTS_DIR [LABEL ...]: one row per result dir (cmpbench.sh layout) as markdown + JSON."""
import json, os, re, sys


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def row(d):
    r = {"label": os.path.basename(d)}
    st = open(os.path.join(d, "startup.txt")).read() if os.path.exists(os.path.join(d, "startup.txt")) else ""
    m = re.search(r"ready_s (\d+)", st); r["ready_s"] = int(m.group(1)) if m else None
    m = re.search(r"host (\S+)", st); r["host"] = m.group(1) if m else None
    sb = load(os.path.join(d, "speedbench.json"))
    if sb:
        s = sb["summary"]
        for k in ("prose", "code", "structured", "agentic", "multilingual", "longctx", "ALL"):
            if k in s:
                r["sb_" + k] = s[k].get("geomean_tok_s")
        r["sb_failed"] = s.get("failed")
        r["sb_tps"] = s["ALL"].get("median_tokens_per_step")
        r["sb_ttft_ms"] = s["ALL"].get("median_ttft_ms")
    th = os.path.join(d, "think.jsonl")
    if os.path.exists(th):
        for line in open(th):
            try:
                t = json.loads(line)
            except Exception:
                continue
            c = t["concurrency"]
            r[f"think_c{c}_agg"] = t["aggregate_tok_s"]; r[f"think_c{c}_med"] = t["per_request_decode_tok_s_median"]
            r[f"think_c{c}_failed"] = t["failed"]; r[f"think_c{c}_ttft"] = t.get("ttft_median_s")
    dt = load(os.path.join(d, "decode.json"))
    if dt:
        for typ, cells in dt["table"].items():
            for c, cell in cells.items():
                r[f"dt_{typ}_c{c}"] = cell["per_stream_tok_s"] if c == "1" else cell["aggregate_tok_s"]
                if cell.get("failed"):
                    r[f"dt_{typ}_c{c}_failed"] = cell["failed"]
    lc = load(os.path.join(d, "longctx.json"))
    if lc:
        for t in lc["table"]:
            k = t["context"] // 1024
            r[f"pf_{k}k"] = t.get("prefill_tok_s"); r[f"ttft_cached_{k}k"] = t.get("ttft_cached_s")
            r[f"ttft_cold_{k}k"] = t.get("ttft_cold_s"); r[f"lc_failed_{k}k"] = t.get("n_failed")
            if t.get("decode_tok_s") is not None:
                r[f"dec_{k}k"] = t["decode_tok_s"]
    for n in ("needle128k", "needle240k"):
        j = load(os.path.join(d, n + ".json"))
        if j and j.get("results"):
            x = j["results"][0]; r[n] = ("PASS" if x.get("pass") else "FAIL") + f" ({x.get('prompt_tokens')} tok)"
    g = load(os.path.join(d, "guard.json"))
    if g and g.get("guard"):
        items = g["guard"]["items"]; r["guard"] = f"{sum(1 for i in items if i.get('pass'))}/{len(items)}"
    qd = os.path.join(d, "inkqc")
    if os.path.isdir(qd):
        runs = [load(os.path.join(qd, f)) for f in sorted(os.listdir(qd)) if f.endswith(".json")]
        runs = [x for x in runs if x]
        if runs:
            r["q_n"] = len(runs)
            r["q_total"] = [x["correct"] for x in runs]
            for fam in ("gsm8k", "qeval", "lc"):
                r["q_" + fam] = [x["families"][fam][0] for x in runs]
            r["q_wall"] = [x["wall_s"] for x in runs]; r["q_len"] = [x["length_finishes"] for x in runs]
            r["q_failed"] = [x["failed_requests"] for x in runs]
            r["q_items_sha"] = runs[0]["items_sha256"][:8]
    mp = os.path.join(d, "mem.tsv")
    if os.path.exists(mp):
        vals = []
        for line in open(mp):
            try:
                vals.append(float(line.split("\t")[1]))
            except Exception:
                pass
        r["mem_worst_gib"] = min(vals) if vals else None
    r["memguard"] = os.path.exists(os.path.join(d, "MEMGUARD"))
    return r


def main():
    base = sys.argv[1]
    labels = sys.argv[2:] or sorted(x for x in os.listdir(base) if os.path.isdir(os.path.join(base, x)))
    rows = [row(os.path.join(base, l)) for l in labels]
    json.dump(rows, open(os.path.join(base, "summary.json"), "w"), indent=1)
    cols = ["label", "host", "sb_prose", "sb_ALL", "sb_code", "sb_tps", "think_c1_med", "think_c24_agg", "think_c8_agg",
            "dt_prose_c1", "dt_prose_c8", "dt_prose_c24", "dt_code_c1", "dt_code_c8", "dt_code_c24",
            "pf_8k", "pf_32k", "pf_128k", "ttft_cached_32k", "dec_32k", "dec_128k", "needle128k", "needle240k", "guard", "q_total", "q_gsm8k", "q_qeval", "q_lc", "q_wall",
            "ready_s", "mem_worst_gib"]
    print("| " + " | ".join(cols) + " |"); print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")


main()
