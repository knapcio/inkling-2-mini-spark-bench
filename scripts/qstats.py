#!/usr/bin/env python3
"""qstats.py RESULTS_DIR: detection limit of the 3-run quality test from the run-to-run spread of the recipes that
serve the official weights with BF16-exact KV (pooled within-recipe SD), and from this recipe alone."""
import json, math, os, statistics, sys
base = sys.argv[1]
rows = {r["label"]: r for r in json.load(open(os.path.join(base, "summary.json")))}
LOSSLESS = ["knapcio-boxA-q", "tony-boxB-qx", "sxuff-boxB", "rnijhara-boxA", "stock-boxB", "mia-exact-boxA"]
T = {2: 4.303, 4: 2.776, 6: 2.447, 8: 2.306, 10: 2.228, 12: 2.179, 14: 2.145, 16: 2.120, 18: 2.101}
for key in ("q_total", "q_gsm8k", "q_qeval", "q_lc"):
    groups = [rows[l][key] for l in LOSSLESS if l in rows and rows[l].get(key) and len(rows[l][key]) == 3]
    if not groups:
        continue
    ss = sum(sum((x - statistics.mean(g)) ** 2 for x in g) for g in groups); df = sum(len(g) - 1 for g in groups)
    sp = math.sqrt(ss / df)
    dl = T.get(df, 2.0) * sp * math.sqrt(2 / 3)
    own = rows.get("knapcio-boxA-q", {}).get(key)
    so = statistics.stdev(own) if own else float("nan")
    print(f"{key}: {len(groups)} recipes, pooled SD {sp:.2f} items (df {df}) -> 95 % detection limit for a difference of two "
          f"3-run means {dl:.1f} items; knapcio v2.9.7 alone: SD {so:.2f} -> {4.303 * so * math.sqrt(2 / 3):.1f}")
